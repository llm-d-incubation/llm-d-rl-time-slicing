package store

import (
	"context"
	"fmt"
	"sync"
	"time"

	pb "github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/api/v1alpha1"
)

// GroupLockStore defines the interface for persisting lock state for a specific group.
type GroupLockStore interface {
	GetLock(ctx context.Context) (string, error)
	Lock(ctx context.Context, jobID string) error
	Unlock(ctx context.Context, jobID string) error
}

// GroupSpec defines the specification of desired end state of a time-slice group.
type GroupSpec struct {
	mu        sync.RWMutex
	lockStore GroupLockStore
	// lockingJob is job we want to hold the lock.
	lockingJob string
	queue      *WaitingJobQueue
	// activeJob is job for which we want context loaded on nodes.
	// This can be non-empty when lockingJob is empty as an optimization
	// when there is no one waiting to be the locking job.
	activeJob string
	// lockRequests tracks the Acquire calls in flight per job, so that a cancelled
	// call only withdraws the job's request when no other call is still waiting on it.
	lockRequests map[string]*lockRequest
	// grant identifies the current lock grant: it is incremented every time a
	// job takes the lock, so a retention recorded for an earlier grant does not
	// apply to a later one.
	grant uint64
	// withdrawGrant is the grant whose withdrawal by CancelLockRequest failed to
	// unlock in the lock store; TryPromote retries that unlock. Zero if none.
	withdrawGrant uint64
}

// lockRequest is the state shared by the in-flight Acquire calls of one job.
type lockRequest struct {
	calls int
	// keepGrant is the grant that must outlive a cancelled call: the job already
	// held it when a call started, or a call returned it to its caller. Zero if
	// none. It only applies while that grant is still the current one.
	keepGrant uint64
}

// GroupStatus represents the current status of a time-slice group.
// Updated by the controller reconcile loop.
type GroupStatus struct {
	mu             sync.RWMutex
	nodes          []string
	state          pb.GroupStatus_State
	stateTimestamp time.Time
	// loadedJob is a job that the controller has loaded all
	// the snapshotted context for on the nodes. Context for all
	// other jobs will have been offloaded as well.
	loadedJob string
}

func (s *GroupStatus) Nodes() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return append([]string(nil), s.nodes...)
}

func (s *GroupStatus) SetNodes(nodes []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.nodes = append([]string(nil), nodes...)
}

func (s *GroupStatus) State() (pb.GroupStatus_State, time.Time) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.state, s.stateTimestamp
}

func (s *GroupStatus) SetState(state pb.GroupStatus_State) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state == state {
		return
	}
	s.state = state
	s.stateTimestamp = time.Now()
}

func (s *GroupStatus) LoadedJob() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.loadedJob
}

func (s *GroupStatus) SetLoadedJob(jobID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.loadedJob = jobID
}

// Group represents the in-memory and persistent state of a time-slice group.
type Group struct {
	id     string
	spec   *GroupSpec
	status *GroupStatus
}

// NewGroup creates a new Group and initializes its locking state from the lockStore if available.
func NewGroup(ctx context.Context, id string, lockStore GroupLockStore) (*Group, error) {
	group := &Group{
		id: id,
		spec: &GroupSpec{
			lockStore: lockStore,
			queue:     NewWaitingJobQueue(),
		},
		status: &GroupStatus{
			state:          pb.GroupStatus_STATE_UNSPECIFIED,
			stateTimestamp: time.Now(),
		},
	}

	if lockStore != nil {
		lockingJob, err := lockStore.GetLock(ctx)
		if err != nil {
			return nil, fmt.Errorf("failed to get lock status for group %s: %w", id, err)
		}
		group.spec.lockingJob = lockingJob
		group.spec.activeJob = lockingJob
		if lockingJob != "" {
			// A restored lock is a grant too; grant 0 means none.
			group.spec.grant = 1
		}
	}

	return group, nil
}

func (g *Group) ID() string {
	return g.id
}

// Spec returns the GroupSpec for the group.
func (g *Group) Spec() *GroupSpec {
	// No lock is safe here because the pointer is not
	// modifiable after the Group is created. Fields
	// on the spec itself are controlled by the internal mutex.
	return g.spec
}

// Status returns the GroupStatus.
func (g *Group) Status() *GroupStatus {
	return g.status
}

// Delete deletes the group by releasing its lock if it is currently held.
func (g *Group) Delete(ctx context.Context) error {
	return g.spec.Delete(ctx)
}

// Methods on GroupSpec

// ActiveJob returns the job ID for which the context should be loaded on nodes.
func (s *GroupSpec) ActiveJob() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.activeJob
}

// LockingJob returns the job ID that currently holds the lock, or empty if none.
func (s *GroupSpec) LockingJob() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.lockingJob
}

// GetWaitingJobQueue returns the queue of jobs waiting for the lock.
func (s *GroupSpec) GetWaitingJobQueue() *WaitingJobQueue {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.queue
}

// Delete cleans up the spec information.
func (s *GroupSpec) Delete(ctx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lockingJob == "" {
		return nil
	}
	return s.unlock(ctx, s.lockingJob)
}

// lock assumes s.mu is held.
func (s *GroupSpec) lock(ctx context.Context, jobID string) error {
	if s.lockStore != nil {
		if err := s.lockStore.Lock(ctx, jobID); err != nil {
			return err
		}
	}
	s.lockingJob = jobID
	s.activeJob = jobID
	s.grant++
	s.withdrawGrant = 0
	return nil
}

// unlock assumes s.mu is held.
func (s *GroupSpec) unlock(ctx context.Context, jobID string) error {
	if s.lockStore != nil {
		if err := s.lockStore.Unlock(ctx, jobID); err != nil {
			return err
		}
	}
	s.lockingJob = ""
	s.withdrawGrant = 0
	// Notice we do not clear the active job. This is because
	// we actually want to leave the context on the machines until
	// there is a new job that wants to lock the group.
	return nil
}

// GroupSnapshot represents an immutable, point-in-time copy of a Group's state.
type GroupSnapshot struct {
	ID               string
	Nodes            []string
	State            pb.GroupStatus_State
	StateTimestamp   time.Time
	LockingJob       string
	ActiveJob        string
	WaiterQueueDepth int
	LoadedJob        string
}

// Snapshot returns a consistent, point-in-time snapshot of the group's state.
func (g *Group) Snapshot() *GroupSnapshot {
	g.status.mu.RLock()
	defer g.status.mu.RUnlock()

	// Deep copy nodes slice
	nodes := make([]string, len(g.status.nodes))
	copy(nodes, g.status.nodes)

	loadedJob := g.status.loadedJob

	g.spec.mu.RLock()
	defer g.spec.mu.RUnlock()

	return &GroupSnapshot{
		ID:               g.id,
		Nodes:            nodes,
		State:            g.status.state,
		StateTimestamp:   g.status.stateTimestamp,
		LockingJob:       g.spec.lockingJob,
		ActiveJob:        g.spec.activeJob,
		WaiterQueueDepth: g.spec.queue.Len(),
		LoadedJob:        loadedJob,
	}
}

// TryPromote attempts to promote the next waiting job in the queue to be the locking job
// if the group is currently unlocked.
func (s *GroupSpec) TryPromote(ctx context.Context) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.lockingJob != "" {
		if s.withdrawGrant == 0 || s.withdrawGrant != s.grant {
			return false, nil
		}
		// A cancelled Acquire's withdrawal could not unlock in the lock store;
		// retry it so the next waiter is not blocked behind a job whose caller
		// has gone.
		if err := s.unlock(ctx, s.lockingJob); err != nil {
			return false, fmt.Errorf("failed to release the lock of a cancelled acquire: %w", err)
		}
	}

	nextJobID, ok := s.queue.Peek()
	if !ok {
		return false, nil
	}

	if err := s.lock(ctx, nextJobID); err != nil {
		return false, fmt.Errorf("failed to lock promoted job %s: %w", nextJobID, err)
	}

	s.queue.Dequeue()
	return true, nil
}

// Yield releases the lock for the current job.
func (s *GroupSpec) Yield(ctx context.Context, jobID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	return s.unlock(ctx, jobID)

	// Note that promoting the next job to take the lock is
	// done in the reconiliation loop to not block a RL job trying
	// to yield their job if there is a temporary issue locking for next job.
}

// RequestLock requests a lock for the given job.
// If the job already holds the lock, it returns immediately.
// Otherwise, it enqueues the job in the waiting queue.
func (s *GroupSpec) RequestLock(jobID string) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.lockingJob == jobID {
		return
	}

	s.queue.Enqueue(jobID)
}

// StartLockRequest requests the lock for jobID like RequestLock, on behalf of one
// Acquire call. Every call must be ended with FinishLockRequest or CancelLockRequest.
func (s *GroupSpec) StartLockRequest(jobID string) {
	s.mu.Lock()
	defer s.mu.Unlock()

	req, ok := s.lockRequests[jobID]
	if !ok {
		if s.lockRequests == nil {
			s.lockRequests = make(map[string]*lockRequest)
		}
		req = &lockRequest{}
		s.lockRequests[jobID] = req
	}
	req.calls++

	if s.lockingJob == jobID {
		// The job holds the lock as this call starts, so the call returns it
		// to its caller; a pending withdrawal no longer applies.
		req.keepGrant = s.grant
		s.withdrawGrant = 0
		return
	}
	s.queue.Enqueue(jobID)
}

// FinishLockRequest ends an Acquire call that returned to its caller.
// granted reports whether the call handed the lock to the caller. A call that
// failed for another reason leaves the job's request in place, since its caller
// is expected to retry.
func (s *GroupSpec) FinishLockRequest(jobID string, granted bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	req, ok := s.lockRequests[jobID]
	if !ok {
		return
	}
	if granted && s.lockingJob == jobID {
		req.keepGrant = s.grant
	}
	s.endCall(jobID, req)
}

// CancelLockRequest ends an Acquire call whose caller stopped waiting. If it was
// the job's last call in flight, and the lock was neither held before the calls
// started nor returned by one of them, the job's request is withdrawn: the job
// leaves the waiting queue, or releases the lock if it was already promoted.
// Only the current grant counts: a lock returned to a caller, released, and
// granted again is withdrawn. If releasing the lock fails, the withdrawal stays
// pending and TryPromote retries it. Reports whether the lock was released.
func (s *GroupSpec) CancelLockRequest(ctx context.Context, jobID string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	req, ok := s.lockRequests[jobID]
	if !ok {
		return false, nil
	}
	s.endCall(jobID, req)
	if req.calls > 0 {
		return false, nil
	}

	if s.lockingJob != jobID {
		s.queue.Remove(jobID)
		return false, nil
	}
	if req.keepGrant == s.grant {
		// The current grant was held before a call started or returned to a
		// caller. A retention recorded for an earlier grant does not count.
		return false, nil
	}
	if err := s.unlock(ctx, jobID); err != nil {
		// Leave the withdrawal pending: TryPromote retries the unlock.
		s.withdrawGrant = s.grant
		return false, err
	}
	return true, nil
}

// endCall assumes s.mu is held.
func (s *GroupSpec) endCall(jobID string, req *lockRequest) {
	req.calls--
	if req.calls <= 0 {
		delete(s.lockRequests, jobID)
	}
}

// SetActiveJob sets the active job.
// Primarily used for testing.
func (s *GroupSpec) SetActiveJob(jobID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.activeJob = jobID
}
