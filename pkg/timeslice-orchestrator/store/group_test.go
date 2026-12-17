package store_test

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"testing"
	"time"

	pb "github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/api/v1alpha1"
	"github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/store"
)

func TestGroup_GettersAndSetters(t *testing.T) {
	tests := []struct {
		name       string
		groupID    string
		nodes      []string
		lockingJob string
		state      pb.GroupStatus_State
		loadedJob  string
	}{
		{
			name:       "empty/nil values",
			groupID:    "",
			nodes:      nil,
			lockingJob: "",
			state:      pb.GroupStatus_STATE_UNSPECIFIED,
			loadedJob:  "",
		},
		{
			name:       "populated values",
			groupID:    "group-123",
			nodes:      []string{"node-a", "node-b"},
			lockingJob: "job-a",
			state:      pb.GroupStatus_STATE_IDLE,
			loadedJob:  "job-loaded",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var wrappedLockStore store.GroupLockStore
			if tc.lockingJob != "" {
				lockStore := store.NewMemLockStore()
				if err := lockStore.Lock(context.Background(), tc.groupID, tc.lockingJob); err != nil {
					t.Fatalf("failed to lock: %v", err)
				}
				wrappedLockStore = store.NewGroupLockStoreWrapper(lockStore, tc.groupID)
			}
			group, err := store.NewGroup(context.Background(), tc.groupID, wrappedLockStore)
			if err != nil {
				t.Fatalf("NewGroup failed: %v", err)
			}
			group.Status().SetNodes(tc.nodes)
			group.Status().SetLoadedJob(tc.loadedJob)

			if group.ID() != tc.groupID {
				t.Errorf("ID() = %q, want %q", group.ID(), tc.groupID)
			}

			if !reflect.DeepEqual(group.Status().Nodes(), tc.nodes) {
				t.Errorf("Nodes() = %+v, want %+v", group.Status().Nodes(), tc.nodes)
			}

			if group.Status().LoadedJob() != tc.loadedJob {
				t.Errorf("LoadedJob() = %q, want %q", group.Status().LoadedJob(), tc.loadedJob)
			}

			// Verify deep copy/mutation protection for Nodes
			if len(tc.nodes) > 0 {
				mutatedNodes := group.Status().Nodes()
				mutatedNodes[0] = "mutated"
				if reflect.DeepEqual(group.Status().Nodes(), mutatedNodes) {
					t.Errorf("mutating returned Nodes slice modified the internal state")
				}
			}

			if group.Spec().LockingJob() != tc.lockingJob {
				t.Errorf("LockingJob() = %q, want %q", group.Spec().LockingJob(), tc.lockingJob)
			}

			if group.Spec().ActiveJob() != tc.lockingJob {
				t.Errorf("ActiveJob() = %q, want %q", group.Spec().ActiveJob(), tc.lockingJob)
			}

			_, initialTimestamp := group.Status().State()
			beforeSet := time.Now()
			group.Status().SetState(tc.state)
			gotState, gotTimestamp := group.Status().State()

			if gotState != tc.state {
				t.Errorf("State() state = %v, want %v", gotState, tc.state)
			}
			if tc.state != pb.GroupStatus_STATE_UNSPECIFIED {
				if gotTimestamp.Before(beforeSet) || gotTimestamp.After(time.Now()) {
					t.Errorf("State() timestamp %v is not close to set time", gotTimestamp)
				}
			} else {
				if !gotTimestamp.Equal(initialTimestamp) {
					t.Errorf("State() timestamp %v changed from %v, want unmodified", gotTimestamp, initialTimestamp)
				}
			}
		})
	}
}

func TestGroup_Delete(t *testing.T) {
	ctx := context.Background()

	t.Run("delete with MemLockStore", func(t *testing.T) {
		lockStore := store.NewMemLockStore()
		groupStore := store.NewGroupStore(lockStore)
		groupID := "group-1"
		jobID := "job-a"

		// 1. Initialize group with job-a holding the lock
		if err := lockStore.Lock(ctx, groupID, jobID); err != nil {
			t.Fatalf("failed to lock: %v", err)
		}
		group, _, err := groupStore.GetOrCreate(ctx, groupID)
		if err != nil {
			t.Fatalf("failed to get or create group: %v", err)
		}

		// 2. Delete should succeed and unlock
		err = group.Spec().Delete(ctx)
		if err != nil {
			t.Fatalf("delete failed: %v", err)
		}
		if group.Spec().LockingJob() != "" {
			t.Errorf("expected group to be unlocked, got %q", group.Spec().LockingJob())
		}

		// 3. Delete again should be idempotent (succeed)
		err = group.Spec().Delete(ctx)
		if err != nil {
			t.Fatalf("subsequent delete failed: %v", err)
		}
	})
}

func TestNewGroup_InitializeLock(t *testing.T) {
	ctx := context.Background()
	lockStore := store.NewMemLockStore()
	groupID := "group-test"
	jobID := "job-lock"

	// 1. Lock the group in the lockStore directly
	if err := lockStore.Lock(ctx, groupID, jobID); err != nil {
		t.Fatalf("failed to setup lock in lockStore: %v", err)
	}

	// 2. Create NewGroup and check if it initialized lockingJob
	wrappedLockStore := store.NewGroupLockStoreWrapper(lockStore, groupID)
	group, err := store.NewGroup(ctx, groupID, wrappedLockStore)
	if err != nil {
		t.Fatalf("NewGroup failed: %v", err)
	}

	if group.Spec().LockingJob() != jobID {
		t.Errorf("NewGroup did not initialize lockingJob from lockStore, got %q, want %q", group.Spec().LockingJob(), jobID)
	}
	if group.Spec().ActiveJob() != jobID {
		t.Errorf("NewGroup did not initialize activeJob from lockStore, got %q, want %q", group.Spec().ActiveJob(), jobID)
	}
}

func TestGroupSpec_RequestLock(t *testing.T) {
	ctx := context.Background()

	// Start with job-1 holding the lock
	lockStore := store.NewMemLockStore()
	if err := lockStore.Lock(ctx, "group-1", "job-1"); err != nil {
		t.Fatalf("failed to lock: %v", err)
	}
	wrapped := store.NewGroupLockStoreWrapper(lockStore, "group-1")
	group, err := store.NewGroup(ctx, "group-1", wrapped)
	if err != nil {
		t.Fatalf("failed to create group: %v", err)
	}
	spec := group.Spec()
	queue := spec.GetWaitingJobQueue()

	// 1. Request lock for job-1 (already holds lock) -> should NOT enqueue
	spec.RequestLock("job-1")
	if queue.Len() != 0 {
		t.Errorf("Expected queue to be empty, got %d", queue.Len())
	}

	// 2. Request lock for job-2 (does not hold lock) -> should enqueue
	spec.RequestLock("job-2")
	if queue.Len() != 1 {
		t.Errorf("Expected queue len to be 1, got %d", queue.Len())
	}
	if !queue.Exists("job-2") {
		t.Errorf("Expected job-2 to be in queue")
	}

	// 3. Request lock for job-2 again -> should be no-op (no duplicate)
	spec.RequestLock("job-2")
	if queue.Len() != 1 {
		t.Errorf("Expected queue len to remain 1, got %d", queue.Len())
	}
}

func TestGroupSpec_CancelLockRequest(t *testing.T) {
	type step struct {
		// op is one of "start", "promote", "yield", "finish-granted",
		// "finish-failed" and "cancel".
		op           string
		job          string
		wantReleased bool
	}
	tests := []struct {
		name        string
		initialLock string
		steps       []step
		wantLock    string
		wantQueue   []string
	}{
		{
			name:        "cancelled waiter leaves the queue and keeps the others in order",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "start", job: "job-2"},
				{op: "start", job: "job-3"},
				{op: "cancel", job: "job-2"},
			},
			wantLock:  "holder",
			wantQueue: []string{"job-1", "job-3"},
		},
		{
			name:        "cancel after promotion releases the lock",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "yield", job: "holder"},
				{op: "promote"},
				{op: "cancel", job: "job-1", wantReleased: true},
			},
			wantLock: "",
		},
		{
			name:        "cancel keeps a lock the job held before it asked again",
			initialLock: "job-1",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "cancel", job: "job-1"},
			},
			wantLock: "job-1",
		},
		{
			name:        "cancel keeps a lock another call already returned",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "start", job: "job-1"},
				{op: "yield", job: "holder"},
				{op: "promote"},
				{op: "finish-granted", job: "job-1"},
				{op: "cancel", job: "job-1"},
			},
			wantLock: "job-1",
		},
		{
			// A grant returned to one call, then yielded, must not keep a
			// later grant that no call has returned yet.
			name:        "retention of a released grant does not keep a later grant",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "start", job: "job-1"},
				{op: "yield", job: "holder"},
				{op: "promote"},
				{op: "finish-granted", job: "job-1"},
				{op: "yield", job: "job-1"},
				{op: "start", job: "job-1"},
				{op: "cancel", job: "job-1"},
				{op: "promote"},
				{op: "cancel", job: "job-1", wantReleased: true},
			},
			wantLock: "",
		},
		{
			name:        "a call starting while the job holds the lock keeps it",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "yield", job: "holder"},
				{op: "promote"},
				{op: "start", job: "job-1"},
				{op: "cancel", job: "job-1"},
				{op: "cancel", job: "job-1"},
			},
			wantLock: "job-1",
		},
		{
			name:        "request stays queued while another call still waits on it",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "start", job: "job-1"},
				{op: "cancel", job: "job-1"},
			},
			wantLock:  "holder",
			wantQueue: []string{"job-1"},
		},
		{
			name:        "last cancelled call withdraws the request",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "start", job: "job-1"},
				{op: "cancel", job: "job-1"},
				{op: "cancel", job: "job-1"},
			},
			wantLock: "holder",
		},
		{
			name:        "failed call leaves the request queued for a retry",
			initialLock: "holder",
			steps: []step{
				{op: "start", job: "job-1"},
				{op: "finish-failed", job: "job-1"},
			},
			wantLock:  "holder",
			wantQueue: []string{"job-1"},
		},
		{
			name:        "cancel without a call in flight is a no-op",
			initialLock: "job-1",
			steps: []step{
				{op: "cancel", job: "job-1"},
			},
			wantLock: "job-1",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			lockStore := store.NewMemLockStore()
			if tc.initialLock != "" {
				if err := lockStore.Lock(ctx, "group-1", tc.initialLock); err != nil {
					t.Fatalf("failed to lock: %v", err)
				}
			}
			group, err := store.NewGroup(ctx, "group-1", store.NewGroupLockStoreWrapper(lockStore, "group-1"))
			if err != nil {
				t.Fatalf("failed to create group: %v", err)
			}
			spec := group.Spec()

			for stepIdx, st := range tc.steps {
				switch st.op {
				case "start":
					spec.StartLockRequest(st.job)
				case "promote":
					if _, err := spec.TryPromote(ctx); err != nil {
						t.Fatalf("step %d: TryPromote() error = %v", stepIdx, err)
					}
				case "yield":
					if err := spec.Yield(ctx, st.job); err != nil {
						t.Fatalf("step %d: Yield() error = %v", stepIdx, err)
					}
				case "finish-granted", "finish-failed":
					spec.FinishLockRequest(st.job, st.op == "finish-granted")
				case "cancel":
					released, err := spec.CancelLockRequest(ctx, st.job)
					if err != nil {
						t.Fatalf("step %d: CancelLockRequest() error = %v", stepIdx, err)
					}
					if released != st.wantReleased {
						t.Errorf("step %d: CancelLockRequest() released = %v, want %v", stepIdx, released, st.wantReleased)
					}
				default:
					t.Fatalf("step %d: unknown op %q", stepIdx, st.op)
				}
			}

			if got := spec.LockingJob(); got != tc.wantLock {
				t.Errorf("LockingJob() = %q, want %q", got, tc.wantLock)
			}
			if got, err := lockStore.GetLock(ctx, "group-1"); err != nil || got != tc.wantLock {
				t.Errorf("lock store holder = %q (err %v), want %q", got, err, tc.wantLock)
			}
			waiting := spec.GetWaitingJobQueue().List()
			gotQueue := make([]string, 0, len(waiting))
			for _, job := range waiting {
				gotQueue = append(gotQueue, job.JobID)
			}
			if !slices.Equal(gotQueue, tc.wantQueue) {
				t.Errorf("waiting queue = %v, want %v", gotQueue, tc.wantQueue)
			}
		})
	}
}

// flakyUnlockStore fails Unlock while failUnlock is set.
type flakyUnlockStore struct {
	store.GroupLockStore
	failUnlock bool
}

func (f *flakyUnlockStore) Unlock(ctx context.Context, jobID string) error {
	if f.failUnlock {
		return errors.New("lock store unavailable")
	}
	return f.GroupLockStore.Unlock(ctx, jobID)
}

// If the lock store rejects the unlock of a cancelled call's withdrawal, the
// withdrawal stays pending and TryPromote finishes it once the store recovers,
// promoting the next waiter in the same pass.
func TestGroupSpec_CancelLockRequestRetriesFailedUnlock(t *testing.T) {
	ctx := context.Background()
	memStore := store.NewMemLockStore()
	lockStore := &flakyUnlockStore{GroupLockStore: store.NewGroupLockStoreWrapper(memStore, "group-1")}
	group, err := store.NewGroup(ctx, "group-1", lockStore)
	if err != nil {
		t.Fatalf("failed to create group: %v", err)
	}
	spec := group.Spec()

	spec.StartLockRequest("job-1")
	spec.StartLockRequest("job-2")
	if _, err := spec.TryPromote(ctx); err != nil {
		t.Fatalf("TryPromote() error = %v", err)
	}

	lockStore.failUnlock = true
	if released, err := spec.CancelLockRequest(ctx, "job-1"); err == nil || released {
		t.Fatalf("CancelLockRequest() = %v, %v; want an unlock error", released, err)
	}
	// A repeated cancel finds no call in flight; the withdrawal must not be lost.
	if _, err := spec.CancelLockRequest(ctx, "job-1"); err != nil {
		t.Fatalf("repeated CancelLockRequest() error = %v", err)
	}
	if promoted, err := spec.TryPromote(ctx); err == nil || promoted {
		t.Fatalf("TryPromote() with the store down = %v, %v; want an error", promoted, err)
	}
	if got := spec.LockingJob(); got != "job-1" {
		t.Fatalf("LockingJob() = %q while the store is down, want job-1", got)
	}

	lockStore.failUnlock = false
	promoted, err := spec.TryPromote(ctx)
	if err != nil || !promoted {
		t.Fatalf("TryPromote() after recovery = %v, %v; want job-2 promoted", promoted, err)
	}
	if got := spec.LockingJob(); got != "job-2" {
		t.Errorf("LockingJob() = %q, want job-2", got)
	}
	if got, err := memStore.GetLock(ctx, "group-1"); err != nil || got != "job-2" {
		t.Errorf("lock store holder = %q (err %v), want job-2", got, err)
	}
}

// A new Acquire for the job while its withdrawal is pending gets the lock, so
// the withdrawal is dropped instead of retried.
func TestGroupSpec_StartLockRequestDropsPendingWithdrawal(t *testing.T) {
	ctx := context.Background()
	lockStore := &flakyUnlockStore{GroupLockStore: store.NewGroupLockStoreWrapper(store.NewMemLockStore(), "group-1")}
	group, err := store.NewGroup(ctx, "group-1", lockStore)
	if err != nil {
		t.Fatalf("failed to create group: %v", err)
	}
	spec := group.Spec()

	spec.StartLockRequest("job-1")
	spec.StartLockRequest("job-2")
	if _, err := spec.TryPromote(ctx); err != nil {
		t.Fatalf("TryPromote() error = %v", err)
	}
	lockStore.failUnlock = true
	if _, err := spec.CancelLockRequest(ctx, "job-1"); err == nil {
		t.Fatal("CancelLockRequest() expected an unlock error")
	}
	lockStore.failUnlock = false

	spec.StartLockRequest("job-1")
	if promoted, err := spec.TryPromote(ctx); err != nil || promoted {
		t.Fatalf("TryPromote() = %v, %v; want job-1 to keep the lock", promoted, err)
	}
	if got := spec.LockingJob(); got != "job-1" {
		t.Errorf("LockingJob() = %q, want job-1", got)
	}
}

func TestGroupSpec_Yield(t *testing.T) {
	tests := []struct {
		name        string
		initialLock string
		yieldJob    string
		wantErr     error
		wantLock    string
	}{
		{
			name:        "yield by holder succeeds and unlocks",
			initialLock: "job-1",
			yieldJob:    "job-1",
			wantErr:     nil,
			wantLock:    "",
		},
		{
			name:        "yield by non-holder fails",
			initialLock: "job-1",
			yieldJob:    "job-2",
			wantErr:     store.ErrNotLockHolder,
			wantLock:    "job-1",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			lockStore := store.NewMemLockStore()
			if tc.initialLock != "" {
				if err := lockStore.Lock(ctx, "group-1", tc.initialLock); err != nil {
					t.Fatalf("failed to lock: %v", err)
				}
			}
			wrapped := store.NewGroupLockStoreWrapper(lockStore, "group-1")
			group, err := store.NewGroup(ctx, "group-1", wrapped)
			if err != nil {
				t.Fatalf("failed to create group: %v", err)
			}
			spec := group.Spec()

			err = spec.Yield(ctx, tc.yieldJob)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Yield() error = %v, want %v", err, tc.wantErr)
			}
			if spec.LockingJob() != tc.wantLock {
				t.Errorf("LockingJob() = %q, want %q", spec.LockingJob(), tc.wantLock)
			}
		})
	}
}

func TestGroupSpec_TryPromote(t *testing.T) {
	tests := []struct {
		name         string
		initialLock  string
		initialQueue []string
		wantPromoted bool
		wantLock     string
		wantQueueLen int
		wantErr      error
	}{
		{
			name:         "promote when unlocked and queue has waiters",
			initialLock:  "",
			initialQueue: []string{"job-1"},
			wantPromoted: true,
			wantLock:     "job-1",
			wantQueueLen: 0,
		},
		{
			name:         "do not promote when already locked",
			initialLock:  "job-holder",
			initialQueue: []string{"job-waiter"},
			wantPromoted: false,
			wantLock:     "job-holder",
			wantQueueLen: 1,
		},
		{
			name:         "do not promote when queue is empty",
			initialLock:  "",
			initialQueue: nil,
			wantPromoted: false,
			wantLock:     "",
			wantQueueLen: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			lockStore := store.NewMemLockStore()
			if tc.initialLock != "" {
				if err := lockStore.Lock(ctx, "group-1", tc.initialLock); err != nil {
					t.Fatalf("failed to lock: %v", err)
				}
			}
			wrapped := store.NewGroupLockStoreWrapper(lockStore, "group-1")
			group, err := store.NewGroup(ctx, "group-1", wrapped)
			if err != nil {
				t.Fatalf("failed to create group: %v", err)
			}
			spec := group.Spec()

			for _, qJob := range tc.initialQueue {
				spec.RequestLock(qJob)
			}

			promoted, err := spec.TryPromote(ctx)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("TryPromote() error = %v, want %v", err, tc.wantErr)
			}
			if promoted != tc.wantPromoted {
				t.Errorf("TryPromote() promoted = %v, want %v", promoted, tc.wantPromoted)
			}
			if spec.LockingJob() != tc.wantLock {
				t.Errorf("LockingJob() = %q, want %q", spec.LockingJob(), tc.wantLock)
			}
			if spec.GetWaitingJobQueue().Len() != tc.wantQueueLen {
				t.Errorf("Queue Len = %d, want %d", spec.GetWaitingJobQueue().Len(), tc.wantQueueLen)
			}
		})
	}
}

func TestGroup_Snapshot(t *testing.T) {
	ctx := context.Background()
	lockStore := store.NewMemLockStore()
	if err := lockStore.Lock(ctx, "group-1", "job-lock"); err != nil {
		t.Fatalf("failed to lock: %v", err)
	}
	wrappedLockStore := store.NewGroupLockStoreWrapper(lockStore, "group-1")
	group, err := store.NewGroup(ctx, "group-1", wrappedLockStore)
	if err != nil {
		t.Fatalf("failed to create group: %v", err)
	}

	group.Status().SetNodes([]string{"node-a", "node-b"})
	group.Status().SetState(pb.GroupStatus_STATE_IDLE)
	group.Status().SetLoadedJob("job-loaded")
	group.Spec().SetActiveJob("job-active")
	group.Spec().GetWaitingJobQueue().Enqueue("job-wait-1")
	group.Spec().GetWaitingJobQueue().Enqueue("job-wait-2")

	// Take snapshot
	snap := group.Snapshot()

	// Verify snapshot values
	if snap.ID != "group-1" {
		t.Errorf("Snap ID = %q, want %q", snap.ID, "group-1")
	}
	if !reflect.DeepEqual(snap.Nodes, []string{"node-a", "node-b"}) {
		t.Errorf("Snap Nodes = %+v, want %+v", snap.Nodes, []string{"node-a", "node-b"})
	}
	if snap.State != pb.GroupStatus_STATE_IDLE {
		t.Errorf("Snap State = %v, want %v", snap.State, pb.GroupStatus_STATE_IDLE)
	}
	if snap.LockingJob != "job-lock" {
		t.Errorf("Snap LockingJob = %q, want %q", snap.LockingJob, "job-lock")
	}
	if snap.ActiveJob != "job-active" {
		t.Errorf("Snap ActiveJob = %q, want %q", snap.ActiveJob, "job-active")
	}
	if snap.WaiterQueueDepth != 2 {
		t.Errorf("Snap WaiterQueueDepth = %d, want %d", snap.WaiterQueueDepth, 2)
	}
	if snap.LoadedJob != "job-loaded" {
		t.Errorf("Snap LoadedJob = %q, want %q", snap.LoadedJob, "job-loaded")
	}

	// Modify original group
	group.Status().SetNodes([]string{"node-c"})
	group.Status().SetState(pb.GroupStatus_STATE_LOCKED)
	group.Status().SetLoadedJob("job-new-loaded")

	if reflect.DeepEqual(snap.Nodes, group.Status().Nodes()) {
		t.Errorf("Snap Nodes changed after original changed (deep copy failed)")
	}
	state, _ := group.Status().State()
	if snap.State == state {
		t.Errorf("Snap State changed after original changed")
	}
	if snap.LoadedJob == group.Status().LoadedJob() {
		t.Errorf("Snap LoadedJob changed after original changed")
	}
}
