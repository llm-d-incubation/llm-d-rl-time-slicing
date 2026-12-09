package simulate_test

import (
	"context"
	"net"
	"testing"
	"time"

	agentpb "github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/snapshot-agent/api/v1alpha1"
	pb "github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/api/v1alpha1"
	"github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/controller"
	"github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/server"
	"github.com/llm-d-incubation/llm-d-rl-time-slicing/pkg/timeslice-orchestrator/store"
	"github.com/llm-d-incubation/llm-d-rl-time-slicing/tests/integration/orchestrator/simulate"
	google_grpc "google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"k8s.io/client-go/util/workqueue"
)

// staticInfra is an InfrastructureOrchestrator whose groups, nodes and jobs
// are set up directly in the stores by the test.
type staticInfra struct{}

func (staticInfra) Init(context.Context) error                      { return nil }
func (staticInfra) ObserveGroupState(context.Context, string) error { return nil }

// TestSimulated_FaultedParkedJobDoesNotBlockAcquire reproduces #210: job-1
// finished and its final snapshot failed, so the agent reports it FAULTED,
// while job-2 waits for the lock with its context SAVED. The controller
// promotes and restores job-2 (it skips the parked FAULTED job), so job-2's
// Acquire must succeed instead of failing with "group is faulted" forever.
func TestSimulated_FaultedParkedJobDoesNotBlockAcquire(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	const (
		groupID = "trainers"
		node    = "node-trainer-1"
	)

	groupStore := store.NewGroupStore(store.NewMemLockStore())
	jobStore := store.NewJobStore()
	g, _, err := groupStore.GetOrCreate(ctx, groupID)
	if err != nil {
		t.Fatalf("failed to create group: %v", err)
	}
	g.Status().SetNodes([]string{node})
	// job-1 yielded its last turn; the yield releases the lock but leaves it active.
	g.Spec().SetActiveJob("job-1")
	for _, jobID := range []string{"job-1", "job-2"} {
		if err := jobStore.Put(ctx, store.NewJob(groupID, jobID)); err != nil {
			t.Fatalf("failed to put %s: %v", jobID, err)
		}
	}

	agent := simulate.NewFakeSnapshotAgentStore()
	agent.SetJobState(node, "job-1", agentpb.JobState_JOB_STATE_FAULTED)
	agent.SetJobState(node, "job-2", agentpb.JobState_JOB_STATE_SAVED)

	queue := workqueue.NewTypedRateLimitingQueueWithConfig(
		workqueue.DefaultTypedControllerRateLimiter[string](),
		workqueue.TypedRateLimitingQueueConfig[string]{Name: "test-faulted-parked-job"},
	)
	ctrl := controller.NewController(groupStore, jobStore, queue, staticInfra{}, agent)
	go func() {
		if err := ctrl.Run(ctx, 1); err != nil {
			t.Errorf("Controller Run failed: %v", err)
		}
	}()

	lc := net.ListenConfig{}
	lis, err := lc.Listen(ctx, "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("Failed to listen: %v", err)
	}
	grpcServer := google_grpc.NewServer()
	pb.RegisterTimeSliceOrchestratorServiceServer(grpcServer, server.NewServer(ctrl, groupStore, jobStore))
	go func() {
		if err := grpcServer.Serve(lis); err != nil {
			t.Errorf("gRPC server failed: %v", err)
		}
	}()
	defer grpcServer.Stop()

	conn, err := google_grpc.NewClient(lis.Addr().String(), google_grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("Failed to create gRPC client: %v", err)
	}
	defer conn.Close()
	client := pb.NewTimeSliceOrchestratorServiceClient(conn)

	acquireCtx, acquireCancel := context.WithTimeout(ctx, 10*time.Second)
	defer acquireCancel()
	resp, err := client.Acquire(acquireCtx, &pb.AcquireRequest{GroupId: groupID, JobId: "job-2"})
	if err != nil {
		t.Fatalf("job-2 Acquire failed with job-1 FAULTED but parked: %v", err)
	}
	if !resp.GetSuccess() {
		t.Fatalf("job-2 Acquire was not successful")
	}
	if got := agent.GetJobState(node, "job-2"); got != agentpb.JobState_JOB_STATE_RUNNING {
		t.Errorf("job-2 agent state = %v, want RUNNING", got)
	}

	// job-1 itself is still FAULTED, so it must not be granted the lock again.
	if _, err := client.Yield(ctx, &pb.YieldRequest{GroupId: groupID, JobId: "job-2"}); err != nil {
		t.Fatalf("job-2 Yield failed: %v", err)
	}
	job1Ctx, job1Cancel := context.WithTimeout(ctx, 10*time.Second)
	defer job1Cancel()
	if _, err := client.Acquire(job1Ctx, &pb.AcquireRequest{GroupId: groupID, JobId: "job-1"}); err == nil {
		t.Errorf("job-1 Acquire succeeded, want it to fail while job-1 is FAULTED")
	}
}
