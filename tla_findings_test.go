package fantasy

import (
	"context"
	"errors"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type tlaTool struct {
	name     string
	parallel bool
	run      func(ctx context.Context, call ToolCall) (ToolResponse, error)
}

func (t *tlaTool) Info() ToolInfo {
	return ToolInfo{Name: t.name, Parameters: map[string]any{}, Parallel: t.parallel}
}
func (t *tlaTool) Run(ctx context.Context, call ToolCall) (ToolResponse, error) {
	return t.run(ctx, call)
}
func (t *tlaTool) ProviderOptions() ProviderOptions     { return nil }
func (t *tlaTool) SetProviderOptions(_ ProviderOptions) {}

func tlaTwoCallModel(first, second string) *mockLanguageModel {
	var step atomic.Int32
	return &mockLanguageModel{
		streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
			n := step.Add(1)
			return func(yield func(StreamPart) bool) {
				if n == 1 {
					if !yield(StreamPart{Type: StreamPartTypeToolCall, ID: "c1", ToolCallName: first, ToolCallInput: `{}`}) {
						return
					}
					if !yield(StreamPart{Type: StreamPartTypeToolCall, ID: "c2", ToolCallName: second, ToolCallInput: `{}`}) {
						return
					}
					yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonToolCalls})
					return
				}
				yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
			}, nil
		},
	}
}

// FAN-1: a non-parallel tool runs while an earlier parallel tool is still running.
func TestTLA_FAN1_SequentialToolOverlapsParallel(t *testing.T) {
	t.Skip("TLA finding FAN-1: not fixed")
	var pRunning atomic.Bool
	var overlap atomic.Bool
	release := make(chan struct{})
	p := &tlaTool{name: "p", parallel: true, run: func(ctx context.Context, _ ToolCall) (ToolResponse, error) {
		pRunning.Store(true)
		select {
		case <-release:
		case <-time.After(time.Second):
		}
		pRunning.Store(false)
		return ToolResponse{Content: "p"}, nil
	}}
	s := &tlaTool{name: "s", run: func(ctx context.Context, _ ToolCall) (ToolResponse, error) {
		time.Sleep(50 * time.Millisecond)
		overlap.Store(pRunning.Load())
		close(release)
		return ToolResponse{Content: "s"}, nil
	}}
	a := NewAgent(tlaTwoCallModel("p", "s"), WithTools(p, s))
	if _, err := a.Stream(context.Background(), AgentStreamCall{Prompt: "x"}); err != nil {
		t.Fatal(err)
	}
	if overlap.Load() {
		t.Fatal("non-parallel tool s ran concurrently with parallel tool p")
	}
}

// FAN-2: OnToolResult is invoked concurrently from parallel tool goroutines.
func TestTLA_FAN2_OnToolResultConcurrent(t *testing.T) {
	t.Skip("TLA finding FAN-2: not fixed")
	var barrier sync.WaitGroup
	barrier.Add(2)
	mk := func(name string) *tlaTool {
		return &tlaTool{name: name, parallel: true, run: func(ctx context.Context, _ ToolCall) (ToolResponse, error) {
			barrier.Done()
			barrier.Wait()
			return ToolResponse{Content: name}, nil
		}}
	}
	var in, maxIn atomic.Int32
	a := NewAgent(tlaTwoCallModel("a", "b"), WithTools(mk("a"), mk("b")))
	_, err := a.Stream(context.Background(), AgentStreamCall{
		Prompt: "x",
		OnToolResult: func(ToolResultContent) error {
			v := in.Add(1)
			if v > maxIn.Load() {
				maxIn.Store(v)
			}
			time.Sleep(100 * time.Millisecond)
			in.Add(-1)
			return nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if maxIn.Load() > 1 {
		t.Fatalf("OnToolResult ran %d times concurrently", maxIn.Load())
	}
}

// FAN-3: an OnToolCall error returns before close(toolChan), leaking the
// coordinator goroutine forever.
func TestTLA_FAN3_CoordinatorLeakOnToolCallError(t *testing.T) {
	t.Skip("TLA finding FAN-3: not fixed")
	ok := &tlaTool{name: "a", run: func(context.Context, ToolCall) (ToolResponse, error) {
		return ToolResponse{Content: "a"}, nil
	}}
	a := NewAgent(tlaTwoCallModel("a", "a"), WithTools(ok))
	_, err := a.Stream(context.Background(), AgentStreamCall{
		Prompt:     "x",
		OnToolCall: func(ToolCallContent) error { return errors.New("boom") },
	})
	if err == nil {
		t.Fatal("expected error")
	}
	time.Sleep(100 * time.Millisecond)
	buf := make([]byte, 1<<20)
	dump := string(buf[:runtime.Stack(buf, true)])
	if strings.Contains(dump, "fantasy.(*agent).processStepStream") {
		t.Fatal("coordinator goroutine leaked:\n" + dump)
	}
}
