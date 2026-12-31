package fantasy

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type exclusiveTestInput struct {
	N int `json:"n"`
}

func exclusiveTestModel(names ...string) *mockLanguageModel {
	return &mockLanguageModel{streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
		for _, msg := range call.Prompt {
			if msg.Role == MessageRoleTool {
				return func(yield func(StreamPart) bool) {
					yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
				}, nil
			}
		}
		return func(yield func(StreamPart) bool) {
			for i, name := range names {
				id := string(rune('a' + i))
				if !yield(StreamPart{Type: StreamPartTypeToolCall, ID: id, ToolCallName: name, ToolCallInput: `{"n":1}`}) {
					return
				}
			}
			yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonToolCalls})
		}, nil
	}}
}

// A non-parallel tool must not run while earlier parallel tools are still
// running (ToolInfo.Parallel documents parallel execution as opt-in).
func TestStreamingAgent_SequentialToolWaitsForParallelTools(t *testing.T) {
	t.Parallel()

	var running, overlap atomic.Int32
	par := NewParallelAgentTool("par", "parallel",
		func(ctx context.Context, in exclusiveTestInput, call ToolCall) (ToolResponse, error) {
			running.Add(1)
			time.Sleep(50 * time.Millisecond)
			running.Add(-1)
			return NewTextResponse("par"), nil
		})
	seq := NewAgentTool("seq", "sequential",
		func(ctx context.Context, in exclusiveTestInput, call ToolCall) (ToolResponse, error) {
			if running.Load() > 0 {
				overlap.Add(1)
			}
			return NewTextResponse("seq"), nil
		})

	agent := NewAgent(exclusiveTestModel("par", "par", "seq"), WithTools(par, seq))
	_, err := agent.Stream(context.Background(), AgentStreamCall{Prompt: "go"})
	require.NoError(t, err)
	require.Zero(t, overlap.Load(), "sequential tool ran concurrently with parallel tools")
}

// Parallel tools that follow a sequential tool must not start before it
// finishes.
func TestStreamingAgent_ParallelToolWaitsForSequentialTool(t *testing.T) {
	t.Parallel()

	var seqRunning, overlap atomic.Int32
	seq := NewAgentTool("seq", "sequential",
		func(ctx context.Context, in exclusiveTestInput, call ToolCall) (ToolResponse, error) {
			seqRunning.Store(1)
			time.Sleep(50 * time.Millisecond)
			seqRunning.Store(0)
			return NewTextResponse("seq"), nil
		})
	par := NewParallelAgentTool("par", "parallel",
		func(ctx context.Context, in exclusiveTestInput, call ToolCall) (ToolResponse, error) {
			if seqRunning.Load() > 0 {
				overlap.Add(1)
			}
			return NewTextResponse("par"), nil
		})

	agent := NewAgent(exclusiveTestModel("seq", "par"), WithTools(par, seq))
	_, err := agent.Stream(context.Background(), AgentStreamCall{Prompt: "go"})
	require.NoError(t, err)
	require.Zero(t, overlap.Load(), "parallel tool started before sequential tool finished")
}
