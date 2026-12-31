package fantasy

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// OnToolResult must never be invoked concurrently, even for parallel tools.
func TestStreamingAgent_OnToolResultNotConcurrent(t *testing.T) {
	t.Parallel()

	type input struct {
		N int `json:"n"`
	}
	par := NewParallelAgentTool("par", "parallel",
		func(ctx context.Context, in input, call ToolCall) (ToolResponse, error) {
			return NewTextResponse("par"), nil
		})
	model := &mockLanguageModel{streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
		for _, msg := range call.Prompt {
			if msg.Role == MessageRoleTool {
				return func(yield func(StreamPart) bool) {
					yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonStop})
				}, nil
			}
		}
		return func(yield func(StreamPart) bool) {
			for _, id := range []string{"c1", "c2", "c3", "c4"} {
				if !yield(StreamPart{Type: StreamPartTypeToolCall, ID: id, ToolCallName: "par", ToolCallInput: `{"n":1}`}) {
					return
				}
			}
			yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonToolCalls})
		}, nil
	}}

	var inCallback, overlap atomic.Int32
	agent := NewAgent(model, WithTools(par))
	_, err := agent.Stream(context.Background(), AgentStreamCall{
		Prompt: "go",
		OnToolResult: func(ToolResultContent) error {
			if inCallback.Add(1) > 1 {
				overlap.Add(1)
			}
			time.Sleep(20 * time.Millisecond)
			inCallback.Add(-1)
			return nil
		},
	})
	require.NoError(t, err)
	require.Zero(t, overlap.Load(), "OnToolResult called concurrently")
}
