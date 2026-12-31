package fantasy

import (
	"context"
	"errors"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// An OnToolCall error must not leak the tool dispatch coordinator goroutine.
func TestStreamingAgent_OnToolCallErrorDoesNotLeakGoroutine(t *testing.T) {
	type input struct {
		N int `json:"n"`
	}
	tool := NewParallelAgentTool("par", "parallel",
		func(ctx context.Context, in input, call ToolCall) (ToolResponse, error) {
			return NewTextResponse("par"), nil
		})
	model := &mockLanguageModel{streamFunc: func(ctx context.Context, call Call) (StreamResponse, error) {
		return func(yield func(StreamPart) bool) {
			if !yield(StreamPart{Type: StreamPartTypeToolCall, ID: "c1", ToolCallName: "par", ToolCallInput: `{"n":1}`}) {
				return
			}
			yield(StreamPart{Type: StreamPartTypeFinish, FinishReason: FinishReasonToolCalls})
		}, nil
	}}
	agent := NewAgent(model, WithTools(tool))
	errBoom := errors.New("boom")

	countStuck := func() int {
		buf := make([]byte, 1<<20)
		buf = buf[:runtime.Stack(buf, true)]
		return strings.Count(string(buf), "fantasy.(*agent).processStepStream")
	}
	run := func() {
		_, err := agent.Stream(context.Background(), AgentStreamCall{
			Prompt:     "go",
			OnToolCall: func(ToolCallContent) error { return errBoom },
		})
		require.ErrorIs(t, err, errBoom)
	}

	run()
	time.Sleep(20 * time.Millisecond)
	before := countStuck()
	for range 20 {
		run()
	}
	time.Sleep(50 * time.Millisecond)
	require.Equal(t, before, countStuck(), "tool dispatch goroutines leaked")
}
