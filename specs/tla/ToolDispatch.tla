---- MODULE ToolDispatch ----
\* Models the per-step tool execution pipeline of the agent loop.
\* Source (tag v0.31.3-fork, commit b8f01c6):
\*   agent.go:1439      pendingDispatches declared nil
\*   agent.go:1669-1720 toolChan (cap len(pendingDispatches) == 0), coordinator goroutine,
\*                      parallelSem (cap 5), sequentialMu, per-tool worker goroutines
\*   agent.go:1741-1786 post-stream loop; OnToolCall may return an error (1757, 1771)
\*   agent.go:1795-1803 dispatch, close(toolChan), toolExecutionWg.Wait()
\*   agent.go:808-880   executeSingleTool, which invokes OnToolResult
\*   tool.go:21         ToolInfo.Parallel: "Whether this tool can run in parallel with other tools"
\* Abstracted: tool bodies are one atomic "run" step; toolStateMu/result append is atomic
\* with run completion; validation/repair, provider-executed calls and finish reasons other
\* than tool-calls are omitted; OnToolCall error is a nondeterministic choice per call.
\* toolChan is unbuffered (its capacity is computed while pendingDispatches is still nil).
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Par,        \* Par[i] = TRUE iff tool i is Parallel
          SemCap,     \* parallelSem capacity (5 in code)
          CallbackCanFail

N == Len(Par)
Tools == 1..N

VARIABLES
  mainPc,     \* "callbacks" | "dispatch" | "wait" | "done" | "returnedErr"
  cbIdx,      \* next tool for OnToolCall
  sendIdx,    \* next tool to send on toolChan
  chOpen,     \* toolChan open
  coordPc,    \* "recv" | "acquire" | "seqRun" | "exit"
  cur,        \* request held by coordinator
  sem,        \* parallelSem occupancy
  running,    \* set of tools currently executing
  finished,   \* set of tools whose result is recorded
  inCb  \* set of tools inside concurrent OnToolResult callbacks in flight

vars == <<mainPc, cbIdx, sendIdx, chOpen, coordPc, cur, sem, running, finished, inCb>>

Init == mainPc = "callbacks" /\ cbIdx = 1 /\ sendIdx = 1 /\ chOpen = TRUE
     /\ coordPc = "recv" /\ cur = 0 /\ sem = 0 /\ running = {} /\ finished = {}
     /\ inCb = {}

\* main goroutine: OnToolCall for each validated call
CallbackOK == mainPc = "callbacks" /\ cbIdx <= N /\ cbIdx' = cbIdx + 1
  /\ UNCHANGED <<mainPc, sendIdx, chOpen, coordPc, cur, sem, running, finished, inCb>>
CallbackErr == CallbackCanFail /\ mainPc = "callbacks" /\ cbIdx <= N
  /\ mainPc' = "returnedErr"   \* return without close(toolChan) (agent.go:1759/1773)
  /\ UNCHANGED <<cbIdx, sendIdx, chOpen, coordPc, cur, sem, running, finished, inCb>>
CallbacksDone == mainPc = "callbacks" /\ cbIdx > N /\ mainPc' = "dispatch"
  /\ UNCHANGED <<cbIdx, sendIdx, chOpen, coordPc, cur, sem, running, finished, inCb>>

\* unbuffered send/recv rendezvous
Send == mainPc = "dispatch" /\ sendIdx <= N /\ coordPc = "recv"
  /\ cur' = sendIdx /\ sendIdx' = sendIdx + 1
  /\ coordPc' = (IF Par[sendIdx] THEN "acquire" ELSE "seqRun")
  /\ UNCHANGED <<mainPc, cbIdx, chOpen, sem, running, finished, inCb>>
Close == mainPc = "dispatch" /\ sendIdx > N /\ chOpen' = FALSE /\ mainPc' = "wait"
  /\ UNCHANGED <<cbIdx, sendIdx, coordPc, cur, sem, running, finished, inCb>>
Wait == mainPc = "wait" /\ coordPc = "exit" /\ running = {} /\ inCb = {}
  /\ mainPc' = "done"
  /\ UNCHANGED <<cbIdx, sendIdx, chOpen, coordPc, cur, sem, running, finished, inCb>>

CoordExit == coordPc = "recv" /\ ~chOpen /\ coordPc' = "exit"
  /\ UNCHANGED <<mainPc, cbIdx, sendIdx, chOpen, cur, sem, running, finished, inCb>>
Acquire == coordPc = "acquire" /\ sem < SemCap /\ sem' = sem + 1
  /\ running' = running \cup {cur} /\ coordPc' = "recv" /\ cur' = 0
  /\ UNCHANGED <<mainPc, cbIdx, sendIdx, chOpen, finished, inCb>>
\* sequential tool: holds sequentialMu (only the coordinator ever takes it) and runs inline
SeqStart == coordPc = "seqRun" /\ cur \notin running \cup inCb \cup finished
  /\ running' = running \cup {cur}
  /\ UNCHANGED <<mainPc, cbIdx, sendIdx, chOpen, coordPc, cur, sem, finished, inCb>>

\* a running tool finishes: OnToolResult is entered (not serialized), then result recorded
EnterCb(t) == t \in running /\ running' = running \ {t} /\ inCb' = inCb \cup {t}
  /\ UNCHANGED <<mainPc, cbIdx, sendIdx, chOpen, coordPc, cur, sem, finished>>
LeaveCb(t) == t \in inCb /\ inCb' = inCb \ {t} /\ finished' = finished \cup {t}
  /\ (IF Par[t] THEN sem' = sem - 1 /\ UNCHANGED <<coordPc, cur>>
                ELSE coordPc' = "recv" /\ cur' = 0 /\ sem' = sem)
  /\ UNCHANGED <<mainPc, cbIdx, sendIdx, chOpen, running>>

Terminated == mainPc \in {"done", "returnedErr"} /\ UNCHANGED vars

Next == Terminated \/ CallbackOK \/ CallbackErr \/ CallbacksDone \/ Send \/ Close \/ Wait
     \/ CoordExit \/ Acquire \/ SeqStart \/ \E t \in Tools : EnterCb(t) \/ LeaveCb(t)

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

\* tool.go:21 — a non-parallel tool must not run alongside any other tool
NonParallelExclusive == \A t \in running : ~Par[t] => running = {t}
\* OnToolResult callbacks are invoked one at a time (assumed by consumers that append
\* to shared state; Crush's callback writes message history)
CallbacksSerialized == Cardinality(inCb) <= 1
\* the coordinator goroutine always terminates (no leak) once main has returned
CoordinatorTerminates == <>[](coordPc = "exit")
====
