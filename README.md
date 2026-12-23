# JARVIS — Autonomous Voice Schedule Agent (backend)

A modular, production-shaped backend for an Iron Man–style desktop assistant that
manages a personal schedule by voice. Reasoning runs on **Gemini** via
**LangChain**; the decision loop and human-in-the-loop confirmation run on
**LangGraph**; state and long-term memory persist to **Google Cloud Firestore**.

> This is the backend/agent core only. Speech-to-Text and Text-to-Speech are
> injected by the desktop app through clean hooks (`jarvis_agent/voice_io.py`);
> no audio engine is bundled.

## Where I stopped

**Last worked on:** 8 July 2026 · **State:** backend core done, no voice app yet

- **Done:** the agent loop, 6 schedule tools, spoken confirmation when plans clash, Firestore storage with retries and caching, and safety checks. All 19 offline tests pass (checked 23 December 2026).
- **Next:**
  1. Build the desktop voice app. Speech-to-text and text-to-speech connect through `jarvis_agent/voice_io.py`.
  2. Try it with a real Gemini key and a real Firestore project.
  3. Update `GEMINI_MODEL` in `.env.example` to a current model.

## Architecture

```
 voice app ──(STT text)──► JarvisAgent.process_utterance ──► LangGraph
                                                              │
        START ─► agent ─► (tools | END)                       │
                 tools ─► (confirm | agent)                   │
                 confirm ─► agent    ← interrupt() pauses     │
                                       the thread and asks     ▼
        ◄──(TTS payload)── {"speech_response","status","data"}
```

- **agent** — Gemini reasoning; emits tool calls or a final spoken reply.
- **tools** — async executor. Enforces the **tool allowlist** (the real safety
  boundary) and detects high-priority overlaps.
- **confirm** — raises a LangGraph `interrupt()` so a conflict becomes a spoken
  yes/no; the thread pauses on the checkpointer and resumes on the next utterance.

## Firestore schema

```
/users/{userId}/profile/main                       wake-word, timezone, address term
/users/{userId}/tasks/{taskId}                     title, start, end, due_date, status, priority
/users/{userId}/sessions/{sessionId}/history/*     ordered {role, content, ts}
```

## Safety model (read this)

The agent can **only** call the six registered tools; anything else is denied at
the executor. That allowlist — not code sandboxing — is the primary containment
for the MVP, since there is no arbitrary code execution in the hot path.

For any *future* dynamic-code feature, `jarvis_agent/safety.py` provides an AST
static guard (rejects `os`, `subprocess`, `os.environ`, `/etc`, `eval/exec`, …)
**and** a hardened Docker runner (`--network none`, read-only rootfs, non-root,
capped CPU/mem). **The AST guard is a filter, not a jail** — the container is the
actual boundary, and in-process `exec()` of untrusted code is refused outright.

## Resilience

Every Firestore call runs through exponential backoff (`tenacity`) + a circuit
breaker + a per-call timeout. Reads fall back to a 5-minute TTL cache when the
datastore is unreachable. All logs are single-line JSON at DEBUG/INFO/WARN/ERROR.

## Run

```bash
pip install -r requirements.txt          # or: pip install -e .
cp .env.example .env                      # add GEMINI_API_KEY + GCP_PROJECT_ID
pytest -q                                 # offline suite (no creds needed)
```

Wire it up:

```python
from jarvis_agent import build_agent

agent = build_agent()          # real Firestore + in-process checkpointer
payload = await agent.process_utterance(
    user_id="u_123",
    session_id="sess_abc",
    text="Clear my afternoon tomorrow and set up deep work from 2 to 5 PM.",
)
# -> {"speech_response": "...", "status": "success" | "needs_confirmation" | "error", "data": {...}}
```

On a high-priority conflict the first call returns `status="needs_confirmation"`
with the spoken question in `speech_response`. Feed the user's next utterance
("yes" / "no") back into `process_utterance` with the **same `session_id`** — the
paused thread resumes automatically.

## Notes / assumptions

- There is no public "Gemini 3.5 Flash"; `GEMINI_MODEL` defaults to a real Flash
  model and is a one-line env override when a newer Flash ships.
- The default checkpointer is in-process (`MemorySaver`); durable task/history
  state lives in Firestore. For multi-process durability, inject a persistent
  checkpointer (e.g. `AsyncPostgresSaver`) into `build_agent`.

## Layout

```
jarvis_agent/
  config.py        settings (env)              graph.py     LangGraph assembly + interrupt
  schemas.py       Pydantic domain/tool I/O    agent.py     public JarvisAgent service
  repository.py    persistence Protocol        llm.py       Gemini factory + system prompt
  firestore_repo.py backoff + cache + breaker  safety.py    AST guard + Docker sandbox
  operations.py    pure schedule logic         voice_io.py  STT/TTS hooks
  tools.py         LangChain tool allowlist    state.py     LangGraph state
tests/             offline suite (fake repo, stub LLM)
```
