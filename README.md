# agent-runtime

gRPC service that hosts agent sessions for the PolyAgent platform.
Each session embeds a [pi](https://github.com/earendil-works/pi) agent
(`@earendil-works/pi-agent-core` + `@earendil-works/pi-ai`) pointed at any
OpenAI-compatible LLM endpoint.

## API

Implements `runtime.v1.AgentService` from the
[Duke-ECE/protos](https://github.com/Duke-ECE/protos) repo
(`proto/runtime/v1/agent.proto`, pinned to tag `v0.9.1`). The proto is loaded
at runtime with `@grpc/grpc-js` + `@grpc/proto-loader` — no codegen.

Methods: `CreateSession`, `EndSession`, `ListSessions`, `Chat` (server-streaming:
`text_delta` / `tool_call` / `tool_result` / `error` / `done`).

To refresh the pinned proto copy:

```bash
npm run sync-proto
```

The optional workspace lifecycle uses `sandbox.v3.WorkspaceLifecycleService`
from `v0.10.0` (`npm run sync-workspace-proto`). Set
`SANDBOX_WORKSPACE_LIFECYCLE=1` with the internal manager address and service
token only when deploying matching lifecycle services. A task lease covers
model waits and tool calls. Starting a turn alone does not allocate compute.

## Sessions

In-memory session map. `CreateSession` issues `sess-<random>` ids and enforces
`MAX_SESSIONS` (gRPC `RESOURCE_EXHAUSTED` when full). `EndSession` deletes the
session; unknown sessions yield `NOT_FOUND`. A reaper runs every minute and
removes sessions idle longer than `SESSION_TTL_MINUTES`.

When `SESSION_MANAGER_ADDR` is set, each completed Chat turn is written through
to session-manager via `session.v1.AppendTurn` before sending `done`. If the
append cannot be confirmed, the stream reports an error and the next request
reloads the live session from durable history. If `CreateSession`
then arrives with a caller-provided `session_id` that is not live in memory
(e.g. after a runtime restart), the runtime fetches the durable transcript via
`session.v1.GetTranscript` (token-only, `x-service-token` metadata) and seeds
the new agent's history with it. Hydration is fail-open: any error starts the
session with empty history.

Hydration is **windowed**: only the latest `HYDRATION_MAX_TURNS` transcript
messages are requested (`limit=HYDRATION_MAX_TURNS`, `before_seq=0`), so
resume cost stays bounded as sessions grow. When the response's `has_more` is
true (older history exists before the window) the runtime logs that earlier
history was skipped. A window that opens mid-tool-pair hydrates cleanly — the
orphan `tool_result` at the window's start is skipped like any other
unpairable entry. The `system`/`config` markers usually sit at the
transcript's head, so a truncated window may contain none: in that case the
runtime makes one extra **full-transcript fetch used only to extract the
markers** (frozen LLM triple + persisted system prompt) — the conversation
context still comes from the window alone. Without this, long sessions would
silently lose the frozen-LLM guarantee (the request llm would take over and
the session could switch models) and the deleted-template prompt fallback.

Auto session titles: after the **first completed Chat turn** of a session that
began empty (not hydrated, no seeded history), the runtime makes one detached
one-shot call ("title this conversation", seeded with the first user message)
to the current platform title provider, with the session's own model as
fallback. A private gateway lookup runs before each attempt, including the
single delayed retry. The runtime sanitizes the result (first line, trimmed,
surrounding quotes stripped, capped at 80 chars) and reports it via
`session.v1.SetTitle` with `x-service-token`. Title failures only warn and
never affect chat or its frozen configuration. The legacy
`CreateSession.title_llm` field is ignored.

- `TITLE_PROVIDER_URL` — Full private gateway URL ending in
  `/internal/llm-providers/title`. Use HTTPS outside the trusted local
  Compose network. Unset uses the chat model for titles.
- `TITLE_PROVIDER_SERVICE_TOKEN` — Dedicated bearer token shared with
  the gateway. Unset disables lookup and uses the chat model for titles.

Project attachments: `ChatRequest.attachments` carries `{name, path, size}` for
files the gateway imported before the turn. The runtime appends those file
references to the model prompt and persists the same list on the user
transcript payload; the chat text stays separate. Hydration restores saved
attachments and legacy path lists. Paths outside `/workspace/uploads/` or with
traversal segments are rejected before the session lookup. Requests without
attachments behave unchanged.

LLM config resolution per session: `CreateSession.llm` (api_key / base_url /
model) wins; anything absent falls back to `LLM_API_KEY` / `LLM_BASE_URL` /
`LLM_MODEL` env vars. Once a session has started, though, its LLM triple is
**frozen**: see the config-turn paragraph below.

For `deepseek-flash` on the official `api.deepseek.com` endpoint, the runtime
adds `thinking: {"type":"disabled"}` to each OpenAI-compatible request.
DeepSeek otherwise defaults to high-effort thinking, while this runtime only
streams final answer text. Other models and endpoints keep their existing
request behavior. The public API and CLI do not expose a thinking setting.

`CreateSession` also accepts an optional `system_prompt` (empty = no system
prompt — the runtime carries no built-in default; the platform's "Default
assistant" template lives in the backend's template store, which sends the
prompt explicitly when one is wanted) and an optional `tools` whitelist
(empty = all built-ins; unknown names are rejected with `INVALID_ARGUMENT`).

The session's system prompt is persisted in the durable transcript as
`role: "system"` messages (content_json `{"content": "<prompt>"}`, the same
shape as user turns): a session whose current prompt is non-empty records it in
the next `AppendTurn` whenever it differs from the last system message already
recorded, placed before the turn's other messages. On resume, prompt precedence
is request `system_prompt` (non-empty) > the transcript's last system message >
none — so a live template's current value wins, while a session whose template
was deleted keeps its persona from the transcript. Hydration seeds the
"last recorded" marker from the transcript's last system message, so an
unchanged prompt is not re-recorded; system turns never become pi conversation
messages (the last one wins, malformed ones are skipped with a warning).

The session's resolved LLM triple is likewise persisted, as `role: "config"`
messages (content_json `{"llm": {"api_key": ..., "base_url": ..., "model": ...}}`,
recorded faithfully as-is — `api_key` may be `""` when no key was resolved):
the first `AppendTurn` that finds no matching config turn recorded prepends
one, after the system message (if any) and before the user message. Resume
precedence is deliberately **asymmetric** with the system prompt: the
transcript's last config turn WINS over the request `llm` (snapshot semantics —
once a session starts, its model must never switch, so editing the agent
template's LLM or the platform default cannot affect existing sessions), while
for the prompt the request value wins (reference semantics — a live template's
current prompt governs). The request/env resolution above is only the fallback
for fresh sessions and pre-config-turn transcripts; a config turn with an
empty `api_key` does not take over (it merely records that no key was resolved
at the time). Hydration seeds the "last recorded" marker from the transcript's
last config turn (last one wins, malformed skipped with a warning, never a pi
message), so an unchanged triple is not re-recorded.

Assistant transcript messages also carry the turn's token usage: content_json
is `{"content": "...", "usage": {"input_tokens": N, "output_tokens": M}}`
(JSON numbers, the same counts sent in the Chat `done` event; the `usage` key
is omitted when the provider reported none). The frontend reads it to show
historical usage. User, system, config, and tool messages keep their plain
shapes.
Hydration ignores the extra key (hydrated assistant messages get zero usage).

## Tools

The agent exposes `read` / `write` / `bash` / `edit` tools (schemas modeled on
pi-coding-agent). Execution goes through a `ToolExecutor` interface. With
`SANDBOX_MANAGER_ADDR` unset, `NullExecutor` reports that tools are unavailable.
When set, `CubeToolExecutor` calls the manager's session-scoped `sandbox.v3`
service: it ensures a sandbox for the current session, sends a typed tool call,
and relays the result. Multi-replacement edits are applied against one original
file snapshot in the manager. The runtime never receives Cube credentials or
Cube sandbox IDs. The deployment manifest leaves this feature off by default.

## Environment variables

| Variable              | Default                       | Description                                   |
| --------------------- | ----------------------------- | --------------------------------------------- |
| `PORT`                | `50052`                       | gRPC listen port                              |
| `MAX_SESSIONS`        | `20`                          | Max concurrent sessions (`RESOURCE_EXHAUSTED`)|
| `SESSION_TTL_MINUTES` | `30`                          | Idle session TTL; reaper runs every minute    |
| `HYDRATION_MAX_TURNS` | `50`                          | Transcript window fetched on session resume   |
| `LLM_API_KEY`         | _(none)_                      | Fallback API key when `CreateSession.llm` omits it |
| `LLM_BASE_URL`        | `https://api.openai.com/v1`   | Fallback OpenAI-compatible base URL           |
| `LLM_MODEL`           | `gpt-4o-mini`                 | Fallback model id                             |
| `SANDBOX_MANAGER_ADDR` | _(none)_ | Internal gRPC address of sandbox-manager; unset keeps tools disabled |
| `SANDBOX_SERVICE_TOKEN` | _(none)_ | Sandbox-only bearer token sent on ensure, execute and close RPCs; required by the Alibaba manager, optional for the legacy Cube pilot |

The sandbox token is independent of `SERVICE_TOKEN` used by session-manager.
Neither the Alibaba API key nor Supabase credentials belong in the runtime's
sandbox configuration. Unset tokens preserve legacy Cube compatibility; an
authenticated manager rejects missing or incorrect tokens without an unauthenticated
retry. Plaintext gRPC must remain on a trusted private container network.

The server boots fine with no `LLM_*` env set; `Chat` then returns an `error`
event explaining the LLM is not configured.

## Local development

```bash
npm install
npm run build      # tsc -> dist/
npm test           # build + node:test unit tests
npm start          # node dist/src/server.js (listens on :50052)
```

## Deployment

`Dockerfile` builds on `node:22-alpine` and runs the compiled output.
`k8s.yaml` deploys one replica behind a ClusterIP `Service` on port 50052;
the LLM API key comes from the optional secret `agent-runtime-llm` (key
`api_key`). CI/CD (`.github/workflows/ci-cd.yml`) runs build+test, pushes
`ghcr.io/duke-ece/agent-runtime`, and rolls out to the cluster (requires the
`KUBE_CONFIG` repo secret).
