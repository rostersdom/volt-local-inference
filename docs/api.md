# Local HTTP endpoints

The UI is at `http://127.0.0.1:8098/`. No external or LAN binding. Requests from other websites are rejected using Host/Origin/Sec-Fetch-Site checks; this local API is not a multi-user authentication scheme. The owned native llama server gets a separate ephemeral random key never returned in browser/API status. Do not expose this service publicly.

- `GET /api/capabilities`, `/api/status`, `/api/settings`, `/api/history`: capabilities, real native/backend status and private local history.
- `POST /api/settings` with all validated settings. Generation-only changes apply to the next request; runtime changes require explicit restart. No arbitrary model paths, environment or process arguments over HTTP.
- `POST /api/start`, `/api/stop`, `/api/restart`, `/api/cancel`, `/api/new-chat` with `{}`. Start loads only the configured local runtime. Stop affects only its own process group. Cancel confirms the upstream slot is free before returning ready; otherwise safe stop.
- `POST /api/chat` with `{"message":"..."}` streams JSON SSE `status`, `delta`, optional `reasoning` where genuinely supported, `metrics`, `done` or `error`. `finish_reason=length` means incomplete, and real `output_limit` / `limit_kind` disclose the actual limit.
- `POST /api/continue` with `{"turn_id":"<last incomplete assistant turn id>"}`. Exact persisted assistant prefix; only the last resumable nonempty turn. It streams appended content only and updates that same turn rather than adding a duplicate message. If context is insufficient or template prefix cannot be preserved, it refuses without silently changing history.
- `GET /v1/models`, `POST /v1/chat/completions`: local text-only OpenAI-compatible subset. No tools, remote files, arbitrary backend argv, model downloads or hidden fallback. Explicit API max_tokens remains bounded by configured maximum and context; fails instead of silently exceeding it.

Example (with a loaded model):

```sh
curl --noproxy '*' -N -H 'Content-Type: application/json' \
  -d '{"message":"Сколько будет 6*7?"}' http://127.0.0.1:8098/api/chat
```
