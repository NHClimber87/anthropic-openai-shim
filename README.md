# anthropic-openai-shim

A ~200-line, **stdlib-only** HTTP proxy that lets any **Anthropic-SDK-shaped client**
drive any **local OpenAI-compatible server**.

It translates Anthropic `POST /v1/messages` requests into OpenAI
`POST /v1/chat/completions` calls and translates the responses back — so a tool that
only speaks the Anthropic Messages protocol (and would normally hit
`api.anthropic.com`) can instead be pointed at llama.cpp, vLLM, LM Studio, Ollama's
OpenAI endpoint, TGI, or anything else that exposes the OpenAI chat-completions schema.

Zero non-stdlib imports. One file. Runs anywhere Python 3.8+ runs.

## Why this exists

A growing number of tools and agent frameworks are built directly against the
**Anthropic Messages API** — they POST the Anthropic request schema to
`${ANTHROPIC_BASE_URL}/v1/messages` and parse the Anthropic response shape back. That
makes them painless to point at `api.anthropic.com`, but awkward to run against a
**local model**, because local inference servers almost universally speak the **OpenAI
chat-completions** schema, not Anthropic's.

The two schemas differ in ways that matter:

| Concern | Anthropic Messages | OpenAI chat/completions |
|---|---|---|
| System prompt | top-level `system` (str **or** list of content blocks) | a `{"role": "system"}` message |
| Message content | `str` **or** list of typed blocks | a flat `str` |
| Structured output | `output_config.format.json_schema` | `response_format.json_schema` |
| Reasoning control | top-level `thinking` block | (not present — server-specific) |
| Token usage | `input_tokens` / `output_tokens` | `prompt_tokens` / `completion_tokens` |
| Reasoning text | inline `<think>…</think>` or absent | `content` and/or `reasoning_content` |

This shim does that translation in both directions. It's the small, boring piece of
plumbing that makes "run my Anthropic-shaped tool against a local model" actually work.

## Architecture

```
Anthropic-SDK-shaped client
        │  POST ${ANTHROPIC_BASE_URL}/v1/messages
        │  (Anthropic Messages schema)
        ▼
anthropic_openai_shim.py   (:8788, this repo)
        │  system → system message
        │  content blocks → flat strings
        │  output_config.format.json_schema → response_format.json_schema
        │  drop `thinking` / `output_config`
        │  strip <think>…</think>, fall back to reasoning_content
        │  map usage prompt/completion → input/output tokens
        ▼
local OpenAI-compatible server   (e.g. :8002)
   POST /v1/chat/completions  (OpenAI schema)
```

## Quickstart

```bash
git clone <this-repo> && cd anthropic-openai-shim

# 1. Start the shim, pointed at your local OpenAI-compatible server.
#    Defaults to http://127.0.0.1:8002/v1/chat/completions if you omit --upstream.
python3 anthropic_openai_shim.py --upstream http://127.0.0.1:8002/v1/chat/completions

# 2. Point your Anthropic-SDK-shaped client at the shim:
#    ANTHROPIC_BASE_URL=http://127.0.0.1:8788
#    ANTHROPIC_API_KEY=sk-ant-dummy   # placeholder ONLY; the shim ignores auth.
```

Smoke-test it directly with `curl` (no SDK needed):

```bash
curl -s http://127.0.0.1:8788/v1/messages \
  -H 'content-type: application/json' \
  -d '{
        "model": "<your-local-model>",
        "max_tokens": 256,
        "system": "You are concise.",
        "messages": [{"role": "user", "content": "Say hi in five words."}]
      }' | python3 -m json.tool
```

You get an Anthropic-shaped response back:

```json
{
  "type": "message",
  "role": "assistant",
  "model": "<your-local-model>",
  "stop_reason": "end_turn",
  "content": [{"type": "text", "text": "Hello, nice to meet you."}],
  "usage": {"input_tokens": 12, "output_tokens": 6}
}
```

> No local model handy? Any OpenAI-compatible mock that answers
> `POST /v1/chat/completions` will do — point `--upstream` at it.

## Configuration (THE KNOBS)

Every knob is an env var with a sensible default; the three connection knobs also have
CLI flags (flags win over env vars).

| Knob | Env var | CLI flag | Default | What it does |
|---|---|---|---|---|
| Upstream URL | `OPENAI_BASE_URL` | `--upstream` | `http://127.0.0.1:8002/v1/chat/completions` | Full URL of your local OpenAI chat/completions endpoint |
| Listen host | `SHIM_LISTEN_HOST` | `--host` | `127.0.0.1` | Interface the shim binds to |
| Listen port | `SHIM_LISTEN_PORT` | `--port` | `8788` | Port the shim listens on |
| Default max tokens | `SHIM_MAX_TOKENS` | — | `16000` | Used when the request omits `max_tokens` |
| Temperature | `SHIM_TEMPERATURE` | — | `0.2` | Sampling temperature sent upstream |
| Upstream timeout (s) | `SHIM_UPSTREAM_TIMEOUT` | — | `600` | Read timeout — keep high for reasoning models |

On the **client** side (not the shim), two settings matter:

| Client setting | Value | Note |
|---|---|---|
| `ANTHROPIC_BASE_URL` | `http://127.0.0.1:8788` | Point the client at the shim |
| `ANTHROPIC_API_KEY` | `sk-ant-dummy` | **Placeholder only.** Clients require a non-empty key; the shim ignores auth entirely. This is not a real key — never put a real key here. |

See [`.env.example`](./.env.example) for a copy-paste starting point.

## Earned pain (the non-obvious bits)

These are the things that cost real debugging time. They're vendor-neutral and worth
knowing before you wire a reasoning model behind a structured-output client.

- **Reasoning model + structured output is the whole ballgame.** With a local
  `response_format: json_schema` (e.g. llama.cpp's GBNF grammar), the server is forced
  to emit clean JSON and the reasoning leak is *suppressed* — this is the happy path.
  But the **no-schema** path on the same model leaks reasoning straight into `content`
  with **no `<think>` tags to strip**. For schema-less calls, read `reasoning_content`
  separately. The shim does both: it strips `<think>…</think>`, and if `content` comes
  back empty (reasoning ate the whole token budget) it falls back to
  `reasoning_content`.

- **Never low-cap `max_tokens` on a reasoning model.** The reasoning trace consumes the
  budget *before* the answer is emitted; a tight cap yields an empty `content`. The shim
  defaults to a generous 16000 and mirrors the request's `max_tokens` into `n_predict`
  (a llama.cpp alias) so either knob works.

- **Graceful schema-fallback is essential.** Some reasoning models choke when forced
  through a grammar-constrained `response_format`. The shim tries **with** the schema
  first; on an HTTP error it retries once **without** it and relies on the prompt's own
  "return JSON" instruction. This turns a hard 4xx/5xx into a degraded-but-working
  response.

- **Match the structured-output contract exactly.** Clients built on the current
  Anthropic schema send `output_config.format.json_schema` (not the deprecated
  top-level `output_format`) and parse `content[].type == "text"` as the payload. The
  shim mirrors this precisely — the schema goes to `response_format.json_schema` with
  `strict: true`, and the answer comes back as a single text block.

- **Some clients HEAD-probe the base URL.** When a client treats `ANTHROPIC_BASE_URL`
  as a "remote" provider it may issue a `HEAD` request to check liveness before posting.
  The shim answers `HEAD` with `200` so the probe passes.

## Secret hygiene

The only `sk-` string anywhere in this repo is the documented placeholder
`sk-ant-dummy`. It is **not** a key — it exists because Anthropic-SDK clients refuse to
start with an empty `ANTHROPIC_API_KEY`, and the shim ignores auth entirely. Never put a
real key in `ANTHROPIC_API_KEY` when talking to the shim; the local path never needs
one.

## Testing

Pure-function unit tests (network-free) cover the protocol mapping:

```bash
pip install pytest
pytest -v
```

The tests exercise `_flatten` (string + content blocks), `translate_request`
(with/without schema, system as string vs blocks, dropping Anthropic-only keys), and
`translate_response` (`<think>` stripping, `reasoning_content` fallback, usage mapping).

## License

[MIT](./LICENSE)
