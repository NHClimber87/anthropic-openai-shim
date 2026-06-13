#!/usr/bin/env python3
"""anthropic_openai_shim.py — translate Anthropic /v1/messages → OpenAI /v1/chat/completions.

Point ANY Anthropic-SDK-shaped client (anything that POSTs the Anthropic Messages
schema to ${ANTHROPIC_BASE_URL}/v1/messages) at ANY local OpenAI-compatible server
(llama.cpp, vLLM, LM Studio, Ollama's OpenAI endpoint, TGI, ...) instead of
api.anthropic.com.

Configure the client to talk to the shim:

    ANTHROPIC_BASE_URL=http://127.0.0.1:8788   # this shim
    ANTHROPIC_API_KEY=sk-ant-dummy             # placeholder ONLY — client needs a
                                               # non-empty key; the shim ignores auth.
                                               # This is NOT a real key.

Configure the shim to talk to your local server (env or CLI flag):

    OPENAI_BASE_URL=http://127.0.0.1:8002/v1/chat/completions
    # or: python3 anthropic_openai_shim.py --upstream http://127.0.0.1:8002/v1/chat/completions

Translation:
  request  : system(str|blocks) -> system message; messages passthrough;
             output_config.format.json_schema -> response_format json_schema;
             drop Anthropic `thinking`/`output_config` (most OpenAI servers reject them).
  response : choices[0].message.content, strip <think>...</think>, wrap as
             {content:[{type:text,text:...}], usage:{input_tokens,output_tokens}}.

Robustness: if the upstream rejects response_format (grammar/schema trouble on a
reasoning model), retry once WITHOUT it and rely on the prompt's own "return JSON"
instruction. stdlib only — zero non-stdlib imports.
"""
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# --- Config (env vars, overridable by CLI flags in main) ---------------------
DEFAULT_UPSTREAM = os.environ.get(
    "OPENAI_BASE_URL", "http://127.0.0.1:8002/v1/chat/completions"
)
DEFAULT_LISTEN_HOST = os.environ.get("SHIM_LISTEN_HOST", "127.0.0.1")
DEFAULT_LISTEN_PORT = int(os.environ.get("SHIM_LISTEN_PORT", "8788"))
DEFAULT_MAX_TOKENS = int(os.environ.get("SHIM_MAX_TOKENS", "16000"))
DEFAULT_TEMPERATURE = float(os.environ.get("SHIM_TEMPERATURE", "0.2"))
UPSTREAM_TIMEOUT = float(os.environ.get("SHIM_UPSTREAM_TIMEOUT", "600"))

# Mutated by main() once CLI flags are parsed; the pure functions read these.
UPSTREAM = DEFAULT_UPSTREAM

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _flatten(content):
    """Anthropic content (str | list-of-blocks) -> a single string.

    Keeps `text` blocks (and bare/typeless dict blocks); ignores image/tool blocks.
    """
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") in (None, "text")
        )
    return content if isinstance(content, str) else ""


def translate_request(anth, with_schema=True, max_tokens=DEFAULT_MAX_TOKENS,
                      temperature=DEFAULT_TEMPERATURE):
    """Anthropic Messages request -> OpenAI chat/completions request.

    - system (str or blocks) -> a leading {"role": "system"} message
    - messages -> {"role", "content"} with content flattened to a string
    - output_config.format.json_schema -> response_format json_schema (if with_schema)
    - Anthropic-only keys (`thinking`, `output_config`) are dropped.
    """
    msgs = []
    sysp = _flatten(anth.get("system"))
    if sysp:
        msgs.append({"role": "system", "content": sysp})
    for m in anth.get("messages", []):
        msgs.append({"role": m.get("role", "user"), "content": _flatten(m.get("content"))})
    oai = {
        "model": anth.get("model"),
        "messages": msgs,
        "max_tokens": anth.get("max_tokens", max_tokens),
        "n_predict": anth.get("max_tokens", max_tokens),  # llama.cpp alias; harmless elsewhere
        "temperature": temperature,
        "stream": False,
        "cache_prompt": True,  # llama.cpp prompt-cache hint; ignored by other servers
    }
    fmt = (anth.get("output_config") or {}).get("format") or {}
    if with_schema and fmt.get("type") == "json_schema" and fmt.get("schema"):
        oai["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": fmt["schema"], "strict": True},
        }
    return oai


def translate_response(oai, model):
    """OpenAI chat/completions response -> Anthropic Messages response.

    - choices[0].message.content, with <think>...</think> stripped
    - falls back to reasoning_content when content is empty
      (reasoning ate the token budget and emitted nothing)
    - maps usage.prompt_tokens/completion_tokens -> input_tokens/output_tokens
    """
    msg = (oai.get("choices") or [{}])[0].get("message", {}) or {}
    text = msg.get("content") or ""
    text = THINK_RE.sub("", text).strip()
    if not text:  # reasoning ate the budget, nothing emitted as content
        text = (msg.get("reasoning_content") or "").strip()
    usage = oai.get("usage") or {}
    return {
        "id": oai.get("id", "msg_shim"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": text}],
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _post(oai):
    req = urllib.request.Request(
        UPSTREAM,
        data=json.dumps(oai).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8"))


def call_upstream(anth):
    """Try with schema-constrained output; on HTTP error, retry without it.

    Returns (response_dict, None) on success or (None, error_string) on failure.
    """
    try:
        return _post(translate_request(anth, with_schema=True)), None
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        sys.stderr.write(f"[shim] schema attempt failed {e.code}: {detail}\n")
        try:
            return _post(translate_request(anth, with_schema=False)), None
        except Exception as e2:
            return None, f"{type(e2).__name__}: {e2}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):  # some clients HEAD-probe the base url in remote mode
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            anth = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self._send(400, {"type": "error", "error": {"message": "bad json"}})
            return
        oai, err = call_upstream(anth)
        if err:
            self._send(502, {"type": "error", "error": {"type": "upstream_error", "message": err}})
            return
        self._send(200, translate_response(oai, anth.get("model")))

    def log_message(self, fmt, *args):
        sys.stderr.write("[shim] " + (fmt % args) + "\n")


def main(argv=None):
    global UPSTREAM
    parser = argparse.ArgumentParser(
        description="Anthropic /v1/messages -> OpenAI /v1/chat/completions translation shim."
    )
    parser.add_argument(
        "--upstream", default=DEFAULT_UPSTREAM,
        help="Full upstream chat/completions URL (default: $OPENAI_BASE_URL or "
             "http://127.0.0.1:8002/v1/chat/completions)",
    )
    parser.add_argument(
        "--host", default=DEFAULT_LISTEN_HOST,
        help="Listen host (default: $SHIM_LISTEN_HOST or 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_LISTEN_PORT,
        help="Listen port (default: $SHIM_LISTEN_PORT or 8788)",
    )
    args = parser.parse_args(argv)

    UPSTREAM = args.upstream
    listen = (args.host, args.port)
    sys.stderr.write(
        f"[shim] listening on http://{listen[0]}:{listen[1]} -> {UPSTREAM}\n"
    )
    ThreadingHTTPServer(listen, Handler).serve_forever()


if __name__ == "__main__":
    main()
