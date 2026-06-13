"""Network-free unit tests for the pure translation functions.

These exercise the protocol mapping (Anthropic Messages <-> OpenAI chat/completions)
without touching the HTTP server or any upstream — pure dict-in/dict-out.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anthropic_openai_shim import _flatten, translate_request, translate_response


# --- _flatten ----------------------------------------------------------------

def test_flatten_plain_string():
    assert _flatten("hello world") == "hello world"


def test_flatten_text_blocks():
    blocks = [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
    ]
    assert _flatten(blocks) == "first\nsecond"


def test_flatten_typeless_block_kept():
    # A bare dict with no `type` is treated as text (type in (None, "text")).
    assert _flatten([{"text": "bare"}]) == "bare"


def test_flatten_non_text_blocks_dropped():
    blocks = [
        {"type": "text", "text": "keep"},
        {"type": "image", "source": {"data": "..."}},
        {"type": "tool_use", "name": "x"},
    ]
    assert _flatten(blocks) == "keep"


def test_flatten_none_and_unexpected_types():
    assert _flatten(None) == ""
    assert _flatten(123) == ""


# --- translate_request -------------------------------------------------------

def test_request_system_string_becomes_leading_system_message():
    anth = {
        "model": "my-model",
        "system": "you are helpful",
        "messages": [{"role": "user", "content": "hi"}],
    }
    oai = translate_request(anth)
    assert oai["messages"][0] == {"role": "system", "content": "you are helpful"}
    assert oai["messages"][1] == {"role": "user", "content": "hi"}
    assert oai["model"] == "my-model"


def test_request_system_blocks_flattened():
    anth = {
        "model": "m",
        "system": [{"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}],
        "messages": [{"role": "user", "content": "q"}],
    }
    oai = translate_request(anth)
    assert oai["messages"][0]["content"] == "line1\nline2"


def test_request_no_system_no_system_message():
    anth = {"model": "m", "messages": [{"role": "user", "content": "q"}]}
    oai = translate_request(anth)
    assert all(m["role"] != "system" for m in oai["messages"])


def test_request_message_content_blocks_flattened():
    anth = {
        "model": "m",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "blocky"}]}],
    }
    oai = translate_request(anth)
    assert oai["messages"][0] == {"role": "user", "content": "blocky"}


def test_request_max_tokens_passthrough_and_mirror():
    anth = {"model": "m", "messages": [], "max_tokens": 999}
    oai = translate_request(anth)
    assert oai["max_tokens"] == 999
    assert oai["n_predict"] == 999  # llama.cpp alias mirrors max_tokens


def test_request_with_schema_emits_response_format():
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    anth = {
        "model": "m",
        "messages": [],
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    oai = translate_request(anth, with_schema=True)
    assert oai["response_format"]["type"] == "json_schema"
    assert oai["response_format"]["json_schema"]["schema"] == schema
    assert oai["response_format"]["json_schema"]["strict"] is True


def test_request_without_schema_drops_response_format():
    schema = {"type": "object"}
    anth = {
        "model": "m",
        "messages": [],
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    oai = translate_request(anth, with_schema=False)
    assert "response_format" not in oai


def test_request_drops_anthropic_only_keys():
    anth = {
        "model": "m",
        "messages": [{"role": "user", "content": "q"}],
        "thinking": {"type": "enabled", "budget_tokens": 1000},
        "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}},
    }
    oai = translate_request(anth)
    assert "thinking" not in oai
    assert "output_config" not in oai


# --- translate_response ------------------------------------------------------

def test_response_basic_text_and_usage_mapping():
    oai = {
        "id": "cmpl-123",
        "choices": [{"message": {"content": "the answer"}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }
    res = translate_response(oai, "my-model")
    assert res["type"] == "message"
    assert res["role"] == "assistant"
    assert res["model"] == "my-model"
    assert res["id"] == "cmpl-123"
    assert res["content"] == [{"type": "text", "text": "the answer"}]
    assert res["usage"] == {"input_tokens": 11, "output_tokens": 7}


def test_response_strips_think_tags():
    oai = {"choices": [{"message": {"content": "<think>reasoning here</think>final"}}]}
    res = translate_response(oai, "m")
    assert res["content"][0]["text"] == "final"


def test_response_strips_multiline_think_tags():
    oai = {"choices": [{"message": {"content": "<think>\nline1\nline2\n</think>\n  answer  "}}]}
    res = translate_response(oai, "m")
    assert res["content"][0]["text"] == "answer"


def test_response_falls_back_to_reasoning_content_when_empty():
    # Reasoning ate the budget: content is empty, reasoning_content has the text.
    oai = {"choices": [{"message": {"content": "", "reasoning_content": "fallback text"}}]}
    res = translate_response(oai, "m")
    assert res["content"][0]["text"] == "fallback text"


def test_response_missing_usage_defaults_zero():
    oai = {"choices": [{"message": {"content": "x"}}]}
    res = translate_response(oai, "m")
    assert res["usage"] == {"input_tokens": 0, "output_tokens": 0}


def test_response_no_choices_safe():
    res = translate_response({}, "m")
    assert res["content"][0]["text"] == ""
    assert res["id"] == "msg_shim"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
