import json

import pytest


# ---------------------------------------------------------------------------
# Effort / agent-count mapping
# ---------------------------------------------------------------------------


def test_normalize_effort_valid_and_default(gm):
    assert gm._normalize_effort("low") == "low"
    assert gm._normalize_effort("  HIGH ") == "high"
    assert gm._normalize_effort("xhigh") == "xhigh"
    # Unknown / None fall back to "high".
    assert gm._normalize_effort("turbo") == "high"
    assert gm._normalize_effort(None) == "high"


def test_agents_for_effort(gm):
    assert gm._agents_for_effort("low") == 4
    assert gm._agents_for_effort("medium") == 4
    assert gm._agents_for_effort("high") == 16
    assert gm._agents_for_effort("xhigh") == 16
    assert gm._agents_for_effort("garbage") == 16  # defaults to high


# ---------------------------------------------------------------------------
# Content conversion
# ---------------------------------------------------------------------------


def test_convert_content_string_passthrough(gm):
    assert gm._convert_content("hello") == "hello"


def test_convert_content_user_text_part_collapses(gm):
    out = gm._convert_content([{"type": "text", "text": "hi"}])
    assert out == "hi"


def test_convert_content_assistant_uses_output_text(gm):
    out = gm._convert_content(
        [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
        assistant=True,
    )
    assert out == [
        {"type": "output_text", "text": "a"},
        {"type": "output_text", "text": "b"},
    ]


def test_convert_content_image_url(gm):
    out = gm._convert_content(
        [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:img"}},
        ]
    )
    assert {"type": "input_text", "text": "look"} in out
    assert {"type": "input_image", "image_url": "data:img"} in out


def test_convert_content_none(gm):
    assert gm._convert_content(None) == ""


# ---------------------------------------------------------------------------
# System/input splitting
# ---------------------------------------------------------------------------


def test_split_system_and_input_basic(gm):
    messages = [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "more"},
    ]
    instructions, items = gm._split_system_and_input(messages)
    assert instructions == "be terse"
    assert items == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "more"},
    ]


def test_split_concatenates_multiple_system(gm):
    messages = [
        {"role": "system", "content": "one"},
        {"role": "developer", "content": "two"},
        {"role": "user", "content": "q"},
    ]
    instructions, items = gm._split_system_and_input(messages)
    assert instructions == "one\n\ntwo"
    assert len(items) == 1


def test_split_drops_empty_turns(gm):
    messages = [
        {"role": "user", "content": ""},
        {"role": "user", "content": "real"},
        {"role": "assistant", "content": []},
    ]
    _, items = gm._split_system_and_input(messages)
    assert items == [{"role": "user", "content": "real"}]


def test_split_handles_non_dict_messages(gm):
    instructions, items = gm._split_system_and_input(["bad", {"role": "user", "content": "ok"}])
    assert instructions == ""
    assert items == [{"role": "user", "content": "ok"}]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def test_build_tools_selects_enabled(gm):
    tools = gm._build_tools(True, False, True, False)
    assert tools == [{"type": "web_search"}, {"type": "code_execution"}]


def test_build_tools_none(gm):
    assert gm._build_tools(False, False, False, False) == []


def test_build_tools_preserves_canonical_order(gm):
    tools = gm._build_tools(True, True, True, True)
    assert [t["type"] for t in tools] == list(gm.BUILTIN_TOOLS)


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------


def test_build_payload_core_fields(gm):
    payload = gm._build_payload(
        model="grok-4.20-multi-agent",
        instructions="sys",
        input_items=[{"role": "user", "content": "q"}],
        tools=[{"type": "web_search"}],
        effort="high",
        stream=True,
    )
    assert payload["model"] == "grok-4.20-multi-agent"
    assert payload["input"] == [{"role": "user", "content": "q"}]
    assert payload["reasoning"] == {"effort": "high"}
    assert payload["stream"] is True
    assert payload["instructions"] == "sys"
    assert payload["tools"] == [{"type": "web_search"}]


def test_build_payload_omits_empty_optionals(gm):
    payload = gm._build_payload(
        model="m",
        instructions="",
        input_items=[],
        tools=[],
        effort="low",
        stream=False,
    )
    assert "instructions" not in payload
    assert "tools" not in payload
    assert "use_encrypted_content" not in payload
    assert "previous_response_id" not in payload


def test_build_payload_encrypted_and_previous(gm):
    payload = gm._build_payload(
        model="m",
        instructions="",
        input_items=[],
        tools=[],
        effort="xhigh",
        stream=False,
        use_encrypted_content=True,
        previous_response_id="resp_123",
    )
    assert payload["use_encrypted_content"] is True
    assert payload["previous_response_id"] == "resp_123"


def test_build_payload_extra_never_smuggles_unsupported(gm):
    payload = gm._build_payload(
        model="m",
        instructions="",
        input_items=[],
        tools=[],
        effort="high",
        stream=False,
        extra={"max_tokens": 999, "temperature": 0.5, "model": "evil"},
    )
    assert "max_tokens" not in payload
    assert payload["model"] == "m"  # not overridden
    assert payload["temperature"] == 0.5


def test_build_payload_normalizes_effort(gm):
    payload = gm._build_payload(
        model="m", instructions="", input_items=[], tools=[],
        effort="BOGUS", stream=False,
    )
    assert payload["reasoning"]["effort"] == "high"


# ---------------------------------------------------------------------------
# Output extraction
# ---------------------------------------------------------------------------


def test_extract_output_text_top_level_string(gm):
    assert gm._extract_output_text({"output_text": "final answer"}) == "final answer"


def test_extract_output_text_top_level_list(gm):
    assert gm._extract_output_text({"output_text": ["a", "b"]}) == "ab"


def test_extract_output_text_from_output_array(gm):
    response = {
        "output": [
            {"type": "reasoning", "content": []},
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello "},
                    {"type": "output_text", "text": "world"},
                ],
            },
        ]
    }
    assert gm._extract_output_text(response) == "Hello world"


def test_extract_output_text_empty_and_bad(gm):
    assert gm._extract_output_text({}) == ""
    assert gm._extract_output_text("nope") == ""
    assert gm._extract_output_text({"output": "weird"}) == ""


def test_extract_error(gm):
    assert gm._extract_error({"error": {"message": "boom"}}) == "boom"
    assert gm._extract_error({"error": "flat"}) == "flat"
    assert gm._extract_error({}) is None
    assert gm._extract_error("x") is None


# ---------------------------------------------------------------------------
# SSE parsing
# ---------------------------------------------------------------------------


def test_parse_sse_event_data_line(gm):
    event = gm._parse_sse_event('data: {"type": "response.created"}')
    assert event == {"type": "response.created"}


def test_parse_sse_event_ignores_noise(gm):
    assert gm._parse_sse_event("") is None
    assert gm._parse_sse_event(": comment") is None
    assert gm._parse_sse_event("data: [DONE]") is None
    assert gm._parse_sse_event("data: not json") is None


def test_event_text_delta(gm):
    e = {"type": "response.output_text.delta", "delta": "chunk"}
    assert gm._event_text_delta(e) == "chunk"
    assert gm._event_text_delta({"type": "response.created"}) is None


def test_event_completed_text(gm):
    e = {
        "type": "response.completed",
        "response": {"output_text": "the whole thing"},
    }
    assert gm._event_completed_text(e) == "the whole thing"
    assert gm._event_completed_text({"type": "response.created"}) is None


def test_event_status_tool_calls(gm):
    s = gm._event_status({"type": "response.web_search_call.in_progress"})
    assert s == "web search: in progress"
    s2 = gm._event_status({"type": "response.code_execution_call.completed"})
    assert s2 == "code execution: completed"


def test_event_status_lifecycle(gm):
    assert gm._event_status({"type": "response.created"}) == "Multi-agent run started"
    assert gm._event_status({"type": "response.in_progress"}) == "Agents working..."
    assert gm._event_status({"type": "response.output_text.delta"}) is None


def test_event_error(gm):
    assert gm._event_error({"type": "error", "error": {"message": "bad"}}) == "bad"
    assert gm._event_error({"type": "response.failed", "response": {"message": "x"}}) == "x"
    assert gm._event_error({"type": "response.created"}) is None


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------


def test_parse_models(gm):
    assert gm._parse_models("") == [gm.DEFAULT_MODEL]
    assert gm._parse_models("a, b\nc") == ["a", "b", "c"]
    assert gm._parse_models("dup, dup") == ["dup"]


def test_resolve_model_id_strips_prefix(gm):
    known = ["grok-4.20-multi-agent"]
    assert (
        gm._resolve_model_id("grok_multi_agent.grok-4.20-multi-agent", known)
        == "grok-4.20-multi-agent"
    )


def test_resolve_model_id_fallback(gm):
    known = ["grok-4.20-multi-agent"]
    assert gm._resolve_model_id("unknown.thing", known) == "grok-4.20-multi-agent"
    assert gm._resolve_model_id(None, known) == "grok-4.20-multi-agent"


# ---------------------------------------------------------------------------
# Pipe class: listing, config, and async paths
# ---------------------------------------------------------------------------


def test_pipes_listing(gm):
    p = gm.Pipe()
    p.valves.models = "grok-4.20-multi-agent, grok-other"
    p.valves.reasoning_effort = "high"
    entries = p.pipes()
    assert entries[0]["id"] == "grok-4.20-multi-agent"
    assert "16 agents" in entries[0]["name"]
    assert entries[1]["id"] == "grok-other"


def test_make_payload_wires_valves(gm):
    p = gm.Pipe()
    p.valves.reasoning_effort = "low"
    p.valves.enable_web_search = True
    p.valves.enable_x_search = False
    p.valves.enable_code_execution = False
    p.valves.enable_collections_search = False
    body = {
        "model": "grok_multi_agent.grok-4.20-multi-agent",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ],
    }
    payload = p._make_payload(body, stream=True)
    assert payload["model"] == "grok-4.20-multi-agent"
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["tools"] == [{"type": "web_search"}]
    assert payload["instructions"] == "sys"
    assert payload["input"] == [{"role": "user", "content": "hi"}]


def test_resolve_effort_metadata_override(gm):
    p = gm.Pipe()
    p.valves.reasoning_effort = "high"
    body = {"metadata": {"reasoning_effort": "low"}}
    assert p._resolve_effort(body) == "low"
    # Invalid override ignored.
    assert p._resolve_effort({"metadata": {"reasoning_effort": "nope"}}) == "high"


async def test_pipe_requires_api_key(gm):
    p = gm.Pipe()
    p.valves.api_key = ""
    out = await p.pipe({"messages": [{"role": "user", "content": "hi"}]})
    assert "not configured" in out


async def test_pipe_nonstream_success(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = False

    captured = {}

    async def fake_post(self, url, payload):
        captured["url"] = url
        captured["payload"] = payload
        return {"output_text": "the multi-agent answer"}

    monkeypatch.setattr(gm.Pipe, "_post_json", fake_post)
    body = {
        "model": "grok_multi_agent.grok-4.20-multi-agent",
        "messages": [{"role": "user", "content": "research X"}],
        "stream": False,
    }
    result = await p.pipe(body)
    assert result == "the multi-agent answer"
    assert captured["url"].endswith("/responses")
    assert captured["payload"]["stream"] is False


async def test_pipe_nonstream_error_is_graceful(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = False

    async def boom(self, url, payload):
        raise RuntimeError("xAI API error 429: rate limited")

    monkeypatch.setattr(gm.Pipe, "_post_json", boom)
    out = await p.pipe({"messages": [{"role": "user", "content": "hi there"}], "stream": False})
    assert out.startswith("⚠️")
    assert "rate limited" in out


async def test_pipe_nonstream_empty_response(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = False

    async def empty(self, url, payload):
        return {"output": []}

    monkeypatch.setattr(gm.Pipe, "_post_json", empty)
    out = await p.pipe({"messages": [{"role": "user", "content": "hi"}], "stream": False})
    assert "empty response" in out


def _sse(*events):
    """Build raw SSE chunks from event dicts."""
    return [f"data: {json.dumps(e)}\n\n" for e in events]


async def test_pipe_stream_yields_deltas(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = True

    async def fake_iter(self, url, payload):
        for chunk in _sse(
            {"type": "response.created"},
            {"type": "response.output_text.delta", "delta": "Hello "},
            {"type": "response.output_text.delta", "delta": "world"},
            {"type": "response.completed", "response": {"output_text": "Hello world"}},
        ):
            yield chunk

    monkeypatch.setattr(gm.Pipe, "_iter_sse_lines", fake_iter)
    gen = await p.pipe(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    collected = [chunk async for chunk in gen]
    assert "".join(collected) == "Hello world"


async def test_pipe_stream_emits_status(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = True
    events = []

    async def emitter(e):
        events.append(e)

    async def fake_iter(self, url, payload):
        for chunk in _sse(
            {"type": "response.web_search_call.in_progress"},
            {"type": "response.output_text.delta", "delta": "answer"},
        ):
            yield chunk

    monkeypatch.setattr(gm.Pipe, "_iter_sse_lines", fake_iter)
    gen = await p.pipe(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True},
        __event_emitter__=emitter,
    )
    _ = [chunk async for chunk in gen]
    descriptions = [e["data"]["description"] for e in events if e.get("type") == "status"]
    assert any("web search" in d for d in descriptions)
    assert any("Coordinating" in d for d in descriptions)


async def test_pipe_stream_error_event(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = True

    async def fake_iter(self, url, payload):
        for chunk in _sse({"type": "error", "error": {"message": "upstream blew up"}}):
            yield chunk

    monkeypatch.setattr(gm.Pipe, "_iter_sse_lines", fake_iter)
    gen = await p.pipe(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    collected = "".join([chunk async for chunk in gen])
    assert "upstream blew up" in collected


async def test_pipe_stream_completed_fallback_without_deltas(gm, monkeypatch):
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = True

    async def fake_iter(self, url, payload):
        # No deltas, only the terminal completed event.
        for chunk in _sse(
            {"type": "response.created"},
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "recovered"}],
                        }
                    ]
                },
            },
        ):
            yield chunk

    monkeypatch.setattr(gm.Pipe, "_iter_sse_lines", fake_iter)
    gen = await p.pipe(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    collected = "".join([chunk async for chunk in gen])
    assert collected == "recovered"


async def test_pipe_stream_split_across_chunks(gm, monkeypatch):
    """SSE lines arriving split mid-line must still be parsed once complete."""
    p = gm.Pipe()
    p.valves.api_key = "sk-test"
    p.valves.stream = True

    async def fake_iter(self, url, payload):
        full = 'data: {"type": "response.output_text.delta", "delta": "spli'
        rest = 't ok"}\n\n'
        yield full
        yield rest

    monkeypatch.setattr(gm.Pipe, "_iter_sse_lines", fake_iter)
    gen = await p.pipe(
        {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    )
    collected = "".join([chunk async for chunk in gen])
    assert collected == "split ok"
