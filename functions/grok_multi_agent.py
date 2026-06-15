"""
title: Grok Multi-Agent
author: bezz
version: 1.0.0
description: Pipe that exposes xAI's multi-agent Grok model in Open WebUI. Coordinates a team of specialized sub-agents behind a leader agent for deep research, using xAI's Responses API with configurable agent count (reasoning effort), built-in tools (web/X/code/collections search), streaming with live agent + tool status, and graceful error handling.
required_open_webui_version: 0.9.1
"""

# xAI multi-agent reference:
#   https://docs.x.ai/developers/model-capabilities/text/multi-agent
#
# Unlike single-turn tool use, the multi-agent model coordinates a team of
# specialized agents. A leader agent synthesizes their discussion into the
# final answer. It is served over the Responses API (NOT Chat Completions),
# and the number of agents is controlled by `reasoning.effort`:
#   low / medium -> 4 agents
#   high / xhigh -> 16 agents
# Only built-in server-side tools are supported (no client-side/custom tools),
# and `max_tokens` is not accepted.

import json
import logging
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger("grok_multi_agent")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "https://api.x.ai/v1"
DEFAULT_MODEL = "grok-4.20-multi-agent"

# Valid reasoning effort levels accepted by the Responses API, ordered from
# fewest to most agents.
VALID_EFFORTS = ("low", "medium", "high", "xhigh")

# The four built-in, server-side tools the multi-agent model can call.
BUILTIN_TOOLS = ("web_search", "x_search", "code_execution", "collections_search")


# ---------------------------------------------------------------------------
# Agent-count <-> reasoning-effort mapping
# ---------------------------------------------------------------------------


def _normalize_effort(effort: Optional[str]) -> str:
    """Coerce an arbitrary effort string to a valid level (default 'high')."""
    if isinstance(effort, str):
        normalized = effort.strip().lower()
        if normalized in VALID_EFFORTS:
            return normalized
    return "high"


def _agents_for_effort(effort: str) -> int:
    """Approximate number of agents the model spins up for a given effort."""
    return 4 if _normalize_effort(effort) in ("low", "medium") else 16


# ---------------------------------------------------------------------------
# Message conversion: Open WebUI chat messages -> Responses API input
# ---------------------------------------------------------------------------


def _convert_content(content: Any, *, assistant: bool = False) -> Any:
    """Convert a single message's content into Responses API form.

    Strings pass through unchanged. List content (multimodal) is converted to
    typed input parts: text -> input_text, images -> input_image. The Responses
    API uses `output_text` for assistant turns and `input_text` for user turns.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    text_type = "output_text" if assistant else "input_text"
    parts: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            if isinstance(part, str) and part:
                parts.append({"type": text_type, "text": part})
            continue
        ptype = part.get("type", "")
        if ptype == "text":
            parts.append({"type": text_type, "text": part.get("text", "")})
        elif ptype in ("input_text", "output_text"):
            parts.append({"type": text_type, "text": part.get("text", "")})
        elif ptype in ("image_url", "input_image"):
            image_url = part.get("image_url")
            if isinstance(image_url, dict):
                image_url = image_url.get("url", "")
            if image_url:
                # Images are only meaningful on user turns for this model.
                parts.append({"type": "input_image", "image_url": image_url})
    # Collapse a single text part back to a plain string for compactness.
    if len(parts) == 1 and parts[0].get("type") in ("input_text", "output_text"):
        return parts[0].get("text", "")
    return parts


def _split_system_and_input(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split chat messages into (instructions, input_items).

    System/developer messages are concatenated into a single `instructions`
    string (the Responses API convention); everything else becomes input items
    preserving order. Empty messages are dropped.
    """
    instructions: list[str] = []
    input_items: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        if role in ("system", "developer"):
            text = msg.get("content", "")
            if isinstance(text, list):
                text = " ".join(
                    p.get("text", "")
                    for p in text
                    if isinstance(p, dict) and p.get("type") in ("text", "input_text")
                )
            if isinstance(text, str) and text.strip():
                instructions.append(text.strip())
            continue

        is_assistant = role == "assistant"
        content = _convert_content(msg.get("content", ""), assistant=is_assistant)
        # Skip genuinely empty turns so we never send blank input items.
        if content == "" or content == []:
            continue
        input_items.append({"role": role, "content": content})

    return "\n\n".join(instructions), input_items


# ---------------------------------------------------------------------------
# Request payload construction
# ---------------------------------------------------------------------------


def _build_tools(
    web_search: bool,
    x_search: bool,
    code_execution: bool,
    collections_search: bool,
) -> list[dict]:
    """Build the Responses API `tools` array from enabled built-in tools."""
    enabled = {
        "web_search": web_search,
        "x_search": x_search,
        "code_execution": code_execution,
        "collections_search": collections_search,
    }
    return [{"type": name} for name in BUILTIN_TOOLS if enabled.get(name)]


def _build_payload(
    *,
    model: str,
    instructions: str,
    input_items: list[dict],
    tools: list[dict],
    effort: str,
    stream: bool,
    use_encrypted_content: bool = False,
    previous_response_id: Optional[str] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Assemble the Responses API request body for the multi-agent model.

    Note: the multi-agent model rejects `max_tokens` and custom/client-side
    tools, so neither is ever included here.
    """
    payload: dict[str, Any] = {
        "model": model,
        "input": input_items,
        "reasoning": {"effort": _normalize_effort(effort)},
        "stream": bool(stream),
    }
    if instructions:
        payload["instructions"] = instructions
    if tools:
        payload["tools"] = tools
    if use_encrypted_content:
        payload["use_encrypted_content"] = True
    if previous_response_id:
        payload["previous_response_id"] = previous_response_id
    if extra:
        for key, value in extra.items():
            # Never let overrides smuggle in unsupported fields.
            if key in ("max_tokens", "model", "input", "stream"):
                continue
            payload[key] = value
    return payload


# ---------------------------------------------------------------------------
# Non-streaming response extraction
# ---------------------------------------------------------------------------


def _extract_output_text(response: Any) -> str:
    """Pull the assistant's final text from a Responses API result.

    Handles both the convenience top-level `output_text` and the canonical
    `output` array of items (collecting `output_text` parts from message items).
    Returns "" on any unexpected shape.
    """
    if not isinstance(response, dict):
        return ""

    top = response.get("output_text")
    if isinstance(top, str) and top.strip():
        return top
    if isinstance(top, list):
        joined = "".join(t for t in top if isinstance(t, str))
        if joined.strip():
            return joined

    chunks: list[str] = []
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    text = part.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
    return "".join(chunks)


def _extract_error(response: Any) -> Optional[str]:
    """Return a human-readable error message from a Responses API error body."""
    if not isinstance(response, dict):
        return None
    err = response.get("error")
    if isinstance(err, dict):
        msg = err.get("message") or err.get("code") or json.dumps(err)
        return str(msg)
    if isinstance(err, str) and err:
        return err
    return None


# ---------------------------------------------------------------------------
# Streaming SSE handling
# ---------------------------------------------------------------------------


def _parse_sse_event(line: str) -> Optional[dict]:
    """Parse a single SSE `data:` line into a JSON event dict.

    Returns None for blank lines, comments, the `[DONE]` sentinel, or any line
    that isn't valid JSON event data.
    """
    if not isinstance(line, str):
        return None
    line = line.strip()
    if not line or line.startswith(":"):
        return None
    if line.startswith("data:"):
        line = line[len("data:"):].strip()
    if not line or line == "[DONE]":
        return None
    try:
        event = json.loads(line)
    except (ValueError, TypeError):
        return None
    return event if isinstance(event, dict) else None


def _event_text_delta(event: dict) -> Optional[str]:
    """Extract an incremental output-text delta from a streaming event."""
    if not isinstance(event, dict):
        return None
    etype = event.get("type", "")
    if etype == "response.output_text.delta":
        delta = event.get("delta")
        if isinstance(delta, str):
            return delta
    return None


def _event_completed_text(event: dict) -> Optional[str]:
    """Extract the full text from a terminal `response.completed` event."""
    if not isinstance(event, dict):
        return None
    if event.get("type") != "response.completed":
        return None
    response = event.get("response")
    text = _extract_output_text(response)
    return text or None


def _event_status(event: dict) -> Optional[str]:
    """Map an event to a short, human-friendly agent/tool status line."""
    if not isinstance(event, dict):
        return None
    etype = event.get("type", "")
    if not isinstance(etype, str):
        return None

    # Tool activity, e.g. response.web_search_call.in_progress
    for tool in BUILTIN_TOOLS:
        prefix = f"response.{tool}_call."
        if etype.startswith(prefix):
            phase = etype[len(prefix):].replace("_", " ")
            label = tool.replace("_", " ")
            return f"{label}: {phase}"

    if etype == "response.reasoning_summary_text.delta":
        delta = event.get("delta")
        if isinstance(delta, str) and delta.strip():
            return None  # streamed separately; not a status line
    if etype == "response.created":
        return "Multi-agent run started"
    if etype == "response.in_progress":
        return "Agents working..."
    return None


def _event_error(event: dict) -> Optional[str]:
    """Extract an error message from a streaming error event."""
    if not isinstance(event, dict):
        return None
    etype = event.get("type", "")
    if etype in ("error", "response.error", "response.failed"):
        err = event.get("error") or event.get("response", {})
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or json.dumps(err))
        if isinstance(err, str):
            return err
        return "Unknown streaming error"
    return None


# ---------------------------------------------------------------------------
# Model id resolution
# ---------------------------------------------------------------------------


def _parse_models(raw: str) -> list[str]:
    """Parse the comma/newline-separated `models` valve into a clean list."""
    if not isinstance(raw, str) or not raw.strip():
        return [DEFAULT_MODEL]
    out: list[str] = []
    for chunk in raw.replace("\n", ",").split(","):
        name = chunk.strip()
        if name and name not in out:
            out.append(name)
    return out or [DEFAULT_MODEL]


def _resolve_model_id(body_model: Optional[str], known_models: list[str]) -> str:
    """Resolve the actual xAI model id from Open WebUI's namespaced model id.

    Open WebUI prefixes manifold model ids like ``<function_id>.<pipe_id>``.
    We strip the prefix and match against the configured model list, falling
    back to the first configured model.
    """
    fallback = known_models[0] if known_models else DEFAULT_MODEL
    if not isinstance(body_model, str) or not body_model:
        return fallback
    candidate = body_model.split(".")[-1] if "." in body_model else body_model
    if candidate in known_models:
        return candidate
    # Exact match without prefix stripping (defensive).
    if body_model in known_models:
        return body_model
    return fallback


# ---------------------------------------------------------------------------
# Pipe
# ---------------------------------------------------------------------------


class Pipe:
    class Valves(BaseModel):
        api_key: str = Field(
            default="",
            description="xAI API key (XAI_API_KEY). Required.",
        )
        base_url: str = Field(
            default=DEFAULT_BASE_URL,
            description="xAI API base URL. Override for proxies/gateways.",
        )
        models: str = Field(
            default=DEFAULT_MODEL,
            description=(
                "Comma-separated multi-agent model id(s) to expose in the model "
                "picker. Defaults to the multi-agent model."
            ),
        )
        reasoning_effort: str = Field(
            default="high",
            description=(
                "Agent team size via reasoning effort: 'low'/'medium' = 4 agents, "
                "'high'/'xhigh' = 16 agents. More agents = deeper research, higher cost."
            ),
        )
        enable_web_search: bool = Field(
            default=True,
            description="Allow agents to use the built-in web_search tool.",
        )
        enable_x_search: bool = Field(
            default=True,
            description="Allow agents to use the built-in x_search (X/Twitter) tool.",
        )
        enable_code_execution: bool = Field(
            default=False,
            description="Allow agents to use the built-in code_execution tool.",
        )
        enable_collections_search: bool = Field(
            default=False,
            description="Allow agents to use the built-in collections_search tool.",
        )
        use_encrypted_content: bool = Field(
            default=False,
            description=(
                "Request encrypted sub-agent reasoning state to be returned. "
                "Needed only for stateless multi-turn continuation."
            ),
        )
        stream: bool = Field(
            default=True,
            description="Stream the leader agent's answer token-by-token.",
        )
        show_status: bool = Field(
            default=True,
            description="Emit live status events for agent and tool activity.",
        )
        request_timeout: int = Field(
            default=900,
            description="Per-request timeout in seconds. Multi-agent runs can be long.",
        )
        debug: bool = Field(
            default=False,
            description="Verbose debug logging.",
        )

    def __init__(self):
        self.valves = self.Valves()

    # -- Manifold model listing -------------------------------------------

    def pipes(self) -> list[dict]:
        models = _parse_models(self.valves.models)
        entries: list[dict] = []
        for model_id in models:
            agents = _agents_for_effort(self.valves.reasoning_effort)
            entries.append(
                {
                    "id": model_id,
                    "name": f"{model_id} ({agents} agents)",
                }
            )
        return entries

    # -- Helpers -----------------------------------------------------------

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.valves.api_key}",
            "Content-Type": "application/json",
        }

    def _resolve_effort(self, body: dict) -> str:
        # A per-request override may arrive via body metadata; valve is default.
        effort = self.valves.reasoning_effort
        meta = body.get("metadata") if isinstance(body, dict) else None
        if isinstance(meta, dict):
            override = meta.get("reasoning_effort")
            if isinstance(override, str) and override.strip().lower() in VALID_EFFORTS:
                effort = override
        return _normalize_effort(effort)

    def _make_payload(self, body: dict, stream: bool) -> dict:
        known_models = _parse_models(self.valves.models)
        model = _resolve_model_id(body.get("model"), known_models)
        instructions, input_items = _split_system_and_input(body.get("messages", []))
        tools = _build_tools(
            self.valves.enable_web_search,
            self.valves.enable_x_search,
            self.valves.enable_code_execution,
            self.valves.enable_collections_search,
        )
        return _build_payload(
            model=model,
            instructions=instructions,
            input_items=input_items,
            tools=tools,
            effort=self._resolve_effort(body),
            stream=stream,
            use_encrypted_content=self.valves.use_encrypted_content,
        )

    async def _emit_status(
        self,
        emitter: Optional[Callable[[Any], Awaitable[None]]],
        description: str,
        done: bool = False,
    ) -> None:
        if emitter is None or not self.valves.show_status:
            return
        try:
            await emitter(
                {"type": "status", "data": {"description": description, "done": done}}
            )
        except Exception:  # never let status emission break the pipe
            pass

    # -- Network calls (split out so tests can monkeypatch) ----------------

    async def _post_json(self, url: str, payload: dict) -> dict:
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=self.valves.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                url, headers=self._headers(), json=payload
            ) as resp:
                text = await resp.text()
                try:
                    data = json.loads(text) if text else {}
                except (ValueError, TypeError):
                    data = {}
                if resp.status >= 400:
                    msg = _extract_error(data) or text or f"HTTP {resp.status}"
                    raise RuntimeError(f"xAI API error {resp.status}: {msg}")
                return data if isinstance(data, dict) else {}

    async def _iter_sse_lines(self, url: str, payload: dict) -> AsyncGenerator[str, None]:
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=self.valves.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                url, headers=self._headers(), json=payload
            ) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    try:
                        data = json.loads(text)
                    except (ValueError, TypeError):
                        data = {}
                    msg = _extract_error(data) or text or f"HTTP {resp.status}"
                    raise RuntimeError(f"xAI API error {resp.status}: {msg}")
                async for raw in resp.content:
                    yield raw.decode("utf-8", errors="replace")

    # -- Entry point -------------------------------------------------------

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __request__: Any = None,
        __event_emitter__: Optional[Callable[[Any], Awaitable[None]]] = None,
        __metadata__: Optional[dict] = None,
    ):
        if not self.valves.api_key:
            return (
                "⚠️ Grok Multi-Agent is not configured: set the `api_key` valve "
                "to your xAI API key."
            )

        url = f"{self.valves.base_url.rstrip('/')}/responses"
        stream = bool(self.valves.stream) and bool(body.get("stream", True))

        if self.valves.debug:
            logger.info(
                "pipe model=%s stream=%s effort=%s",
                _resolve_model_id(body.get("model"), _parse_models(self.valves.models)),
                stream,
                self._resolve_effort(body),
            )

        if stream:
            return self._stream(url, body, __event_emitter__)
        return await self._complete(url, body, __event_emitter__)

    async def _complete(
        self,
        url: str,
        body: dict,
        emitter: Optional[Callable[[Any], Awaitable[None]]],
    ) -> str:
        payload = self._make_payload(body, stream=False)
        agents = _agents_for_effort(payload["reasoning"]["effort"])
        await self._emit_status(emitter, f"Coordinating {agents} agents...")
        try:
            response = await self._post_json(url, payload)
        except Exception as exc:
            logger.exception("Multi-agent request failed: %s", exc)
            await self._emit_status(emitter, "Multi-agent request failed.", done=True)
            return f"⚠️ Grok Multi-Agent request failed: {exc}"

        text = _extract_output_text(response)
        await self._emit_status(emitter, f"Done ({agents} agents).", done=True)
        if not text:
            err = _extract_error(response)
            if err:
                return f"⚠️ Grok Multi-Agent returned an error: {err}"
            return "⚠️ Grok Multi-Agent returned an empty response."
        return text

    async def _stream(
        self,
        url: str,
        body: dict,
        emitter: Optional[Callable[[Any], Awaitable[None]]],
    ) -> AsyncGenerator[str, None]:
        payload = self._make_payload(body, stream=True)
        agents = _agents_for_effort(payload["reasoning"]["effort"])
        await self._emit_status(emitter, f"Coordinating {agents} agents...")

        emitted_any = False
        try:
            buffer = ""
            async for raw in self._iter_sse_lines(url, payload):
                buffer += raw
                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    event = _parse_sse_event(line)
                    if event is None:
                        continue

                    error = _event_error(event)
                    if error:
                        await self._emit_status(
                            emitter, "Multi-agent run failed.", done=True
                        )
                        yield f"\n\n⚠️ Grok Multi-Agent error: {error}"
                        return

                    delta = _event_text_delta(event)
                    if delta:
                        emitted_any = True
                        yield delta
                        continue

                    status = _event_status(event)
                    if status:
                        await self._emit_status(emitter, status)

                    # Fallback: if we never saw deltas, recover text from the
                    # terminal completed event.
                    if not emitted_any:
                        completed = _event_completed_text(event)
                        if completed:
                            emitted_any = True
                            yield completed
        except Exception as exc:
            logger.exception("Multi-agent stream failed: %s", exc)
            await self._emit_status(emitter, "Multi-agent stream failed.", done=True)
            yield f"\n\n⚠️ Grok Multi-Agent stream failed: {exc}"
            return

        await self._emit_status(emitter, f"Done ({agents} agents).", done=True)
        if not emitted_any:
            yield "⚠️ Grok Multi-Agent returned an empty response."
