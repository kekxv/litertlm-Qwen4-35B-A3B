"""Run LiteRT-LM's OpenAI server with multi-turn Responses support."""

import base64
from contextlib import closing, suppress
from copy import deepcopy
from functools import cached_property
from hmac import compare_digest
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import socket
import sqlite3
import sys
import time
from uuid import uuid4

import litert_lm
from litert_lm_cli import config
from litert_lm_cli.commands.serve import openai_chat_completions, openai_common, openai_handler, util


THINKING_BUDGETS = {
    "none": 0,
    "minimal": 128,
    "low": 256,
    "medium": 1024,
    "high": 4096,
    "xhigh": 8192,
}
FUNCTION_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def reasoning_effort(body):
    reasoning = body.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ValueError("reasoning must be an object")
    nested = reasoning.get("effort") if reasoning else None
    flat = body.get("reasoning_effort")
    if nested is None and flat is None:
        return "medium"
    for effort in (nested, flat):
        if effort is not None and (not isinstance(effort, str)
                                   or effort.lower() not in THINKING_BUDGETS):
            raise ValueError("reasoning effort must be one of " + ", ".join(THINKING_BUDGETS))
    if nested is not None and flat is not None and nested.lower() != flat.lower():
        raise ValueError("reasoning.effort and reasoning_effort disagree")
    return (nested if nested is not None else flat).lower()


def thinking_config(effort):
    budget = THINKING_BUDGETS[effort]
    return litert_lm.ThinkingConfig(enable_thinking=budget > 0, thinking_token_budget=budget)


def resized_image_url(url, max_edge):
    from PIL import Image, ImageOps

    if url.startswith("data:"):
        header, separator, encoded = url.partition(",")
        if not separator or not header.endswith(";base64"):
            raise ValueError("Image data URLs must use Base64")
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise ValueError("Invalid Base64 image") from error
    elif url.startswith(("https://", "http://")):
        try:
            data = openai_common.download_image_bytes(url)
        except OSError as error:
            raise ValueError("Could not download the input image") from error
    else:
        raise ValueError("Image URLs must use HTTP(S) or a Base64 data URL")

    try:
        with Image.open(BytesIO(data)) as source:
            image_format = source.format
            orientation = source.getexif().get(274, 1)
            if max(source.size) > max_edge or orientation != 1 or image_format not in {"JPEG", "PNG"}:
                if image_format == "JPEG":
                    source.draft("RGB", (max_edge, max_edge))
                with ImageOps.exif_transpose(source) as image:
                    needs_alpha = "A" in image.getbands() or "transparency" in image.info
                    image_format = "PNG" if image_format == "PNG" or needs_alpha else "JPEG"
                    mode = "RGBA" if needs_alpha else "RGB"
                    with image.convert(mode) as converted, BytesIO() as result:
                        converted.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                        options = {"quality": 90} if image_format == "JPEG" else {}
                        converted.save(result, image_format, **options)
                        data = result.getvalue()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Could not decode or resize the input image") from error

    mime_type = "image/png" if image_format == "PNG" else "image/jpeg"
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


def resample_images(messages, effort):
    image_parts = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        parts = content if isinstance(content, list) else [content]
        image_parts.extend(
            part for part in parts
            if isinstance(part, dict) and part.get("type") == "image_url"
        )

    default_edge = 1024 if len(image_parts) >= 15 else 2048
    resized = {}
    for part in image_parts:
        image_url = part.get("image_url")
        if isinstance(image_url, str):
            image_url = {"url": image_url}
        if not isinstance(image_url, dict) or not isinstance(image_url.get("url"), str):
            raise ValueError("image parts require an image_url")
        url = image_url["url"]
        detail = part.get("detail", image_url.get("detail"))
        max_edge = 512 if effort == "low" or detail == "low" else default_edge
        cache_key = (url, max_edge)
        if cache_key not in resized:
            resized[cache_key] = resized_image_url(url, max_edge)
        part["image_url"] = {**image_url, "url": resized[cache_key]}


def performance_metrics(stats, elapsed):
    def reported(value, scale=1):
        return round(value * scale, 2) if math.isfinite(value) and value > 0 else None

    return {
        "prefill_tokens_per_second": reported(stats.last_prefill_tokens_per_second) if stats else None,
        "decode_tokens_per_second": reported(stats.last_decode_tokens_per_second) if stats else None,
        "time_to_first_token_ms": reported(stats.time_to_first_token_in_second, 1000) if stats else None,
        "elapsed_ms": round(elapsed * 1000, 2),
    }


class ResponseTiming:
    def __init__(self):
        self.started = self.boundary = time.perf_counter()
        self.phases = {}
        self.first_text_ms = None
        self.last_delta_at = None
        self.stream_ended_at = None
        self.runtime_wait_after_delta = 0.0
        self.engine_reused = False

    def end_phase(self, name):
        now = time.perf_counter()
        self.phases[name] = round((now - self.boundary) * 1000, 2)
        self.boundary = now

    def record_delta(self):
        now = time.perf_counter()
        if self.first_text_ms is None:
            self.first_text_ms = round((now - self.started) * 1000, 2)
        self.last_delta_at = now
        self.runtime_wait_after_delta = 0.0

    def stream_tail(self):
        if self.stream_ended_at is None:
            return None
        def elapsed(seconds):
            return round(seconds * 1000, 2)

        last_delta = self.last_delta_at
        return {
            "last_delta_from_start": elapsed(last_delta - self.started) if last_delta is not None else None,
            "last_delta_to_stream_end": (
                elapsed(self.stream_ended_at - last_delta) if last_delta is not None else None
            ),
            "runtime_wait_after_last_delta": (
                elapsed(self.runtime_wait_after_delta) if last_delta is not None else None
            ),
            "stream_end_to_terminal_ready": elapsed(time.perf_counter() - self.stream_ended_at),
        }


class TurnStatistics:
    def __init__(self, conversation, timing):
        self.conversation = conversation
        self.timing = timing

    @cached_property
    def benchmark(self):
        started = time.perf_counter()
        try:
            return self.conversation.get_benchmark_info()
        except (litert_lm.LiteRtLmError, AttributeError, RuntimeError):
            return None
        finally:
            self.timing.phases["benchmark_read_ms"] = round((time.perf_counter() - started) * 1000, 2)

    def usage(self):
        stats = self.benchmark
        prefill = stats.last_prefill_token_count if stats is not None else 0
        decode = stats.last_decode_token_count if stats is not None else 0
        return {
            "input_tokens": prefill,
            "output_tokens": decode,
            "total_tokens": prefill + decode,
            # Each Responses request starts a fresh conversation and replays its history.
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        }


class ObservedStream:
    # The native HTTP handler reads this optional property when calculating usage.
    # Reading the live conversation's token_count can synchronize the runtime.
    token_count = None

    def __init__(self, conversation, timing, statistics, on_end):
        self.conversation = conversation
        self.timing = timing
        self.statistics = statistics
        self.on_end = on_end

    def __getattr__(self, name):
        return getattr(self.conversation, name)

    def get_benchmark_info(self):
        return self.statistics.benchmark

    def send_message_stream(self, prompt, **kwargs):
        waiting_since = time.perf_counter()
        for chunk in self.conversation.send_message_stream(prompt, **kwargs):
            self.timing.runtime_wait_after_delta += time.perf_counter() - waiting_since
            yield chunk
            waiting_since = time.perf_counter()
        self.timing.stream_ended_at = time.perf_counter()
        self.timing.runtime_wait_after_delta += self.timing.stream_ended_at - waiting_since
        self.timing.end_phase("generation_ms")
        self.on_end()


class ResponseHistory:
    def __init__(self, path, max_entries, max_bytes, max_entry_bytes):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.max_entry_bytes = max_entry_bytes
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA cache_size = -4096")
        with self.db:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS response_history (
                    sequence INTEGER PRIMARY KEY,
                    response_id TEXT NOT NULL UNIQUE,
                    model TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    byte_size INTEGER NOT NULL
                )
            """)
            self.db.execute("""
                CREATE INDEX IF NOT EXISTS response_history_retention
                ON response_history(sequence DESC, byte_size)
            """)
            self.db.execute("DELETE FROM response_history WHERE byte_size > ?", (max_entry_bytes,))
            self.prune()

    def close(self):
        self.db.close()

    def prune(self):
        self.db.execute("""
            DELETE FROM response_history WHERE sequence IN (
                SELECT sequence FROM (
                    SELECT sequence,
                           ROW_NUMBER() OVER newest_first AS position,
                           SUM(byte_size) OVER newest_first AS total_bytes
                    FROM response_history
                    WINDOW newest_first AS (
                        ORDER BY sequence DESC ROWS UNBOUNDED PRECEDING
                    )
                )
                WHERE position > ? OR total_bytes > ?
            )
        """, (self.max_entries, self.max_bytes))

    def get(self, response_id):
        entry = self.db.execute("""
            SELECT model, payload FROM response_history
            WHERE response_id = ? AND byte_size <= ?
        """, (response_id, self.max_entry_bytes)).fetchone()
        if entry is None:
            return None
        model, payload = entry
        return {"model": model, "messages": json.loads(payload)}

    def save(self, response_id, model, messages):
        payload = encode_messages(messages)
        if len(payload) > self.max_entry_bytes:
            return False
        with self.db:
            self.db.execute("""
                INSERT INTO response_history (response_id, model, payload, byte_size)
                VALUES (?, ?, ?, ?)
            """, (response_id, model, payload, len(payload)))
            self.prune()
        return True


def encode_messages(messages):
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def response_tools(body):
    tools = body.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise ValueError("tools must be an array")
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise ValueError("Only custom tools of type function are available")
        name = tool.get("name")
        if not isinstance(name, str) or not FUNCTION_NAME.fullmatch(name) or name in names:
            raise ValueError("Function tools require unique names of up to 64 letters, digits, _ or -")
        if tool.get("parameters") is not None and not isinstance(tool["parameters"], dict):
            raise ValueError("Function parameters must be a JSON Schema object")
        if tool.get("description") is not None and not isinstance(tool["description"], str):
            raise ValueError("Function description must be a string")
        if tool.get("strict") is not None and not isinstance(tool["strict"], bool):
            raise ValueError("Function strict must be a boolean")
        names.add(name)

    choice = body.get("tool_choice")
    if choice is None:
        choice = "auto"
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = choice.get("name")
        if not isinstance(name, str) or name not in names:
            raise ValueError("tool_choice must name a declared function")
        native_choice = {"type": "function", "function": {"name": name}}
    elif choice in ("auto", "none", "required"):
        if choice == "required" and not names:
            raise ValueError("tool_choice required needs at least one function")
        native_choice = choice if names else None
    else:
        raise ValueError("tool_choice must be auto, none, required, or a named function")

    parallel = body.get("parallel_tool_calls")
    if parallel is None:
        parallel = True
    if not isinstance(parallel, bool):
        raise ValueError("parallel_tool_calls must be a boolean")
    return tools, choice, native_choice, parallel


def native_function_tools(tools):
    return [
        openai_chat_completions._ProxyTool({"type": "function", "function": {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            **({"strict": tool["strict"]} if tool.get("strict") is not None else {}),
        }})
        for tool in tools
    ]


def history_tool_call(call):
    return {
        "id": call["call_id"],
        "type": "function",
        "function": {"name": call["name"], "arguments": call["arguments"]},
    }


def append_function_input(messages, item, kind):
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError(f"{kind} requires call_id")
    if kind == "function_call":
        name, arguments = item.get("name"), item.get("arguments")
        if not isinstance(name, str) or not FUNCTION_NAME.fullmatch(name) or not isinstance(arguments, str):
            raise ValueError("function_call requires a function name and JSON arguments string")
        if not messages or messages[-1]["role"] != "assistant":
            messages.append({"role": "assistant", "content": ""})
        messages[-1].setdefault("tool_calls", []).append(history_tool_call(item))
        return

    result = item.get("output")
    if isinstance(result, list) and all(
        isinstance(part, dict) and part.get("type") == "input_text"
        and isinstance(part.get("text"), str) for part in result
    ):
        result = "\n".join(part["text"] for part in result)
    if not isinstance(result, str):
        raise ValueError("function_call_output requires a string or an array of input_text content")
    messages.append({"role": "tool", "tool_call_id": call_id, "content": result})


def translate_response_messages(messages):
    outstanding = set()
    seen = set()
    for message in messages:
        for call in message.get("tool_calls", ()):
            call_id = call["id"]
            if call_id in seen:
                raise ValueError("Duplicate function call_id in history")
            seen.add(call_id)
            outstanding.add(call_id)
        if message.get("role") == "tool":
            call_id = message["tool_call_id"]
            if call_id not in outstanding:
                raise ValueError("function_call_output must match an unanswered function_call in history")
            outstanding.remove(call_id)
    return openai_common.translate_openai_messages(
        messages, openai_common.build_name_by_tool_call_id_map(messages),
    )


def input_messages(value):
    if isinstance(value, str):
        value = [{"role": "user", "content": value}] if value else []
    elif isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ValueError("input must be a non-empty string or an array of input items")
    messages = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("input items must be objects")
        kind = item.get("type", "message")
        if kind in ("function_call", "function_call_output"):
            append_function_input(messages, item, kind)
            continue
        if kind != "message":
            raise ValueError(f"Unsupported input item type {kind!r}")
        role, content = item.get("role"), item.get("content")
        if role not in ("user", "assistant", "system", "developer"):
            raise ValueError("input messages require a user, assistant, system or developer role")
        if isinstance(content, list):
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    raise ValueError("message content parts must be objects")
                kind = part.get("type")
                if kind in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
                    parts.append({"type": "text", "text": part["text"]})
                elif kind in ("input_image", "image_url") and role == "user":
                    url = part.get("image_url")
                    if isinstance(url, str):
                        url = {"url": url}
                    if not isinstance(url, dict) or not isinstance(url.get("url"), str):
                        raise ValueError("image parts require an image_url")
                    parts.append({"type": "image_url", "image_url": url,
                                  "detail": part.get("detail", url.get("detail"))})
                else:
                    raise ValueError(f"unsupported message content type {kind!r}")
            content = parts
        if not isinstance(content, (str, list)) or not content:
            raise ValueError("message content must be non-empty text or content parts")
        messages.append({"role": "system" if role == "developer" else role, "content": content})
    if messages[-1]["role"] not in ("user", "tool"):
        raise ValueError("The final input item must be a user message or function_call_output")
    return messages


class ResponsesOutput(openai_common.OpenAIStreamFormatter):
    def __init__(self, model, previous_id, instructions, store, max_tokens, statistics,
                 save_history, timing, tools, choice, parallel):
        super().__init__("", int(time.time()), model)
        self.statistics = statistics
        self.sequence = 0
        self.parts = []
        self.items = []
        self.message_index = None
        self.tool_names = {tool["name"] for tool in tools}
        self.has_tool_call = False
        self.parallel = parallel
        self.choice = choice
        self.text_finished = False
        self.save_history = save_history
        self.timing = timing
        self.response = {
            "id": f"resp_{uuid4().hex}", "object": "response", "created_at": self._created_ts,
            "model": model, "status": "in_progress", "output": [], "error": None,
            "incomplete_details": None, "previous_response_id": previous_id,
            "instructions": instructions, "max_output_tokens": max_tokens, "store": store,
            "usage": None, "tools": tools, "tool_choice": choice, "parallel_tool_calls": parallel,
        }
        self.message = {
            "id": f"msg_{uuid4().hex}", "type": "message", "role": "assistant",
            "status": "in_progress", "content": [],
        }

    def event(self, kind, **data):
        payload = {"type": kind, "sequence_number": self.sequence, **data}
        self.sequence += 1
        return openai_common.sse_data(openai_common.dump_json(payload), event=kind)

    def format_initial(self):
        return self.event("response.created", response=self.response)

    def start_text(self):
        if self.message_index is not None:
            return b""
        self.message_index = len(self.items)
        self.items.append(self.message)
        part = {"type": "output_text", "text": "", "annotations": []}
        return (
            self.event("response.output_item.added", output_index=self.message_index, item=self.message)
            + self.event("response.content_part.added", item_id=self.message["id"],
                         output_index=self.message_index, content_index=0, part=part)
        )

    def format_delta(self, text_output):
        if text_output:
            self.timing.record_delta()
        self.parts.append(text_output)
        return self.start_text() + self.event(
            "response.output_text.delta", item_id=self.message["id"], output_index=self.message_index,
            content_index=0, delta=text_output, logprobs=[],
        )

    def append_tool_calls(self, tool_calls):
        added = []
        for call in tool_calls:
            if self.has_tool_call and not self.parallel:
                break
            function = call.get("function", {})
            name = function.get("name")
            if self.choice == "none" or name not in self.tool_names:
                raise ValueError("The model emitted an unavailable function")
            item = {
                "id": f"fc_{uuid4().hex}", "type": "function_call", "status": "completed",
                "call_id": f"call_{uuid4().hex}", "name": name,
                "arguments": json.dumps(function.get("arguments", {}), ensure_ascii=False),
            }
            self.has_tool_call = True
            index = len(self.items)
            self.items.append(item)
            added.append((index, item))
        return added

    def format_tool_call_delta(self, tool_calls):
        events = []
        for index, item in self.append_tool_calls(tool_calls):
            fields = {"item_id": item["id"], "output_index": index}
            events.extend((
                self.event("response.output_item.added", output_index=index,
                           item={**item, "status": "in_progress", "arguments": ""}),
                self.event("response.function_call_arguments.delta", **fields, delta=item["arguments"]),
                self.event("response.function_call_arguments.done", **fields,
                           name=item["name"], arguments=item["arguments"]),
                self.event("response.output_item.done", output_index=index, item=item),
            ))
        return b"".join(events)

    def complete(self, text, finish_reason, usage=None, tool_calls=()):
        status = "incomplete" if finish_reason == "length" else "completed"
        if self.message_index is None and (text or not (self.items or tool_calls)):
            self.message_index = len(self.items)
            self.items.append(self.message)
        if self.message_index is not None:
            self.message["status"] = status
            self.message["content"] = [{"type": "output_text", "text": text, "annotations": []}]
        self.append_tool_calls(tool_calls)
        if usage is None:
            usage = self.statistics.usage()
        self.response.update(status=status, output=self.items, usage=usage)
        if status == "incomplete":
            self.response["incomplete_details"] = {"reason": "max_output_tokens"}
        sqlite_save_ms = None
        if self.response["store"]:
            save_started = time.perf_counter()
            self.response["store"] = self.save_history(self.response["id"], self.items)
            sqlite_save_ms = round((time.perf_counter() - save_started) * 1000, 2)
        self.timing.phases["sqlite_save_ms"] = sqlite_save_ms
        performance = performance_metrics(
            self.statistics.benchmark, time.perf_counter() - self.timing.started,
        )
        performance.update(phases_ms=self.timing.phases, first_text_ms=self.timing.first_text_ms,
                           engine_reused=self.timing.engine_reused,
                           stream_tail_ms=self.timing.stream_tail())
        self.response["performance"] = performance
        prefill = performance["prefill_tokens_per_second"]
        decode = performance["decode_tokens_per_second"]
        phases = " · ".join(
            f"{name.removesuffix('_ms')} {duration:.2f}ms"
            for name, duration in self.timing.phases.items() if duration is not None
        )
        tail = performance["stream_tail_ms"]
        if tail and tail["last_delta_to_stream_end"] is not None:
            phases += (f" · stream_tail {tail['last_delta_to_stream_end']:.2f}ms"
                       f" · runtime_wait_after_delta {tail['runtime_wait_after_last_delta']:.2f}ms"
                       f" · terminal_ready {tail['stream_end_to_terminal_ready']:.2f}ms")
        print(f"Inference {self.response['id']} · input {usage['input_tokens']} tokens"
              f" · output {usage['output_tokens']} tokens"
              f" · prefill {prefill if prefill is not None else 'n/a'} tok/s"
              f" · decode {decode if decode is not None else 'n/a'} tok/s"
              f" · total {performance['elapsed_ms']}ms · {phases}", flush=True)
        return self.response

    def format_text_done(self):
        if self.message_index is None or self.text_finished:
            return b""
        self.text_finished = True
        text = "".join(self.parts)
        indices = {"item_id": self.message["id"], "output_index": self.message_index, "content_index": 0}
        return (
            self.event("response.output_text.done", **indices, text=text, logprobs=[])
            + self.event("response.content_part.done", **indices, part={
                "type": "output_text", "text": text, "annotations": [],
            })
        )

    def format_complete(self, finish_reason="stop"):
        text_events = self.start_text() if not self.items else b""
        text_events += self.format_text_done()
        response = self.complete("".join(self.parts), finish_reason)
        if self.message_index is not None:
            text_events += self.event("response.output_item.done", output_index=self.message_index,
                                      item=self.message)
        return text_events + self.event(f"response.{response['status']}", response=response)


class ResponsesHandler(openai_handler.OpenAIHandler):
    history: ResponseHistory
    max_context: int
    api_keys = ()
    close_stream_response = False

    def authorize(self):
        if not self.api_keys:
            return True
        headers = self.headers.get_all("Authorization", [])
        parts = headers[0].split() if len(headers) == 1 else []
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate = parts[1].encode("utf-8")
            matches = False
            for key in self.api_keys:
                matches |= compare_digest(candidate, key)
            if matches:
                return True
        self.close_connection = True
        self.send_error(401, "Missing or invalid API key", error_code="invalid_api_key")
        return False

    def send_response(self, code, message=None):
        super().send_response(code, message)
        if code == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        elif code == 200 and self.close_stream_response:
            self.send_header("Connection", "close")

    def do_GET(self):
        if self.authorize():
            super().do_GET()

    def do_POST(self):
        if not self.authorize():
            return
        if self.path.partition("?")[0] == "/v1/responses":
            self.create_response()
        else:
            super().do_POST()

    def parse_request_body(self):
        body = super().parse_request_body()
        if not isinstance(body, dict) or self.path.partition("?")[0] != "/v1/chat/completions":
            return body
        try:
            effort = reasoning_effort(body)
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                messages = [body.get("input")]
            resample_images(messages, effort)
            if body.get("reasoning") is not None and body["reasoning"].get("effort") is not None:
                body["reasoning_effort"] = effort
        except ImportError:
            self.send_error(503, "Image resampling requires Pillow in the LiteRT-LM Python environment")
            return None
        except (ValueError, RuntimeError) as error:
            self.send_error(400, str(error))
            return None
        return body

    def create_response(self):
        timing = ResponseTiming()
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length < 0:
                raise ValueError
        except ValueError:
            self.send_error(400, "Invalid Content-Length")
            return
        if content_length > self.history.max_entry_bytes:
            self.send_error(413, "Responses request body exceeds the configured size limit")
            return
        body = self.parse_request_body()
        if body is None:
            return
        timing.end_phase("request_read_ms")
        try:
            if not isinstance(body, dict):
                raise ValueError("request body must be an object")
            model = body.get("model")
            if not isinstance(model, str) or not model:
                raise ValueError("model must be a non-empty string")
            model_id, backend, context = openai_common.parse_model_parameter(model)
            if context is not None and context > self.max_context:
                raise ValueError("Requested context exceeds model.max_tokens")
            messages = input_messages(body.get("input"))
            previous_id, instructions = body.get("previous_response_id"), body.get("instructions")
            if previous_id is not None and (not isinstance(previous_id, str) or not previous_id):
                raise ValueError("previous_response_id must be a non-empty string")
            if instructions is not None and not isinstance(instructions, str):
                raise ValueError("instructions must be a string")
            stream, store = body.get("stream", False), body.get("store", True)
            if not isinstance(stream, bool) or not isinstance(store, bool):
                raise ValueError("stream and store must be booleans")
            if body.get("conversation") is not None:
                raise ValueError("Use previous_response_id to continue a Responses conversation")
            tools, choice, tool_choice, parallel = response_tools(body)
            max_tokens = openai_common.parse_positive_int_param(body, "max_output_tokens")
            effort = reasoning_effort(body)
            thinking = thinking_config(effort)
            response_format = openai_common.parse_response_format(body)
        except ValueError as error:
            self.send_error(400, str(error))
            return

        if previous_id is not None:
            try:
                previous = self.history.get(previous_id)
            except sqlite3.Error as error:
                self.handle_inference_error(error, model, None)
                return
            if previous is None:
                self.send_error(404, "Previous response not found", param="previous_response_id",
                                error_code="previous_response_not_found")
                return
            if previous["model"] != model_id:
                self.send_error(400, "The previous response belongs to a different model")
                return
            messages = previous["messages"] + messages
        prefix = [{"role": "system", "content": instructions}] if instructions else []
        try:
            input_size = len(encode_messages(prefix + messages))
        except UnicodeError:
            self.send_error(400, "Conversation contains invalid Unicode")
            return
        if input_size > self.history.max_entry_bytes:
            self.send_error(413, "Combined conversation history exceeds the configured size limit")
            return
        timing.end_phase("input_prepare_ms")
        prepared = deepcopy(prefix + messages)
        try:
            resample_images(prepared, effort)
            translated = translate_response_messages(prepared)
        except ImportError:
            self.send_error(503, "Image resampling requires Pillow in the LiteRT-LM Python environment")
            return
        except (ValueError, RuntimeError) as error:
            self.send_error(400, str(error))
            return
        prompt = translated[-1]
        timing.end_phase("image_prepare_ms")
        previous_engine = self.server.litert_lm_engine
        engine = self.get_engine(model_id, prompt=prompt, backend=backend, max_num_tokens=context)
        if engine is None:
            return
        timing.end_phase("engine_acquire_ms")
        timing.engine_reused = engine is previous_engine
        resolved_model = getattr(self.server, "resolved_model_id", None) or model_id
        token_limit = openai_common.resolve_max_output_tokens(max_tokens, model_id=resolved_model)
        provider = litert_lm.LiteRtLmConstraintProviderType.LL_GUIDANCE if response_format else None

        def save_history(response_id, items):
            assistant = {"role": "assistant", "content": ""}
            for item in items:
                if item["type"] == "function_call":
                    assistant.setdefault("tool_calls", []).append(history_tool_call(item))
                elif item["type"] == "message":
                    assistant["content"] = "".join(part["text"] for part in item["content"])
            return self.history.save(response_id, model_id, messages + [assistant])

        stream_sent_at = None
        try:
            with engine.create_conversation(
                messages=translated[:-1], automatic_tool_calling=False,
                tools=native_function_tools(tools) if tools else None,
                thinking_config=thinking, allow_file_paths=False,
                # Responses replays saved messages in a new conversation on every request.
                filter_channel_content_from_kv_cache=False,
                constrained_decoding_config=litert_lm.ConstrainedDecodingConfig(
                    enable=True, provider=provider,
                ),
            ) as conversation:
                timing.end_phase("conversation_setup_ms")
                statistics = TurnStatistics(conversation, timing)
                output = ResponsesOutput(model, previous_id, instructions, store, max_tokens,
                                         statistics, save_history, timing, tools, choice, parallel)
                if stream:
                    def finish_text():
                        if output.parts:
                            self.wfile.write(output.format_text_done())
                            self.wfile.flush()

                    self.close_stream_response = True
                    result = self.stream_response(
                        ObservedStream(conversation, timing, statistics, finish_text), prompt, output,
                        max_completion_tokens=token_limit, tool_choice=tool_choice,
                        response_format=response_format,
                    )
                    if result is not None:
                        # LiteRT has already flushed [DONE]. Finish the close-delimited
                        # HTTP body before the conversation waits for native cleanup.
                        self.close_connection = True
                        with suppress(OSError):
                            self.connection.shutdown(socket.SHUT_WR)
                        stream_sent_at = time.perf_counter()
                    return
                answer = conversation.send_message(prompt, max_output_tokens=token_limit,
                                                   response_format=response_format, tool_choice=tool_choice)
                timing.end_phase("generation_ms")
                usage = statistics.usage()
                calls = [call.to_json() for call in getattr(answer, "tool_calls", ())]
                finish = openai_common.openai_finish_reason(
                    has_tool_calls=bool(calls), litert_finish_reason=answer.finish_reason,
                    completion_tokens=usage["output_tokens"], max_output_tokens=token_limit,
                )
                response = output.complete(str(answer), finish, usage, calls)
                payload = openai_common.dump_json(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.headers_sent = True
                self.wfile.write(payload)
        except Exception as error:
            self.handle_inference_error(error, model, prompt)
        finally:
            if stream_sent_at is not None:
                cleanup_ms = (time.perf_counter() - stream_sent_at) * 1000
                if cleanup_ms >= 100:
                    print(f"Conversation cleanup {output.response['id']} · {cleanup_ms:.2f}ms"
                          " after sending SSE EOF", flush=True)


def load_api_keys():
    path = os.environ.get("QWEN4_API_KEYS_JSON")
    if path:
        with open(path, encoding="utf-8") as file:
            return tuple(token.encode("ascii") for token in json.load(file))
    return ()


def serve(host, port, preload_model):
    try:
        with util.LiteRTLMServer((host, port), ResponsesHandler) as server:
            try:
                if preload_model:
                    started = time.perf_counter()
                    print(f"Preloading model {preload_model} and warming up text inference...", flush=True)
                    engine = util.get_or_initialize_server_engine(server, model_id=preload_model)
                    thinking = litert_lm.ThinkingConfig(enable_thinking=False, thinking_token_budget=0)
                    with engine.create_conversation(
                        automatic_tool_calling=False, thinking_config=thinking,
                    ) as conversation:
                        conversation.send_message("Reply with OK.", max_output_tokens=1)
                    print(f"Model {preload_model} ready in {time.perf_counter() - started:.2f}s", flush=True)
                print(f"Starting OpenAI-compatible API server on {host}:{port}...", flush=True)
                server.serve_forever()
            finally:
                server.close_conversation()
                if server.litert_lm_engine is not None:
                    server.litert_lm_engine.__exit__(None, None, None)
                if server.litert_lm_embedding_engine is not None:
                    server.litert_lm_embedding_engine.close()
    except KeyboardInterrupt:
        print("Shutting down server...", flush=True)


def main():
    config_path, host, port, db_path, max_entries, max_mib, entry_mib, max_context = sys.argv[1:9]
    config.set_config_path(config_path)
    options = sys.argv[9:]
    if "--verbose" in options:
        litert_lm.set_min_log_severity(litert_lm.LogSeverity.VERBOSE)
    preload_model = options[options.index("--preload-model") + 1] if "--preload-model" in options else None
    ResponsesHandler.api_keys = load_api_keys()
    ResponsesHandler.max_context = int(max_context)
    mib = 1024 * 1024
    with closing(ResponseHistory(db_path, int(max_entries), int(max_mib) * mib,
                                 int(entry_mib) * mib)) as history:
        ResponsesHandler.history = history
        serve(host, int(port), preload_model)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, litert_lm.LiteRtLmError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
