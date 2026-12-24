# Qwen4 API deployment with systemd

[简体中文](README.md)

This service runs an imported Qwen4 model through LiteRT-LM on NVIDIA. It serves `GET /v1/models`, `POST /v1/responses`, and `POST /v1/chat/completions`. The examples use `qwen4-q2` imported by root and a deployment directory of `/root/qwen4`.

## Install or upgrade

Stop any foreground instance before starting the systemd service so the port and GPU memory are available. The commands below preserve an existing `config.yaml` and SQLite database. Run them as root.

```bash
mkdir -p /root/qwen4
unzip -o qwen4-systemd-code.zip -d /root/qwen4 -x config.yaml
unzip -n qwen4-systemd-code.zip config.yaml -d /root/qwen4
cd /root/qwen4
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" -r requirements-api.txt
install -m 0644 qwen4-api.service /etc/systemd/system/qwen4-api.service
systemctl daemon-reload
systemctl enable qwen4-api.service
systemctl restart qwen4-api.service
```

When deploying from Git, copy [config.example.yaml](config.example.yaml) to `config.yaml` if one does not exist. The system Python needs PyYAML. On Debian, install it with `apt install python3-yaml`. Install the dependencies in `requirements-api.txt` into the Python environment that runs LiteRT-LM. For the offline virtual environment, use `/root/qwen4-offline/venv/bin/python` as the value of `--python`. If LiteRT-LM is installed elsewhere, set `server.litert_lm` to the absolute path to its executable.

To run in the foreground, use `python3 /root/qwen4/serve-qwen4.py --config /root/qwen4/config.yaml`.

## Configuration and service management

| Setting | Default or behavior |
| --- | --- |
| `server.host`, `server.port` | `127.0.0.1:9379`. Use `0.0.0.0` to listen on all IPv4 interfaces. |
| `server.verbose` | `false`. Set to `true` to see native INFO logs. |
| `device.gpu` | `1`. Accepts an `nvidia-smi` index or physical GPU UUID for CUDA. |
| `model.id`, `model.max_tokens` | `qwen4-q2`, `131072` context tokens. |
| `model.preload` | `true`. Loads the engine and runs a one-token text warm-up before listening. |
| `model.vision_backend` | `auto`. See [Vision backends](#vision-backends). |
| `responses.max_concurrent` | `2` active Responses conversations for the same model, backend, and context configuration. |
| `responses.disconnect_grace_seconds` | `3` seconds after a disconnect is detected. Set to `0` for immediate cancellation. |

Restart the service after editing `config.yaml`.

```bash
systemctl status qwen4-api.service --no-pager
journalctl -u qwen4-api.service -f -o cat
systemctl restart qwen4-api.service
```

Requests above the configured concurrency limit wait. Requests that switch the model, backend, or context, and native Chat Completions or Embeddings requests, wait for active Responses conversations to finish. Each conversation has its own inference state. LiteRT controls GPU scheduling. If two long contexts or multimodal requests exceed GPU memory, set `responses.max_concurrent: 1`.

A streaming Responses request sends `response.created` after request validation. During queueing, model loading, inference, or search, the server sends an SSE `ping` after five seconds without output. Proxies that honor `X-Accel-Buffering: no` disable buffering for the stream. The HTTP response closes immediately after `[DONE]`. Native cleanup can finish afterward, and a queued stream can keep receiving pings while waiting for its slot.

An active request is cancelled if it is still running after the disconnect grace period. A disconnected queued request leaves the queue. A new HTTP request starts a new inference. Use `previous_response_id` to continue a saved conversation.

### Response history

The default SQLite path is `/root/qwen4/data/responses.sqlite3`. Relative values of `responses.db_path` resolve from the YAML file's directory. Point it to your existing database when moving the service so saved response IDs remain usable.

History is bounded by `responses.max_entries` (4096) and `responses.max_mib` (256 MiB of saved payloads). The oldest entries are evicted when either limit is reached. `responses.max_entry_mib` defaults to 2 MiB and limits both the Responses request body and individual stored records. Set `store: false` to disable persistence for one request. The API can continue from response IDs whose records are still stored, including after a restart.

### API keys

Configure Bearer keys by name in the top-level `api-key` array. An empty or absent array disables authentication. The launcher keeps the keys in the YAML file and lists only names with `--list-keys`.

```bash
cd /root/qwen4
python3 serve-qwen4.py --create-key ci
python3 serve-qwen4.py --list-keys
python3 serve-qwen4.py --delete-key ci
systemctl restart qwen4-api.service
```

The create command prints the new key and sets the YAML permissions to `600`. The local `config.yaml` is Git-ignored. Use the API base URL printed at startup and send the generated key in `Authorization: Bearer …`.

```bash
read -rsp 'Qwen4 API Key: ' QWEN4_API_KEY
printf '\n'
export QWEN4_API_KEY
curl -fsS http://127.0.0.1:9379/v1/models \
  -H "Authorization: Bearer $QWEN4_API_KEY"
```

## Reasoning and performance

Responses accepts `reasoning.effort` and the top-level alias `reasoning_effort`. The default is `medium`. Chat Completions uses the configured default budget when reasoning is omitted, and its explicit effort handling is delegated to LiteRT-LM.

| Responses effort | Thinking-token budget |
| --- | ---: |
| `none` | Disabled |
| `minimal` | 128 |
| `low` | 256 |
| `medium` | 1024 |
| `high` | 4096 |
| `xhigh` | 8192 |

```json
{
  "model": "qwen4-q2",
  "input": "Explain the KV cache in one sentence.",
  "reasoning": {"effort": "none"},
  "max_output_tokens": 256
}
```

Thinking and the answer share `max_output_tokens`. `usage.output_tokens` comes from LiteRT's decode benchmark and is not a count of visible text alone. The reasoning budget is a limit rather than a measurement. Responses also forwards `temperature` and `top_p` to LiteRT.

For OCR comparisons, keep the image and prompt fixed and set `reasoning.effort: "none"`. If the first chunk arrives quickly but `decode estimated` and `LLM.plain_step_time` are long, check the number of generated tokens. If the delay is mainly before the first chunk, check the visual backend, image preparation, and native encoding.

Logs group preparation, runtime, benchmark, and cleanup by response ID. The response's `performance` object exposes:

- `first_chunk_ms` and `first_chunk_from_generation_ms` measure the first generated chunk from request receipt and from the start of generation. A chunk can carry text, reasoning, or a tool call.
- `first_text_ms` measures the first visible text in a streaming response. It is null for non-streaming responses.
- `phases_ms` records request parsing, image preparation, queueing, engine acquisition, generation, and SQLite writes. Visual encoding inside LiteRT is part of `generation_ms`.
- `runtime` includes estimated prefill and decode durations and any native executor timing. Estimates use token counts and throughput. Compare durations individually because the timers can overlap.
- `stream_tail_ms` measures the tail between the last text delta, the end of the LiteRT stream, and terminal event preparation.

The `cleanup` log records how long conversation cleanup took after the response was sent. LiteRT warm-up can finish before the first image, so that image may still pay visual initialization costs.

## Responses function tools

Define function tools with the flat Responses format. Each function's parameters are validated with `jsonschema` from `requirements-api.txt`.

```json
{
  "model": "qwen4-q2",
  "input": "Find the status of order A1001.",
  "tools": [{
    "type": "function",
    "name": "get_order_status",
    "description": "Look up an order",
    "parameters": {
      "type": "object",
      "properties": {"order_id": {"type": "string"}},
      "required": ["order_id"]
    }
  }],
  "tool_choice": "required",
  "parallel_tool_calls": false
}
```

Read the `function_call` item in `output` and execute it in the client. Return the result using the matching `call_id` and the originating response ID.

```json
{
  "model": "qwen4-q2",
  "previous_response_id": "resp_example",
  "input": [{
    "type": "function_call_output",
    "call_id": "call_example",
    "output": "{\"status\":\"shipped\"}"
  }]
}
```

A client can also replay conversation input items and previous calls and results. Include `tools` again when another call should be available. Tool choice supports `auto`, `none`, `required`, and a named function. Streaming emits function argument and output item events. Codex namespaces and custom text tools round-trip in the client-visible format. The service handles `web_search` and `web_search_preview`, and skips declarations for hosted tools it does not implement such as `file_search` and `tool_search`.

### Validation and errors

The same function call checks apply across tool names and visual backends. An empty object succeeds when it conforms to the schema. If the model fails to produce a required call, calls the wrong tool, or produces invalid arguments, a non-streaming request returns HTTP 500 with `error.code: server_error`. After SSE begins, the failure uses `response.failed` with `response.error.code: server_error`.

An invalid tool schema returns HTTP 400 with `invalid_json_schema` before streaming starts. If a schema error surfaces during streaming, the failure uses `invalid_prompt`. The message and service logs explain the error without printing generated argument values. The server preserves valid model arguments, including null where the schema permits it. Schema validation accepts local references and does not fetch remote references.

### Web search

Install search dependencies into the LiteRT-LM environment to use hosted web search.

```bash
cd /root/qwen4
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" -r requirements-search.txt
systemctl restart qwen4-api.service
```

`web_search.enabled` defaults to `true`. With `web_search.provider: auto`, the server tries DDGS first. DDGS does not require a key. Tavily is an optional fallback when `web_search.tavily_api_key` or `TAVILY_API_KEY` is set. Requests specifying `external_web_access: false` allow DDGS indexed search only. Search requires outbound network access, and the selected provider receives the query. The defaults are four results, two searches per request, and an eight-second provider timeout.

The service supplies search snippets to the current conversation and returns a `web_search_call` output item. Source URLs appear in `action.sources`. Search timing appears in `performance.phases_ms.web_search_ms`.

## Codex and Pi Coding Agent

Use the API base URL from the startup log. For remote clients, use a reachable server address. Clients add `/responses` to the base URL. Export the server key as `QWEN4_API_KEY`. If authentication is disabled, a nonempty placeholder such as `local` satisfies client settings that require a key.

### Codex CLI

Install the CLI with `npm install -g @openai/codex`. Save the following as `~/.codex/qwen4.config.toml`. The default tool profile and namespaced tool round-trip were verified with Codex CLI 0.180.0. [Codex configuration](https://developers.openai.com/codex/config-advanced) · [CLI reference](https://developers.openai.com/codex/cli/reference)

```toml
model = "qwen4-q2"
model_provider = "litert"
model_context_window = 131072
model_reasoning_effort = "low"
model_reasoning_summary = "none"

[model_providers.litert]
name = "Qwen4 LiteRT-LM"
base_url = "http://127.0.0.1:9379/v1"
env_key = "QWEN4_API_KEY"
wire_api = "responses"
supports_websockets = false
stream_idle_timeout_ms = 180000
```

```bash
codex --profile qwen4
codex exec --profile qwen4 --sandbox read-only 'Reply only with OK.'
```

Existing Codex clients can keep their settings. If a client reports `Only custom tools of type function are available`, upgrade the service files and restart the service.

### Pi Coding Agent

Install Pi with `npm install -g @earendil-works/pi-coding-agent`. Merge the following provider into `~/.pi/agent/models.json`. This setup was verified with Pi 1.10.0. [Pi model configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md#configure-a-compatible-endpoint)

```json
{
  "providers": {
    "litert": {
      "baseUrl": "http://127.0.0.1:9379/v1",
      "api": "openai-responses",
      "apiKey": "$QWEN4_API_KEY",
      "models": [{
        "id": "qwen4-q2",
        "name": "Qwen4 Q2 (LiteRT-LM)",
        "reasoning": true,
        "input": ["text", "image"],
        "contextWindow": 131072,
        "maxTokens": 4096
      }]
    }
  }
}
```

```bash
pi --model litert/qwen4-q2 --thinking low
pi -p --no-session --model litert/qwen4-q2 --thinking low 'Reply only with OK.'
```

Match `model_context_window` in Codex or `contextWindow` in Pi to `model.max_tokens` if you change the server context.

## Image input

Install Pillow in the LiteRT-LM Python environment if it is missing.

```bash
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" Pillow
systemctl restart qwen4-api.service
```

Responses accepts URL and Base64 data URL images through `input_image`. Chat Completions uses the `image_url` content part. The default 2 MiB limit on a Responses request body includes Base64 expansion. The current Q2 model supports images and text.

```json
{
  "model": "qwen4-q2",
  "reasoning": {"effort": "none"},
  "input": [{
    "role": "user",
    "content": [
      {"type": "input_text", "text": "What is in this image?"},
      {"type": "input_image", "image_url": "https://example.com/photo.jpg"}
    ]
  }]
}
```

The service preserves aspect ratio and keeps small images at their original size. The regular long-edge limit is 2048 pixels, or 1024 when the input sent to the model contains 15 or more images. Automatic detail uses a 512-pixel limit for `none` and `low` reasoning. Explicit `detail: low` also uses 512. Explicit `detail: high` uses the regular limit and can retain small print.

### Vision backends

Set `model.vision_backend` in `config.yaml`:

| Value | Meaning |
| --- | --- |
| `auto` | Use the backend selected from model metadata. |
| `cpu` | Use the CPU for vision. |
| `gpu` | Use the LiteRT GPU delegate. If a known delegate incompatibility prevents startup during preload, the launcher retries once on CPU using a temporary runtime configuration. |
| `npu` | Use the dispatch backend. With the NVIDIA SDK on an RTX machine, this uses the TensorRT-RTX path for vision. Unsupported operations can still execute on CPU. |

For NVIDIA vision on a supported installation, set `model.vision_backend: npu` and restart. Check `vision · resolved backend npu` on an image request and compare `first chunk from generation` with a CPU run of the same image. On the tested RTX 3090, warm single-image OCR requests went from roughly 16.5 seconds on CPU vision to 2.9 seconds through the NVIDIA path. This is a measured example, and results depend on the model, GPU memory, and request settings.

The selected backend log reports the runtime configuration. For graph delegation and per-image Encode latency, apply [litert-vision-logging.patch](litert-vision-logging.patch) to matching LiteRT-LM source and rebuild and install `liblitert-lm.so` with the deployment's original build settings. The patch is based on `fc17a81321127fa4c75e377980af1991c6f475a2`. Keep the NVIDIA support and SDK matching the Python bindings.

```bash
# Run in the LiteRT-LM source tree.
git apply --check /root/qwen4/litert-vision-logging.patch
git apply /root/qwen4/litert-vision-logging.patch
# The Linux Bazel C API target is //c:litert-lm.
```

```bash
journalctl -u qwen4-api --no-pager | rg 'VisionNative|resolved backend|first chunk from generation'
```

`VisionNative graph` and `VisionNative delegate` report graph placement for the encoder and any adapter. Each `VisionNative encode` line shows the wall time of one native Encode call after acquiring the executor. Run one request at a time to correlate the native lines with a response.
