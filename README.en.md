# Qwen4 API deployment with systemd

[简体中文](README.md)

This service runs Qwen4 through LiteRT-LM and serves `/v1/models`, `/v1/responses`, and `/v1/chat/completions`. On Linux, it can use NVIDIA TensorRT-RTX or LiteRT's WebGPU path. Install the runtime, import the model, and run the service under the same account.

## Install or upgrade

Choose any deployment directory. The example uses `$HOME/qwen4`. For a Git deployment, open the checkout and run `cp config.example.yaml config.yaml` if the config is missing. For a ZIP deployment, run the following from the download directory. The commands preserve existing configuration and database files.

```bash
QWEN4_DIR="$HOME/qwen4"
mkdir -p "$QWEN4_DIR"
unzip -o qwen4-systemd-code.zip -d "$QWEN4_DIR" -x config.yaml
unzip -n qwen4-systemd-code.zip config.yaml -d "$QWEN4_DIR"
cd "$QWEN4_DIR"
```

### Install the project with uv

Install uv under the account that will run the service. If uv is already installed, skip this command. Reopen your terminal and confirm that `uv --version` works. [Official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the Git checkout or the extracted ZIP directory, choose the command for your hardware. uv uses `uv.lock` to install LiteRT-LM, PyYAML, JSON Schema validation, and Pillow into the project's `.venv`. The prebuilt LiteRT-LM runtime supports Linux x86-64 and AArch64, and these examples use Python 3.11. The `nvidia` extra enables NVIDIA TensorRT-RTX on Linux x86-64. The SDK fetches the NVIDIA plugin from Google Cloud Storage on first install.

```bash
# AMD or CPU
uv sync --locked --python 3.11

# NVIDIA TensorRT-RTX
uv sync --locked --python 3.11 --extra nvidia
```

For web search, append `--extra search` to the command you selected. For example, pass `--extra nvidia --extra search` to use both on NVIDIA. Keep your selected extras when syncing again. When migrating an existing configuration to the uv environment, set `server.litert_lm` to `litert-lm` so the launcher finds the project's CLI.

```bash
test -f config.yaml || cp config.example.yaml config.yaml
uv run --no-sync python serve-qwen4.py
```

`--no-sync` runs with the environment you already synced. After updating the project files, rerun your original `uv sync --locked` command with its extras in the deployment directory and restart the service. To update the locked dependencies yourself, run `uv lock --upgrade` and sync again.

Existing `uv tool` and separate virtual environment deployments can keep their launch commands. For a tool environment, install the API dependencies with `uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" -r requirements-api.txt`. The Python running the launcher needs PyYAML.

On first startup, if the selected built-in model (`qwen4-q2`, `qwen4-q3`, or `qwen4-q4`) is missing, the launcher downloads it from ModelScope. The Q2 download is about 20.5 GiB. The foreground terminal and `journalctl --user -u qwen4-api.service -f -o cat` show progress, bytes downloaded, transfer speed, and estimated time remaining about every five seconds.

Restart the launcher after an interruption to resume the download. The partial data stays in a hidden `.part` file in the model directory. After download and SHA-256 verification, the launcher installs the file at the model path and continues API startup. Both sources can resume the same model revision.

Existing models are reused. Set `model.download_source` to `huggingface` to use Hugging Face or to `disabled` for offline deployment. Import custom model IDs ahead of time with `uv run --no-sync litert-lm import /path/to/model.litertlm my-model`.

For a manually managed virtual environment, you can set `server.litert_lm` to the absolute path of its CLI. Models default to `~/.litert-lm/models` for the service account. To use shared models, set `LITERT_LM_DIR` to the directory containing `models/` and grant the service account read access. Set the same environment variable in the systemd drop-in when running as a user service.

### Run with systemd

Stop the foreground process before starting the service. When migrating from the old system service, disable it with `sudo systemctl disable --now qwen4-api.service` and migrate any configuration or history you still need.

```bash
install -Dm0644 qwen4-api.service "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/qwen4-api.service"
systemctl --user daemon-reload
```

For a uv deployment, run `systemctl --user edit qwen4-api.service` and set the start command as shown below. The user unit starts in `%h/qwen4` by default. For a different deployment directory, add `WorkingDirectory=/srv/qwen4` with your actual absolute path.

```ini
[Service]
ExecStart=
ExecStart=/usr/bin/env uv run --no-sync python -u serve-qwen4.py
```

```bash
systemctl --user enable qwen4-api.service
systemctl --user restart qwen4-api.service
```

To start the service at boot and keep it running after logout, run `sudo loginctl enable-linger "$(id -un)"`.

## AMD GPUs

On Debian, install RADV and the diagnostics utility with `sudo apt install mesa-vulkan-drivers vulkan-tools`. From the service account, verify that you can access the render node and see a hardware device such as `AMD Radeon Graphics (RADV GFX1103_R1)`. The `llvmpipe` device is a software renderer.

```bash
vulkaninfo --summary | grep -E 'deviceName|driverName'
ls -l /dev/dri/renderD*
```

Merge these keys into your existing configuration. This selects the LiteRT `gpu` text backend for AMD. LiteRT and the system driver choose the Vulkan device on multi-GPU machines. The `device.gpu` setting and `--gpu` flag select NVIDIA CUDA devices.

```yaml
device:
  platform: amd
model:
  backend: gpu
  vision_backend: auto
  max_tokens: 8192
responses:
  max_concurrent: 1
```

Automatic platform detection tries `nvidia-smi` first, then checks Linux DRM render devices for AMD's vendor ID. If neither is detected, the default backend is CPU. On a machine with both vendors, use `device.platform: amd` or `--platform amd` to select AMD. If `device.gpu` is omitted, the launcher prefers NVIDIA index 1 and otherwise uses the first enumerated NVIDIA GPU.

Start with a text test using `uv run --no-sync litert-lm run qwen4-q2 --backend=gpu --max-num-tokens=8192`. Once that works, test GPU vision separately with `model.vision_backend: gpu` and check the native delegation logs for an image request. Use `cpu` to check vision compatibility on the CPU.

On a shared-memory device such as GFX1103, the reported 26.21 GiB is a Vulkan heap budget that can change with system memory availability. Inspect heaps by device when `vulkaninfo` lists several adapters. Start with an 8192-token context and one concurrent request, then increase them based on peak usage. Device enumeration verifies the Vulkan driver layer. Actual inference also depends on the LiteRT WebGPU build, supported operations, and tensor buffers. See the [Qwen4 LiteRT-LM model card](https://huggingface.co/litert-community/Qwen4-35B-A3B).

## Configuration and service management

| Setting | Default or behavior |
| --- | --- |
| `server.host`, `server.port` | `127.0.0.1:9379`. Use `0.0.0.0` to listen on all IPv4 interfaces. |
| `server.verbose` | `false`. Set to `true` to see native INFO logs. |
| `device.platform` | `auto`. Accepts explicit `nvidia`, `amd`, or `cpu`. |
| `model.backend` | `auto`. Uses `npu` for NVIDIA, `gpu` for AMD, and `cpu` otherwise. Accepts explicit `cpu`, `gpu`, or `npu`. |
| `model.download_source` | `modelscope`. Also accepts `huggingface` or `disabled`. |
| `device.gpu` | Optional `nvidia-smi` index or physical GPU UUID. |
| `model.id`, `model.max_tokens` | `qwen4-q2`, `131072` context tokens. |
| `model.alias` | Public model name. The sample config uses `qwen4`. |
| `model.preload` | `true`. Loads the engine and runs a one-token text warm-up before listening. |
| `model.vision_backend` | `auto`. See [Vision backends](#vision-backends). |
| `responses.max_concurrent` | `2` active Responses conversations for the same model, backend, and context configuration. |
| `responses.disconnect_grace_seconds` | `3` seconds after a disconnect is detected. Set to `0` for immediate cancellation. |

Restart the service after editing `config.yaml`.

Once the API is listening, the startup log shows a table with the hardware platform, text and vision backends, warm-up or on-demand loading mode, public model name, and API URLs.

```bash
systemctl --user status qwen4-api.service --no-pager
journalctl --user -u qwen4-api.service -f -o cat
systemctl --user restart qwen4-api.service
```

Requests above the configured concurrency limit wait. Requests that switch the model, backend, or context, and native Chat Completions or Embeddings requests, wait for active Responses conversations to finish. Each conversation has its own inference state. LiteRT controls GPU scheduling. If two long contexts or multimodal requests exceed GPU memory, set `responses.max_concurrent: 1`.

A streaming Responses request sends `response.created` after request validation. During queueing, model loading, inference, or search, the server sends an SSE `ping` after five seconds without output. Proxies that honor `X-Accel-Buffering: no` disable buffering for the stream. The HTTP response closes immediately after `[DONE]`. Native cleanup can finish afterward, and a queued stream can keep receiving pings while waiting for its slot.

An active request is cancelled if it is still running after the disconnect grace period. A disconnected queued request leaves the queue. A new HTTP request starts a new inference. Use `previous_response_id` to continue a saved conversation.

### Model aliases

```yaml
model:
  id: qwen4-q2
  alias: qwen4
```

`model.id` selects the downloaded model. `model.alias` sets the client-facing name in `GET /v1/models` and in Responses, Chat Completions, and Embeddings output, including SSE model fields. Existing clients can still send `qwen4-q2`, and existing Responses history remains usable. Omit the alias or set it to an empty string to retain the original model name. The API examples below use the sample alias `qwen4`.

### Response history

The default SQLite path is `data/responses.sqlite3` under the directory containing `config.yaml`. Relative values of `responses.db_path` resolve from the YAML file's directory. Point it to your existing database when moving the service so saved response IDs remain usable.

History is bounded by `responses.max_entries` (4096) and `responses.max_mib` (256 MiB of saved payloads). The oldest entries are evicted when either limit is reached. `responses.max_entry_mib` defaults to 2 MiB and limits both the Responses request body and individual stored records. Set `store: false` to disable persistence for one request. The API can continue from response IDs whose records are still stored, including after a restart.

### API keys

Configure Bearer keys by name in the top-level `api-key` array. An empty or absent array disables authentication. The launcher keeps the keys in the YAML file and lists only names with `--list-keys`.

```bash
uv run --no-sync python serve-qwen4.py --create-key ci
uv run --no-sync python serve-qwen4.py --list-keys
uv run --no-sync python serve-qwen4.py --delete-key ci
systemctl --user restart qwen4-api.service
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
  "model": "qwen4",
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
  "model": "qwen4",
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
  "model": "qwen4",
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

For a uv project deployment, run `uv sync --locked --extra search` from the deployment directory, keep `--extra nvidia` if you use TensorRT-RTX, and restart the service. For an existing uv tool deployment, use the command below.

```bash
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" -r requirements-search.txt
systemctl --user restart qwen4-api.service
```

`web_search.enabled` defaults to `true`. With `web_search.provider: auto`, the server tries DDGS first. DDGS does not require a key. Tavily is an optional fallback when `web_search.tavily_api_key` or `TAVILY_API_KEY` is set. Requests specifying `external_web_access: false` allow DDGS indexed search only. Search requires outbound network access, and the selected provider receives the query. The defaults are four results, two searches per request, and an eight-second provider timeout.

The service supplies search snippets to the current conversation and returns a `web_search_call` output item. Source URLs appear in `action.sources`. Search timing appears in `performance.phases_ms.web_search_ms`.

## Codex and Pi Coding Agent

Use the API base URL from the startup log. For remote clients, use a reachable server address. Clients add `/responses` to the base URL. Export the server key as `QWEN4_API_KEY`. If authentication is disabled, a nonempty placeholder such as `local` satisfies client settings that require a key.

### Codex CLI

Install the CLI with `npm install -g @openai/codex`. Save the following as `~/.codex/qwen4.config.toml`. The default tool profile and namespaced tool round-trip were verified with Codex CLI 0.180.0. [Codex configuration](https://developers.openai.com/codex/config-advanced) · [CLI reference](https://developers.openai.com/codex/cli/reference)

```toml
model = "qwen4"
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
        "id": "qwen4",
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
pi --model litert/qwen4 --thinking low
pi -p --no-session --model litert/qwen4 --thinking low 'Reply only with OK.'
```

Match `model_context_window` in Codex or `contextWindow` in Pi to `model.max_tokens` if you change the server context.

## Image input

The uv project environment already includes Pillow. For an existing uv tool environment that lacks Pillow, install it with:

```bash
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" Pillow
systemctl --user restart qwen4-api.service
```

Responses accepts URL and Base64 data URL images through `input_image`. Chat Completions uses the `image_url` content part. The default 2 MiB limit on a Responses request body includes Base64 expansion. The current Q2 model supports images and text.

```json
{
  "model": "qwen4",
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
# Run in the LiteRT-LM source tree and set the actual deployment directory.
QWEN4_DIR="$HOME/qwen4"
git apply --check "$QWEN4_DIR/litert-vision-logging.patch"
git apply "$QWEN4_DIR/litert-vision-logging.patch"
# The Linux Bazel C API target is //c:litert-lm.
```

```bash
journalctl --user -u qwen4-api --no-pager | rg 'VisionNative|resolved backend|first chunk from generation'
```

`VisionNative graph` and `VisionNative delegate` report graph placement for the encoder and any adapter. Each `VisionNative encode` line shows the wall time of one native Encode call after acquiring the executor. Run one request at a time to correlate the native lines with a response.
