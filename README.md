# Qwen4 API 的 systemd 部署

[English documentation](README.en.md)

本服务通过 LiteRT-LM 运行 Qwen4，提供 `/v1/models`、`/v1/responses` 和 `/v1/chat/completions`。Linux 上可使用 NVIDIA TensorRT-RTX 或 LiteRT 的 WebGPU 路径。安装、导入模型和运行服务使用同一个账号。

## 安装或升级

部署目录可以自选。下例使用当前账号的 `$HOME/qwen4`。从 Git 部署时，进入仓库目录并在缺少 `config.yaml` 时执行 `cp config.example.yaml config.yaml`。从 ZIP 部署时，在下载目录执行以下命令，已有配置和数据库会保留。

```bash
QWEN4_DIR="$HOME/qwen4"
mkdir -p "$QWEN4_DIR"
unzip -o qwen4-systemd-code.zip -d "$QWEN4_DIR" -x config.yaml
unzip -n qwen4-systemd-code.zip config.yaml -d "$QWEN4_DIR"
cd "$QWEN4_DIR"
```

### 用 uv 安装项目

用运行服务的账号安装 uv。已有 uv 时可跳过安装命令。安装后重新打开终端，确认 `uv --version` 可用。[uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

进入 Git 检出目录或 ZIP 解压目录后，按硬件选择一条命令。uv 按 `uv.lock` 将 LiteRT-LM、PyYAML、JSON Schema 校验和 Pillow 安装进项目的 `.venv`。预编译的 LiteRT-LM 运行库适用于 Linux x86-64 和 AArch64，下例使用 Python 3.11。NVIDIA TensorRT-RTX 的 `nvidia` 扩展用于 Linux x86-64，首次安装时 SDK 还会从 Google Cloud Storage 获取 NVIDIA 插件。

```bash
# AMD 或 CPU
uv sync --locked --python 3.11

# NVIDIA TensorRT-RTX
uv sync --locked --python 3.11 --extra nvidia
```

如果需要网页搜索，在所选命令末尾加 `--extra search`。例如 NVIDIA 同时使用网页搜索时传入 `--extra nvidia --extra search`。后续同步时保留自己使用的扩展。使用已有配置迁移到 uv 环境时，将 `server.litert_lm` 设为 `litert-lm`，让启动器找到项目环境里的 CLI。

```bash
test -f config.yaml || cp config.example.yaml config.yaml
uv run --no-sync python serve-qwen4.py
```

`--no-sync` 使用已经同步的环境。更新项目文件后，在部署目录重新执行原先的 `uv sync --locked` 命令及其扩展参数，再重启服务。如果要主动更新锁定的依赖，执行 `uv lock --upgrade` 后重新同步。

此前通过 `uv tool` 或独立虚拟环境安装的服务仍可使用原启动方式。工具环境可继续用 `uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" -r requirements-api.txt` 安装 API 依赖，启动器所用的 Python 需要 PyYAML。

首次启动时，如果 `qwen4-q2`、`qwen4-q3` 或 `qwen4-q4` 尚未导入，启动器会从 ModelScope（魔搭）下载所选模型。Q2 约 20.5 GiB。下载时每隔约 5 秒记录进度、已下载量、速度和预计剩余时间。前台终端和 `journalctl --user -u qwen4-api.service -f -o cat` 都能查看。

中断后重新运行同一条启动命令即可续传。未完成的数据保存在模型目录的隐藏 `.part` 文件中，下载完成并通过 SHA-256 校验后，才会写入正式模型路径并继续启动 API。两处下载源的同一版本文件可以共用续传数据。

已导入同名模型时直接复用本地文件。用 `model.download_source: huggingface` 可切换到 Hugging Face，设为 `disabled` 可用于离线部署。自定义模型 ID 通过 `uv run --no-sync litert-lm import /path/to/model.litertlm my-model` 提前导入。

使用自建虚拟环境时，可将 `server.litert_lm` 指向该环境里的 CLI 绝对路径。默认模型目录为运行账号的 `~/.litert-lm/models`。已有共享模型目录时，可设置 `LITERT_LM_DIR` 指向包含 `models/` 的目录，并给运行账号读取权限。用户服务需要在 systemd drop-in 中设置同一个环境变量。

### 用 systemd 运行

启动服务前先退出前台进程。如果正在迁移旧的系统级服务，先用 `sudo systemctl disable --now qwen4-api.service` 停用旧服务，并迁移仍需保留的配置或历史。

```bash
install -Dm0644 qwen4-api.service "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/qwen4-api.service"
systemctl --user daemon-reload
```

用 uv 部署时，运行 `systemctl --user edit qwen4-api.service`，将启动命令设为下面的内容。用户单元默认从 `%h/qwen4` 启动。如果部署在其他目录，另加一行 `WorkingDirectory=/srv/qwen4`，并改成实际绝对路径。

```ini
[Service]
ExecStart=
ExecStart=/usr/bin/env uv run --no-sync python -u serve-qwen4.py
```

```bash
systemctl --user enable qwen4-api.service
systemctl --user restart qwen4-api.service
```

如果服务需要在账号退出登录后继续运行并在开机时启动，可执行 `sudo loginctl enable-linger "$(id -un)"`。

默认 SQLite 路径为 `config.yaml` 所在目录下的 `data/responses.sqlite3`。迁移时可以把 `responses.db_path` 指向原数据库的绝对路径，以便继续使用已保存的 `previous_response_id`。运行账号需要可写的数据库文件及其上级目录。网页搜索依赖见[网页搜索](#网页搜索)。

## AMD 显卡

Debian 上可用 `sudo apt install mesa-vulkan-drivers vulkan-tools` 安装 RADV 和诊断工具。用运行服务的账号检查 Vulkan 设备和 `/dev/dri/renderD*` 的访问权限，确认能看到 `AMD Radeon Graphics (RADV GFX1103_R1)` 一类的硬件设备。`llvmpipe` 是软件渲染器。

```bash
vulkaninfo --summary | grep -E 'deviceName|driverName'
ls -l /dev/dri/renderD*
```

合并下面的键到现有配置。AMD 路径将文本后端设为 `gpu`，装有多个 Vulkan 设备时由 LiteRT 和系统驱动选择设备。`device.gpu` 和 `--gpu` 用于 NVIDIA 的 CUDA 设备选择。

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

`device.platform: auto` 会先查询 `nvidia-smi`，再检查 Linux 上 DRM 渲染设备的 AMD 厂商 ID。检测不到这两类 GPU 时选择 CPU。混合显卡机器默认优先 NVIDIA，可用 `device.platform: amd` 或 `--platform amd` 指定 AMD。NVIDIA 未指定 `device.gpu` 时优先选编号 1，找不到该编号时使用检测到的第一张卡。

`model.backend: auto` 在 NVIDIA 上选择 `npu`，在 AMD 上选择 `gpu`，在 CPU 上选择 `cpu`。也可以显式填写 `cpu`、`gpu` 或 `npu`。

可先用 `uv run --no-sync litert-lm run qwen4-q2 --backend=gpu --max-num-tokens=8192` 测试文本推理。文本能跑通后，用 `model.vision_backend: gpu` 单独测试 GPU 视觉编码，并检查带图请求的原生委派日志。显式选择 `cpu` 可验证视觉兼容性。

在 GFX1103 一类共享内存设备上，示例中的 26.21 GiB 是 Vulkan 报告的堆预算，会随可用系统内存变化。带多个设备的 `vulkaninfo` 输出要按设备检查各自的内存堆。先用 8192 token 上下文和单并发测试，再按实际峰值逐步提高。RADV 能枚举设备只验证了 Vulkan 驱动这一层，LiteRT 的 WebGPU 构建、算子和缓冲区兼容性还需通过推理验证。参见 [Qwen4 的 LiteRT-LM 模型卡](https://huggingface.co/litert-community/Qwen4-35B-A3B)。

`/v1/responses` 默认保存历史。保留上限为 4096 条和 256 MiB 的历史内容，达到任一上限时会淘汰旧记录。`responses.max_entry_mib` 默认是 2 MiB，同时限制单次请求体和单条保存记录。只有已保存且仍保留的响应可以通过 `previous_response_id` 续接。`store: false` 可关闭单次请求的持久化。

## 管理和查看日志

```bash
systemctl --user status qwen4-api.service --no-pager
journalctl --user -u qwen4-api.service -f -o cat
systemctl --user restart qwen4-api.service
systemctl --user stop qwen4-api.service
systemctl --user start qwen4-api.service
```

修改 `config.yaml` 后重启服务。默认接口监听本机的 9379 端口。

API 开始监听后，启动日志会打印状态表，显示设备平台、文本和视觉后端、预热或按需加载模式、公开模型名和 API 地址。

### 模型别名

```yaml
model:
  id: qwen4-q2
  alias: qwen4
```

`model.id` 用于下载和加载模型，`model.alias` 是客户端使用的名称。此配置下，`GET /v1/models` 会将该模型列为 `qwen4`，Responses、Chat Completions 和 Embeddings 的结果也会使用该别名，包括 SSE 中的模型字段。旧客户端仍可用 `qwen4-q2` 发请求，已有的 Responses 历史也可继续使用。省略别名或设为空字符串时沿用原有模型名。以下 API 示例使用示例配置中的 `qwen4`。

`server.verbose: false`（默认）会隐藏 LiteRT 和 TensorRT 的底层 INFO 消息，保留启动、HTTP 请求、警告和错误日志。排查底层问题时可改为 `true` 后重启服务。

同一个模型、后端和上下文配置的 `/v1/responses` 请求默认可以同时运行两个 LiteRT 会话。后续请求排队。切换模型、后端或上下文配置，以及调用 Chat Completions 或 Embeddings 时，会等当前会话清理后再执行。每个会话有独立的推理状态，GPU 调度由 LiteRT 决定。长上下文和图片会增加显存占用，如果单卡显存不足，可以把 `responses.max_concurrent` 调为 `1`。

流式 `/v1/responses` 通过校验后先发送 `response.created`。排队、加载模型、等待 LiteRT 或搜索时，如果连续 5 秒没有输出，服务会发送一个 SSE `ping` 事件。Codex 沿用原有配置。响应带有 `X-Accel-Buffering: no`，支持该响应头的反向代理会关闭缓冲。请求校验失败仍返回 HTTP 错误，流开启后发生的推理错误通过 `response.failed` 返回。

写入心跳或响应时检测到连接断开，正在运行的推理默认保留 3 秒。到期后如果仍在运行，服务会取消该请求的 LiteRT 会话，清理完成后释放并发名额。仍在排队的请求会直接退出队列。新连接会发起独立推理。可用 `responses.disconnect_grace_seconds` 调整等待时间，设为 `0` 会立即取消。

## 预加载、思考级别和 token 统计

`model.preload: true`（默认）会在服务启动时加载同一个推理引擎，再生成一个文本 token 预热。等日志出现 `Starting OpenAI-compatible API server` 后即可发请求。首次图片请求仍可能有视觉编码路径的初始化开销。设置 `model.preload: false` 可恢复按需加载。

`POST /v1/responses` 接受 `reasoning.effort`，也兼容顶层 `reasoning_effort`。省略时默认 `medium`。`/v1/chat/completions` 在省略思考参数时也使用相同的默认预算。Responses 的预算如下：

| 级别 | 思考 token 预算 |
| --- | ---: |
| `none` | 关闭 |
| `minimal` | 128 |
| `low` | 256 |
| `medium` | 1024 |
| `high` | 4096 |
| `xhigh` | 8192 |

示例请求体：`{"model":"qwen4","input":"解释一下什么是 KV cache。","reasoning":{"effort":"low"},"max_output_tokens":1024}`。思考和最终回答共用 `max_output_tokens`，请为回答留出足够的预算。

排查 OCR 耗时，先确认日志里的思考级别。使用 `"reasoning":{"effort":"none"}` 关闭思考，再用同一张图和提示词复测。输出 token 数来自 LiteRT 的解码统计，思考预算是上限。若首块很快到达而 `decode estimated` 和 `LLM.plain_step_time` 较长，优先检查生成 token 数。若主要耗时在首块之前，则对比视觉后端、图像准备和 LiteRT 内部的视觉编码。

响应中的 `usage` 包含输入、输出和总 token 数。`performance` 包含 LiteRT 报告的 prefill、decode 的 token/s 和首 token 耗时（毫秒），以及服务处理耗时。LiteRT 未报告的指标为 `null`。流式请求在最后的 `response.completed` 或 `response.incomplete` 事件中返回统计。请求完成后，服务日志也会打印输入、输出 token 数和两阶段速度。

`performance.phases_ms` 记录读入 JSON、准备输入、获取引擎、创建会话、生成和写 SQLite 的服务端耗时。`generation_ms` 覆盖完整的 LiteRT 生成调用，包含在调用内部执行的图片处理；流式请求还包含发送已生成文本片段的时间。响应中的 `engine_reused` 表示本次是否复用了现有引擎，`first_text_ms` 表示从服务开始处理请求到首段流式文本就绪的时间。非流式请求的 `first_text_ms` 和不保存历史的 `sqlite_save_ms` 为 `null`。

流式终止事件的 `performance.stream_tail_ms` 还显示最后一段文本到 LiteRT 流结束的间隔（`last_delta_to_stream_end`）、这段时间里等待 LiteRT 流迭代的耗时（`runtime_wait_after_last_delta`），以及流结束后准备终止事件的耗时（`stream_end_to_terminal_ready`，含 SQLite 写入）。这些是服务端时间，终止事件在网络和客户端上的传输耗时需要在客户端测量。

Responses 在 LiteRT 流结束时发送文本完成事件。每次生成读取一次 LiteRT benchmark 快照，`performance.phases_ms.benchmark_read_ms` 记录读取耗时。网页搜索可能触发多次生成，此时 token 数按各次生成累加，速度取最后一次生成，首 token 耗时取第一次生成。`generation_ms` 包含搜索等待，`web_search_ms` 单列这部分耗时。

服务日志用相同的响应 ID 分行显示思考级别和预算、图片尺寸及读入和重编码耗时、推理名额等待和引擎锁等待、生成及会话清理。`first output` 行记录从收到请求和从启动 LiteRT 生成到第一个输出块的耗时，对应 `performance.first_chunk_ms` 和 `performance.first_chunk_from_generation_ms`。流式和非流式 Responses 都会记录，首块可能包含文本、思考通道内容或工具调用。SSE 心跳、`response.created` 以及 LiteRT 终止消息不计入首块。流式请求另外记录首段可见文本的时间。`performance.runtime` 中的预填充和解码耗时按 LiteRT 报告的 token 数和速度估算。执行器报告的细分时间记录在 `executor_latencies_ms`，缺少数据时该数组为空。总生成耗时还可能包含视觉编码、后端调度和其他等待，各项时间不能直接相加。

Responses 流式请求在刷新 `data: [DONE]` 后停止心跳并立即结束 HTTP 响应体。每条 Responses 请求使用独立会话，结束时跳过为复用当前会话而进行的思考通道 KV 缓存回填。通过 `previous_response_id` 续聊时，会在新会话里重放已保存的可见消息。LiteRT 清理会话期间，排队的流式请求可以收到心跳，等待时间计入 `performance.phases_ms.inference_queue_ms`。响应发送后的会话清理耗时单独记录在 `cleanup` 行。

## Responses 函数调用

函数参数使用安装步骤中 `requirements-api.txt` 提供的 `jsonschema` 依赖校验。

在 `POST /v1/responses` 中使用 Responses 的扁平函数定义：

```json
{
  "model": "qwen4",
  "input": "查询订单 A1001 的状态。",
  "tools": [{
    "type": "function",
    "name": "get_order_status",
    "description": "查询订单进度",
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

从响应 `output` 中读取 `type: "function_call"` 项，解析 `arguments` 并由客户端执行函数。把对应的 `call_id` 和结果发回来：

```json
{
  "model": "qwen4",
  "previous_response_id": "resp_实际响应ID",
  "input": [{
    "type": "function_call_output",
    "call_id": "call_实际调用ID",
    "output": "{\"status\":\"shipped\"}"
  }]
}
```

也可以在 `input` 里重传完整的消息、`function_call` 项和对应的 `function_call_output` 项。要让模型在下一轮还能发起新调用，可再次传入 `tools`。支持 `tool_choice` 的 `auto`、`none`、`required` 和 `{"type":"function","name":"get_order_status"}`。并行结果按调用顺序还原；`parallel_tool_calls: false` 时每个响应最多返回一个调用。

`stream: true` 时会发送 `response.function_call_arguments.delta`、`response.function_call_arguments.done` 和对应的输出项事件。Codex 的 `namespace` 工具会转换为模型可调用的函数，返回时保留原来的命名空间与名称。`custom` 文本工具也经过服务端转换，客户端仍收到 `custom_tool_call`，并用 `custom_tool_call_output` 回传结果。带语法约束的自定义工具由客户端校验原始输入。服务端识别 `web_search` 和 `web_search_preview`，同时跳过尚未实现的托管工具，例如 `file_search` 和 `tool_search`。

### 函数参数校验和错误

普通函数参数须为符合请求所声明 JSON Schema 的 JSON 对象。模型未生成要求的工具调用、调用了错误的工具，或参数不符合 Schema 时，非流式返回 HTTP 500 和 `error.code: server_error`。如果 SSE 已经开启，服务发送 `response.failed`，其中的 `response.error.code` 同为 `server_error`。两种格式都在 `message` 和服务日志里保留具体原因。工具 Schema 错误在开启 SSE 前返回 HTTP 400 和 `invalid_json_schema`，流开启后通过 `response.failed` 返回 `invalid_prompt`。

空参数对象在符合 Schema 时有效。服务保留模型给出的参数值，哪些字段可以为 `null` 由请求的 Schema 决定。错误消息不会包含生成的参数值。Schema 可使用本地引用，校验时不会下载远程引用。

### 网页搜索

搜索在服务器执行。Codex 发来 `web_search` 后，服务把搜索摘要交回同一轮模型对话，并返回 `web_search_call` 输出项和对应的 SSE 事件。来源 URL 位于 `action.sources`，模型会收到引用来源的提示。实际搜索耗时见 `performance.phases_ms.web_search_ms`。

使用 uv 项目环境时，在部署目录执行 `uv sync --locked --extra search`，NVIDIA 部署同时传入 `--extra nvidia`，然后重启服务。使用旧的 uv 工具环境时，可执行下面的命令。

```bash
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" -r requirements-search.txt
systemctl --user restart qwen4-api
```

自建虚拟环境可将 `--python` 的值替换为该环境的 Python 路径。搜索服务需要出站网络。

原有 `config.yaml` 可以直接使用以下默认值，也可以加入这段配置。

```yaml
web_search:
  enabled: true
  provider: auto
  tavily_api_key: ""
  max_results: 4
  max_calls: 2
  timeout_seconds: 8
```

`auto` 优先使用无需 Key 的 DDGS。当它失败或没有匹配结果时，如果服务端设有 `tavily_api_key` 或 `TAVILY_API_KEY`，才尝试 Tavily。也可以指定 `ddgs` 或 `tavily`。客户端传入 `external_web_access: false` 时，服务仅使用 DDGS 查询公开搜索索引。查询包含模型生成的搜索词，会发送给所选服务。Codex 一侧沿用原有配置。

## 启用 API Key

在 `config.yaml` 的顶层用名称区分多个 Bearer 密钥：

```yaml
api-key:
  - ci: sk-example-ci
  - user1: sk-example-user1
```

进入安装目录运行以下命令生成实际密钥。命令会将密钥写入 YAML，并输出给调用者。已有同名密钥时会报错。配置文件包含明文密钥，生成命令将文件权限设为 `600`。如果手动编辑 YAML，也应执行 `chmod 600 config.yaml`。

```bash
uv run --no-sync python serve-qwen4.py --create-key ci
uv run --no-sync python serve-qwen4.py --create-key user1
uv run --no-sync python serve-qwen4.py --list-keys
uv run --no-sync python serve-qwen4.py --delete-key user1
systemctl --user restart qwen4-api.service
```

`--list-keys` 每行只输出一个名称。创建和删除密钥后重启服务，使修改生效。顶层 `api-key` 缺失或为空时关闭校验，旧的 `server.api_key_file` 字段可以删除。

客户端的 API Key 字段填写某一项的密钥，Base URL 填启动日志里的地址。监听 `0.0.0.0` 时，日志会打印本机 IPv4 对应的 API 地址。

启用鉴权后，可从服务器本机发请求测试：

```bash
read -rsp 'API Key: ' API_KEY
printf '\n'
curl -fsS http://127.0.0.1:9379/v1/models -H "Authorization: Bearer $API_KEY"
curl -fsS http://127.0.0.1:9379/v1/responses \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","input":"请用一句话介绍你自己。","max_output_tokens":128}'
```

## 从 Codex 或 Pi Agent 使用

在运行客户端的机器上使用服务的 Base URL。同一台机器上可用 `http://127.0.0.1:9379/v1`；从其他机器访问时，将主机名换为服务端 IP，并确认服务监听在可访问的地址。客户端会自动添加 `/responses`。

将本服务的 API Key 导入当前 Bash 会话。有鉴权时填写生成的密钥；服务关闭鉴权时可填写非空占位值 `local`。

```bash
read -rsp 'Qwen4 API Key: ' QWEN4_API_KEY
printf '\n'
export QWEN4_API_KEY
```

### Codex CLI

安装 Codex CLI，可用 `npm install -g @openai/codex`。将以下内容写入 `~/.codex/qwen4.config.toml`，用单独的 profile 保留其他会话的默认模型。已用 Codex CLI `0.180.0` 的默认工具配置验证连接和命名空间工具结果回传。 [Codex 高级配置](https://developers.openai.com/codex/config-advanced) · [CLI 参数](https://developers.openai.com/codex/cli/reference)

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
codex exec --profile qwen4 --sandbox read-only '只回复 OK。'
```

已经接入的 Codex 客户端可以沿用现有配置。收到 `Only custom tools of type function are available` 时，更新服务端的 `qwen4-responses.py` 并重启服务。

### Pi Coding Agent

安装 Pi，可用 `npm install -g @earendil-works/pi-coding-agent`。将下面的 `litert` 项合并进 `~/.pi/agent/models.json` 的 `providers`，保留已有 provider。这里用的是 `openai-responses`，API Key 从同一个环境变量读取。配置在 Pi `1.10.0` 上验证过。 [Pi 模型配置](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md#configure-a-compatible-endpoint)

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
pi -p --no-session --model litert/qwen4 --thinking low '只回复 OK。'
```

若服务改过 `model.max_tokens`，请同步调整 Codex 的 `model_context_window` 或 Pi 的 `contextWindow`。首次验证可以先运行上面的单条提示词，再在交互模式中试一个本地文件读取任务。

## 图片输入

uv 项目环境已包含图片请求所需的 Pillow。若使用旧的 uv 工具环境且还缺 Pillow，可执行：

```bash
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" Pillow
systemctl --user restart qwen4-api.service
```

自建虚拟环境可将 `--python` 的值替换为该环境的 Python 路径，也可使用本地 Pillow wheel。

当前 Qwen4 Q2 支持图片理解。`/v1/responses` 的用户消息可以同时包含 `input_text` 和 `input_image`：

```json
{
  "model": "qwen4",
  "input": [{
    "role": "user",
    "content": [
      {"type": "input_text", "text": "图里有什么？"},
      {"type": "input_image", "image_url": "https://example.com/photo.jpg"}
    ]
  }]
}
```

把示例地址换成实际图片 URL，也可以发送 `data:image/jpeg;base64,...`。`/v1/chat/completions` 使用 `image_url` 类型。Responses 的请求大小默认上限是 2 MiB，内嵌图片按 Base64 编码后的大小计算。当前 Q2 模型没有音频输入或输出能力。

两个接口都在推理前按比例缩小图片。省略 `detail` 或传 `auto` 时，思考级别为 `none` 或 `low` 的请求会使用 512 像素长边上限。显式传 `detail: low` 同样使用 512 像素上限。显式传 `detail: high` 时使用常规上限，适合保留证件小字，常规上限为 2048 像素，发送给模型的消息中有 15 张及以上图片时为 1024 像素。其他思考级别的自动分辨率也使用常规上限。小图保持原有尺寸。

Responses 响应的 `reasoning.effort` 和推理日志显示实际采用的思考级别。请求中的 `temperature` 和 `top_p` 会传给 LiteRT 采样器。`performance.phases_ms.image_prepare_ms` 包括下载、缩放及转换为 LiteRT 输入的时间，LiteRT 内部的视觉编码计入 `generation_ms`。

### 确认视觉编码器的后端和耗时

可在 `config.yaml` 的现有 `model` 分组中设置 `vision_backend: gpu`，请求使用 LiteRT GPU 委派来运行视觉编码器。保留 `auto` 或省略这一项会使用模型元数据的默认值，`cpu` 会显式选择 CPU。修改后重启 `qwen4-api`，再发带图请求检查日志。在 NVIDIA 上，`device.gpu` 用于 CUDA 设备绑定，视觉 GPU 委派能否使用以及如何选择物理卡取决于已安装的 LiteRT GPU 委派和驱动。启用预加载时，如果 GPU 视觉编译因委派或张量缓冲区不兼容而在启动阶段失败，服务会记录警告并用 CPU 视觉后端重启一次。本次回退只写入临时配置。若希望每次直接使用 CPU，将 `vision_backend` 设为 `cpu`。

安装 NVIDIA SDK 插件的 RTX 机器可以设 `model.vision_backend: npu`，让视觉编码器走已加载的 TensorRT-RTX 编译插件。启动器会保留这一选择并报告原生初始化错误。LiteRT 的 NPU 视觉配置仍允许个别算子使用 CPU，`resolved backend npu` 只表示选择了这条路径。需要确认视觉图是否实际使用显卡时，检查下述原生委派日志中的 `role=encoder` 和对应节点数。

含图片的请求会输出 `vision · resolved backend`。这是 LiteRT CLI 根据模型配置和元数据选出并传给引擎的视觉后端。文本 decoder 可以使用不同的后端。发布版 Python 绑定没有导出视觉图的算子委派结果或每张图的 `Encode()` 时间。

RTX 3090 实测的一个单图 OCR 样本，CPU 视觉热跑约 16.5 秒，切换到 `npu` 后约 2.9 秒。对比时请用同一张图、同一提示词和相同思考级别，主要看 `first chunk from generation`。

需要逐图实测时，在与部署版本匹配的 LiteRT-LM 源码上应用包里的 `litert-vision-logging.patch`，用原来构建该版本原生库的设置重新构建并安装 `liblitert-lm.so`。补丁以 LiteRT-LM 的 `fc17a81321127fa4c75e377980af1991c6f475a2` 源码为基准。使用 NVIDIA 插件时保留原构建的 NVIDIA 支持和 SDK，确保原生库与 Python 绑定匹配。

```bash
# 在 LiteRT-LM 源码目录执行，改成实际部署目录
QWEN4_DIR="$HOME/qwen4"
git apply --check "$QWEN4_DIR/litert-vision-logging.patch"
git apply "$QWEN4_DIR/litert-vision-logging.patch"
# Linux 的 Bazel C API 目标是 //c:litert-lm，沿用部署版本的构建选项
```

重启服务后用单请求测试 1 张图和 2 张图，方便把原生日志与响应 ID 对照。

```bash
journalctl --user -u qwen4-api --no-pager | rg 'VisionNative|resolved backend|first chunk from generation'
```

- `VisionNative graph` 分别报告编码器和可选适配器的编译后端与委派节点数。
- `VisionNative delegate` 报告实际获得算子的加速器名称和算子数。若编译后端为 CPU，即使日志中还有 TensorRT 的文本推理信息，视觉编码也使用 CPU。
- 每一行 `VisionNative encode … wall_ms=…` 对应一次原生 `Encode()`，计时从取得视觉执行器后开始，覆盖编码和可选适配器执行。并发时这些原生日志可能交错。
