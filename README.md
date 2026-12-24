# Qwen4 API 的 systemd 部署

服务使用 `/root/qwen4` 下的脚本和 `config.yaml`，沿用 root 已导入的 `qwen4-q2`。安装前先退出正在前台运行的 Qwen4 API 或交互进程，释放端口和显存。

从 Git 仓库部署时，将 `config.example.yaml` 复制为 `config.yaml`，再填写本机配置。含有 API Key 的本地配置由 Git 忽略。ZIP 部署包已将模板命名为 `config.yaml`。

## 安装或升级

以 root 执行。以下命令会更新脚本和服务文件，并保留现有的 `config.yaml` 和 SQLite 数据库。

```bash
mkdir -p /root/qwen4
unzip -o qwen4-systemd-code.zip -d /root/qwen4 -x config.yaml
unzip -n qwen4-systemd-code.zip config.yaml -d /root/qwen4
install -m 0644 /root/qwen4/qwen4-api.service /etc/systemd/system/qwen4-api.service
systemctl daemon-reload
systemctl enable qwen4-api.service
systemctl restart qwen4-api.service
```

系统 Python 需要 PyYAML。Debian 上可用 `apt install python3-yaml` 安装。服务的 PATH 包含 uv 默认工具目录及 `/root/qwen4-offline/venv/bin`。如果 LiteRT-LM 安装在其他目录，请在 `config.yaml` 的 `server.litert_lm` 中填写可执行文件的绝对路径。

如果现有的 SQLite 数据库放在其他目录，将 `responses.db_path` 指向原数据库的绝对路径即可继续使用已有的 `previous_response_id`。默认数据库在 `/root/qwen4/data/responses.sqlite3`。

## 管理和查看日志

```bash
systemctl status qwen4-api.service --no-pager
journalctl -u qwen4-api.service -f -o cat
systemctl restart qwen4-api.service
systemctl stop qwen4-api.service
systemctl start qwen4-api.service
```

修改 `config.yaml` 后重启服务。默认接口监听本机的 9379 端口。

`server.verbose: false`（默认）会隐藏 LiteRT 和 TensorRT 的底层 INFO 消息，保留启动、HTTP 请求、警告和错误日志。排查底层问题时可改为 `true` 后重启服务。

当前服务逐个处理 HTTP 请求。多个客户端同时连接时，后续请求会等待前一个请求处理完毕；流式推理期间，模型列表请求也可能等待。

## 预加载、思考级别和 token 统计

`model.preload: true`（默认）会在服务启动时加载同一个推理引擎，再生成一个文本 token 预热。等日志出现 `Model qwen4-q2 ready` 后即可发请求。首次图片请求仍可能有视觉编码路径的初始化开销。设置 `model.preload: false` 可恢复按需加载。

`POST /v1/responses` 接受 `reasoning.effort`，也兼容顶层 `reasoning_effort`。省略时默认 `medium`。`/v1/chat/completions` 在省略思考参数时也使用相同的默认预算。Responses 的预算如下：

| 级别 | 思考 token 预算 |
| --- | ---: |
| `none` | 关闭 |
| `minimal` | 128 |
| `low` | 256 |
| `medium` | 1024 |
| `high` | 4096 |
| `xhigh` | 8192 |

示例请求体：`{"model":"qwen4-q2","input":"解释一下什么是 KV cache。","reasoning":{"effort":"low"},"max_output_tokens":1024}`。思考和最终回答共用 `max_output_tokens`，请为回答留出足够的预算。

响应中的 `usage` 包含输入、输出和总 token 数。`performance` 包含 LiteRT 报告的 prefill、decode 的 token/s 和首 token 耗时（毫秒），以及服务处理耗时。LiteRT 未报告的指标为 `null`。流式请求在最后的 `response.completed` 或 `response.incomplete` 事件中返回统计。请求完成后，服务日志也会打印输入、输出 token 数和两阶段速度。

`performance.phases_ms` 记录读入 JSON、准备输入、获取引擎、创建会话、生成和写 SQLite 的服务端耗时。`generation_ms` 覆盖完整的 LiteRT 生成调用，包含在调用内部执行的图片处理；流式请求还包含发送已生成文本片段的时间。响应中的 `engine_reused` 表示本次是否复用了现有引擎，`first_text_ms` 表示从服务开始处理请求到首段流式文本就绪的时间。非流式请求的 `first_text_ms` 和不保存历史的 `sqlite_save_ms` 为 `null`。

流式终止事件的 `performance.stream_tail_ms` 还显示最后一段文本到 LiteRT 流结束的间隔（`last_delta_to_stream_end`）、这段时间里等待 LiteRT 流迭代的耗时（`runtime_wait_after_last_delta`），以及流结束后准备终止事件的耗时（`stream_end_to_terminal_ready`，含 SQLite 写入）。这些是服务端时间，终止事件在网络和客户端上的传输耗时需要在客户端测量。

Responses 在 LiteRT 流结束时立即发送文本完成事件。每次请求只读一次 LiteRT 的 benchmark 快照，`performance.phases_ms.benchmark_read_ms` 记录这次读取的耗时。token 数和速度来自该快照；Responses 每次新建会话并重放历史，所以服务不额外查询会话的实时缓存计数。

Responses 流式请求在刷新 `data: [DONE]` 后立即结束 HTTP 响应体。每条 Responses 请求使用独立会话，结束时跳过为复用当前会话而进行的思考通道 KV 缓存回填。通过 `previous_response_id` 续聊时，会在新会话里重放已保存的可见消息。LiteRT 仍会正常清理会话；清理超过 100 ms 时，日志会记录 `Conversation cleanup`。当前服务逐个处理请求，剩余清理时后续请求仍在排队。

## Responses 函数调用

在 `POST /v1/responses` 中使用 Responses 的扁平函数定义：

```json
{
  "model": "qwen4-q2",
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
  "model": "qwen4-q2",
  "previous_response_id": "resp_实际响应ID",
  "input": [{
    "type": "function_call_output",
    "call_id": "call_实际调用ID",
    "output": "{\"status\":\"shipped\"}"
  }]
}
```

也可以在 `input` 里重传完整的消息、`function_call` 项和对应的 `function_call_output` 项。要让模型在下一轮还能发起新调用，可再次传入 `tools`。支持 `tool_choice` 的 `auto`、`none`、`required` 和 `{"type":"function","name":"get_order_status"}`。并行结果按调用顺序还原；`parallel_tool_calls: false` 时每个响应最多返回一个调用。

`stream: true` 时会发送 `response.function_call_arguments.delta`、`response.function_call_arguments.done` 和对应的输出项事件。当前服务支持客户端执行的自定义函数。OpenAI 托管的 `web_search`、`file_search` 等工具需要另行接入。

## 启用 API Key

在 `config.yaml` 的顶层用名称区分多个 Bearer 密钥：

```yaml
api-key:
  - ci: sk-example-ci
  - user1: sk-example-user1
```

进入安装目录运行以下命令生成实际密钥。命令会将密钥写入 YAML，并输出给调用者。已有同名密钥时会报错。配置文件包含明文密钥，生成命令将文件权限设为 `600`。如果手动编辑 YAML，也应执行 `chmod 600 /root/qwen4/config.yaml`。

```bash
cd /root/qwen4
python3 serve-qwen4.py --create-key ci
python3 serve-qwen4.py --create-key user1
python3 serve-qwen4.py --list-keys
python3 serve-qwen4.py --delete-key user1
systemctl restart qwen4-api.service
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
  -d '{"model":"qwen4-q2","input":"请用一句话介绍你自己。","max_output_tokens":128}'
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

安装 Codex CLI，可用 `npm install -g @openai/codex`。将以下内容写入 `~/.codex/qwen4.config.toml`，用单独的 profile 保留其他会话的默认模型。配置在 Codex CLI `0.180.0` 上验证过。 [Codex 高级配置](https://developers.openai.com/codex/config-advanced) · [CLI 参数](https://developers.openai.com/codex/cli/reference)

```toml
model = "qwen4-q2"
model_provider = "litert"
model_context_window = 131072
model_reasoning_effort = "low"
model_reasoning_summary = "none"
web_search = "disabled"

[model_providers.litert]
name = "Qwen4 LiteRT-LM"
base_url = "http://127.0.0.1:9379/v1"
env_key = "QWEN4_API_KEY"
wire_api = "responses"
supports_websockets = false
stream_idle_timeout_ms = 180000

[tools.experimental_request_user_input]
enabled = false

[agents]
enabled = false

[features]
goals = false
send_message_to_user_async = false
```

```bash
codex --profile qwen4
codex exec --profile qwen4 --sandbox read-only '只回复 OK。'
```

该 profile 保留 Codex 的普通函数工具。若现有 MCP 配置或扩展引入了 `namespace`、`custom` 等工具，而服务返回 `Only custom tools of type function are available`，请在此 profile 中禁用对应的 MCP 服务或扩展。 [Codex 配置参考](https://developers.openai.com/codex/config-reference)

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
pi -p --no-session --model litert/qwen4-q2 --thinking low '只回复 OK。'
```

若服务改过 `model.max_tokens`，请同步调整 Codex 的 `model_context_window` 或 Pi 的 `contextWindow`。首次验证可以先运行上面的单条提示词，再在交互模式中试一个本地文件读取任务。

## 图片输入

图片请求需要 LiteRT-LM 的 Python 环境里已有 Pillow。已安装时可跳过这一步。通过 `uv tool` 安装的 LiteRT-LM 可这样安装：

```bash
cd /root/qwen4
uv pip install --python "$(uv tool dir)/litert-lm-nightly/bin/python" Pillow
systemctl restart qwen4-api.service
```

如果使用离线虚拟环境，把 `--python` 后的路径改成 `/root/qwen4-offline/venv/bin/python`。离线安装时可以用自行准备的本地 Pillow wheel。

当前 Qwen4 Q2 支持图片理解。`/v1/responses` 的用户消息可以同时包含 `input_text` 和 `input_image`：

```json
{
  "model": "qwen4-q2",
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

两个接口都在推理前按比例缩小图片。一般情况下长边最多 2048 像素；发送给模型的消息中有 15 张及以上图片时，长边最多 1024 像素；指定 `detail: low` 的图片或使用 `low` 思考级别的请求，长边最多 512 像素。小图保持原有尺寸。Responses 的 `performance.phases_ms.image_prepare_ms` 包括图片下载、缩放及转换为 LiteRT 输入的时间。
