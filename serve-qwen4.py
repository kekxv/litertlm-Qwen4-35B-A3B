#!/usr/bin/env python3
"""Start the LiteRT-LM OpenAI server with NVIDIA or AMD GPU support."""

import argparse
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
from http.client import HTTPException
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from textwrap import indent
from time import monotonic
from unicodedata import east_asian_width
from urllib.request import Request, urlopen

from qwen4_web_search import WebSearchSettings


ACCESS_LOG = re.compile(
    r'^(\S+) - - \[[^\]]+\] "(\S+) (\S+) HTTP/[\d.]+" (\d{3})\b'
)
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
NATIVE_INFO = re.compile(r"^(?:INFO:\s*\[|I\d{4}\s)")
SERVER_READY = "Starting OpenAI-compatible API server"
COLORS = {"INFO": "36", "OK": "32", "WARN": "33", "ERROR": "31", "HTTP": "35", "INFER": "36",
          "LiteRT": "90"}
MODEL_IDS = {"q2": "qwen4-q2", "q3": "qwen4-q3", "q4": "qwen4-q4"}
MODEL_REPO = "litert-community/Qwen4-35B-A3B"
MODEL_SOURCES = {
    "modelscope": f"https://modelscope.cn/models/{MODEL_REPO}/resolve/c1ef526bfac99396045b36cdf39bd04f82854e51",
    "huggingface": f"https://huggingface.co/{MODEL_REPO}/resolve/ea07e48a981f3ae0cc70a1e9117094fe9583276a",
}
# Both repository revisions publish the same byte lengths and SHA-256 hashes.
MODEL_FILES = {
    "qwen4-q2": ("qwen4-35b-a3b-q2.litertlm", 21993537536,
                 "d3fe1ebdecf0c0c317bb3044d8df3db90b491957f538f251a5eb436513f5153e"),
    "qwen4-q3": ("qwen4-35b-a3b-q3.litertlm", 26758283264,
                 "ed6b2aef49b0e546fb302340f5e456ea6b00421c5b3de255b9995f74d41f72bc"),
    "qwen4-q4": ("qwen4-35b-a3b.litertlm", 29401530368,
                 "48c14c7ed34af31dad12f683ed4231dbd2018e60471e3298e41312c3772d6c81"),
}
DEFAULTS = {
    "platform": "auto",
    "gpu": "",
    "host": "127.0.0.1",
    "port": 9379,
    "model": "qwen4-q2",
    "alias": "",
    "download_source": "modelscope",
    "max_tokens": 131072,
    "preload": True,
    "backend": "auto",
    "vision_backend": "auto",
    "litert_lm": "litert-lm",
    "verbose": False,
    "db_path": "./data/responses.sqlite3",
    "max_entries": 4096,
    "max_mib": 256,
    "max_entry_mib": 2,
    "max_concurrent": 2,
    "disconnect_grace_seconds": 3,
}
CONFIG_GROUPS = {
    "server": {"host", "port", "litert_lm", "verbose"},
    "device": {"platform", "gpu"},
    "model": {"id", "alias", "download_source", "max_tokens", "preload", "backend", "vision_backend"},
    "responses": {"db_path", "max_entries", "max_mib", "max_entry_mib",
                  "max_concurrent", "disconnect_grace_seconds"},
}
DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.yaml")
KEY_NAME = re.compile(r"[A-Za-z0-9._-]{1,64}")
BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/\-]+=*")


def log(level, message):
    label = f"{level:<6}"
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ:
        label = f"\033[{COLORS[level]}m{label}\033[0m"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp}  {label}  {message}", flush=True)


def print_server_line(line, *, verbose=False):
    line = ANSI_ESCAPE.sub("", line).strip()
    if not line or (not verbose and NATIVE_INFO.match(line)):
        return
    access = ACCESS_LOG.match(line)
    if access:
        client, method, path, status = access.groups()
        level = "ERROR" if status.startswith("5") else "HTTP"
        log(level, f"{status}  {method:<5}  {path.partition('?')[0]}  {client}")
    elif line.startswith(SERVER_READY):
        log("OK", line)
    elif line.startswith(("Inference resp_", "VisionNative ")):
        log("INFER", line)
    elif re.match(r"^(?:ERROR\b|F\d{4}\b|E\d{4}\b|Traceback\b)", line):
        log("ERROR", line)
    elif re.match(r"^(?:WARNING\b|W\d{4}\b)", line):
        log("WARN", line)
    else:
        log("LiteRT", line)


def yaml_module():
    try:
        import yaml
    except ImportError as error:
        raise ValueError("需要 PyYAML。Debian 可用 apt install python3-yaml 安装。") from error
    return yaml


def read_yaml(contents):
    yaml = yaml_module()
    try:
        return yaml.safe_load(contents)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f"第 {mark.line + 1} 行，第 {mark.column + 1} 列" if mark else "位置未知"
        raise ValueError(f"YAML 格式错误（{location}）") from error


def load_config(path):
    contents = path.expanduser().read_text(encoding="utf-8")
    data = json.loads(contents) if path.suffix.lower() == ".json" else read_yaml(contents)
    return {} if data is None else data


def parse_api_keys(items):
    if items is None or items == "":
        return {}
    if not isinstance(items, list):
        raise ValueError("api-key 必须是数组")
    keys = {}
    for index, item in enumerate(items, 1):
        if isinstance(item, dict) and len(item) == 1:
            name, token = next(iter(item.items()))
        elif isinstance(item, str) and len(item.split()) == 2:
            name, token = item.split()
        else:
            raise ValueError(f"api-key 第 {index} 项应为名称与密钥，例如 - ci: sk-...")
        if not isinstance(name, str) or not KEY_NAME.fullmatch(name):
            raise ValueError(f"api-key 第 {index} 项的名称无效")
        if not isinstance(token, str) or not BEARER_TOKEN.fullmatch(token.strip()):
            raise ValueError(f"api-key 第 {index} 项的密钥格式无效")
        if name in keys:
            raise ValueError(f"API Key 名称 {name!r} 已存在")
        keys[name] = token.strip()
    return keys


def add_key_to_yaml(yaml, source, data, name, token):
    entry = {name: token}
    root = yaml.compose(source, Loader=yaml.SafeLoader)
    item = yaml.safe_dump([entry], sort_keys=False, allow_unicode=True)
    if root is None:
        prefix = source.rstrip("\n") + "\n\n" if source else ""
        return prefix + "api-key:\n" + indent(item, "  ")
    if root.flow_style:
        data["api-key"] = [*(data.get("api-key") or []), entry]
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    value_node = next((value for key, value in root.value if key.value == "api-key"), None)
    if value_node is None:
        offset = root.end_mark.index
        return source[:offset].rstrip("\n") + "\n\napi-key:\n" + indent(item, "  ") + source[offset:]
    if isinstance(value_node, yaml.ScalarNode) or value_node.flow_style:
        items = yaml.safe_dump([*(data["api-key"] or []), entry], sort_keys=False,
                               allow_unicode=True)
        start, end = value_node.start_mark.index, value_node.end_mark.index
        return source[:start].rstrip(" \t") + "\n" + indent(items.rstrip("\n"), "  ") + source[end:]
    offset = value_node.end_mark.index - value_node.end_mark.column
    if value_node.end_mark.index == len(source) and value_node.end_mark.column:
        offset = len(source)
    separator = "\n" if offset > 0 and source[offset - 1] != "\n" else ""
    return source[:offset] + separator + indent(item, " " * value_node.start_mark.column) + source[offset:]


def remove_key_from_yaml(yaml, source, data, name):
    root = yaml.compose(source, Loader=yaml.SafeLoader)
    node = next(value for key, value in root.value if key.value == "api-key")
    entries = [item for item in data["api-key"] if name not in parse_api_keys([item])]
    start = node.start_mark.index
    if node.flow_style:
        replacement = yaml.safe_dump(entries, default_flow_style=True, width=4096).strip()
        return source[:start] + replacement + source[node.end_mark.index:]

    last = node.value[-1]
    if isinstance(last, yaml.MappingNode) and not last.flow_style:
        last = last.value[-1][1]
    end = last.end_mark.index
    column = node.start_mark.column
    prefix = source[:start]
    if entries:
        block = yaml.safe_dump(entries, sort_keys=False, allow_unicode=True).rstrip("\n")
        replacement = indent(block, " " * column).lstrip(" ")
    else:
        prefix, inlined = re.subn(r"(?m)^api-key:[ \t]*\n[ \t]*\Z", "api-key: ", prefix)
        replacement = "[]" if inlined else " " * max(0, 2 - column) + "[]"
    if source[end - 1] == "\n":
        replacement += "\n"
    return prefix + replacement + source[end:]


def modify_key(path, name, *, delete=False):
    if not KEY_NAME.fullmatch(name):
        raise ValueError("名称须为 1–64 个字母、数字、点、下划线或连字符")
    path = path.expanduser().resolve()
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("修改 API Key 需要 YAML 配置文件")
    yaml = yaml_module()
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = path.read_text(encoding="utf-8") if path.exists() else ""
        data = read_yaml(source) if source.strip() else {}
        if data is None and yaml.compose(source, Loader=yaml.SafeLoader) is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("配置文件顶层必须是键值映射")
        keys = parse_api_keys(data.get("api-key", []))
        if delete:
            if name not in keys:
                raise ValueError(f"API Key 名称 {name!r} 不存在")
            del keys[name]
            updated = remove_key_from_yaml(yaml, source, data, name)
        else:
            if name in keys:
                raise ValueError(f"API Key 名称 {name!r} 已存在")
            token = "sk-" + secrets.token_hex(32)
            keys[name] = token
            updated = add_key_to_yaml(yaml, source, data, name, token)
        result = read_yaml(updated)
        if (not isinstance(result, dict) or parse_api_keys(result.pop("api-key", None)) != keys
                or result != {field: value for field, value in data.items() if field != "api-key"}):
            raise ValueError("无法安全更新 api-key，请检查配置格式")
        file = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                          prefix=f".{path.name}.", delete=False)
        pending = Path(file.name)
        try:
            with file:
                file.write(updated)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    if delete:
        print(f"已从 {path} 删除 API Key {name!r}")
    else:
        print(f"已将 API Key {name!r} 写入 {path}")
        print(token)


def list_keys(path):
    data = load_config(path)
    if not isinstance(data, dict):
        raise ValueError("配置文件顶层必须是键值映射")
    for name in parse_api_keys(data.get("api-key")):
        print(name)


def config_items(data):
    if not isinstance(data, dict):
        raise ValueError("配置文件顶层必须是键值映射")
    for key, value in data.items():
        if key == "api_key_file":
            continue
        if key not in CONFIG_GROUPS or (key == "model" and isinstance(value, str)):
            yield key, value
            continue
        if not isinstance(value, dict):
            raise ValueError(f"配置分组 {key!r} 必须是键值映射")
        for name, setting in value.items():
            if key == "server" and name == "api_key_file":
                continue
            if name not in CONFIG_GROUPS[key]:
                raise ValueError(f"未知配置字段 {key}.{name}")
            yield "model" if key == "model" and name == "id" else name, setting


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_pos", nargs="?", metavar="GPU")
    parser.add_argument("quant", nargs="?", metavar="q2|q3|q4", choices=MODEL_IDS)
    parser.add_argument("tokens_pos", nargs="?", metavar="CONTEXT", type=int)
    parser.add_argument("--config", type=Path, help="launcher YAML configuration")
    key_commands = parser.add_mutually_exclusive_group()
    key_commands.add_argument("--create-key", metavar="NAME", help="generate an API key and save it to YAML")
    key_commands.add_argument("--list-keys", action="store_true", help="list configured API key names")
    key_commands.add_argument("--delete-key", metavar="NAME", help="delete a named API key from YAML")
    parser.add_argument("--gpu", help="nvidia-smi index or GPU UUID")
    parser.add_argument("--platform", choices=("auto", "nvidia", "amd", "cpu"),
                        help="GPU platform (default: auto)")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--model", help="imported model ID")
    parser.add_argument("--max-tokens", type=int, help="context size")
    parser.add_argument("--preload", action=argparse.BooleanOptionalAction,
                        help="load the model and generate a warm-up token at startup")
    parser.add_argument("--litert-lm", help="path to the CLI")
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction,
                        help="verbose LiteRT logs")
    args = parser.parse_args()
    if args.create_key is not None:
        modify_key(args.config or DEFAULT_CONFIG, args.create_key)
        raise SystemExit(0)
    if args.list_keys:
        list_keys(args.config or DEFAULT_CONFIG)
        raise SystemExit(0)
    if args.delete_key is not None:
        modify_key(args.config or DEFAULT_CONFIG, args.delete_key, delete=True)
        raise SystemExit(0)
    settings = DEFAULTS.copy()
    api_keys = {}
    web_search = WebSearchSettings()
    config_path = args.config or (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    if config_path:
        try:
            config_entries = list(config_items(load_config(config_path)))
        except (OSError, ValueError) as error:
            parser.error(f"无法读取配置 {config_path}: {error}")
        for key, value in config_entries:
            if key == "api-key":
                try:
                    api_keys = parse_api_keys(value)
                except ValueError as error:
                    parser.error(str(error))
                continue
            if key == "web_search":
                try:
                    web_search = WebSearchSettings.from_config(value)
                except ValueError as error:
                    parser.error(str(error))
                continue
            if key not in DEFAULTS:
                parser.error(f"未知配置字段 {key!r}")
            if key == "gpu" and type(value) is int:
                value = str(value)
            if type(value) is not type(DEFAULTS[key]):
                parser.error(f"配置字段 {key!r} 的类型应为 {type(DEFAULTS[key]).__name__}")
            settings[key] = value
    positional = {
        "gpu": args.gpu_pos,
        "model": MODEL_IDS.get(args.quant),
        "max_tokens": args.tokens_pos,
    }
    settings.update({key: value for key, value in positional.items() if value is not None})
    settings.update({key: value for key, value in vars(args).items()
                     if key in DEFAULTS and value is not None})
    args = argparse.Namespace(**settings)
    args.api_keys = api_keys
    args.web_search = web_search
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.platform not in {"auto", "nvidia", "amd", "cpu"}:
        parser.error("device.platform must be auto, nvidia, amd, or cpu")
    if args.backend not in {"auto", "cpu", "gpu", "npu"}:
        parser.error("model.backend must be auto, cpu, gpu, or npu")
    if args.download_source not in {"modelscope", "huggingface", "disabled"}:
        parser.error("model.download_source must be modelscope, huggingface, or disabled")
    if args.vision_backend not in {"auto", "cpu", "gpu", "npu"}:
        parser.error("model.vision_backend must be auto, cpu, gpu, or npu")
    if args.max_entries < 1 or not 1 <= args.max_entry_mib <= args.max_mib:
        parser.error("responses.max_entries must be positive and 1 <= max_entry_mib <= max_mib")
    if args.max_concurrent < 1 or args.disconnect_grace_seconds < 0:
        parser.error("responses.max_concurrent must be positive and disconnect_grace_seconds must be non-negative")
    if not args.db_path.strip():
        parser.error("responses.db_path must be a non-empty path")
    config_dir = (config_path or DEFAULT_CONFIG).expanduser().absolute().parent
    args.db_path = (config_dir / Path(args.db_path).expanduser()).resolve()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.model) or args.model in {".", ".."}:
        parser.error("--model must be a single imported model ID")
    if args.alias and (not re.fullmatch(r"[A-Za-z0-9._-]+", args.alias) or args.alias in {".", ".."}):
        parser.error("model.alias must be a single public model ID")
    return args


def cli_python(executable):
    entrypoint = Path(executable).resolve()
    with entrypoint.open("rb") as file:
        shebang = file.readline(512).decode(errors="replace")
    if shebang.startswith("#!"):
        command = shlex.split(shebang[2:])
        if command and re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", Path(command[-1]).name):
            return command
    for name in ("python", "python3"):
        python = entrypoint.with_name(name)
        if os.access(python, os.X_OK):
            return [str(python)]
    raise ValueError(f"无法从 {executable} 找到 LiteRT-LM 使用的 Python")


def machine_ipv4_addresses():
    try:
        result = subprocess.run(
            ["hostname", "-I"], check=True, capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    addresses = {}
    for value in result.stdout.split():
        try:
            address = IPv4Address(value)
        except ValueError:
            continue
        if not (address.is_loopback or address.is_unspecified or address.is_multicast):
            addresses.setdefault(str(address))
    return list(addresses)


def log_startup_summary(args, platform, backend, vision_backend):
    hosts = [args.host] if args.host != "0.0.0.0" else ["127.0.0.1", *machine_ipv4_addresses()]
    addresses = [f"[{host}]" if ":" in host else host for host in hosts]
    rows = [
        ("平台", f"{platform}（{'自动检测' if args.platform == 'auto' else '手动配置'}）"),
        ("公开模型", args.alias or args.model),
        ("文本后端", backend),
        ("视觉后端", "auto（模型默认）" if vision_backend == "auto" else vision_backend),
        ("加载模式", "启动时预热" if args.preload else "首次请求时加载"),
        ("上下文上限", f"{args.max_tokens:,} tokens"),
        ("Responses 并发", str(args.max_concurrent)),
        ("鉴权", "Bearer" if args.api_keys else "关闭"),
        ("网页搜索", args.web_search.provider if args.web_search.enabled else "关闭"),
        ("SQLite 历史", str(args.db_path)),
        *(("API Base URL", f"http://{address}:{args.port}/v1") for address in addresses),
    ]

    def width(value):
        return sum(2 if east_asian_width(char) in {"W", "F"} else 1 for char in value)

    label_width = max(width(label) for label, _ in rows)
    value_width = max(width(value) for _, value in rows)
    border = f"+-{'-' * label_width}-+-{'-' * value_width}-+"
    table = [border]
    for label, value in rows:
        table.append(f"| {label}{' ' * (label_width - width(label))} |"
                     f" {value}{' ' * (value_width - width(value))} |")
    print("\n".join([*table, border]), flush=True)


def run_server_child(command, env, verbose, on_ready):
    ready = stopping = vision_error = delegate_error = False
    with subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", start_new_session=True,
    ) as server:
        def stop_server(_signum, _frame):
            nonlocal stopping
            stopping = True
            server.send_signal(signal.SIGINT)

        handlers = {signum: signal.signal(signum, stop_server)
                    for signum in (signal.SIGINT, signal.SIGTERM)}
        try:
            for line in server.stdout:
                print_server_line(line, verbose=verbose)
                if ready:
                    continue
                message = ANSI_ESCAPE.sub("", line).strip()
                ready = message.startswith(SERVER_READY)
                if ready and not stopping:
                    on_ready()
                vision_error |= "vision_litert_compiled_model_executor.cc" in message and "ERROR:" in message
                delegate_error |= any(marker in message for marker in (
                    "Failed to modify graph with delegate",
                    "incompatible supported tensor buffer types",
                ))
            status = server.wait()
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    return status, status != 0 and not (ready or stopping) and vision_error and delegate_error


def nvidia_gpus(selector=""):
    device_args = ["-i", selector] if selector else []
    gpu = subprocess.run(
        ["nvidia-smi", *device_args, "--query-gpu=index,uuid,name,memory.free",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    devices = []
    for line in gpu.stdout.strip().splitlines():
        fields = [field.strip() for field in line.split(",", 3)]
        if (len(fields) != 4 or not fields[0].isdecimal()
                or not fields[1].startswith("GPU-") or not fields[3].isdecimal()):
            raise ValueError(f"无法解析 NVIDIA GPU 信息 {line}")
        devices.append(tuple(fields))
    return devices


def has_amd_gpu():
    for node in Path("/sys/class/drm").glob("renderD*"):
        try:
            if (node / "device/vendor").read_text().strip().lower() == "0x1002":
                return True
        except OSError:
            continue
    return False


def bind_nvidia_gpu(devices, env):
    if not devices:
        raise ValueError("nvidia-smi 未返回可用的 NVIDIA GPU。")
    index, uuid, name, free_mib = next((gpu for gpu in devices if gpu[0] == "1"), devices[0])
    env["CUDA_VISIBLE_DEVICES"] = uuid
    log("INFO", f"GPU {index} · {name} · 空闲 {free_mib} MiB · {uuid}")


def configure_device(args, env):
    platform = args.platform
    devices = []
    if platform == "auto":
        if shutil.which("nvidia-smi"):
            try:
                devices = nvidia_gpus()
            except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                log("WARN", f"NVIDIA GPU 自动探测失败 · {error}")
        if devices:
            platform = "nvidia"
        else:
            platform = "amd" if has_amd_gpu() else "cpu"
        log("INFO", f"设备自动识别 · {platform}")
    if platform == "nvidia":
        bind_nvidia_gpu(nvidia_gpus(args.gpu) if args.gpu or not devices else devices, env)
    elif platform == "amd":
        log("INFO", "AMD · GPU 设备由 LiteRT 和系统驱动选择")
    return platform


def download_model(url, partial, size, model_id):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == size:
        return
    if offset > size:
        raise ValueError(f"下载文件大于预期大小，请检查 {partial}。")
    if shutil.disk_usage(partial.parent).free < size - offset:
        raise ValueError(f"磁盘空间不足，还需 {(size - offset) / 2**30:.2f} GiB · {partial}")
    log("INFO", f"模型 {model_id} · 从 {offset / 2**30:.2f}/{size / 2**30:.2f} GiB 下载 · {partial}")

    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            if offset:
                expected_range = f"bytes {offset}-{size - 1}/{size}"
                if response.status != 206 or response.getheader("Content-Range") != expected_range:
                    raise ValueError("下载源未返回预期的续传范围，已有数据已保留。")
            elif response.status != 200:
                raise ValueError(f"下载源返回了意外的 HTTP 状态 {response.status}。")
            length = response.getheader("Content-Length")
            if ((length is not None and length != str(size - offset))
                    or response.getheader("Content-Encoding", "identity") != "identity"):
                raise ValueError("下载响应的长度或编码与模型文件不匹配。")

            received = last_received = offset
            last_report = monotonic()
            with partial.open("ab") as output:
                while chunk := response.read1(1024 * 1024):
                    if received + len(chunk) > size:
                        raise ValueError("下载响应超过模型文件的预期大小。")
                    output.write(chunk)
                    received += len(chunk)
                    now = monotonic()
                    if now - last_report >= 5 or received == size:
                        speed = (received - last_received) / max(now - last_report, 0.001)
                        eta = int((size - received) / speed)
                        log("INFO", f"模型 {model_id} · {received / size:.1%}"
                                    f" · {received / 2**30:.2f}/{size / 2**30:.2f} GiB"
                                    f" · {speed / 2**20:.2f} MiB/s · 剩余 {eta // 3600:02d}:"
                                    f"{eta % 3600 // 60:02d}:{eta % 60:02d}")
                        last_report, last_received = now, received
                if received != size:
                    raise ValueError(f"连接提前结束，已保存 {received} / {size} 字节。")
                output.flush()
                os.fsync(output.fileno())
    except (OSError, HTTPException, ValueError) as error:
        raise ValueError(f"模型 {model_id} 下载未完成，重启后可继续 · {error}") from error


def ensure_model(model_id, source):
    root = Path(os.environ.get("LITERT_LM_DIR") or Path.home() / ".litert-lm")
    models = root / "models"
    model_path = models / model_id / "model.litertlm"
    if model_path.is_file():
        return
    artifact = MODEL_FILES.get(model_id)
    if source == "disabled" or artifact is None:
        raise ValueError(f"找不到已导入的模型 {model_path}，请先用 litert-lm import 导入。")

    models.mkdir(parents=True, exist_ok=True)
    with (models / f".{model_id}.import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if model_path.is_file():
            return
        filename, size, checksum = artifact
        model_path.parent.mkdir(exist_ok=True)
        partial = model_path.with_name(f".model.{checksum[:12]}.part")
        log("INFO", f"模型 {model_id} 未导入 · 下载源 {source}")
        download_model(f"{MODEL_SOURCES[source]}/{filename}", partial, size, model_id)
        log("INFO", f"模型 {model_id} · 校验 SHA-256")
        digest = hashlib.sha256()
        with partial.open("rb") as downloaded:
            while chunk := downloaded.read(4 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != checksum:
            raise ValueError(f"模型 {model_id} 校验失败，请删除损坏的文件后重试 · {partial}")
        if model_path.is_file():
            partial.unlink()
        else:
            partial.replace(model_path)
        log("OK", f"模型 {model_id} 已就绪 · {model_path}")


def main():
    args = parse_args()

    executable = shutil.which(os.path.expanduser(args.litert_lm))
    if not executable:
        log("ERROR", "找不到 litert-lm，请用 --litert-lm 指定 CLI 路径。")
        return 1
    ensure_model(args.model, args.download_source)

    env = dict(os.environ, PYTHONUNBUFFERED="1", QWEN4_API_KEYS_JSON="")
    platform = configure_device(args, env)
    backend = args.backend
    if backend == "auto":
        backend = {"nvidia": "npu", "amd": "gpu", "cpu": "cpu"}[platform]
    if not args.api_keys and args.host not in {"127.0.0.1", "localhost", "::1"}:
        log("WARN", "接口没有 API Key 校验，请仅开放给可信网络。")

    env["QWEN4_MODEL_ID"] = args.model
    env["QWEN4_MODEL_ALIAS"] = args.alias
    env["QWEN4_MAX_CONCURRENT"] = str(args.max_concurrent)
    env["QWEN4_DISCONNECT_GRACE_SECONDS"] = str(args.disconnect_grace_seconds)
    native_defaults = {"backend": backend, "max_num_tokens": args.max_tokens,
                       "thinking": True, "thinking_budget": 1024}
    if args.vision_backend != "auto":
        native_defaults["vision_backend"] = args.vision_backend

    def on_ready():
        log_startup_summary(args, platform, backend, native_defaults.get("vision_backend", "auto"))

    with tempfile.TemporaryDirectory(prefix="qwen4-serve-") as directory:
        config_path = Path(directory) / "config.json"
        config_path.write_text(json.dumps({"default": native_defaults}), encoding="utf-8")
        web_search_path = Path(directory) / "web-search.json"
        web_search_path.touch(mode=0o600)
        web_search_path.write_text(json.dumps(asdict(args.web_search)), encoding="utf-8")
        env["QWEN4_WEB_SEARCH_CONFIG"] = str(web_search_path)
        if args.api_keys:
            keys_path = Path(directory) / "api-keys.json"
            keys_path.touch(mode=0o600)
            keys_path.write_text(json.dumps(list(args.api_keys.values())), encoding="utf-8")
            env["QWEN4_API_KEYS_JSON"] = str(keys_path)
        command = [
            *cli_python(executable), str(Path(__file__).resolve().with_name("qwen4-responses.py")),
            str(config_path), args.host, str(args.port), str(args.db_path),
            str(args.max_entries), str(args.max_mib), str(args.max_entry_mib), str(args.max_tokens),
        ]
        if args.verbose:
            command.append("--verbose")
        if args.preload:
            command.extend(["--preload-model", args.model])
        status, vision_delegate_failed = run_server_child(command, env, args.verbose, on_ready)
        if args.vision_backend == "gpu" and vision_delegate_failed:
            log("WARN", "GPU 视觉委派初始化失败，使用 CPU 视觉后端重启一次。")
            native_defaults["vision_backend"] = "cpu"
            config_path.write_text(json.dumps({"default": native_defaults}), encoding="utf-8")
            status, _ = run_server_child(command, env, args.verbose, on_ready)
    if status:
        log("ERROR", f"LiteRT-LM 已退出，退出码 {status}")
    else:
        log("INFO", "服务已停止。")
    return status if status >= 0 else 128 - status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("INFO", "已停止。")
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        log("ERROR", (error.stderr or str(error)).strip())
        sys.exit(1)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        log("ERROR", str(error))
        sys.exit(1)
