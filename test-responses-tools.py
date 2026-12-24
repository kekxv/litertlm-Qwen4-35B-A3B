#!/usr/bin/env python3
"""Test the Qwen4 Responses API's streaming function-call round trip."""

import argparse
import getpass
from ipaddress import ip_address
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener


def style(text, ansi):
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb":
        return f"\033[{ansi}m{text}\033[0m"
    return text


def print_field(label, value):
    print(f"  {style(label, '90')}  {value}")


def sse_events(response):
    event_name = None
    data = []
    for raw_line in response:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if line.startswith("event:"):
            event_name = line[6:].lstrip(" ")
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        elif not line:
            if data:
                payload = "\n".join(data)
                if payload == "[DONE]":
                    return
                item = json.loads(payload)
                if not isinstance(item, dict):
                    raise ValueError("SSE 数据必须是 JSON 对象")
                yield item.get("type", event_name), item
            event_name = None
            data.clear()


def error_message(value):
    if isinstance(value, dict):
        return value.get("message") or value.get("code") or "服务器返回了错误"
    return value if isinstance(value, str) and value else "服务器返回了错误"


def responses(opener, url, key, timeout, payload):
    request = Request(url, method="POST", data=json.dumps(payload).encode("utf-8"), headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    })
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("接口没有返回 SSE，请检查 Base URL 和 stream 参数")
            for kind, event in sse_events(response):
                if kind in {"error", "response.error", "response.failed"}:
                    details = event.get("response") or event
                    raise ValueError(error_message(details.get("error")))
                if kind == "response.incomplete":
                    details = event["response"].get("incomplete_details") or {}
                    raise ValueError(f"响应未完成（{details.get('reason', '原因未知')}）")
                yield kind, event
    except HTTPError as error:
        with error:
            try:
                message = error_message(json.loads(error.read()).get("error"))
            except (ValueError, AttributeError):
                message = error.reason
        raise ValueError(f"HTTP {error.code} {message}") from error


def print_stats(response):
    usage = response.get("usage") or {}
    performance = response.get("performance") or {}
    fields = []
    if usage:
        fields.append(f"输入 {usage.get('input_tokens', '—')} / 输出 {usage.get('output_tokens', '—')} token")
    if performance.get("elapsed_ms") is not None:
        fields.append(f"耗时 {performance['elapsed_ms'] / 1000:.2f} s")
    if performance.get("decode_tokens_per_second") is not None:
        fields.append(f"解码 {performance['decode_tokens_per_second']:.1f} tok/s")
    if fields:
        print_field("推理统计", " · ".join(fields))


def get_tool_call(events, order_id):
    call = None
    arguments = {}
    response = None
    for kind, event in events:
        if kind == "response.output_item.done":
            item = event["item"]
            if item.get("type") == "function_call" and item.get("name") == "get_order_status":
                call = item
        elif kind == "response.function_call_arguments.done":
            arguments[event["item_id"]] = json.loads(event["arguments"])
        elif kind == "response.completed":
            response = event["response"]
    if call is None or response is None or not call.get("call_id"):
        raise ValueError("第一轮 SSE 缺少完整的工具调用或结束事件")
    params = arguments.get(call["id"])
    if params != {"order_id": order_id} or params != json.loads(call["arguments"]):
        raise ValueError("第一轮 SSE 缺少完整参数，或返回的订单号与请求不一致")
    return response, call, params


def print_answer(events):
    response = None
    has_text = False
    line_start = True
    for kind, event in events:
        if kind == "response.output_text.delta":
            for line in event["delta"].splitlines(keepends=True):
                print(("  " if line_start else "") + line, end="", flush=True)
                has_text |= bool(line.strip())
                line_start = line.endswith("\n")
        elif kind == "response.completed":
            response = event["response"]
    if not line_start:
        print()
    if response is None or not has_text:
        raise ValueError("第二轮 SSE 缺少模型文本或结束事件")
    print()
    print_field("响应编号", response["id"])
    print_stats(response)
    print("\n" + style("✓ 验证通过", "1;32") + "  函数参数完整，工具结果续接成功。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=os.getenv("QWEN4_BASE_URL", "http://127.0.0.1:9379/v1"))
    parser.add_argument("--model", default="qwen4-q2")
    parser.add_argument("--order-id", default="A1001")
    parser.add_argument("--timeout", type=float, default=90, help="socket timeout in seconds")
    args = parser.parse_args()

    url = urlsplit(args.base_url)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.query or url.fragment or args.timeout <= 0):
        parser.error("请提供有效的 HTTP(S) Base URL 和正数超时")
    try:
        loopback = ip_address(url.hostname).is_loopback
    except ValueError:
        loopback = url.hostname == "localhost"
    opener = build_opener(ProxyHandler({})) if loopback else build_opener()
    print(style("Responses · 流式工具调用测试", "1;36"))
    print_field("服务地址", args.base_url)
    print_field("测试目标", f"{args.model} · 订单 {args.order_id}")
    key = os.getenv("QWEN4_API_KEY", "").strip()
    if not key:
        if not sys.stdin.isatty():
            parser.error("请设置 QWEN4_API_KEY，或在交互终端运行")
        key = getpass.getpass("API Key: ").strip()
    if not key:
        parser.error("API Key 不能为空")
    endpoint = args.base_url.rstrip("/") + "/responses"
    common = {"model": args.model, "stream": True, "reasoning": {"effort": "none"}}

    print("\n" + style("第一轮 · 模型发出函数调用", "1;36"), flush=True)
    response, call, params = get_tool_call(responses(opener, endpoint, key, args.timeout, {
        **common, "input": f"请调用 get_order_status 查询订单 {args.order_id} 的状态。",
        "store": True, "max_output_tokens": 512, "parallel_tool_calls": False,
        "tool_choice": {"type": "function", "name": "get_order_status"},
        "tools": [{
            "type": "function", "name": "get_order_status", "description": "查询订单的物流状态",
            "parameters": {
                "type": "object", "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"], "additionalProperties": False,
            },
        }],
    }), args.order_id)
    print_field("函数名称", call["name"])
    print_field("函数参数", f"order_id = {params['order_id']}")
    print_field("调用编号", call["call_id"])
    print_field("响应编号", response["id"])
    print_stats(response)

    print("\n" + style("第二轮 · 回传工具结果", "1;36"))
    print_field("模拟结果", "已发货（shipped）")
    print("\n  " + style("模型回复", "1"), flush=True)
    print_answer(responses(opener, endpoint, key, args.timeout, {
        **common, "previous_response_id": response["id"], "max_output_tokens": 256,
        "instructions": "用一句中文复述工具返回的订单状态，不使用 Markdown 表格。",
        "input": [{
            "type": "function_call_output", "call_id": call["call_id"],
            "output": json.dumps({"order_id": params["order_id"], "status": "shipped"}),
        }],
    }))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, URLError) as error:
        sys.exit(f"测试失败：{error}")
    except KeyboardInterrupt:
        sys.exit("\n测试已中止。")
