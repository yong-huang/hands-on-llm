"""serving.py — 被测推理服务的启停助手（qa 线项目 05-08 共用）。

起一个 mlx_lm.server（OpenAI 兼容接口），等 /v1/models 就绪后交出 base_url 与登记的 model id；
退出时无论成败都收掉进程。端口被占时直接报错——这时探查会连到别人的服务上。
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from framework import localhttp


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


@dataclasses.dataclass(frozen=True)
class Server:
    """一个起好了的服务：base_url、登记的 model id、进程号（长稳测试按它采样 RSS 与句柄数）。"""
    base: str
    model: str
    pid: int


def _wait_ready(base: str, proc: subprocess.Popen, timeout_s: float, what: str) -> list[dict]:
    """轮询 /v1/models 直到返回模型列表；进程提前退出或超时都报错。"""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline and proc.poll() is None:
        try:
            data = localhttp.get(base + "/v1/models", timeout=2).json()["data"]
            if data:
                return data
        except (httpx.HTTPError, KeyError, ValueError):
            time.sleep(0.5)  # 轮询就绪：带超时上限，不裸等
    raise RuntimeError(f"{what} 在 {timeout_s:.0f}s 内未就绪（进程{'已退出' if proc.poll() is not None else '仍在运行'}）")


def _stop(proc: subprocess.Popen, log) -> None:
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    log.close()


@contextlib.contextmanager
def mlx_server(model_dir: str, port: int, host: str = "127.0.0.1", log_path: str | None = None,
               ready_timeout_s: float = 120.0):
    """起 mlx_lm.server（OpenAI 兼容接口），yield Server(base, model, pid)。"""
    if not port_free(host, port):
        raise RuntimeError(f"端口 {port} 已被占用，不起服务（避免探到别人的服务）")
    log = open(log_path or os.devnull, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "mlx_lm", "server", "--model", str(Path(model_dir).expanduser()),
         "--host", host, "--port", str(port)],
        stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        base = f"http://{host}:{port}"
        data = _wait_ready(base, proc, ready_timeout_s, "mlx_lm.server")
        # /v1/models 可能列出 mlx_lm 服务端「模型缓存」里的历史模型（首个未必是本次加载的）：
        # 必须选与本次 model 目录匹配的 id，否则请求会点名缓存里的旧模型，串模型。
        ids = [d["id"] for d in data]
        want = Path(model_dir).expanduser().resolve()
        picked = ids[-1]
        for i in ids:
            if i == str(want) or i.endswith("/" + want.name) or i.endswith(want.name):
                picked = i
                break
        yield Server(base, picked, proc.pid)   # 请求体的 model 字段必须用与本次加载匹配的 id
    finally:
        _stop(proc, log)


@contextlib.contextmanager
def mock_server(port: int, ttft_ms: float = 200.0, itl_ms: float = 100.0, leak_mb: float = 0.0,
                host: str = "127.0.0.1", ready_timeout_s: float = 30.0):
    """起 qa/framework/mock_server.py（节拍可配置的假推理服务），yield Server。"""
    if not port_free(host, port):
        raise RuntimeError(f"端口 {port} 已被占用，不起 mock 服务")
    log = open(os.devnull, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "framework.mock_server", "--host", host, "--port", str(port),
         "--ttft-ms", str(ttft_ms), "--itl-ms", str(itl_ms), "--leak-mb", str(leak_mb)],
        cwd=str(Path(__file__).resolve().parents[1]), stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        base = f"http://{host}:{port}"
        _wait_ready(base, proc, ready_timeout_s, "mock_server")
        yield Server(base, "mock-echo", proc.pid)
    finally:
        _stop(proc, log)


@contextlib.contextmanager
def llama_server(gguf: str, port: int, alias: str = "llama", ctx: int = 65536, parallel: int = 8, host: str = "127.0.0.1",
                ready_timeout_s: float = 180.0):
    """起 llama-server（llama.cpp 的 OpenAI 兼容服务，加载 GGUF），yield Server。就绪探针是 GET /health。"""
    exe = shutil.which("llama-server")
    if not exe:
        raise RuntimeError("找不到 llama-server（brew install llama.cpp）")
    if not port_free(host, port):
        raise RuntimeError(f"端口 {port} 已被占用，不起 llama-server")
    log = open(os.devnull, "w")
    proc = subprocess.Popen([exe, "-m", str(Path(gguf).expanduser()), "--host", host, "--port", str(port), "-c", str(ctx),
                             "-np", str(parallel), "--alias", alias, "--no-webui"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        base = f"http://{host}:{port}"
        deadline = time.perf_counter() + ready_timeout_s
        while time.perf_counter() < deadline and proc.poll() is None:
            try:
                if localhttp.get(base + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"llama-server 在 {ready_timeout_s:.0f}s 内未就绪（进程{'已退出' if proc.poll() is not None else '仍在运行'}）")
        data = localhttp.get(base + "/v1/models", timeout=10).json()["data"]
        yield Server(base, data[0]["id"], proc.pid)
    finally:
        _stop(proc, log)


@contextlib.contextmanager
def minivll_server(model_dir: str, port: int, quant: str | None = None, host: str = "127.0.0.1", ready_timeout_s: float = 300.0,
                  log_path: str | None = None):
    """起 minivll 的 OpenAI 兼容服务（engine 线自研引擎），可选 int8 / int4 量化，yield Server。就绪探针是 GET /health。"""
    if not port_free(host, port):
        raise RuntimeError(f"端口 {port} 已被占用，不起 minivll 服务")
    log = open(log_path or os.devnull, "w")
    cmd = [sys.executable, "-m", "framework.minivll_serve", "--model", str(Path(model_dir).expanduser()), "--host", host, "--port", str(port)]
    if quant:
        cmd += ["--quant", quant]
    proc = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parents[1]),
                            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "engine")},
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        base = f"http://{host}:{port}"
        deadline = time.perf_counter() + ready_timeout_s
        while time.perf_counter() < deadline and proc.poll() is None:
            try:
                if localhttp.get(base + "/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"minivll 服务在 {ready_timeout_s:.0f}s 内未就绪（进程{'已退出' if proc.poll() is not None else '仍在运行'}，日志：{log_path or '未保存'}）")
        data = localhttp.get(base + "/v1/models", timeout=10).json()["data"]
        yield Server(base, data[0]["id"], proc.pid)
    finally:
        _stop(proc, log)
