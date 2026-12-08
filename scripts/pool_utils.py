from __future__ import annotations
import json
import os
import signal
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)

def event(run, payload):
    with (run / "dispatch.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": time.time(), **payload}, ensure_ascii=False) + "\n")

def alive(pid):
    try:
        os.kill(int(pid), 0)
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except (OSError, ValueError, IndexError):
        return False

def spawn(command, log, environment, cwd=ROOT):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        return subprocess.Popen(
            command, cwd=cwd, env=environment, stdout=handle,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
        )

def stop(pid):
    if not alive(pid):
        return
    try:
        os.killpg(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 30
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.5)
    if alive(pid):
        os.killpg(int(pid), signal.SIGKILL)

def ready(service):
    if not alive(service["pid"]):
        return False
    try:
        if service["kind"] == "q":
            req = urllib.request.Request(
                f'http://127.0.0.1:{service["port"]}/health', data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=3) as response:
                return bool(json.load(response).get("scorer_ready"))
        with socket.create_connection(("127.0.0.1", service["port"]), timeout=2):
            return "server listening" in Path(service["log"]).read_text()
    except (OSError, ValueError):
        return False
