"""A tiny MCP server over stdio, for the integration tests (run with ``python fake_mcp_stdio.py``).

``FAKE_MCP_MODE`` is a comma list: ``banner`` prints a non-JSON line first, ``stderr_flood`` writes
300 KB to stderr before answering, ``die_on_call`` exits when a tool named ``die`` is called.
The tools: ``fast`` answers at once, ``slow`` after 0.3 s, ``echo`` returns its arguments.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

MODES = set(filter(None, os.environ.get("FAKE_MCP_MODE", "").split(",")))
LOCK = threading.Lock()


def send(message: dict[str, object]) -> None:
    with LOCK:
        sys.stdout.write(json.dumps(message) + "\n")
        sys.stdout.flush()


def handle(message: dict[str, object]) -> None:
    method, request_id = message.get("method"), message.get("id")
    raw_params = message.get("params")
    params: dict[str, object] = raw_params if isinstance(raw_params, dict) else {}
    if request_id is None:
        return
    if method == "initialize":
        result: object = {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {"listChanged": True}},
            "serverInfo": {"name": "fake-stdio", "version": "1"},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {"name": n, "description": n, "inputSchema": {"type": "object", "properties": {}}}
                for n in ("fast", "slow", "echo", "die", "env")
            ]
        }
    elif method == "tools/call":
        name = str(params["name"])
        raw_args = params.get("arguments")
        args: dict[str, object] = raw_args if isinstance(raw_args, dict) else {}
        if name == "die" and "die_on_call" in MODES:
            os._exit(3)
        if name == "slow":
            time.sleep(0.3)
        if name == "env":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": os.environ.get(str(args["name"]), "<unset>"),
                            }
                        ]
                    },
                }
            )
            return
        result = {"content": [{"type": "text", "text": f"{name}:{json.dumps(args)}"}]}
    elif method == "ping":
        result = {}
    else:
        send({"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "nope"}})
        return
    send({"jsonrpc": "2.0", "id": request_id, "result": result})


def main() -> None:
    if "banner" in MODES:
        print("starting fake server (not JSON)", flush=True)
    if "stderr_flood" in MODES:
        sys.stderr.write("x" * 300_000 + "\n")
        sys.stderr.flush()
    for line in sys.stdin:
        line = line.strip()
        if line:
            threading.Thread(target=handle, args=(json.loads(line),), daemon=True).start()


if __name__ == "__main__":
    main()
