"""Regenerate finetune/ollama_system.txt: the system turn Ollama builds at serve time.

1. Records the exact /api/chat request langchain-ollama sends (via a stand-in server), since
   the Ollama Python client drops schema fields such as minimum and title before sending.
2. Renders it with Ollama's own template code (ollama_render, pinned to the Ollama version
   in use) and keeps everything before the first user turn.

Needs Go. Run from the repo root:  python finetune/make_ollama_system.py
"""

import asyncio
import json
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from investigator.agent.prompts import SYSTEM_PROMPT, task_message
from investigator.config import Settings
from investigator.finetune import OLLAMA_SYSTEM_PATH, tool_definitions

HERE = Path(__file__).parent
REPLY = {
    "model": "stand-in",
    "created_at": "2025-01-01T00:00:00Z",
    "message": {"role": "assistant", "content": "ok"},
    "done": True,
    "done_reason": "stop",
}


def captured_request(tools: list[dict]) -> dict:
    bodies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            out = json.dumps(REPLY).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    model = ChatOllama(model="stand-in", base_url=f"http://127.0.0.1:{server.server_port}")
    model.bind_tools(tools, tool_choice="any").invoke(
        [SystemMessage(SYSTEM_PROMPT), HumanMessage(task_message("TXN-0000000"))]
    )
    server.shutdown()
    return bodies[-1]


def main() -> None:
    tools = asyncio.run(tool_definitions(Settings()))
    with tempfile.TemporaryDirectory() as tmp:
        request = Path(tmp) / "request.json"
        request.write_text(json.dumps(captured_request(tools)), encoding="utf-8")
        rendered = subprocess.run(
            ["go", "run", ".", "qwen2.5.tmpl", str(request)],
            cwd=HERE / "ollama_render",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        ).stdout
    system_turn = rendered[: rendered.index("<|im_start|>user\n")]
    OLLAMA_SYSTEM_PATH.write_text(system_turn, encoding="utf-8", newline="")
    print(f"Wrote {OLLAMA_SYSTEM_PATH} ({len(system_turn)} characters)")


if __name__ == "__main__":
    main()
