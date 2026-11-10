"""llama.cpp backend: starts llama-server for one GGUF and sends token-id prompts to /completion. Runs in .venv.

  python -m harness.workers.llamacpp <job.json>

options: ngl (default 999 = all layers; "auto" lets llama.cpp fit the free VRAM, used for 7B BF16 offload),
         flash_attn (default "auto"), threads (default: llama.cpp's choice).
Greedy: temperature 0 (llama.cpp samples argmax), top_k 1, repeat_penalty 1.0, no prompt cache between tasks.
A task may carry a GBNF grammar (GBNF ablation); the server then only samples tokens the grammar allows.
TTFT = prompt_ms (prefill) and decode TPS = predicted_per_second, both measured by the server.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from harness.runners.base import Runner, serve

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "tools" / "llama.cpp" / "build" / "bin" / "llama-server"
STOP_HINT = {"eos": "eos", "word": "stop", "limit": "length"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaCppRunner(Runner):
    name = "llamacpp"

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.url = ""
        self.log = None

    def _get(self, path: str, timeout: float = 5) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read())

    def load(self, model_path: str, options: dict) -> dict:
        self.ignore_eos = bool(options.get("ignore_eos"))
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        cmd = [str(SERVER), "-m", model_path, "--host", "127.0.0.1", "--port", str(port),
               "-c", str(options.get("ctx", 4096)), "-np", "1", "-ngl", str(options.get("ngl", 999)),
               "-fa", str(options.get("flash_attn", "auto")), "--no-webui", "--cache-reuse", "0"]
        if options.get("threads"):
            cmd += ["-t", str(options["threads"])]
        log_path = options.get("server_log")
        self.log = open(log_path, "w") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.time() + float(options.get("load_timeout_s", 600))
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode} (log: {log_path})")
            try:
                if self._get("/health").get("status") == "ok":
                    props = self._get("/props")
                    return {"server_cmd": cmd, "n_ctx": props.get("default_generation_settings", {}).get("n_ctx"),
                            "build": props.get("build_info")}
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not become healthy")

    def generate(self, prompt_ids: list[int], max_new_tokens: int, stops: list[str], eos_ids: list[int],
                 grammar: str | None = None) -> dict:
        body = {"prompt": prompt_ids, "n_predict": max_new_tokens, "temperature": 0.0, "top_k": 1, "top_p": 1.0,
                "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                "seed": 0, "stop": stops, "cache_prompt": False, "return_tokens": True, "stream": False,
                "ignore_eos": self.ignore_eos, **({"grammar": grammar} if grammar else {})}
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            out = json.loads(r.read())
        t = out.get("timings", {})
        return {"token_ids": out.get("tokens", []), "text": out.get("content", ""),
                "stop_hint": STOP_HINT.get(out.get("stop_type"), None),
                "n_tokens": t.get("predicted_n", len(out.get("tokens", []))),
                "ttft_ms": t.get("prompt_ms"), "decode_tps": t.get("predicted_per_second")}

    def unload(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log not in (None, subprocess.DEVNULL):
            self.log.close()


if __name__ == "__main__":
    serve(LlamaCppRunner(), sys.argv[1])
