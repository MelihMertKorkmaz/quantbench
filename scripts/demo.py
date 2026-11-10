"""Start the demo: the API (uvicorn, 127.0.0.1:8000) and the dashboard (Streamlit, 127.0.0.1:8501).

  .venv/bin/python scripts/demo.py [--preload qwc7b-gguf-Q4_K_M-nocal]

Both bind to localhost only and work offline. Ctrl+C stops both and frees the GPU.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
API = "http://127.0.0.1:8000"


def wait_api(timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(API + "/health", timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    raise SystemExit("the API did not start; see logs/demo/api.log")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preload", help="artifact to load before the dashboard opens")
    args = ap.parse_args()
    logs = ROOT / "logs" / "demo"
    logs.mkdir(parents=True, exist_ok=True)
    api = subprocess.Popen([str(PY), "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"],
                           cwd=ROOT, stdout=open(logs / "api.log", "a"), stderr=subprocess.STDOUT)
    try:
        wait_api()
        print(f"API ready at {API} (log: logs/demo/api.log)")
        if args.preload:
            print(f"loading {args.preload} ...")
            req = urllib.request.Request(API + "/models/load", data=json.dumps({"artifact": args.preload}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=960) as r:
                print("loaded:", json.loads(r.read())["artifact"])
        print("dashboard at http://127.0.0.1:8501")
        return subprocess.call([str(PY), "-m", "streamlit", "run", "dashboard/app.py"], cwd=ROOT)
    except KeyboardInterrupt:
        return 0
    finally:
        api.terminate()                     # lifespan shutdown unloads the model and frees the GPU lock
        try:
            api.wait(timeout=90)
        except subprocess.TimeoutExpired:
            api.kill()


if __name__ == "__main__":
    sys.exit(main())
