"""One command: load a model, run the benchmark on the test data, save metrics and plots automatically.

  .venv/bin/python run_test.py --quick                 3B Q4_K_M (llama.cpp), first 20 HumanEval+ and 20
                                                       BigCodeBench-Hard tasks, ~4 min
  .venv/bin/python run_test.py --config configs/eval/qwc7b.yaml [--only NAME ...] [--datasets humaneval]

Every step is the real pipeline: prompt protocol, generation, AST + OPA guard, EvalPlus in the Docker sandbox,
failure taxonomy, metrics (results/.../metrics/*.json), summary CSV and figures.
Checks first that the tools it needs are there, and builds the sandbox image offline if it is missing.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUICK_CONFIG = ROOT / "configs" / "eval" / "quick.yaml"
QUICK_MODEL = "qwc3b-gguf-Q4_K_M-nocal"


def preflight() -> None:
    from harness.guard import opa
    from harness.sandbox import bigcodebench as bcb_sandbox
    from harness.sandbox import evalplus as sandbox

    if shutil.which("docker") is None:
        raise SystemExit("docker is not installed (the sandbox needs it)")
    opa.opa_binary()
    try:
        sandbox.check_image()
    except RuntimeError:
        print(f"building the sandbox image {sandbox.IMAGE} (offline, from the pinned base) ...", flush=True)
        subprocess.run(["docker", "build", "-q", "-t", sandbox.IMAGE, str(ROOT / "harness" / "sandbox")], check=True)
        sandbox.check_image()
    if not (bcb_sandbox.SCORER / "evaluate.py").exists():
        print("fetching Qwen's BigCodeBench scorer (pinned, SHA256-checked) ...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_third_party.py")], check=True)
    if subprocess.run(["docker", "image", "inspect", bcb_sandbox.IMAGE], capture_output=True).returncode != 0:
        print(f"pulling {bcb_sandbox.IMAGE} (about 2.7 GB) ...", flush=True)
        subprocess.run(["docker", "pull", bcb_sandbox.IMAGE], check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small model, 20 HumanEval+ and 20 BigCodeBench-Hard tasks")
    ap.add_argument("--config", help="configs/eval/*.yaml")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--datasets", nargs="+", help="default: each config's suite")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--results", default=None, help="default: results/ (results/quick/ with --quick)")
    a = ap.parse_args(argv)
    if not a.quick and not a.config:
        ap.error("give --quick or --config")
    from harness import bench, report

    preflight()
    if a.quick:
        config, only, datasets, limit = QUICK_CONFIG, [QUICK_MODEL], ["humaneval", "bcb_hard"], a.limit or 20
        results = Path(a.results or ROOT / "results" / "quick")
    else:
        config, only, datasets, limit = Path(a.config), a.only, a.datasets, a.limit
        results = Path(a.results or ROOT / "results")
    args = ["run", str(config), "--results", str(results)] + (["--datasets", *datasets] if datasets else [])
    if only:
        args += ["--only", *only]
    if limit:
        args += ["--limit", str(limit)]
    bench.main(args)
    report.main(["--results", str(results), "--figures", str(results / "figures")])
    print(f"\nmetrics: {results / 'metrics'}\nsummary: {results}/summary-primary-sanitized.csv\n"
          f"figures: {results / 'figures'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
