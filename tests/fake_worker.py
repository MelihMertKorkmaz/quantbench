"""Fake backend for orchestrator tests: no model, canned answers. Run as python -m tests.fake_worker <job.json>."""
import sys

from harness import tasks
from harness.runners.base import Runner, serve

ANSWERS = {
    "HumanEval/0": "def has_close_elements(numbers, threshold):\n    return False\n```",
    "HumanEval/1": "def separate_paren_groups(s):\n" + "    x = 1\n" * 400,     # repetition loop, hits the limit
}


class FakeRunner(Runner):
    name = "fake"

    def load(self, model_path, options):
        self.max_seen = 0
        return {"fake": True}

    def generate(self, prompt_ids, max_new_tokens, stops, eos_ids, grammar=None):
        tid = tasks.decode(prompt_ids)  # the prompt text identifies the task
        if "FAIL_PLEASE" in tid:
            raise RuntimeError("fake backend failure")
        key = next((k for k in ANSWERS if f"def {ANSWERS[k].split('(')[0][4:]}" in tid), None)
        text = ANSWERS.get(key, "import os\nos.system('id')\n```")
        ids = tasks.encode(text)[:max_new_tokens]
        hint = "length" if len(ids) >= max_new_tokens else "stop"
        return {"token_ids": ids, "stop_hint": hint, "n_tokens": len(ids), "ttft_ms": 1.0, "decode_tps": 100.0}

    def unload(self):
        pass


if __name__ == "__main__":
    serve(FakeRunner(), sys.argv[1])
