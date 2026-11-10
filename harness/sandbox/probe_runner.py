"""Runs INSIDE the sandbox container only (mounted read-only at /qb). Never import or run it on the host.

For each failing solution: call the entry point on its base inputs, in a child process with memory and time limits,
and record the first exception type (or "ok" if every call returns). The taxonomy uses it to split
runtime errors from wrong outputs; correctness itself is EvalPlus's job.
  python /qb/probe_runner.py /work/probe_in.jsonl /work/probe_out.jsonl
"""
import json
import multiprocessing as mp
import resource
import signal
import sys

PER_CALL_S = 5
PER_TASK_S = 30
MEM_BYTES = 4 * 1024 ** 3


def _alarm(signum, frame):
    raise TimeoutError("per-call time limit")


def _child(code, entry_point, inputs, q):
    resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))
    signal.signal(signal.SIGALRM, _alarm)
    try:
        ns = {}
        exec(compile(code, "<solution>", "exec"), ns)
        fn = ns[entry_point]
        for args in inputs:
            signal.alarm(PER_CALL_S)
            try:
                fn(*args)
            finally:
                signal.alarm(0)
        q.put("ok")
    except BaseException as e:  # the exception type is the result
        q.put(type(e).__name__)


def probe_one(item):
    q = mp.Queue()
    p = mp.Process(target=_child, args=(item["code"], item["entry_point"], item["inputs"], q))
    p.start()
    p.join(PER_TASK_S)
    if p.is_alive():
        p.kill()
        return "TimeoutError"
    return q.get() if not q.empty() else f"exit{p.exitcode}"


def main(src, dst):
    with open(src) as f, open(dst, "w") as out:
        for line in f:
            item = json.loads(line)
            out.write(json.dumps({"task_id": item["task_id"], "probe": probe_one(item)}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
