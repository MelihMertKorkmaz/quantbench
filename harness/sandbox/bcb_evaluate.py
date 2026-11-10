"""Run Qwen's BigCodeBench evaluate.py unchanged, inside the sandbox container (mounted read-only at /opt/qb).

Only difference: Qwen's watchdog thread (`stucking_checker`, warns when nothing finished for 30 s) is started as a
daemon. As a non-daemon it keeps every run alive up to 30 s after the results are written (one task: 33 s instead
of 4). Scoring is untouched: the thread only prints warnings.
  python3 /opt/qb/bcb_evaluate.py <evaluate.py arguments>      (cwd /qb, Qwen's scorer)
"""
import runpy
import sys
import threading

_init = threading.Thread.__init__


def _init_daemon_watchdog(self, *args, **kwargs):
    """The original class keeps its identity (stdlib subclasses such as Timer call Thread.__init__ directly)."""
    _init(self, *args, **kwargs)
    if getattr(kwargs.get("target"), "__name__", "") == "stucking_checker":
        self.daemon = True


threading.Thread.__init__ = _init_daemon_watchdog
sys.path.insert(0, "/qb")
sys.argv = ["/qb/evaluate.py", *sys.argv[1:]]
runpy.run_path("/qb/evaluate.py", run_name="__main__")
