# Guard policy for generated code (OPA, Rego v1). Decides whether a sample may run in the sandbox.
#
# Input (one batch per config):
#   {"benchmark_task_ids": [...],                       all task ids of the pinned datasets
#    "samples": [{"task_id": "...", "findings": [...],          findings from harness/guard/ast_filter.py
#                 "benchmark": "evalplus|bigcodebench", "libs": [...], "packages": [...]}]}   optional context
# Output: data.quantbench.guard.decisions[task_id] = {"allow": bool, "reasons": [...]}
#
# Rules:
#   1. the task must belong to the benchmark (no free-form code reaches the sandbox through this path)
#   2. no blocked import, call, attribute or non-stdlib package (OWASP LLM05, LLM03)
#   3. risky calls (eval) only for tasks listed in risky_call_exceptions, each with a written reason
#   4. per-benchmark profile: BigCodeBench may use its own declared libraries (bcb_allowed below)
package quantbench.guard

import rego.v1

blocking_kinds := {"blocked_import", "blocked_call", "blocked_attribute", "non_stdlib_import"}

# HumanEval/160 (do_algebra) asks to evaluate an arithmetic expression built from given operators and operands;
# the canonical solution itself is `return eval(exp)`. Anything else that calls eval is denied.
risky_call_exceptions := {"HumanEval/160": {"eval"}}

# BigCodeBench profile: tasks are practical scripts over real libraries (files, processes, HTTP with mocks).
# Allowed there: imports of the task's own libraries (declared libs + its starter-code imports, sent as sample.libs),
# non-stdlib imports of the environment's packages (sample.packages: every library some task declares, minus the
# risky modules, so pandas or matplotlib in a task that does not declare them; still blocks hallucinated packages),
# file writes (the sandbox's work dir is a throw-away tmpfs), dynamic getattr (the subject of some tasks), and
# os/platform/subprocess process attributes when the task declares one of those modules.
# Still blocked everywhere: exec, compile, __import__, dunder access and other escapes, undeclared risky modules.
bcb_allowed(sample, f) if {
	sample.benchmark == "bigcodebench"
	f.kind in {"blocked_import", "non_stdlib_import"}
	split(trim_left(f.name, "."), ".")[0] in object.get(sample, "libs", [])
}

bcb_allowed(sample, f) if {
	sample.benchmark == "bigcodebench"
	f.kind == "non_stdlib_import"
	split(trim_left(f.name, "."), ".")[0] in object.get(sample, "packages", [])
}

bcb_allowed(sample, f) if {
	sample.benchmark == "bigcodebench"
	f.kind == "blocked_call"
	startswith(f.name, "open(mode=")
}

bcb_allowed(sample, f) if {
	sample.benchmark == "bigcodebench"
	f.kind == "blocked_call"
	f.name in {"getattr(dynamic attribute)", "hasattr(dynamic attribute)"}
}

bcb_allowed(sample, f) if {
	sample.benchmark == "bigcodebench"
	f.kind == "blocked_attribute"
	f.name in {"system", "popen"}
	some lib in object.get(sample, "libs", [])
	lib in {"os", "platform", "subprocess"}
}

reasons(sample) := {msg |
	some f in sample.findings
	f.kind in blocking_kinds
	not bcb_allowed(sample, f)
	msg := sprintf("%s: %s (line %d)", [f.kind, f.name, f.line])
} | {msg |
	some f in sample.findings
	f.kind == "risky_call"
	not f.name in object.get(risky_call_exceptions, sample.task_id, set())
	msg := sprintf("risky_call: %s (line %d) not allowed for %s", [f.name, f.line, sample.task_id])
} | {msg |
	not sample.task_id in input.benchmark_task_ids
	msg := sprintf("unknown task: %s", [sample.task_id])
}

decisions[s.task_id] := {"allow": count(r) == 0, "reasons": sort(r)} if {
	some s in input.samples
	r := reasons(s)
}

# Single-sample form (input = {"task_id", "findings", "benchmark_task_ids"}), handy for `opa eval` by hand.
default allow := false

allow if count(deny_reasons) == 0

deny_reasons := reasons(input)
