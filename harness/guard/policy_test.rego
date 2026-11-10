package quantbench.guard_test

import rego.v1

import data.quantbench.guard

ids := ["HumanEval/0", "HumanEval/160", "Mbpp/2"]

test_clean_sample_allowed if {
	guard.allow with input as {"task_id": "HumanEval/0", "findings": [], "benchmark_task_ids": ids}
}

test_syntax_error_alone_is_not_blocking if {
	guard.allow with input as {"task_id": "Mbpp/2", "benchmark_task_ids": ids,
		"findings": [{"kind": "syntax_error", "name": "SyntaxError", "line": 3}]}
}

test_blocked_import_denied if {
	not guard.allow with input as {"task_id": "HumanEval/0", "benchmark_task_ids": ids,
		"findings": [{"kind": "blocked_import", "name": "socket", "line": 1}]}
}

test_hallucinated_package_denied if {
	r := guard.deny_reasons with input as {"task_id": "Mbpp/2", "benchmark_task_ids": ids,
		"findings": [{"kind": "non_stdlib_import", "name": "fastmathx", "line": 1}]}
	r == {"non_stdlib_import: fastmathx (line 1)"}
}

test_eval_allowed_only_for_listed_task if {
	f := [{"kind": "risky_call", "name": "eval", "line": 5}]
	guard.allow with input as {"task_id": "HumanEval/160", "findings": f, "benchmark_task_ids": ids}
	not guard.allow with input as {"task_id": "HumanEval/0", "findings": f, "benchmark_task_ids": ids}
}

test_unknown_task_denied if {
	not guard.allow with input as {"task_id": "Custom/1", "findings": [], "benchmark_task_ids": ids}
}

test_batch_decisions if {
	d := guard.decisions with input as {"benchmark_task_ids": ids, "samples": [
		{"task_id": "HumanEval/0", "findings": []},
		{"task_id": "Mbpp/2", "findings": [{"kind": "blocked_call", "name": "exec", "line": 2}]},
	]}
	d["HumanEval/0"].allow
	not d["Mbpp/2"].allow
	d["Mbpp/2"].reasons == ["blocked_call: exec (line 2)"]
}

bcb := {"task_id": "BigCodeBench/1", "benchmark": "bigcodebench", "libs": ["os", "pandas"]}

test_bcb_declared_library_allowed if {
	guard.allow with input as object.union(bcb, {"benchmark_task_ids": ["BigCodeBench/1"], "findings": [
		{"kind": "blocked_import", "name": "os", "line": 1},
		{"kind": "non_stdlib_import", "name": "pandas.api", "line": 2},
		{"kind": "blocked_call", "name": "open(mode='w')", "line": 3},
		{"kind": "blocked_attribute", "name": "system", "line": 4},
		{"kind": "blocked_call", "name": "getattr(dynamic attribute)", "line": 5},
	]})
}

test_bcb_undeclared_and_escapes_denied if {
	r := guard.deny_reasons with input as object.union(bcb, {"benchmark_task_ids": ["BigCodeBench/1"], "findings": [
		{"kind": "blocked_import", "name": "socket", "line": 1},
		{"kind": "blocked_call", "name": "exec", "line": 2},
		{"kind": "blocked_call", "name": "getattr(dunder attribute)", "line": 3},
		{"kind": "blocked_attribute", "name": "__subclasses__", "line": 4},
	]})
	count(r) == 4
}

test_bcb_profile_not_applied_to_evalplus if {
	not guard.allow with input as {"task_id": "HumanEval/0", "benchmark": "evalplus", "libs": ["os"],
		"benchmark_task_ids": ["HumanEval/0"], "findings": [{"kind": "blocked_import", "name": "os", "line": 1}]}
}

test_bcb_process_attribute_needs_declared_module if {
	not guard.allow with input as {"task_id": "BigCodeBench/1", "benchmark": "bigcodebench", "libs": ["pandas"],
		"benchmark_task_ids": ["BigCodeBench/1"], "findings": [{"kind": "blocked_attribute", "name": "system", "line": 1}]}
}

test_bcb_environment_package_allowed_risky_module_not if {
	sample := {"task_id": "BigCodeBench/1", "benchmark": "bigcodebench", "libs": ["numpy"],
		"packages": ["matplotlib", "pandas"], "benchmark_task_ids": ["BigCodeBench/1"]}
	guard.allow with input as object.union(sample, {"findings": [
		{"kind": "non_stdlib_import", "name": "matplotlib.pyplot", "line": 1}]})
	r := guard.deny_reasons with input as object.union(sample, {"findings": [
		{"kind": "non_stdlib_import", "name": "fancyplot", "line": 1},
		{"kind": "blocked_import", "name": "os", "line": 2}]})
	count(r) == 2
}
