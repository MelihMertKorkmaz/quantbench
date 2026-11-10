#!/usr/bin/env bash
# Mutation testing of the metric, statistics and AST filter code. Settings: [tool.mutmut] in pyproject.toml.
# Usage (repo root): scripts/mutation.sh    (CPU only, about 5 s; scratch copy in mutants/, not committed)
# Output: results/mutation/mutmut_results.txt (one line per mutant) and the counts per module on stdout.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf mutants
.venv/bin/mutmut run > /dev/null
.venv/bin/mutmut results --all true > results/mutation/mutmut_results.txt
sed -E 's/^ *harness\.(guard\.)?([a-z_]+)\..*: (.*)$/\2 \3/' results/mutation/mutmut_results.txt | sort | uniq -c
