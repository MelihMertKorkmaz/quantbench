# Sandbox image for scoring generated code: EvalPlus 0.4.0.dev2 (tree-sitter sanitizer, both dataset versions
# via override paths) plus one bug fix and one exit-delay fix. Build offline from the pinned base:
#   docker build -t quantbench/evalplus:0.4.0.dev2-qb2 harness/sandbox
# Runtime limits (no network, read-only, non-root, ...) are set by harness/sandbox/evalplus.py, not here.
FROM ganler/evalplus@sha256:26b118098bef281fe8dfe999bf05f1d5b45374b4e6c00161ec0f30592aef4740
COPY patch_evalplus.py /opt/quantbench/patch_evalplus.py
RUN python /opt/quantbench/patch_evalplus.py && rm -rf /root/.cache/pip
LABEL org.quantbench.base="ganler/evalplus@sha256:26b118098bef" \
      org.quantbench.patch="find_zero progress count (HumanEval/32); daemon stucking_checker (20 s exit wait)"
