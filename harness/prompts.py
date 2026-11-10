"""Prompt protocols. The default, qwen_eval, copies Qwen's own EvalPlus setup (docs/refs/qwen_eval_protocol.md),
so our 16-bit and Q8 numbers can be checked against the published ones.

A protocol renders the full chat text, including the start of the assistant turn. The orchestrator tokenizes it
once and sends the same ids to every backend.

Prompt ablation (docs/learn/harness_evaluation.md section 10): each variant changes one thing.
  qwen_eval   zero-shot; the answer is pre-filled with ```python, so the model writes code from its first token
  fewshot3    qwen_eval + 3 solved examples as earlier chat turns (harness/fewshot.py); same pre-fill and stops
  free_zero   qwen_eval without the pre-fill: the model answers freely, the code is the last python block
  cot         free_zero + a zero-shot chain-of-thought instruction (explain the approach, then the code)
free_zero vs qwen_eval measures the pre-fill, cot vs free_zero the reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from harness import fewshot

DEFAULT = "qwen_eval"
QWEN_SYSTEM = "You are an intelligent programming assistant to produce Python algorithmic solutions"
QWEN_ASK = "Can you complete the following Python function?"

# Qwen's EOS list (model.py) plus "\n```" (ChatML class). The model's own EOS tokens are passed as ids.
EOS_STOPS = ("<|endoftext|>", "<|endofmask|>", "</s>")
QWEN_STOPS = EOS_STOPS + ("\nif __name__", "\ndef main(", "\nprint(", "\n#", "\n```")
# Kojima et al. (NeurIPS 2022) zero-shot CoT trigger, plus where to put the code so it can be found.
COT_INSTRUCTION = ("Let's think step by step. First explain your approach, then write the complete function "
                   "in one ```python code block.")


@dataclass(frozen=True)
class PromptProtocol:
    name: str
    response_prefix: str
    stops: tuple[str, ...]
    max_new_tokens: int = 2048
    ctx: int = 4096
    code_rule: str = "qwen"           # qwen: text before the first ``` ; last_block: last python block of a free answer
    source: str = ""
    notes: list[str] = field(default_factory=list)

    def render(self, task_prompt: str, dataset: str = "humaneval") -> str:
        raise NotImplementedError


def _user(task_prompt: str, extra: str = "") -> str:
    return f"<|im_start|>user\n{QWEN_ASK}\n```python\n{task_prompt.strip()}\n```\n{extra}<|im_end|>\n"


@dataclass(frozen=True)
class QwenEval(PromptProtocol):
    def render(self, task_prompt: str, dataset: str = "humaneval") -> str:
        return (f"<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n" + _user(task_prompt) +
                f"<|im_start|>assistant\n{self.response_prefix}")


@dataclass(frozen=True)
class FewShot(PromptProtocol):
    """The solved examples come as earlier user/assistant turns, in the format of the task's own benchmark."""
    def render(self, task_prompt: str, dataset: str = "humaneval") -> str:
        shots = ""
        for ex in fewshot.EXAMPLES:
            prompt, answer = fewshot.pair(ex, dataset)
            shots += _user(prompt) + f"<|im_start|>assistant\n```python\n{answer.strip()}\n```<|im_end|>\n"
        return (f"<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n" + shots + _user(task_prompt) +
                f"<|im_start|>assistant\n{self.response_prefix}")


@dataclass(frozen=True)
class FreeAnswer(PromptProtocol):
    """No pre-fill; `instruction` (empty for free_zero) goes after the task in the user turn."""
    instruction: str = ""

    def render(self, task_prompt: str, dataset: str = "humaneval") -> str:
        extra = f"{self.instruction}\n" if self.instruction else ""
        return (f"<|im_start|>system\n{QWEN_SYSTEM}<|im_end|>\n" + _user(task_prompt, extra) +
                "<|im_start|>assistant\n")


QWEN_SOURCE = "QwenLM/Qwen2.5-Coder qwencoder-eval/instruct/eval_plus/model.py @ 33bc6aa"
PROTOCOLS: dict[str, PromptProtocol] = {
    "qwen_eval": QwenEval(
        name="qwen_eval",
        response_prefix="```python\n",
        stops=QWEN_STOPS,
        source=QWEN_SOURCE,
        notes=["Qwen caps prompt + output at 1536 tokens (max_model_len); we use context 4096"],
    ),
    "fewshot3": FewShot(
        name="fewshot3",
        response_prefix="```python\n",
        stops=QWEN_STOPS,
        source=f"{QWEN_SOURCE} + 3 handwritten solved examples (harness/fewshot.py)",
        notes=["few-shot prompting: Brown et al., NeurIPS 2020"],
    ),
    "free_zero": FreeAnswer(
        name="free_zero",
        response_prefix="",
        stops=EOS_STOPS,
        code_rule="last_block",
        source=f"{QWEN_SOURCE} without the ```python pre-fill",
        notes=["control for cot: same answer format and code extraction, no reasoning instruction"],
    ),
    "cot": FreeAnswer(
        name="cot",
        response_prefix="",
        stops=EOS_STOPS,
        code_rule="last_block",
        instruction=COT_INSTRUCTION,
        source=f"{QWEN_SOURCE} without the pre-fill, + zero-shot CoT instruction",
        notes=["zero-shot CoT: Kojima et al., NeurIPS 2022; CoT: Wei et al., NeurIPS 2022"],
    ),
}


def get(name: str) -> PromptProtocol:
    try:
        return PROTOCOLS[name]
    except KeyError:
        raise ValueError(f"unknown prompt protocol {name!r}; known: {sorted(PROTOCOLS)}") from None
