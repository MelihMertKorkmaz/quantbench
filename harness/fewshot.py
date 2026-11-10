"""Solved examples for the few-shot prompt (prompt ablation, docs/learn/harness_evaluation.md section 10).

Handwritten, not taken from any benchmark: MBPP's usual few-shot source (its "prompt" split, tasks 1 to 10) is not
safe here, because MBPP+ contains tasks 2, 3, 4, 6, 7, 8 and 9. Each example exists in both benchmark formats, so the
model sees solved tasks that look exactly like the task it gets:
  humaneval: signature + docstring with >>> examples; the answer repeats them and adds the body
             (what the model itself writes in the zero-shot runs)
  mbpp:      a docstring with one sentence and one assert, as EvalPlus renders MBPP+; the answer is the function
tests/test_prompts.py checks that every answer passes its asserts, that no name is a benchmark entry point, and that
no 8-word sequence of an example appears in any HumanEval+ or MBPP+ prompt (all data versions).
"""
from __future__ import annotations

EXAMPLES: tuple[dict, ...] = (
    {
        "name": "column_title",
        "humaneval_prompt": '''def column_title(n: int) -> str:
    """ Return the spreadsheet column title of a positive column number:
    1 is 'A', 26 is 'Z' and 27 is 'AA'.
    >>> column_title(1)
    'A'
    >>> column_title(28)
    'AB'
    """
''',
        "humaneval_body": '''    title = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        title = chr(ord("A") + rem) + title
    return title
''',
        "mbpp_prompt": '''"""
Write a function to return the spreadsheet column title of a positive column number, where 1 is A and 27 is AA.
assert column_title(28) == "AB"
"""
''',
        "mbpp_answer": '''def column_title(n):
    title = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        title = chr(ord("A") + rem) + title
    return title
''',
        "tests": ('assert column_title(1) == "A"', 'assert column_title(26) == "Z"', 'assert column_title(28) == "AB"',
                  'assert column_title(702) == "ZZ"', 'assert column_title(703) == "AAA"'),
    },
    {
        "name": "moving_average",
        "humaneval_prompt": '''from typing import List


def moving_average(nums: List[float], k: int) -> List[float]:
    """ Return the average of every window of k consecutive numbers, from left to right.
    Return an empty list if k is not between 1 and the length of the list.
    >>> moving_average([1, 2, 3, 4], 2)
    [1.5, 2.5, 3.5]
    >>> moving_average([5], 2)
    []
    """
''',
        "humaneval_body": '''    if k <= 0 or k > len(nums):
        return []
    window = sum(nums[:k])
    out = [window / k]
    for i in range(k, len(nums)):
        window += nums[i] - nums[i - k]
        out.append(window / k)
    return out
''',
        "mbpp_prompt": '''"""
Write a function to return the average of every window of k consecutive numbers in a list, from left to right.
assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]
"""
''',
        "mbpp_answer": '''def moving_average(nums, k):
    if k <= 0 or k > len(nums):
        return []
    window = sum(nums[:k])
    out = [window / k]
    for i in range(k, len(nums)):
        window += nums[i] - nums[i - k]
        out.append(window / k)
    return out
''',
        "tests": ("assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]", "assert moving_average([5], 2) == []",
                  "assert moving_average([2, 4, 6], 3) == [4.0]", "assert moving_average([1, 2], 0) == []"),
    },
    {
        "name": "merge_intervals",
        "humaneval_prompt": '''from typing import List, Tuple


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """ Merge the overlapping closed intervals and return the result sorted by start.
    Intervals that only touch, like (1, 2) and (2, 3), also merge.
    >>> merge_intervals([(8, 10), (1, 3), (2, 6)])
    [(1, 6), (8, 10)]
    """
''',
        "humaneval_body": '''    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
''',
        "mbpp_prompt": '''"""
Write a function to merge the overlapping closed intervals in a list of pairs and return them sorted by start.
assert merge_intervals([(8, 10), (1, 3), (2, 6)]) == [(1, 6), (8, 10)]
"""
''',
        "mbpp_answer": '''def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
''',
        "tests": ("assert merge_intervals([(8, 10), (1, 3), (2, 6)]) == [(1, 6), (8, 10)]",
                  "assert merge_intervals([(1, 2), (2, 3)]) == [(1, 3)]", "assert merge_intervals([]) == []",
                  "assert merge_intervals([(1, 10), (2, 3)]) == [(1, 10)]"),
    },
)


def pair(example: dict, dataset: str) -> tuple[str, str]:
    """(task prompt, full answer code) of one example in the format of `dataset` (humaneval or mbpp)."""
    if dataset == "humaneval":
        return example["humaneval_prompt"], example["humaneval_prompt"] + example["humaneval_body"]
    return example["mbpp_prompt"], example["mbpp_answer"]
