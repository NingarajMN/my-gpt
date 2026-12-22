"""20-task Python coding benchmark (AST syntax % + subprocess unit-test pass@1 %).

Evaluates any MyGPT checkpoint in either `autocomplete` (base model) or `chat` (SFT)
mode, or runs `--check-reference` locally to validate the benchmark suite itself.

Examples:
    # Verify benchmark tasks locally (no GPU or torch needed):
    python scripts/eval_code.py --check-reference

    # Evaluate base 88M Code-GPT:
    python scripts/eval_code.py --checkpoint runs/code_88m/best.pt --tokenizer data/python_codes_16k/tokenizer.json --mode autocomplete --out results_base.json

    # Evaluate SFT 88M Code-GPT:
    python scripts/eval_code.py --checkpoint runs/code_88m_sft/best.pt --tokenizer data/python_codes_16k/tokenizer.json --mode chat --out results_sft.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class CodeTask:
    name: str
    instruction: str
    signature: str
    tests: str
    reference: str


TASKS: List[CodeTask] = [
    CodeTask(
        name="reverse_string",
        instruction="Write a Python function `reverse_string(s)` that returns the reversed string.",
        signature="def reverse_string(s):\n",
        tests="assert reverse_string('hello') == 'olleh'\nassert reverse_string('') == ''\nassert reverse_string('abc') == 'cba'\n",
        reference="def reverse_string(s):\n    return s[::-1]\n",
    ),
    CodeTask(
        name="is_palindrome",
        instruction="Write a Python function `is_palindrome(s)` that returns True if string s reads the same forwards and backwards (case-insensitive).",
        signature="def is_palindrome(s):\n",
        tests="assert is_palindrome('racecar') is True\nassert is_palindrome('Level') is True\nassert is_palindrome('hello') is False\n",
        reference="def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]\n",
    ),
    CodeTask(
        name="is_prime",
        instruction="Write a Python function `is_prime(n)` that returns True if integer n is prime and False otherwise.",
        signature="def is_prime(n):\n",
        tests="assert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(1) is False\nassert is_prime(15) is False\n",
        reference="def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n",
    ),
    CodeTask(
        name="factorial",
        instruction="Write a Python function `factorial(n)` that returns n! for non-negative integer n.",
        signature="def factorial(n):\n",
        tests="assert factorial(0) == 1\nassert factorial(1) == 1\nassert factorial(5) == 120\n",
        reference="def factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n",
    ),
    CodeTask(
        name="fibonacci",
        instruction="Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number with fibonacci(0)=0 and fibonacci(1)=1.",
        signature="def fibonacci(n):\n",
        tests="assert fibonacci(0) == 0\nassert fibonacci(1) == 1\nassert fibonacci(7) == 13\n",
        reference="def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    ),
    CodeTask(
        name="sum_list",
        instruction="Write a Python function `sum_list(nums)` that returns the sum of all numbers in a list.",
        signature="def sum_list(nums):\n",
        tests="assert sum_list([1, 2, 3, 4]) == 10\nassert sum_list([]) == 0\nassert sum_list([-2, 5]) == 3\n",
        reference="def sum_list(nums):\n    total = 0\n    for x in nums:\n        total += x\n    return total\n",
    ),
    CodeTask(
        name="count_vowels",
        instruction="Write a Python function `count_vowels(s)` that counts the vowels (a, e, i, o, u, case-insensitive) in s.",
        signature="def count_vowels(s):\n",
        tests="assert count_vowels('Hello World') == 3\nassert count_vowels('xyz') == 0\nassert count_vowels('AEIOU') == 5\n",
        reference="def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n",
    ),
    CodeTask(
        name="max_in_list",
        instruction="Write a Python function `max_in_list(nums)` that returns the largest number in a non-empty list.",
        signature="def max_in_list(nums):\n",
        tests="assert max_in_list([3, 1, 9, 2]) == 9\nassert max_in_list([-5, -1, -10]) == -1\n",
        reference="def max_in_list(nums):\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best\n",
    ),
    CodeTask(
        name="remove_duplicates",
        instruction="Write a Python function `remove_duplicates(items)` that returns a new list with duplicates removed while preserving order.",
        signature="def remove_duplicates(items):\n",
        tests="assert remove_duplicates([1, 2, 2, 3, 1]) == [1, 2, 3]\nassert remove_duplicates([]) == []\n",
        reference="def remove_duplicates(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
    ),
    CodeTask(
        name="is_even",
        instruction="Write a Python function `is_even(n)` that returns True if integer n is even and False otherwise.",
        signature="def is_even(n):\n",
        tests="assert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True\n",
        reference="def is_even(n):\n    return n % 2 == 0\n",
    ),
    CodeTask(
        name="celsius_to_fahrenheit",
        instruction="Write a Python function `celsius_to_fahrenheit(c)` that converts Celsius to Fahrenheit.",
        signature="def celsius_to_fahrenheit(c):\n",
        tests="assert abs(celsius_to_fahrenheit(0) - 32.0) < 1e-6\nassert abs(celsius_to_fahrenheit(100) - 212.0) < 1e-6\n",
        reference="def celsius_to_fahrenheit(c):\n    return (c * 9 / 5) + 32\n",
    ),
    CodeTask(
        name="count_words",
        instruction="Write a Python function `count_words(text)` that returns the number of whitespace-separated words in text.",
        signature="def count_words(text):\n",
        tests="assert count_words('hello world from python') == 4\nassert count_words('   ') == 0\n",
        reference="def count_words(text):\n    return len(text.split())\n",
    ),
    CodeTask(
        name="flatten_list",
        instruction="Write a Python function `flatten_list(nested)` that flattens a 2D list of lists into a single 1D list.",
        signature="def flatten_list(nested):\n",
        tests="assert flatten_list([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]\nassert flatten_list([]) == []\n",
        reference="def flatten_list(nested):\n    return [x for sub in nested for x in sub]\n",
    ),
    CodeTask(
        name="second_largest",
        instruction="Write a Python function `second_largest(nums)` that returns the second largest unique number in a list.",
        signature="def second_largest(nums):\n",
        tests="assert second_largest([10, 20, 4, 45, 99]) == 45\nassert second_largest([5, 5, 3]) == 3\n",
        reference="def second_largest(nums):\n    uniq = sorted(set(nums))\n    return uniq[-2]\n",
    ),
    CodeTask(
        name="gcd",
        instruction="Write a Python function `gcd(a, b)` that returns the greatest common divisor of two positive integers.",
        signature="def gcd(a, b):\n",
        tests="assert gcd(48, 18) == 6\nassert gcd(7, 13) == 1\n",
        reference="def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
    ),
    CodeTask(
        name="is_anagram",
        instruction="Write a Python function `is_anagram(a, b)` that returns True if strings a and b are anagrams (case-insensitive, ignoring spaces).",
        signature="def is_anagram(a, b):\n",
        tests="assert is_anagram('listen', 'silent') is True\nassert is_anagram('Dormitory', 'Dirty room') is True\nassert is_anagram('cat', 'dog') is False\n",
        reference="def is_anagram(a, b):\n    clean = lambda s: sorted(s.replace(' ', '').lower())\n    return clean(a) == clean(b)\n",
    ),
    CodeTask(
        name="capitalize_words",
        instruction="Write a Python function `capitalize_words(s)` that capitalizes the first letter of each word.",
        signature="def capitalize_words(s):\n",
        tests="assert capitalize_words('hello world') == 'Hello World'\nassert capitalize_words('python gpt') == 'Python Gpt'\n",
        reference="def capitalize_words(s):\n    return ' '.join(w.capitalize() for w in s.split())\n",
    ),
    CodeTask(
        name="merge_sorted",
        instruction="Write a Python function `merge_sorted(a, b)` that merges two sorted lists into one sorted list.",
        signature="def merge_sorted(a, b):\n",
        tests="assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]\nassert merge_sorted([], [1, 2]) == [1, 2]\n",
        reference="def merge_sorted(a, b):\n    return sorted(a + b)\n",
    ),
    CodeTask(
        name="fizzbuzz",
        instruction="Write a Python function `fizzbuzz(n)` that returns 'FizzBuzz' if n divisible by 15, 'Fizz' if by 3, 'Buzz' if by 5, else str(n).",
        signature="def fizzbuzz(n):\n",
        tests="assert fizzbuzz(15) == 'FizzBuzz'\nassert fizzbuzz(9) == 'Fizz'\nassert fizzbuzz(10) == 'Buzz'\nassert fizzbuzz(7) == '7'\n",
        reference="def fizzbuzz(n):\n    if n % 15 == 0:\n        return 'FizzBuzz'\n    if n % 3 == 0:\n        return 'Fizz'\n    if n % 5 == 0:\n        return 'Buzz'\n    return str(n)\n",
    ),
    CodeTask(
        name="binary_search",
        instruction="Write a Python function `binary_search(arr, target)` that returns the index of target in sorted list arr, or -1 if not found.",
        signature="def binary_search(arr, target):\n",
        tests="assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 4) == -1\n",
        reference="def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    ),
]


def extract_python_code(raw: str, signature: Optional[str] = None) -> str:
    """Extract Python code from markdown fences or stop at the end of the first function."""
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    code = fenced.group(1) if fenced else raw

    if signature is not None and signature.strip() not in code:
        code = signature + code

    # Keep only up to the end of the target function block if trailing prose appears
    lines = code.splitlines()
    kept: List[str] = []
    in_def = False
    for line in lines:
        if line.startswith("def "):
            if in_def:
                break
            in_def = True
            kept.append(line)
        elif in_def:
            if line.strip() == "" or line.startswith((" ", "\t")):
                kept.append(line)
            else:
                break
        else:
            if line.startswith(("import ", "from ")):
                kept.append(line)
    return "\n".join(kept).strip() + "\n" if kept else code.strip() + "\n"


def check_syntax(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def run_unit_tests(code: str, tests: str, timeout_sec: float = 2.0) -> tuple[bool, str]:
    """Execute candidate code + assertions in an isolated subprocess with a hard timeout."""
    script = f"{code}\n\n{tests}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            return True, "ok"
        return False, (proc.stderr or proc.stdout).strip()[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        tmp_path.unlink(missing_ok=True)


def evaluate_reference_suite() -> dict:
    syntax_ok = 0
    passed = 0
    details = []
    for task in TASKS:
        syn = check_syntax(task.reference)
        ok, err = run_unit_tests(task.reference, task.tests) if syn else (False, "syntax error")
        syntax_ok += int(syn)
        passed += int(ok)
        details.append({"task": task.name, "syntax_ok": syn, "passed": ok, "error": "" if ok else err})
    return {
        "total": len(TASKS),
        "syntax_valid_pct": round(100.0 * syntax_ok / len(TASKS), 1),
        "pass_at_1_pct": round(100.0 * passed / len(TASKS), 1),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a MyGPT checkpoint on 20 Python coding tasks.")
    parser.add_argument("--check-reference", action="store_true", help="Verify reference solutions pass all 20 tasks.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--mode", choices=["autocomplete", "chat"], default="autocomplete")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    if args.check_reference:
        res = evaluate_reference_suite()
        print(
            f"Reference check: {res['syntax_valid_pct']}% syntax valid | "
            f"{res['pass_at_1_pct']}% pass@1 ({len(TASKS)} tasks)"
        )
        if res["pass_at_1_pct"] < 100.0:
            sys.exit(1)
        return

    if args.checkpoint is None or args.tokenizer is None:
        parser.error("--checkpoint and --tokenizer are required unless --check-reference is set.")

    root = Path(__file__).resolve().parents[1]
    if str(root / "src") not in sys.path:
        sys.path.insert(0, str(root / "src"))

    import torch
    from my_gpt.config import GPTConfig
    from my_gpt.model import MyGPT
    from my_gpt.tokenizer import BPETokenizer

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    tokenizer = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = MyGPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    syntax_ok = 0
    passed = 0
    details = []

    for task in TASKS:
        if args.mode == "chat":
            prompt = f"<|user|>\n{task.instruction}\n<|assistant|>\n"
        else:
            prompt = f"# Task: {task.instruction}\n{task.signature}"

        prompt_ids = tokenizer.encode(prompt)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out_ids = model.generate(
            idx,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=40,
            top_p=0.95,
            eos_id=tokenizer.eos_id,
        )[0].tolist()

        raw_reply = tokenizer.decode(out_ids[len(prompt_ids) :])
        code = extract_python_code(
            raw_reply,
            signature=None if args.mode == "chat" else task.signature,
        )
        syn = check_syntax(code)
        ok, err = run_unit_tests(code, task.tests) if syn else (False, "SyntaxError")
        syntax_ok += int(syn)
        passed += int(ok)
        status = "PASS" if ok else ("SYNTAX_OK" if syn else "SYNTAX_ERR")
        print(f"  [{status:10s}] {task.name}")
        details.append({"task": task.name, "syntax_ok": syn, "passed": ok, "code": code, "error": "" if ok else err})

    summary = {
        "checkpoint": str(args.checkpoint),
        "mode": args.mode,
        "total": len(TASKS),
        "syntax_valid_pct": round(100.0 * syntax_ok / len(TASKS), 1),
        "pass_at_1_pct": round(100.0 * passed / len(TASKS), 1),
        "details": details,
    }
    print("-" * 60)
    print(
        f"Result ({args.mode}): Syntax Valid = {summary['syntax_valid_pct']}% | "
        f"Unit-Test pass@1 = {summary['pass_at_1_pct']}% ({passed}/{len(TASKS)})"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved detailed results to {args.out}")


if __name__ == "__main__":
    main()
