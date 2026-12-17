"""Check answer quality against the questions in samples/eval_questions.md.

Reads the "## Ask" section, where each line looks like:
    1. Question? -> expected answer (expected_file, where)
and for each question checks that the answer contains the expected numbers
and cites the expected file. "NOT IN DOCUMENTS" means the assistant must refuse.

Run:  .venv/bin/python scripts/evaluate.py [--model "Gemma"] [--k 5] [path/to/eval_questions.md]
      --model picks a model from config.MODEL_CHOICES by (part of) its label.

This is a quick, rough check, not a precise score. Read the answers too.
"""

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # allow "import config" from scripts/

import config
from assistant import llm
from assistant.qa import answer_question
from assistant.vector_store import VectorStore

LINE = re.compile(r"^\d+\.\s*(?P<q>.+?)\s*->\s*(?P<expected>.+)$")


def parse_ask_section(path: Path) -> list[tuple[str, str]]:
    cases, in_ask = [], False
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            in_ask = line.strip().lower() == "## ask"
        elif in_ask and (m := LINE.match(line.strip())):
            cases.append((m["q"], m["expected"]))
    return cases


def numbers(text: str) -> set[float]:
    return {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*\.?\d*", text)}


def check(answer, expected: str) -> tuple[bool, str]:
    if "NOT IN DOCUMENTS" in expected.upper():
        return (not answer.found, "refused" if not answer.found else "should have refused")
    if not answer.found:
        return False, "refused but answer exists"
    value, _, source = expected.partition("(")
    expected_file = source.split(",")[0].strip(" )")
    missing = numbers(value) - numbers(answer.text)
    cited_files = " ".join(answer.cited)
    problems = []
    if missing:
        problems.append(f"missing {sorted(missing)}")
    if expected_file and expected_file not in cited_files:
        problems.append(f"didn't cite {expected_file}")
    return (not problems, "; ".join(problems) or "ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check answers against eval_questions.md")
    parser.add_argument("path", nargs="?", type=Path, default=config.SAMPLES_DIR / "eval_questions.md")
    parser.add_argument("--model", help="part of a model label from config.MODEL_CHOICES")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks per question")
    args = parser.parse_args()
    if args.model:
        matches = [label for label in config.MODEL_CHOICES if args.model.lower() in label.lower()]
        if len(matches) != 1:
            sys.exit(f"--model must match exactly one of: {list(config.MODEL_CHOICES)}")
        llm.use(matches[0])
    print(f"Model: {llm.active().label}  ·  chunks per question: {args.k}\n")
    path = args.path
    try:
        llm.check_ready()
    except llm.LLMUnavailable as e:
        sys.exit(str(e))
    store = VectorStore()
    store.index_folder()

    passed = 0
    cases = parse_ask_section(path)
    for i, (question, expected) in enumerate(cases, start=1):
        start = time.time()
        try:
            answer = answer_question(question, store, k=args.k)
        except llm.LLMUnavailable as e:
            print(f"ERROR Q{i}: {e}")
            break
        ok, note = check(answer, expected)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  Q{i}: {question}  ({time.time() - start:.1f}s)")
        print(f"      expected: {expected}")
        print(f"      answer:   {answer.text}")
        print(f"      check:    {note}\n")
    print(f"{passed}/{len(cases)} passed")


if __name__ == "__main__":
    main()
