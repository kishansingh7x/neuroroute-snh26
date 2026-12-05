"""Gold-answer audit for eval/*.jsonl (read-only; never rewrites a dataset).

Checks, per row:
* math_symbolic: the gold parses, it is graded correct against itself, and when the SymPy tool can solve
  the query on its own its result must agree with the gold. Disagreements are reported for human review.
* rag_multihop: every number in the gold occurs in the supporting corpus documents, and every supporting
  doc id exists.
* factual_qa: the gold is non-empty.
* eval/locks.json: every locked dataset still has the recorded SHA-256 (LF-normalised), so the held-out
  split cannot change silently.

Exit code 1 if any problem is found, so it can gate CI.

Usage:  python -m eval.check_gold [--files eval/test.jsonl eval/calibration.jsonl]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import load_config
from backend.app.dag.math_tool import evaluate_math_query
from eval.graders import _no_thousands, grade_math

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _is_derived(value: float, nums: list[float]) -> bool:
    """Multi-hop golds may combine two corpus figures (e.g. 1184 + 1088 bytes, 3.5 km x 0.22 dB/km)."""
    for i, a in enumerate(nums):
        for b in nums[i + 1 :]:
            for cand in (a + b, abs(a - b), a * b, a * b / 1000.0):
                if abs(cand - value) <= 1e-9 * max(1.0, abs(value)):
                    return True
    return False


def check_rows(rows: list[dict], corpus: dict[str, str]) -> list[str]:
    problems: list[str] = []
    for row in rows:
        rid, domain, gold = row.get("id"), row.get("domain"), str(row.get("expected_answer", ""))
        if not gold.strip():
            problems.append(f"{rid}: empty gold")
            continue
        if domain == "math_symbolic":
            if not grade_math(gold, gold, str(row["query"])):
                problems.append(f"{rid}: gold {gold!r} is not gradable against itself")
            tool = evaluate_math_query(str(row["query"]))
            if tool.ok and tool.result is not None and not grade_math(gold, tool.result, str(row["query"])):
                problems.append(f"{rid}: SymPy tool says {tool.result!r} but gold is {gold!r}")
        elif domain == "rag_multihop":
            ids = [str(d) for d in row.get("supporting_doc_ids", [])]
            missing = [d for d in ids if d not in corpus]
            if missing:
                problems.append(f"{rid}: unknown supporting docs {missing}")
                continue
            support = _no_thousands(" ".join(corpus[d] for d in ids))
            support_nums = [float(x) for x in _NUM_RE.findall(support)]
            for n in _NUM_RE.findall(_no_thousands(gold)):
                if re.search(rf"(?<![\d.]){re.escape(n.lstrip('-'))}(?!\d)", support):
                    continue
                if _is_derived(float(n), support_nums):
                    print(f"note {rid}: gold number {n} is derived (sum/difference/product) from {ids}")
                    continue
                problems.append(f"{rid}: gold number {n!r} not found in or derivable from {ids}")
    return problems


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=[cfg.resolve_path(cfg.dataset.test_path), cfg.resolve_path(cfg.dataset.calibration_path)],
    )
    args = parser.parse_args()

    corpus_path = cfg.resolve_path(cfg.dataset.corpus_path)
    corpus: dict[str, str] = {}
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            doc = json.loads(line)
            corpus[str(doc.get("id") or doc.get("doc_id"))] = " ".join(
                str(doc.get(k, "")) for k in ("title", "text", "content")
            )

    total = 0
    problems: list[str] = []
    locks = json.loads((REPO_ROOT / "eval" / "locks.json").read_text(encoding="utf-8"))
    for rel, digest in locks["files"].items():
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if actual != digest:
            problems.append(f"{rel}: content changed but eval/locks.json was not updated (sha256 {actual[:12]})")
    for path in args.files:
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        total += len(rows)
        problems.extend(f"{path.name}:{p}" for p in check_rows(rows, corpus))

    for p in problems:
        print("PROBLEM", p)
    print(f"checked {total} rows, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
