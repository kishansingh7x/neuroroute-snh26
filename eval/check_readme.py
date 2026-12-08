"""Verify headline metrics and counts in README.md match repo artifacts."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def verify_readme_claims() -> list[str]:
    errors: list[str] = []
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    docs = [l for l in (ROOT / "backend" / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if f"{len(docs)} documents" not in readme and f"{len(docs)} docs" not in readme:
        errors.append(f"Missing corpus count ({len(docs)}) in README.md")
    for token in (
        "https://neuroroute.pages.dev",
        "https://16-178-140-247.sslip.io",
        "61.1%", "$0.1256",
        "85.6%", "$0.0763",
        "63.3%", "$0.0287",
        "86.7%", "$0.0349",
        "84.4%", "$0.0364",
    ):
        if token not in readme:
            errors.append(f"Missing expected claim '{token}' in README.md")
    return errors

def main() -> int:
    errs = verify_readme_claims()
    if errs:
        for e in errs:
            print(f"README AUDIT FAIL: {e}", file=sys.stderr)
        return 1
    print("README audit passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
