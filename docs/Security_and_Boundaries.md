# Security, Adversarial Boundaries & Benchmark Integrity

- **Sandboxed Math (`math_tool.py`):** Whitelisted Python `ast` walker over SymPy with strict input length and exponent bounds?zero `eval()` or `exec()`.
- **Entity-Guarded Semantic Cache (`gateway/`):** Requires both embedding similarity and entity/numeric token agreement before returning `0`-hop cached answers, preventing cross-device cache collisions (e.g., `Lumora-7` vs. `Lumora-9`).
- **Corrective RAG & Bounded Escalation (`crag.py`, `gate.py`):** Grades Qdrant hybrid chunks `Correct`, `Ambiguous`, or `Incorrect`; refuses to guess on `Incorrect` and caps escalation at `max_hops = 2`.
- **Unbiased LinUCB Credit Assignment (`bandit.py`):** Attributes reward and real USD cost strictly to the hop-1 tier when hop-2 escalation occurs.
- **Locked Evaluations (`eval/locks.json`):** Pins SHA-256 hashes for `eval/calibration.jsonl` (`40` queries) and `eval/test.jsonl` (`120` queries), audited via `eval/check_gold.py` and `eval/check_readme.py`.
