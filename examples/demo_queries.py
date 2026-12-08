"""Run 4 canonical NeuroRoute queries against the live EC2 API."""
from __future__ import annotations
import json, sys, urllib.request

API = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "https://16-178-140-247.sslip.io"
QUERIES = [
    ("Symbolic Math", "Solve for x: 3*x + 7 = 28"),
    ("Factual QA", "What is the default port number for HTTPS traffic?"),
    ("Multi-Hop CRAG", "What is the Lumora-7 peak luminance, and how long can its battery run before thermal throttling?"),
    ("Repeat Cache Hit", "What is the default port number for HTTPS traffic?"),
]

def main() -> None:
    health = json.loads(urllib.request.urlopen(f"{API}/v1/health", timeout=20).read())
    print(f"Connected: {health.get('service')} | providers={health.get('providers')}\n")
    for label, q in QUERIES:
        req = urllib.request.Request(
            f"{API}/v1/infer",
            data=json.dumps({"query": q, "preset": "balanced", "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req, timeout=45).read())
        t = res.get("telemetry", {})
        print(f"{label:<18} | hops={res.get('hops_used')} | cache={str(res.get('cache_hit')):<5} | {t.get('total_latency_ms', 0):>7.1f} ms | ${t.get('cost_usd', 0):.6f}")

if __name__ == "__main__":
    main()
