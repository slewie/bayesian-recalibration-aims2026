"""Query zero-shot FP8 p0 log-probabilities via OpenRouter for `evidence/prepared.json`.

Requires `OPENROUTER_API_KEY` in the environment (or `.env`) and a rebuilt
`evidence/prepared.json` from `pipeline/rebuild_panel.py`.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen_api_client import Client, atomic  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "evidence" / "prepared.json")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "forecasts.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "openrouter_p0")
    parser.add_argument("--limit", type=float, default=0.90, help="Hard spend cap in USD (<= 0.90)")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    data = json.loads(args.prepared.read_text(encoding="utf-8"))
    values = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    client = Client(args.run_dir, limit=args.limit)
    print(json.dumps({"preflight": client.preflight(), "budget": client.summary()}), flush=True)

    pending_items = [(k, msg) for k, msg in sorted(data["jobs"].items()) if k not in values]
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(client.forecast, msg): k for k, msg in pending_items}
            for fut in as_completed(futs):
                values[futs[fut]] = fut.result()["probability"]
                if len(values) % 20 == 0:
                    atomic(args.output, values)
                    print(json.dumps({"completed": len(values), "total": len(data["jobs"]), "budget": client.summary()}), flush=True)
    finally:
        atomic(args.output, values)
    print(json.dumps({"completed": len(values), "total": len(data["jobs"]), "budget": client.summary()}), flush=True)


if __name__ == "__main__":
    main()
