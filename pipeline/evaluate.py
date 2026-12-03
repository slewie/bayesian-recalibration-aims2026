"""Resumable local Brier ALC evaluation on held-out public benchmarks.

Each subject/benchmark/budget checkpoint is written atomically. A rerun with the
same run directory skips completed checkpoints. Use a new run directory when
data, candidate code, or settings change.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from streaming_ingestion import AcquisitionHook  # noqa: E402

BUDGETS = (0, 1, 3, 7, 15, 31)
WEIGHTS = (0.1, 0.2, 0.2, 0.2, 0.2, 0.1)
SUBJECT_FIELDS = (
    "normalized_name", "provider", "release_date", "access_date", "harness",
    "harness_version", "reasoning_effort", "subject_features_extra",
)


def stable_hash(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def input_fingerprint(candidate: Path, data_root: Path) -> str:
    """Catch accidental source/data changes when resuming a long run."""
    digest = hashlib.sha256()
    for path in sorted(candidate.glob("*")):
        if path.is_file() and path.suffix in (".py", ".json", ".txt"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    for table_dir in sorted(data_root.glob("*/formatted_tables")):
        for name in ("items.parquet", "responses.parquet", "subjects.parquet"):
            path = table_dir / name
            if path.exists():
                stat = path.stat()
                digest.update(str(path.relative_to(data_root)).encode())
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def module_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scalar(value: object) -> str:
    return "" if value is None else str(value)


def parse_pair_caps(spec: str | None) -> dict[str, int]:
    caps = {}
    if not spec:
        return caps
    for entry in spec.split(","):
        name, value = entry.rsplit(":", 1)
        name, count = name.strip(), int(value)
        if not name or count < 1 or name in caps:
            raise ValueError("Each benchmark needs one unique positive pair cap")
        caps[name] = count
    return caps


def eligible_groups(table_dir: Path) -> list[tuple[str, str]]:
    """First pass keeps only distinct item IDs needed for eligibility."""
    distinct = defaultdict(set)
    columns = ["subject_id", "item_id", "benchmark_id", "response"]
    for batch in pq.ParquetFile(table_dir / "responses.parquet").iter_batches(
        batch_size=100_000, columns=columns
    ):
        for row in batch.to_pylist():
            if row["response"] in (0, 0.0, 1, 1.0):
                distinct[(row["subject_id"], scalar(row["benchmark_id"]))].add(row["item_id"])
    return [key for key, item_ids in distinct.items() if len(item_ids) >= 80]


def load_selected_groups(table_dir: Path, selected: set[tuple[str, str]]) -> tuple[dict, dict, dict]:
    subjects = {
        row["subject_id"]: {field: scalar(row.get(field)) for field in SUBJECT_FIELDS}
        for row in pq.read_table(table_dir / "subjects.parquet").to_pylist()
    }
    groups = defaultdict(list)
    needed_items = set()
    columns = ["subject_id", "item_id", "response_id", "benchmark_id", "interactors", "response"]
    for batch in pq.ParquetFile(table_dir / "responses.parquet").iter_batches(
        batch_size=100_000, columns=columns
    ):
        for row in batch.to_pylist():
            if row["response"] not in (0, 0.0, 1, 1.0):
                continue
            key = (row["subject_id"], scalar(row["benchmark_id"]))
            if key in selected and row["subject_id"] in subjects:
                groups[key].append(row)
                needed_items.add(row["item_id"])
    items = {}
    for batch in pq.ParquetFile(table_dir / "items.parquet").iter_batches(
        batch_size=20_000, columns=["item_id", "content", "item_features"]
    ):
        for row in batch.to_pylist():
            if row["item_id"] in needed_items:
                items[row["item_id"]] = row
    if needed_items - items.keys():
        raise ValueError(f"Missing item metadata for {len(needed_items - items.keys())} responses")
    return subjects, items, groups


def make_input(subject: dict, item: dict, benchmark_alias: str, interactors: object) -> list[dict]:
    return [dict(subject), {
        "item_content": scalar(item.get("content")),
        "item_features": scalar(item.get("item_features")),
        "interactors": scalar(interactors),
        "benchmark_id": benchmark_alias,
    }]


def validate_probability(value: object) -> float:
    probability = float(value)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError(f"Invalid probability: {value!r}")
    return probability


def prepare_model(candidate: Path, run_dir: Path, holdout: str, data_root: Path):
    model_dir = run_dir / "models" / holdout
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.py", "labeling.py"):
        source = candidate / name
        if source.exists():
            shutil.copy2(source, model_dir / name)
    if (candidate / "fit.py").exists() and not (model_dir / "priors.json").exists():
        subprocess.run([
            sys.executable, str(candidate / "fit.py"), "--data-root", str(data_root),
            "--output", str(model_dir / "priors.json"), "--exclude", holdout,
        ], check=True)
    model = module_from(model_dir / "model.py", "candidate_" + holdout)
    labeling_path = model_dir / "labeling.py"
    hook = AcquisitionHook(
        module_from(labeling_path, "labeling_" + holdout).acquisition_function
        if labeling_path.exists() else None
    )
    return model, hook


def select_pools(rows: list[dict], seed: int, group_key: str):
    by_item = defaultdict(list)
    for row in rows:
        by_item[row["item_id"]].append(row)
    item_ids = sorted(by_item, key=lambda item_id: stable_hash(seed, group_key, item_id))
    acquisition_size = (len(item_ids) + 1) // 2
    return by_item, item_ids[:acquisition_size], item_ids[acquisition_size:]


def acquisition_trajectory(model, hook, subject, items, by_item, candidates,
                           benchmark_alias: str) -> list[list]:
    acquired = []
    if hook.mode == "random":
        selected = candidates[: min(31, len(candidates))]
        for item_id in selected:
            row = sorted(by_item[item_id], key=lambda r: scalar(r["response_id"]))[0]
            acquired.append([make_input(subject, items[item_id], benchmark_alias,
                                        row["interactors"]), int(row["response"])])
        return acquired
    if hook.mode == "legacy_rank":
        ranked = []
        for position, item_id in enumerate(candidates):
            row = sorted(by_item[item_id], key=lambda r: scalar(r["response_id"]))[0]
            pair = make_input(subject, items[item_id], benchmark_alias, row["interactors"])
            ranked.append((hook(pair), position, pair, int(row["response"])))
        ranked.sort(key=lambda entry: (-entry[0], entry[1]))
        return [[pair, label] for _, _, pair, label in ranked[:31]]
    for position, item_id in enumerate(candidates):
        if len(acquired) >= 31:
            break
        row = sorted(by_item[item_id], key=lambda r: scalar(r["response_id"]))[0]
        pair = make_input(subject, items[item_id], benchmark_alias, row["interactors"])
        context = {
            "subject_id": "local_subject", "benchmark_id": benchmark_alias,
            "labels_acquired": len(acquired), "labels_remaining": 31 - len(acquired),
            "max_labels": 31, "items_remaining": len(candidates) - position,
        }
        prediction = validate_probability(model.predict(pair, acquired)) if hook.needs_prediction else None
        if hook(pair, prediction, acquired, context):
            acquired.append([pair, int(row["response"])])
    return acquired


def score_budget(model, subject, items, by_item, evaluation_ids, benchmark_alias,
                 labeled) -> tuple[float, int, int]:
    squared_error = 0.0
    response_count = 0
    calls = 0
    for item_id in evaluation_ids:
        inputs = defaultdict(list)
        for row in by_item[item_id]:
            inputs[scalar(row["interactors"])].append(int(row["response"]))
        for interactors, outcomes in inputs.items():
            pair = make_input(subject, items[item_id], benchmark_alias, interactors)
            probability = validate_probability(model.predict(pair, labeled))
            squared_error += sum((probability - value) ** 2 for value in outcomes)
            response_count += len(outcomes)
            calls += 1
    return squared_error / response_count, response_count, calls


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def evaluate(args) -> None:
    if args.global_evidence and (args.pair_start or args.pair_count):
        raise ValueError("--global-evidence requires all selected pairs in one invocation; "
                         "do not use --pair-start or --pair-count")
    run_started = time.monotonic()
    pair_caps = parse_pair_caps(args.pairs_per_benchmark)
    candidate = (ROOT / "candidates" / args.candidate).resolve()
    if not (candidate / "model.py").exists():
        raise ValueError(f"Unknown candidate: {args.candidate}")
    data_root = args.data_root.resolve()
    run_dir = args.run_dir.resolve()
    config = {
        "candidate": args.candidate, "data_root": str(data_root), "seed": args.seed,
        "benchmarks": args.benchmarks, "max_pairs_per_benchmark": args.max_pairs_per_benchmark,
        "max_eval_items_per_pair": args.max_eval_items_per_pair,
        "input_fingerprint": input_fingerprint(candidate, data_root),
        "protocol": ("local_leave_one_benchmark_out_global_evidence_v2"
                     if args.global_evidence else "local_leave_one_benchmark_out_v1"),
    }
    if pair_caps:
        config["pairs_per_benchmark"] = pair_caps
    config_path = run_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Run settings changed; choose a new --run-dir")
    else:
        atomic_json(config_path, config)
    names = args.benchmarks.split(",") if args.benchmarks else [
        p.parent.name for p in sorted(data_root.glob("*/formatted_tables"))
        if all((p / f"{name}.parquet").exists() for name in ("items", "subjects", "responses"))
    ]
    if pair_caps.keys() - set(names):
        raise ValueError(f"Unknown pair-cap benchmarks: {sorted(pair_caps.keys() - set(names))}")
    for name in names:
        table_dir = data_root / name / "formatted_tables"
        if not table_dir.exists():
            raise FileNotFoundError(table_dir)
        model, hook = prepare_model(candidate, run_dir, name, data_root)
        eligible = eligible_groups(table_dir)
        eligible.sort(key=lambda key: stable_hash(args.seed, name, key))
        cap = pair_caps.get(name, args.max_pairs_per_benchmark)
        if cap:
            eligible = eligible[:cap]
        selected = eligible[args.pair_start:args.pair_start + args.pair_count]
        if not args.pair_count:
            selected = eligible[args.pair_start:]
        print(f"{name}: {len(eligible)} eligible pairs, processing {len(selected)}", flush=True)
        if not selected:
            continue
        subjects, items, groups = load_selected_groups(table_dir, set(selected))
        contexts = []
        for group_index, (subject_id, original_benchmark_id) in enumerate(selected, 1):
            rows = groups.get((subject_id, original_benchmark_id), [])
            if not rows:
                raise ValueError(f"No valid responses for selected group {subject_id}")
            group_key = stable_hash(name, subject_id, original_benchmark_id)[:16]
            benchmark_alias = "benchmark_" + stable_hash(name, original_benchmark_id)[:10]
            by_item, acquisition_ids, evaluation_ids = select_pools(rows, args.seed, group_key)
            if args.max_eval_items_per_pair:
                evaluation_ids = evaluation_ids[:args.max_eval_items_per_pair]
            group_dir = run_dir / "scores" / name / group_key
            if not args.global_evidence and all(
                (group_dir / f"budget_{budget}.json").exists() for budget in BUDGETS
            ):
                continue
            acquisition_path = group_dir / "acquisition.json"
            if acquisition_path.exists():
                trajectory = json.loads(acquisition_path.read_text(encoding="utf-8"))
            else:
                trajectory = acquisition_trajectory(
                    model, hook, subjects[subject_id], items, by_item, acquisition_ids,
                    benchmark_alias,
                )
                atomic_json(acquisition_path, {"labels": trajectory, "candidate_items": len(acquisition_ids)})
            if isinstance(trajectory, dict):
                trajectory = trajectory["labels"]
            contexts.append((group_index, subject_id, by_item, evaluation_ids,
                             benchmark_alias, group_key, group_dir, trajectory))
        global_evidence = {
            budget: [entry for *_, trajectory in contexts for entry in trajectory[:budget]]
            for budget in BUDGETS
        } if args.global_evidence else {}
        for (group_index, subject_id, by_item, evaluation_ids, benchmark_alias,
             group_key, group_dir, trajectory) in contexts:
            for budget, weight in zip(BUDGETS, WEIGHTS):
                score_path = group_dir / f"budget_{budget}.json"
                if score_path.exists():
                    continue
                started = time.monotonic()
                brier, responses, calls = score_budget(
                    model, subjects[subject_id], items, by_item, evaluation_ids,
                    benchmark_alias,
                    global_evidence[budget] if args.global_evidence else trajectory[:budget],
                )
                atomic_json(score_path, {
                    "candidate": args.candidate, "benchmark": name, "group": group_key,
                    "budget": budget, "weight": weight, "brier": brier,
                    "response_rows": responses, "unique_prediction_calls": calls,
                    "evaluation_items": len(evaluation_ids),
                    "labels_available": min(budget, len(trajectory)),
                    "wall_seconds": time.monotonic() - started,
                })
                print(f"  {group_index}/{len(selected)} {group_key} budget {budget}: {brier:.5f}", flush=True)
                if args.time_budget_minutes and (
                    time.monotonic() - run_started >= args.time_budget_minutes * 60
                ):
                    print("Time budget reached after a saved checkpoint; rerun to resume.", flush=True)
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "measurement-db-six")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--benchmarks", help="Comma-separated holdout benchmark directory names")
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--max-pairs-per-benchmark", type=int, default=0)
    parser.add_argument("--max-eval-items-per-pair", type=int, default=0)
    parser.add_argument("--pair-start", type=int, default=0,
                        help="Start offset in the stable eligible-pair order")
    parser.add_argument("--pair-count", type=int, default=0,
                        help="Number of pairs to process in this invocation; 0 means all remaining")
    parser.add_argument("--time-budget-minutes", type=float, default=0,
                        help="Stop after a completed checkpoint; 0 means no limit")
    parser.add_argument("--global-evidence", action="store_true",
                        help="Give every pair labels acquired across all sampled pairs of the holdout benchmark")
    parser.add_argument("--pairs-per-benchmark",
                        help="Optional mixed composition, e.g. matharena:1,real_webagents:2")
    evaluate(parser.parse_args())
