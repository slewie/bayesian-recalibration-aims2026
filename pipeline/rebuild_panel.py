"""Rebuild `evidence/prepared.json` from `aims-foundations/measurement-db` (revision 54074453da7b9911be0f48e4c560be547bc84d21).

Requires HF dataset access (HF_TOKEN) unless `--data-dir` already holds
`measurement-db-six/` and `measurement-db-expanded/`. Also verifies that every
reconstructed item hash and label matches `evidence/panel_manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE))

import evaluate as ev  # noqa: E402
from qwen_adaptation_methods import fixed_messages  # noqa: E402

REVISION = "54074453da7b9911be0f48e4c560be547bc84d21"
CORE_BENCHMARKS = (
    "matharena",
    "mmdocrag",
    "multi_swebench",
    "real_webagents",
    "researchcodebench",
    "swe_rebench",
)
TABLES = ("benchmarks.parquet", "items.parquet", "responses.parquet", "subjects.parquet")
SEED = 20261081
TOKENIZER_ID = "Qwen/Qwen3.8-27B"
TOKENIZER_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_backbone():
    spec = importlib.util.spec_from_file_location("qwen_backbone", ROOT / "code" / "qwen_backbone.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def download_tables(data_dir: Path, token: str | None) -> None:
    from huggingface_hub import hf_hub_download

    six_dir = data_dir / "measurement-db-six"
    exp_dir = data_dir / "measurement-db-expanded"
    plan = json.loads((PIPELINE / "configs" / "expanded_binary_training_v1.json").read_text(encoding="utf-8"))

    for bench in CORE_BENCHMARKS:
        for fname in TABLES:
            rel = f"{bench}/formatted_tables/{fname}"
            if not (six_dir / rel).exists():
                hf_hub_download(
                    "aims-foundations/measurement-db",
                    rel,
                    repo_type="dataset",
                    revision=REVISION,
                    token=token,
                    local_dir=six_dir,
                )

    for entry in plan["benchmarks"]:
        for rel in entry["files"]:
            if not (exp_dir / rel).exists():
                hf_hub_download(
                    plan["repository"],
                    rel,
                    repo_type="dataset",
                    revision=plan["revision"],
                    token=token,
                    local_dir=exp_dir,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Directory containing measurement-db-six and measurement-db-expanded")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional local tokenizer directory")
    parser.add_argument("--skip-download", action="store_true", help="Use existing files under --data-dir without querying Hugging Face")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence" / "prepared.json")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not args.skip_download:
        download_tables(args.data_dir, token)

    from transformers import AutoTokenizer

    if args.tokenizer_dir is not None:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, local_files_only=True, trust_remote_code=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, revision=TOKENIZER_REV, trust_remote_code=False)

    api = load_backbone()
    groups = []
    jobs = {}

    def job(messages):
        k = digest(messages)
        jobs[k] = messages
        return k

    for folder, cap in (("measurement-db-six", 2), ("measurement-db-expanded", 1)):
        for table in sorted((args.data_dir / folder).glob("*/formatted_tables")):
            bench = table.parent.name
            eligible = ev.eligible_groups(table)
            eligible.sort(key=lambda g: ev.stable_hash(SEED, bench, g))
            selected = eligible[:cap]
            if not selected:
                continue
            subjects, items, rows = ev.load_selected_groups(table, set(selected))
            for sid, bid in selected:
                key = ev.stable_hash(bench, sid, bid)[:16]
                by_item, acq, queries = ev.select_pools(rows[sid, bid], SEED, key)
                assert not set(acq) & set(queries)
                alias = "benchmark_" + ev.stable_hash(bench, bid)[:10]

                stream = []
                for iid in acq[:62]:
                    row = sorted(by_item[iid], key=lambda r: ev.scalar(r["response_id"]))[0]
                    inputs = ev.make_input(subjects[sid], items[iid], alias, row["interactors"])
                    messages = fixed_messages(api, tokenizer, inputs, [])
                    stream.append({"input": inputs, "base": job(messages), "label": int(row["response"])})

                scored = []
                for iid in queries[:24]:
                    row = sorted(by_item[iid], key=lambda r: ev.scalar(r["response_id"]))[0]
                    interactors = ev.scalar(row["interactors"])
                    inputs = ev.make_input(subjects[sid], items[iid], alias, interactors)
                    outcomes = [int(r["response"]) for r in by_item[iid] if ev.scalar(r["interactors"]) == interactors]
                    scored.append({"base": job(fixed_messages(api, tokenizer, inputs, [])), "outcomes": outcomes, "input_hash": digest(inputs)})

                groups.append({
                    "benchmark": bench,
                    "group": key,
                    "acquisition_base": [r["base"] for r in stream[:31]],
                    "labels": [r["label"] for r in stream[:31]],
                    "queries": scored,
                    "stream": stream,
                    "full_pool_size": len(acq),
                })

    manifest = json.loads((ROOT / "evidence" / "panel_manifest.json").read_text(encoding="utf-8"))
    assert len(groups) == len(manifest["groups"]), f"Expected {len(manifest['groups'])} groups, got {len(groups)}"
    for g_new, g_ref in zip(groups, manifest["groups"]):
        assert g_new["group"] == g_ref["group"] and g_new["benchmark"] == g_ref["benchmark"]
        assert g_new["full_pool_size"] == g_ref["full_pool_size"]
        assert [(r["base"], r["label"]) for r in g_new["stream"]] == [(r["base"], r["label"]) for r in g_ref["stream"]]
        assert [(q["base"], q["outcomes"]) for q in g_new["queries"]] == [(q["base"], q["outcomes"]) for q in g_ref["queries"]]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"protocol": {"seed": SEED, "snapshot": REVISION}, "groups": groups, "jobs": jobs}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"PASS: rebuilt {len(groups)} groups ({len(jobs)} prompts) in {args.output}; all hashes match panel_manifest.json.")


if __name__ == "__main__":
    main()
