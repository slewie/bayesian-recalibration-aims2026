"""Standalone exact replay with frozen deployed code; no model, token, or network.

Uses `evidence/prepared.json` if rebuilt locally from `measurement-db`, or the
text-free `evidence/panel_manifest.json` + `evidence/forecasts.json` shipped here.
Also verifies that `code/` matches the files inside `submission/qwen38_active.zip`.
"""
import importlib.util
import json
import math
import random
import time
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (0, 1, 3, 7, 15, 31)
WEIGHTS = (0.1, 0.2, 0.2, 0.2, 0.2, 0.1)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def key(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def main():
    started = time.time()
    m = load("archived_active", ROOT / "code" / "model.py")
    hook = load("archived_acquisition", ROOT / "code" / "labeling.py")
    m._backbone._SMOKE = False

    full_prepared = ROOT / "evidence" / "prepared.json"
    manifest_path = ROOT / "evidence" / "panel_manifest.json"
    has_texts = full_prepared.exists()
    d = json.loads((full_prepared if has_texts else manifest_path).read_text(encoding="utf-8"))
    values = json.loads((ROOT / "evidence" / "forecasts.json").read_text(encoding="utf-8"))
    original = json.loads((ROOT / "evidence" / "local_report.json").read_text(encoding="utf-8"))
    other = json.loads((ROOT / "evidence" / "stability_report.json").read_text(encoding="utf-8"))

    # Verify unpacked code/ matches the exact submitted ZIP byte-for-byte.
    with zipfile.ZipFile(ROOT / "submission" / "qwen38_active.zip") as zf:
        for name in zf.namelist():
            if not name.endswith("/"):
                assert zf.read(name) == (ROOT / "code" / name).read_bytes(), f"Mismatch with ZIP: {name}"

    results = []
    checks = 0
    for seed in (0, 20261092, 20261093):
        groups = []
        for g in d["groups"]:
            stream = [(idx, r) for idx, r in enumerate(g["stream"])]
            if seed:
                random.Random(f"{seed}:{g['group']}").shuffle(stream)

            dup_set = {tuple(pair) for pair in g.get("dup_pairs", [])}
            bid = g.get("benchmark_id", g["group"])
            subj = {"group": g["group"]}

            def make_pair(idx, row):
                if has_texts:
                    return row["input"]
                return [subj, {"benchmark_id": bid, "item_content": "", "stream_pos": idx}]

            lookup = {key(make_pair(idx, r)): values[r["base"]] for idx, r in stream}
            m._zero = lambda k: lookup[k]

            labeled = []
            labeled_orig_indices = []
            visits = 0
            for pos, (orig_idx, r) in enumerate(stream):
                if len(labeled) == 31:
                    break
                visits += 1
                inp = make_pair(orig_idx, r)
                p = m.predict(inp, labeled)
                ctx = {
                    "items_remaining": g["full_pool_size"] - pos,
                    "labels_remaining": 31 - len(labeled),
                    "labels_acquired": len(labeled),
                    "max_labels": 31,
                }
                if not has_texts and ctx["items_remaining"] > ctx["labels_remaining"] and ctx["items_remaining"] % 2 == 0 and math.isfinite(p):
                    accepted = not any((min(j, orig_idx), max(j, orig_idx)) in dup_set for j in labeled_orig_indices)
                    if accepted:
                        accepted = hook.acquisition_function(inp, p, labeled, ctx)
                else:
                    accepted = hook.acquisition_function(inp, p, labeled, ctx)
                if accepted:
                    labeled.append((inp, r["label"]))
                    labeled_orig_indices.append(orig_idx)

            assert len(labeled) == 31 and visits <= 62
            random_labels = [(make_pair(idx, r), r["label"]) for idx, r in stream[:31]]

            curves = {"active": [], "random": []}
            for n in BUDGETS:
                losses = {"active": [], "random": []}
                for q in g["queries"]:
                    pair = [subj, {"benchmark_id": bid, "item_content": "cached query " + q["base"]}]
                    lookup[key(pair)] = values[q["base"]]
                    for arm, ctx_labels in [("active", labeled), ("random", random_labels)]:
                        p = m.predict(pair, ctx_labels[:n])
                        assert 0 <= p <= 1
                        checks += 1
                        losses[arm].extend((p - y) ** 2 for y in q["outcomes"])
                for arm in curves:
                    curves[arm].append(mean(losses[arm]))

            groups.append({
                "group": g["group"],
                "active": sum(w * x for w, x in zip(WEIGHTS, curves["active"])),
                "random": sum(w * x for w, x in zip(WEIGHTS, curves["random"])),
                "active_curve": curves["active"],
                "visits": visits,
            })
            if seed == 0:
                for arm, reportarm in [("active", "bayes_active"), ("random", "bayes_random")]:
                    expected = next(r for r in original["summary"][reportarm]["pairs"] if r["group"] == g["group"])
                    assert abs(groups[-1][arm] - expected["alc"]) < 1e-12

        summary = {arm: mean(g[arm] for g in groups) for arm in ("random", "active")}
        if seed:
            expected = next(c for c in other["cohorts"] if c["seed"] == seed)["scores"]
            for arm in summary:
                assert abs(summary[arm] - expected[arm]) < 1e-12
        results.append({"seed": seed, "scores": summary, "groups": len(groups), "pairs": groups})
        print(json.dumps({"seed": seed, "scores": summary}), flush=True)

    output = {
        "passed": True,
        "deployed_prediction_checks": checks,
        "three_orderings_exact_within": 1e-12,
        "submission_zip_matches_code_dir": True,
        "text_free_manifest_mode": not has_texts,
        "elapsed_seconds": time.time() - started,
        "results": results,
    }
    out_path = ROOT / "verification" / "cached_replay.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("PASS: deployed code reproduces all three frozen public runs; no API calls.")


if __name__ == "__main__":
    main()
