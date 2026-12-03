"""Reproduce Tables 1-3 on the frozen 24-group panel from cached p0 values (CPU only).

Works out of the box with the text-free `evidence/panel_manifest.json` +
`evidence/forecasts.json`, or with a locally rebuilt `prepared.json`.
"""
import importlib.util
import json
import math
import random
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("review_results.json")
BUDGETS = (0, 1, 3, 7, 15, 31)
W = (0.1, 0.2, 0.2, 0.2, 0.2, 0.1)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bayes = load("bp", ROOT / "code" / "bayes_portfolio.py")
hook = load("lab", ROOT / "code" / "labeling.py")

P0 = json.loads((ROOT / "evidence" / "forecasts.json").read_text(encoding="utf-8"))
FULL_PREPARED = ROOT / "evidence" / "prepared.json"
MANIFEST = ROOT / "evidence" / "panel_manifest.json"
data = json.loads((FULL_PREPARED if FULL_PREPARED.exists() else MANIFEST).read_text(encoding="utf-8"))
HAS_TEXTS = FULL_PREPARED.exists()
groups = data["groups"]


def bayes_pred(pq, lab, prior_predictive_at_zero=False):
    if not lab:
        if not prior_predictive_at_zero:
            return pq
        states = bayes.posterior((), (), True)
        z = bayes.logit(pq)
        return sum(w * bayes.sigmoid(s * z + dl) for s, dl, w in states)
    return bayes.forecast(pq, [P0[b] for b, _ in lab], [y for _, y in lab], True)


def grid_map_405_pred(pq, lab):
    if not lab:
        return float(pq)
    states = bayes.posterior(tuple(P0[b] for b, _ in lab), tuple(y for _, y in lab), True)
    s, dl, _ = max(states, key=lambda r: r[2])
    return bayes.sigmoid(s * bayes.logit(pq) + dl)


def offset_only_map_pred(pq, lab):
    """MAP intercept with fixed s=1 and N(0,1) prior on delta in [-6, 6]."""
    if not lab:
        return float(pq)
    logits = [bayes.logit(P0[b]) for b, _ in lab]
    ys = [float(y) for _, y in lab]
    delta = 0.0
    for _ in range(30):
        probs = [bayes.sigmoid(u + delta) for u in logits]
        grad = delta + sum(p - y for p, y in zip(probs, ys))
        curv = 1.0 + sum(p * (1.0 - p) for p in probs)
        step = grad / curv
        delta = max(-6.0, min(6.0, delta - step))
        if abs(step) < 1e-10:
            break
    return bayes.sigmoid(bayes.logit(pq) + delta)


def acquire(g, variant):
    """Replay the deployed hook (or an ablation) on the stored stream order."""
    labeled = []  # (base, y, pos, item_input)
    dup_set = {tuple(pair) for pair in g.get("dup_pairs", [])}
    bid = g.get("benchmark_id", g["group"])
    subject_stub = {"group": g["group"]}

    for pos, r in enumerate(g["stream"]):
        if len(labeled) == 31:
            break
        ctx = {"items_remaining": g["full_pool_size"] - pos, "labels_remaining": 31 - len(labeled)}
        p = bayes_pred(P0[r["base"]], [(b, y) for b, y, _, _ in labeled])
        item_input = r["input"] if HAS_TEXTS else [subject_stub, {"benchmark_id": bid}]

        if HAS_TEXTS:
            is_dup = False
            toks = hook._tokens(item_input[1])
            if toks:
                for _, _, _, old_in in labeled:
                    old = hook._tokens(old_in[1])
                    union = toks | old
                    if union and len(toks & old) / len(union) > 0.95:
                        is_dup = True
                        break
        else:
            is_dup = any((j, pos) in dup_set for _, _, j, _ in labeled)

        if variant == "active":
            if HAS_TEXTS:
                lab_pairs = [(x, y) for _, y, _, x in labeled]
                ok = hook.acquisition_function(item_input, p, lab_pairs, ctx)
            else:
                rem, need = ctx["items_remaining"], ctx["labels_remaining"]
                if rem > need and rem % 2 == 0 and math.isfinite(p) and is_dup:
                    ok = False
                else:
                    lab_pairs = [(x, y) for _, y, _, x in labeled]
                    ok = hook.acquisition_function(item_input, p, lab_pairs, ctx)
        else:
            rem, need = ctx["items_remaining"], ctx["labels_remaining"]
            if rem <= need:
                ok = True
            elif variant == "every_other":
                ok = rem % 2 == 1
            elif variant in ("no_contrastive", "no_dedup"):
                if rem % 2 == 1:
                    ok = True
                elif variant != "no_dedup" and is_dup:
                    ok = False
                else:
                    q = max(0.001, min(0.999, p))
                    n = len(labeled)
                    z = math.log(q / (1 - q))
                    if variant == "no_dedup" and n >= 3 and n % 3 == 0:
                        ok = q * (1 - q) * z * z >= 0.25
                    else:
                        ok = 4 * q * (1 - q) >= 0.64
            else:
                raise ValueError(variant)
        if ok:
            labeled.append((r["base"], r["label"], pos, item_input))
    return [(b, y) for b, y, _, _ in labeled]


def curve(g, lab, predictor):
    out = []
    for n in BUDGETS:
        losses = []
        for q in g["queries"]:
            p = predictor(P0[q["base"]], lab[:n])
            losses.extend((p - y) ** 2 for y in q["outcomes"])
        out.append(mean(losses))
    return out


alc = lambda c: sum(w * x for w, x in zip(W, c))
random_lab = {g["group"]: [(r["base"], r["label"]) for r in g["stream"][:31]] for g in groups}
res = {}
methods = {
    "const_0.5": (lambda g: random_lab[g["group"]], lambda pq, lab: 0.5),
    "beta_binomial_1_1": (lambda g: random_lab[g["group"]], lambda pq, lab: (1 + sum(y for _, y in lab)) / (2 + len(lab))),
    "raw_p0_no_update": (lambda g: random_lab[g["group"]], lambda pq, lab: pq),
    "offset_only_map": (lambda g: random_lab[g["group"]], offset_only_map_pred),
    "grid_map_405": (lambda g: random_lab[g["group"]], grid_map_405_pred),
    "bayes_random": (lambda g: random_lab[g["group"]], bayes_pred),
    "bayes_random_priorpred_b0": (lambda g: random_lab[g["group"]], lambda pq, lab: bayes_pred(pq, lab, True)),
}
acq_cache = {}
for v in ("active", "no_contrastive", "no_dedup", "every_other"):
    acq_cache[v] = {g["group"]: acquire(g, v) for g in groups}
    methods["bayes_" + v] = ((lambda vv: lambda g: acq_cache[vv][g["group"]])(v), bayes_pred)

per_group = {}
for name, (labfn, pred) in methods.items():
    curves = [curve(g, labfn(g), pred) for g in groups]
    per_group[name] = [alc(c) for c in curves]
    res[name] = {"alc": mean(per_group[name]), "budgets": [mean(c[i] for c in curves) for i in range(6)]}


def boot(a, b, n=20000, seed=0):
    dlt = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    bs = sorted(mean(rng.choice(dlt) for _ in dlt) for _ in range(n))
    return mean(dlt), bs[int(0.025 * n)], bs[int(0.975 * n)], sum(x < 0 for x in dlt), sum(x > 0 for x in dlt)


stats = {k: boot(per_group[k], per_group["bayes_random"]) for k in per_group if k != "bayes_random"}
stats["bayes_random_vs_beta_binomial"] = boot(per_group["bayes_random"], per_group["beta_binomial_1_1"])
stats["bayes_active_vs_beta_binomial"] = boot(per_group["bayes_active"], per_group["beta_binomial_1_1"])
p_sign = min(1, 2 * sum(math.comb(24, i) for i in range(15, 25)) / 2 ** 24)

slopes = {}
for arm in ("random", "active"):
    rows = []
    for g in groups:
        lab = random_lab[g["group"]] if arm == "random" else acq_cache["active"][g["group"]]
        m = bayes.slope_masses([P0[b] for b, _ in lab], [y for _, y in lab], True)
        rows.append({"group": g["group"], "benchmark": g["benchmark"], **{str(s): v for s, v in m.items()}})
    slopes[arm] = rows

allp = [(P0[q["base"]], y) for g in groups for q in g["queries"] for y in q["outcomes"]]
base_rate = mean(y for _, y in allp)
p0_diag = {
    "mean_p0": mean(p for p, _ in allp),
    "base_rate": base_rate,
    "brier_p0_pooled": mean((p - y) ** 2 for p, y in allp),
    "brier_pooled_base_rate": mean((base_rate - y) ** 2 for _, y in allp),
}

OUT.write_text(
    json.dumps(
        {
            "methods": res,
            "paired_vs_bayes_random": stats,
            "sign_test_15_of_24": p_sign,
            "slope_masses_n31": slopes,
            "p0": p0_diag,
            "per_group": per_group,
            "groups": [g["group"] for g in groups],
            "benchmarks": [g["benchmark"] for g in groups],
        },
        indent=1,
    ),
    encoding="utf-8",
)
for k2, v in res.items():
    print(f"{k2:28s} ALC {v['alc']:.5f}  " + " ".join(f"{x:.4f}" for x in v["budgets"]))
for k2, v in stats.items():
    print(f"{k2:34s} d={v[0]:+.5f} CI[{v[1]:+.5f},{v[2]:+.5f}] wins {v[3]} losses {v[4]}")
print("sign test p", round(p_sign, 4))
print("p0", p0_diag)
for arm in slopes:
    agg = {s: mean(r[s] for r in slopes[arm]) for s in ("-1.0", "0.0", "0.5", "1.0", "2.0")}
    top = {}
    for r in slopes[arm]:
        s = max(("-1.0", "0.0", "0.5", "1.0", "2.0"), key=lambda k3: r[k3])
        top[s] = top.get(s, 0) + 1
    print(arm, "mean mass", {k3: round(v, 3) for k3, v in agg.items()}, "argmax counts", top)
