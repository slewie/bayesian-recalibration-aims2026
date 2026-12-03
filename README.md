# Bayesian Recalibration of a Frozen LLM Prior

Code and reproducible analysis for the technical report:
**"Bayesian Recalibration of a Frozen LLM Prior for Predicting AI Task Success from Few Labels"**
(Predictive AI Evaluation Competition, submission `1013796`).

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Exact submitted predictor and acquisition hook (`model.py`, `qwen_backbone.py`, `bayes_portfolio.py`, `labeling.py`) |
| `submission/qwen38_active.zip` | Exact ZIP uploaded to Codabench (SHA-256 `13c67f57d119178ce08a5e1a91697bca41e402adb415d2dbba6f7f290a83d18c`) |
| `analysis/review_analysis.py` | Recomputes all numbers in Tables 1–3 (`Offset-only MAP`, `Grid MAP 405`, `Bayes 405`, ablations, slope posteriors) |
| `tools/` | `replay_cached.py`, `check_submission_zip.py`, `run_smoke_test.py`, and competition harness helpers |
| `pipeline/` | Panel construction (`rebuild_panel.py`, `evaluate.py`, `qwen_adaptation_methods.py`) and OpenRouter FP8 `p0` queries (`query_p0.py`, `qwen_api_client.py`) |
| `evidence/` | Non-text cached outputs: `forecasts.json` (hash -> `p0`), `panel_manifest.json` (hashes, outcomes, and duplicate indices without task texts), and reports |
| `sample_data/` | Tiny synthetic competition sample files for `run_smoke_test.py` |

## Reproducibility levels

### Level 1 — Cached analysis replay (CPU only)

Recomputes every number in **Tables 1–3** and verifies the three stream orderings from the stored `p0` values in `evidence/forecasts.json` and the text-free `evidence/panel_manifest.json`. This reproduces the post-LLM calibration, baseline, and screening analysis on stored `p0` outputs; it does **not** re-run LLM inference or rebuild the panel from `measurement-db`.

```bash
python analysis/review_analysis.py
python tools/replay_cached.py
python tools/check_submission_zip.py submission/qwen38_active.zip
python tools/run_smoke_test.py code
```

Expected output highlights:
- `review_analysis.py`: `bayes_random` ALC `0.20086`, `bayes_active` ALC `0.19867`, `grid_map_405` ALC `0.20193`, `offset_only_map` ALC `0.20709`, `beta_binomial_1_1` ALC `0.20120`.
- `replay_cached.py`: `0.198674 / 0.200855` (seed `0`), `0.205835 / 0.207814` (seed `20261092`), `0.198984 / 0.199884` (seed `20261093`), `PASS`.

### Level 2 — Panel construction and FP8 `p0` collection (requires `HF_TOKEN` and `OPENROUTER_API_KEY`)

Raw task texts from [`aims-foundations/measurement-db`](https://huggingface.co/datasets/aims-foundations/measurement-db) (pinned snapshot `54074453da7b9911be0f48e4c560be547bc84d21`) are **not** redistributed in this repository. Anyone with Hugging Face dataset access can rebuild the full `evidence/prepared.json` from scratch:

```bash
pip install -r requirements.txt
export HF_TOKEN=...   # HF token with access to aims-foundations/measurement-db
python pipeline/rebuild_panel.py
```

`rebuild_panel.py` downloads the 19 benchmark tables at snapshot `54074453da7b9911be0f48e4c560be547bc84d21`, reconstructs all 24 groups writes `evidence/prepared.json`, and asserts exact hash parity with `evidence/panel_manifest.json`. Once `evidence/prepared.json` exists locally, `analysis/review_analysis.py` and `tools/replay_cached.py` automatically use the full task texts instead of `panel_manifest.json`.

To re-query FP8 `p0` logprobs via OpenRouter (`OPENROUTER_API_KEY` required):

```bash
export OPENROUTER_API_KEY=...
python pipeline/query_p0.py --output runs/openrouter_p0/forecasts.json
```

### Level 3 — Native BF16 inference (CUDA GPU >= 55 GiB)

The submitted model (`code/`) loads `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` with `transformers==5.8.1`, BF16 weights, SDPA attention, `trust_remote_code=False`, and no CPU offload. No model weights or API keys are included in this repository.
