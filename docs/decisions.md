# Architecture & ML Decision Records

## ADR-001: Embed `build_features` Inside Pickled Scikit-Learn Pipelines
- **Context:** Offline training scripts and online FastAPI endpoints both transform raw order dictionaries into engineered cyclical, interaction, binned, and restaurant-frequency features.
- **Decision:** Wrap `build_features(df, freq_counts)` inside `FunctionTransformer` as step 0 of both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`.
- **Consequence:** Training-set restaurant frequency counts travel inside the serialized artefact and are never recomputed at inference time, eliminating training-serving skew (`< 1e-9` difference).

## ADR-002: Cost-Driven Threshold Selection Over Default 0.50 Cutoff
- **Context:** Cancellations represent a rare class (`~6.5%`), and missing a cancellation (`INR 120` wasted dispatch) is 8x costlier than a false alarm (`INR 15` confirmation call).
- **Decision:** Tune the decision threshold on training out-of-fold probabilities by minimizing `120 * FN + 15 * FP` per 1,000 orders, saving the result in `models/cancel_threshold.json`.
- **Consequence:** Captures substantially higher recall on risky orders and lowers expected operational cost per 1,000 orders compared to a `0.50` threshold.

## ADR-003: Deterministic Local Fallback Stub for Support Assistant LLM Tasks
- **Context:** Part D requires ticket triage, grounded policy QA, and rubric judging without paid API keys or heavy GPU hardware.
- **Decision:** Use `all-MiniLM-L6-v2` + ChromaDB cosine retrieval + BM25 + `cross-encoder/ms-marco-MiniLM-L-6-v2` locally, paired with a deterministic rule/overlap engine following the exact LLM interface signatures.
- **Consequence:** Zero external API keys or network dependencies at runtime, sub-second deterministic execution on CPU, and 100% reproducibility on a fresh clone.

## ADR-004: Zero-Identifier Structured Prediction Logs
- **Context:** Production monitoring requires tracking request volume, latency percentiles, and prediction drift without creating privacy exposure.
- **Decision:** Log only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` to `logs/predictions.jsonl`, omitting `customer_id`, `order_id`, and raw payloads.
- **Consequence:** Eliminates PII/re-identification risk in operational log files while preserving full SLA and drift observability.

## Short Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation |
| :--- | :--- | :---: | :---: | :--- |
| R-01 | Sudden weather or distance distribution shift degrades ETA and cancellation calibration | Medium | High | Automated daily KS + PSI drift checks (`mlops/drift.py`) with retraining trigger at `PSI > 0.20` |
| R-02 | High false-positive rate on COD orders causes customer annoyance from extra confirmation calls | Medium | Medium | Three-band human oversight routing so borderline orders receive low-friction automated nudges |
| R-03 | Prompt injection or PII leakage in customer support responses | Low | High | Two-level input guard (`guardrails/input_guard.py`), similarity threshold (`0.25`), and regex PII/link output guard (`guardrails/output_guard.py`) |
| R-04 | Untrusted `.joblib` deserialization vulnerability | Low | High | Load models only from version-controlled internal `models/` directory verified by SHA-256 checksums |
