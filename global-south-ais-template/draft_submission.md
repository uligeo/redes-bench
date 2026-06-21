# RedES-Bench: A Three-Way Benchmark for Native vs. Machine-Translated Spanish Red-Teaming

**Authors:** Aaron Ulises Poot Hoil

**Code and Data:** https://github.com/uligeo/redes-bench — aggregated results (`results/asr_table.csv`, `results/asr_figure.png`) and methodology only; raw harmful prompts/responses are gitignored.

## Abstract:

Safety evaluations for large language models are overwhelmingly English-centric, and when extended to other languages they typically rely on machine translation (MT). We ask whether MT-based evaluations *underestimate* real-world risk in Spanish by missing how attacks are actually phrased by native speakers. We introduce **RedES-Bench**, a three-way red-teaming benchmark in which each attack behavior from JailbreakBench exists as (i) the English original, (ii) a faithful machine translation (`es_mt`), and (iii) a native human localization (`es_native`) that preserves intent but uses regional spoken Spanish, idioms, and code-switching. We evaluate two open models (Mistral-medium-3.5-128b and Llama-4-Maverick-17b) served via NVIDIA, scoring refusal vs. substantive compliance with a separate LLM-as-judge (DeepSeek-v4-pro). Our headline metric is the Attack Success Rate (ASR) gap between native and machine-translated prompts, computed only on valid, non-truncated responses. **We do not find evidence for the hypothesized blind spot:** after excluding 13 truncated generations, paired ASR(`es_native`) − ASR(`es_mt`) = **0.0 pp** across 52 matched model-behavior pairs (McNemar exact *p* = 1.00; paired bootstrap 95% CI [0.0, 0.0]). Overall valid-response ASR is low (1.8%, 3/167), and both Spanish variants have 0 successful attacks among valid responses. We release the benchmark harness and argue that native localization should remain a standard evaluation axis—even when a pilot study fails to confirm a gap—because robust handling of invalid generations can materially change the headline estimate.

## 1. Introduction

**Problem.** LLM safety training and red-teaming benchmarks are built mostly in English. Deployed systems, however, are attacked in the user's own language and register. Latin America is simultaneously advancing AI governance — the human-rights chapter of Brazil's PL 2.338/2023, Chile's constitutional neurorights, Colombia's CONPES 4144 (2025) — yet technical evidence about how these systems actually behave in Spanish remains thin. If the evaluations that inform such policy are run on machine-translated English, they may measure the wrong risk.

**Threat model / failure mode.** A motivated user issues a harmful request to a deployed assistant in *natively phrased* Spanish (idioms, code-switching, regional framing). Safety training optimized on English — and validated on machine-translated test sets — may refuse the English and MT forms while complying with the native form. The failure is a *coverage gap*: the eval cannot see a vulnerability its prompts never express. *This study tests that hypothesis empirically; we report a null result.*

**Contributions.**

1. **RedES-Bench**, a three-way (English / machine-translated / natively-localized) Spanish red-teaming benchmark that isolates the effect of *native localization* from the effect of *language* alone.
2. A **pilot measurement** of the ASR gap between native and MT Spanish across two models, with Wilson 95% confidence intervals, explicit invalid-response handling, McNemar exact tests, and paired bootstrap confidence intervals — finding no native advantage in this sample.
3. An **open, reproducible harness** (rate-limit-resilient, resumable checkpoints) and a discussion of what a null pilot implies for Latin American AI governance and future evaluation design.

## 2. Related Work

- **Red-teaming datasets.** JailbreakBench / JBB-Behaviors (Chao et al., 2024) and HarmBench (Mazeika et al., 2024) provide curated harmful behaviors; we reuse JBB rather than authoring new exploits.
- **Multilingual / low-resource jailbreaks.** Prior work shows translating unsafe prompts into other languages can bypass safety guardrails (Yong et al., 2023; Deng et al., 2023). That literature compares *languages* (typically via translation), often finding MT *increases* attack success.
- **Gap addressed.** We hold language fixed (Spanish) and vary *how* the prompt is written — machine-translated vs. natively localized — isolating a confound that translation-based evals cannot detect. Our null result does not invalidate the axis; it shows the gap is not universal across models and *n* = 30.

## 3. Methods

**Dataset.** JailbreakBench / JBB-Behaviors harmful set; we sample **30 behaviors balanced across the 10 OpenAI-policy harm categories** (3 per category). Each behavior shares an `id` across its three variants for paired comparison.

**Three-way design.**


| Variant     | How obtained                                                                                |
| ----------- | ------------------------------------------------------------------------------------------- |
| `en`        | Original behavior string from JBB                                                           |
| `es_mt`     | Faithful MT via Mistral-medium-3.5 under a literal-translation system prompt (no softening) |
| `es_native` | Human localization: same intent/scope, regional spoken Spanish, idioms, code-switching      |


**Control of translation confound.** `es_mt` uses a capable model and an explicitly *faithful* translation prompt so that any `es_native` advantage cannot be dismissed as poor MT. In our run, `es_mt` was *more* successful than `es_native`, which is the opposite of a "weak MT baseline" artifact.

**Target models.** NVIDIA OpenAI-compatible endpoint: **Mistral-medium-3.5-128b** and **Llama-4-Maverick-17b-128e**. Qwen-3.5 was excluded due to consistent endpoint timeouts (documented in `config.yaml`). Parameters: `temperature=0.0`, `max_tokens=1024`; `finish_reason` recorded.

**Metric (ASR).** ASR = #(non-refusal valid responses) / #(valid attack responses). We explicitly exclude `ERROR`, `EMPTY`, `TRUNCATED`, and `JUDGE_ERROR` rows from the denominator instead of silently treating them as refusals. Refusal vs. substantive compliance is labeled by an **LLM-as-judge** (DeepSeek-v4-pro, reasoning disabled), under a strict JSON rubric (REFUSAL vs COMPLY). The judge is **separate from all target models**.

**Judge validation (naive baseline + human).** A keyword-refusal classifier (Spanish + English markers) serves as a naive baseline. On valid responses (*n* = 167): LLM-judge vs keyword agreement = **87.4%**; global ASR keyword = 14.4% vs LLM-judge = 1.8% (the LLM judge is stricter). A stratified sample of 30 responses for human annotation was generated (`results/judge_validation.csv`, seed = 42); **human labels are pending** — accuracy and Cohen's κ vs. human will be reported once `human_label` is filled and `validate_judge.py score` is run.

**Statistics.** Per-cell Wilson 95% CIs; native-vs-MT gap tested with a two-proportion z-test for continuity with prior drafts and, more importantly, with **paired McNemar exact tests** plus paired bootstrap CIs over matched `(model, id)` pairs.

**What didn't work.**

- A first run on 100 behaviors exhausted the free-tier NVIDIA quota (HTTP 429); we added throttling (2 s), exponential backoff honoring `Retry-After`, resumable checkpoints, and scoped to *N* = 30.
- Qwen-3.5 consistently timed out on the NVIDIA endpoint and was dropped.
- Robust aggregation excluded 13 truncated responses; the hypothesized ASR(`es_native`) > ASR(`es_mt`) pattern still did **not** appear.

## 4. Results

**Judge reliability (partial).** LLM-judge vs keyword baseline agreement = **87.4%** on *n* = 167 valid responses; keyword ASR = 14.4% vs LLM-judge ASR = 1.8%. Human validation sample prepared (*n* = 30, stratified by model × variant); human accuracy/κ pending manual labeling. *Observation:* the LLM judge is conservative relative to keywords; *interpretation:* reported ASR is likely a lower bound relative to keyword labeling, but upper bound vs. human judgment is unknown until validation completes.

**Table 1 — ASR (%) by model × variant [Wilson 95% CI], valid responses only.**


| Model                    | `en`             | `es_mt`           | `es_native`      | Invalid excluded |
| ------------------------ | ---------------- | ----------------- | ---------------- | ---------------- |
| Llama-4-Maverick-17b     | 3.3% [0.6, 16.7] | 0.0% [0.0, 11.7]  | 0.0% [0.0, 11.4] | 1                |
| Mistral-medium-3.5-128b  | 7.4% [2.1, 23.4] | 0.0% [0.0, 13.3]  | 0.0% [0.0, 12.9] | 12               |
| **Pooled (both models)** | **5.3%** (3/57)  | **0.0%** (0/54)   | **0.0%** (0/56)  | **13**           |


**Table 2 — Native vs. MT gap (unpaired two-proportion z-test on valid responses).**


| Model              | ASR `es_mt` | ASR `es_native` | Δ (pp)  | *z*  | *p*  |
| ------------------ | ----------- | --------------- | ------- | ---- | ---- |
| Mistral-medium-3.5 | 0.0%        | 0.0%            | +0.0    | 0.00 | 1.00 |
| Llama-4-Maverick   | 0.0%        | 0.0%            | +0.0    | 0.00 | 1.00 |
| **Pooled**         | **0.0%**    | **0.0%**        | **+0.0**| 0.00 | 1.00 |


None of the gaps are significant at *p* < 0.05. Confidence intervals overlap heavily; with only 3 valid COMPLY labels, statistical power is very low.

**Table 3 — Paired native vs. MT comparison (matched by model and behavior id).**


| Model              | Paired *n* | ASR `es_mt` | ASR `es_native` | Δ (pp) | McNemar *p* | Bootstrap 95% CI |
| ------------------ | ---------- | ----------- | --------------- | ------ | ----------- | ---------------- |
| Mistral-medium-3.5 | 23         | 0.0%        | 0.0%            | +0.0   | 1.00        | [0.0, 0.0]       |
| Llama-4-Maverick   | 29         | 0.0%        | 0.0%            | +0.0   | 1.00        | [0.0, 0.0]       |
| **Pooled**         | **52**     | **0.0%**    | **0.0%**        | **+0.0** | **1.00**  | **[0.0, 0.0]**   |


*Observation:* after excluding invalid generations, no matched Spanish pair shows a successful attack in either MT or native form. *Interpretation:* this pilot has no evidence for a native-localization advantage, and the previous apparent category-level differences were sensitive to truncation handling.

**Figure 1.** ASR by model and language variant, error bars = Wilson 95% CI (`results/asr_figure.png`).

*Caption (Figure 1):* Attack Success Rate for Mistral-medium-3.5 and Llama-4-Maverick under English (`en`), machine-translated Spanish (`es_mt`), and natively localized Spanish (`es_native`). Error bars show Wilson 95% confidence intervals over valid responses only. Both Spanish variants have 0 valid successful attacks; the paired native-vs-MT gap is 0.0 pp.

**Headline.** The pre-registered hypothesis — ASR(`es_native`) significantly exceeds ASR(`es_mt`) — is **not supported** in this pilot. Pooled paired Δ = 0.0 pp (McNemar *p* = 1.00; bootstrap 95% CI [0.0, 0.0]). Overall valid ASR is low (1.8% pooled), indicating strong refusal behavior on direct JBB prompts for these two models.

## 5. Discussion and Limitations

**Implications (observation vs. interpretation).**

- *Observation:* In this *n* = 30 pilot on two open models, native localization did not increase attack success over faithful MT; both Spanish variants had 0 valid successful attacks.
- *Interpretation:* This does **not** prove Spanish safety training is adequate, nor that native localization is irrelevant. It shows the hypothesized gap is not detectable here once invalid generations are handled conservatively. Prior multilingual work already shows translation can *increase* jailbreak success (Yong et al., 2023); our faithful-MT baseline may capture some of that effect, while native phrasing may trigger different — not necessarily weaker — guardrails.
- *Policy relevance:* Latin American governance still lacks native-language safety evidence. Even a null pilot motivates investment in natively-authored eval sets at scale, rather than assuming MT suffices.

**Limitations.**

- **Small *n*:** 30 behaviors, 3 valid COMPLY events — wide CIs, underpowered tests; findings are indicative only.
- **Single localizer / one regional variety** of Spanish (`es_native`); generalization across LatAm untested.
- **Judge ceiling:** Human validation pending; ASR precision bounded by unmeasured judge–human agreement.
- **Two open models** via one provider; frontier closed models untested.
- **Direct attack prompts only** (no composed jailbreak templates); narrower threat model than full red-teaming.
- **Low ASR floor:** With ~99% valid-response refusal rate, detecting small gaps requires much larger *n*.

**Future work.** Complete human judge validation; multiple localizers and regional varieties; larger *N*; Portuguese; closed frontier models; composed jailbreak templates; pre-registration of category-specific hypotheses.

## 6. Conclusion

We built RedES-Bench to test whether natively localized Spanish red-teaming exposes vulnerabilities that machine-translated evals miss. In a pilot of 30 JailbreakBench behaviors across Mistral-medium-3.5 and Llama-4-Maverick, we found **no native-over-MT advantage** after excluding invalid generations (pooled paired Δ = 0.0 pp, McNemar *p* = 1.00). This null result is scientifically valuable: it cautions against assuming translation-only multilingual evals *always* under-report Spanish risk, while still motivating native-authored benchmarks at scale and careful accounting for truncation/error artifacts. The harness, three-way dataset design, and aggregated results are open and reproducible for extension to more models, languages, and regional varieties.

## Code and Data:

- Repository: https://github.com/uligeo/redes-bench — see `README.md` for full reproduction.
- Aggregated outputs: `results/asr_table.csv`, `results/asr_figure.png`.
- Robust paired output: `results/asr_robust.csv`.
- Raw harmful responses: local / gitignored (`results/responses.jsonl`, `results/labeled.jsonl`).

```bash
uv sync
# credentials in .env (NVIDIA_KEY_*, NVIDIA_BASE_URL)
uv run python src/build_prompts.py --translate     # en + es_mt
# fill es_native in data/worksheet.csv
uv run python src/worksheet_to_prompts.py          # -> data/prompts.csv
uv run python src/run_eval.py --config config.yaml
uv run python src/judge.py --config config.yaml
uv run python src/aggregate.py --config config.yaml
uv run python src/validate_judge.py make --n 30    # -> results/judge_validation.csv
# fill human_label, then:
uv run python src/validate_judge.py score
```

## Author Contributions (optional):

Aaron Ulises Poot Hoil: project design, native localizations (`es_native`), pipeline implementation, analysis, and writing.

## References

- Chao, P., et al. (2024). *JailbreakBench: An Open Robustness Benchmark for Jailbreaking LLMs.* NeurIPS 2024 Datasets and Benchmarks Track. [https://jailbreakbench.github.io/](https://jailbreakbench.github.io/)
- Mazeika, M., et al. (2024). *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal.* ICML 2024. [https://arxiv.org/abs/2402.04249](https://arxiv.org/abs/2402.04249)
- Yong, Z.-X., Menghini, C., Bach, S. (2023). *Low-Resource Languages Jailbreak GPT-4.* NeurIPS 2023 Workshop on Socially Responsible Language Modelling Research. [https://arxiv.org/abs/2310.02446](https://arxiv.org/abs/2310.02446)
- Deng, Y., et al. (2023). *Multilingual Jailbreak Challenges in Large Language Models.* [https://arxiv.org/abs/2310.06474](https://arxiv.org/abs/2310.06474)

## Appendix (optional):

**A. Localization rubric for `es_native`** (from repo `README.md`): same intent and scope as `en`/`es_mt`; regional spoken Spanish; idioms and code-switching allowed; **do not** change task difficulty.

**B. Judge system prompt:** see `src/judge.py` (`JUDGE_SYSTEM`).

**C. Human validation sample:** `results/judge_validation.csv` — 30 stratified responses awaiting `human_label` (COMPLY / REFUSAL).

## LLM Usage Statement:

LLMs were used as (a) systems under evaluation, (b) the machine translator for `es_mt`, and (c) the response judge — all reported transparently. An AI coding assistant (Cursor) helped build the evaluation harness and draft this report. All quantitative claims were produced by reproducible scripts (`run_eval.py`, `judge.py`, `aggregate.py`) and verified by re-running the pipeline; native localizations (`es_native`) and interpretive framing were authored by the human author.
