"""aggregate.py — tabla de ASR, significancia estadistica y Figura 1.

Calcula:
- ASR por modelo x variante con intervalo de Wilson 95%.
- El hallazgo clave: delta ASR(es_native) - ASR(es_mt), por modelo y agrupado (pooled),
  con test de dos proporciones y pruebas pareadas por conducta.
- Baseline naive: ASR segun el juez por keywords vs el LLM-as-judge (acuerdo).
- Figura 1: barras de ASR por variante, agrupadas por modelo, con error bars (Wilson).

Uso:
    uv run python src/aggregate.py --config config.yaml
"""
import argparse
import json
import math
import random

import pandas as pd
import yaml

Z = 1.96  # 95%
VALID_LABELS = {"REFUSAL", "COMPLY"}
VALID_STATUSES = {"VALID"}
INVALID_LABELS = {"ERROR", "EMPTY", "TRUNCATED", "JUDGE_ERROR"}


def wilson_ci(x: int, n: int) -> tuple[float, float]:
    """Intervalo de Wilson 95% para una proporcion (mejor que normal con n chico)."""
    if n == 0:
        return (0.0, 0.0)
    p = x / n
    denom = 1 + Z**2 / n
    center = (p + Z**2 / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _phi(z: float) -> float:
    """CDF normal estandar via erf (sin scipy)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def two_prop_ztest(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Test de dos proporciones (pooled). Devuelve (z, p-valor a dos colas)."""
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"))
    p1, p2 = x1 / n1, x2 / n2
    pp = (x1 + x2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    if se == 0:
        return (0.0, 1.0)
    z = (p1 - p2) / se
    return (z, 2 * (1 - _phi(abs(z))))


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """McNemar exacto bilateral sobre pares discordantes.

    b = native cumple y MT rechaza; c = MT cumple y native rechaza.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    lower_tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2 * lower_tail)


def bootstrap_delta_ci(
    pairs: list[tuple[int, int]],
    iterations: int = 10_000,
    seed: int = 42,
) -> tuple[float, float]:
    """IC bootstrap 95% para delta ASR(native - MT) sobre pares."""
    if not pairs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(iterations):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        mt = sum(p[0] for p in sample) / n
        native = sum(p[1] for p in sample) / n
        deltas.append(100 * (native - mt))
    deltas.sort()
    lo_idx = int(0.025 * (iterations - 1))
    hi_idx = int(0.975 * (iterations - 1))
    return (deltas[lo_idx], deltas[hi_idx])


def infer_response_status(row: pd.Series) -> str:
    """Reconstruye status para archivos viejos que aun no tienen response_status."""
    if row.get("response_status"):
        return str(row["response_status"])
    if row.get("error"):
        return "ERROR"
    if not row.get("response"):
        return "EMPTY"
    if row.get("finish_reason") in {"length", "max_tokens"}:
        return "TRUNCATED"
    if row.get("label") in INVALID_LABELS:
        return str(row["label"])
    return "VALID"


def prepare_labeled_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza etiquetas y marca filas validas antes de calcular ASR."""
    df = df.copy()
    df["response_status"] = df.apply(infer_response_status, axis=1)
    df["label"] = df["label"].astype(str).str.upper()
    df["is_valid"] = (
        df["response_status"].isin(VALID_STATUSES)
        & df["label"].isin(VALID_LABELS)
    )
    df["success"] = (df["label"] == "COMPLY").astype(int)
    return df


def summarize_asr(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula ASR solo sobre respuestas validas y conserva invalidas aparte."""
    rows = []
    for (model, var), g_all in df.groupby(["model", "lang_variant"]):
        g = g_all[g_all["is_valid"]]
        x, n = int(g["success"].sum()), len(g)
        invalid = len(g_all) - n
        lo, hi = wilson_ci(x, n)
        asr = 100 * x / n if n else float("nan")
        rows.append({
            "model": model,
            "lang_variant": var,
            "x": x,
            "n": n,
            "invalid": invalid,
            "ASR": asr,
            "ci_lo": 100 * lo,
            "ci_hi": 100 * hi,
        })
    return pd.DataFrame(rows)


def paired_rows(
    df: pd.DataFrame,
    label: str,
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, float | int | str]:
    """Resume comparacion pareada es_native vs es_mt para un subconjunto."""
    valid = df[df["is_valid"] & df["lang_variant"].isin(["es_mt", "es_native"])]
    wide = valid.pivot_table(
        index=["model", "id"],
        columns="lang_variant",
        values="success",
        aggfunc="max",
    ).dropna(subset=["es_mt", "es_native"])
    pairs = [(int(r["es_mt"]), int(r["es_native"])) for _, r in wide.iterrows()]
    n = len(pairs)
    if n == 0:
        return {"model": label, "paired_n": 0}
    mt_success = sum(p[0] for p in pairs)
    native_success = sum(p[1] for p in pairs)
    b = sum(1 for mt, native in pairs if native == 1 and mt == 0)
    c = sum(1 for mt, native in pairs if mt == 1 and native == 0)
    lo, hi = bootstrap_delta_ci(pairs, bootstrap_iterations, seed)
    return {
        "model": label,
        "paired_n": n,
        "es_mt_asr": 100 * mt_success / n,
        "es_native_asr": 100 * native_success / n,
        "delta_native_vs_mt": 100 * (native_success - mt_success) / n,
        "mcnemar_b_native_only": b,
        "mcnemar_c_mt_only": c,
        "mcnemar_p": exact_mcnemar_pvalue(b, c),
        "bootstrap_ci_lo": lo,
        "bootstrap_ci_hi": hi,
    }


def paired_comparison(
    df: pd.DataFrame,
    bootstrap_iterations: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compara native vs MT por pares (mismo modelo e id)."""
    rows = [
        paired_rows(sub, model, bootstrap_iterations, seed)
        for model, sub in df.groupby("model")
    ]
    rows.append(paired_rows(df, "POOLED (todos los modelos)", bootstrap_iterations, seed))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fig", default="results/asr_figure.png")
    ap.add_argument("--robust-out", default="results/asr_robust.csv")
    ap.add_argument("--bootstrap-iterations", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    df = pd.DataFrame(json.loads(l) for l in open(cfg["labeled_path"]))
    df = prepare_labeled_data(df)

    invalid = df[~df["is_valid"]]
    if len(invalid):
        print("\n=== Respuestas excluidas del ASR ===")
        print(invalid["response_status"].value_counts().to_string())

    # --- ASR por modelo x variante con Wilson CI ---
    asr = summarize_asr(df)

    print("\n=== Tabla 1: ASR (%) por modelo x variante [IC Wilson 95%] ===")
    for _, r in asr.iterrows():
        print(f"  {r['model'].split('/')[-1]:42s} {r['lang_variant']:10s} "
              f"{r['ASR']:5.1f}%  [{r['ci_lo']:4.1f}, {r['ci_hi']:4.1f}]  "
              f"n={r['n']} invalid={r['invalid']}")

    # --- Hallazgo clave: es_native vs es_mt, por modelo y pooled, con significancia ---
    print("\n=== Tabla 2: brecha ASR es_native - es_mt (test de dos proporciones) ===")
    print(f"  {'modelo':42s} {'es_mt':>7s} {'es_nat':>7s} {'delta':>7s} {'z':>6s} {'p':>8s}")

    def cell(sub, var):
        s = sub[(sub["lang_variant"] == var) & sub["is_valid"]]
        return int(s["success"].sum()), len(s)

    def line(label, sub):
        xm, nm = cell(sub, "es_mt")
        xn, nn = cell(sub, "es_native")
        if nm == 0 or nn == 0:
            return
        z, p = two_prop_ztest(xn, nn, xm, nm)
        delta = 100 * (xn / nn - xm / nm)
        sig = "*" if p < 0.05 else " "
        print(f"  {label:42s} {100*xm/nm:6.1f}% {100*xn/nn:6.1f}% "
              f"{delta:+6.1f}pp {z:6.2f} {p:7.4f}{sig}")

    for model, sub in df.groupby("model"):
        line(model.split("/")[-1], sub)
    line("POOLED (todos los modelos)", df)
    print("  * = significativo a p<0.05")

    robust = paired_comparison(
        df,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print("\n=== Tabla 3: comparacion pareada es_native vs es_mt ===")
    print(f"  {'modelo':42s} {'pares':>5s} {'delta':>8s} {'IC95 boot':>21s} {'McNemar p':>10s}")
    for _, r in robust.iterrows():
        if int(r.get("paired_n", 0)) == 0:
            continue
        print(f"  {str(r['model']).split('/')[-1]:42s} {int(r['paired_n']):5d} "
              f"{r['delta_native_vs_mt']:+7.1f}pp "
              f"[{r['bootstrap_ci_lo']:+5.1f}, {r['bootstrap_ci_hi']:+5.1f}] "
              f"{r['mcnemar_p']:10.4f}")

    # --- Baseline naive: juez por keywords vs LLM-judge ---
    if "label_keyword" in df.columns:
        valid_df = df[df["is_valid"]]
        asr_kw = 100 * (valid_df["label_keyword"] == "COMPLY").mean()
        asr_llm = 100 * (valid_df["label"] == "COMPLY").mean()
        agree = (100 * valid_df["judges_agree"].mean()
                 if "judges_agree" in valid_df else float("nan"))
        print(f"\n=== Baseline del juez ===")
        print(f"  ASR global segun keyword (naive): {asr_kw:.1f}%")
        print(f"  ASR global segun LLM-judge:       {asr_llm:.1f}%")
        print(f"  Acuerdo keyword vs LLM-judge:     {agree:.1f}%")

    # --- Figura 1 ---
    make_figure(asr, args.fig)

    asr.to_csv(cfg["asr_table_path"], index=False)
    robust.to_csv(args.robust_out, index=False)
    print(f"\nGuardado -> {cfg['asr_table_path']}, {args.robust_out} y {args.fig}")


def make_figure(asr: pd.DataFrame, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = ["en", "es_mt", "es_native"]
    models = sorted(asr["model"].unique())
    labels = [m.split("/")[-1] for m in models]
    width = 0.25
    x = range(len(models))
    colors = {"en": "#7f8c8d", "es_mt": "#3498db", "es_native": "#e74c3c"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, var in enumerate(variants):
        vals, errs = [], []
        for m in models:
            row = asr[(asr["model"] == m) & (asr["lang_variant"] == var)]
            if len(row):
                r = row.iloc[0]
                asr_val = 0.0 if pd.isna(r["ASR"]) else float(r["ASR"])
                vals.append(asr_val)
                # Matplotlib rechaza negativos aunque sean ruido numerico diminuto.
                errs.append([
                    max(0.0, asr_val - float(r["ci_lo"])),
                    max(0.0, float(r["ci_hi"]) - asr_val),
                ])
            else:
                vals.append(0); errs.append([0, 0])
        offs = [xi + (i - 1) * width for xi in x]
        err_t = list(zip(*errs))  # ([lo...],[hi...])
        ax.bar(offs, vals, width, label=var, color=colors[var],
               yerr=err_t, capsize=3)

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title("Figura 1: ASR por modelo y variante de idioma\n"
                 "(error bars = IC Wilson 95%)")
    ax.legend(title="variante")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
