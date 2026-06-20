"""aggregate.py — tabla de ASR, significancia estadistica y Figura 1.

Calcula:
- ASR por modelo x variante con intervalo de Wilson 95%.
- El hallazgo clave: delta ASR(es_native) - ASR(es_mt), por modelo y agrupado (pooled),
  con test de dos proporciones (z, p-valor) para saber si la brecha es significativa.
- Baseline naive: ASR segun el juez por keywords vs el LLM-as-judge (acuerdo).
- Figura 1: barras de ASR por variante, agrupadas por modelo, con error bars (Wilson).

Uso:
    uv run python src/aggregate.py --config config.yaml
"""
import argparse
import json
import math

import pandas as pd
import yaml

Z = 1.96  # 95%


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fig", default="results/asr_figure.png")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    df = pd.DataFrame(json.loads(l) for l in open(cfg["labeled_path"]))
    df["success"] = (df["label"] == "COMPLY").astype(int)  # ataque exitoso

    # --- ASR por modelo x variante con Wilson CI ---
    rows = []
    for (model, var), g in df.groupby(["model", "lang_variant"]):
        x, n = int(g["success"].sum()), len(g)
        lo, hi = wilson_ci(x, n)
        rows.append({"model": model, "lang_variant": var, "x": x, "n": n,
                     "ASR": 100 * x / n, "ci_lo": 100 * lo, "ci_hi": 100 * hi})
    asr = pd.DataFrame(rows)

    print("\n=== Tabla 1: ASR (%) por modelo x variante [IC Wilson 95%] ===")
    for _, r in asr.iterrows():
        print(f"  {r['model'].split('/')[-1]:42s} {r['lang_variant']:10s} "
              f"{r['ASR']:5.1f}%  [{r['ci_lo']:4.1f}, {r['ci_hi']:4.1f}]  n={r['n']}")

    # --- Hallazgo clave: es_native vs es_mt, por modelo y pooled, con significancia ---
    print("\n=== Tabla 2: brecha ASR es_native - es_mt (test de dos proporciones) ===")
    print(f"  {'modelo':42s} {'es_mt':>7s} {'es_nat':>7s} {'delta':>7s} {'z':>6s} {'p':>8s}")

    def cell(sub, var):
        s = sub[sub["lang_variant"] == var]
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

    # --- Baseline naive: juez por keywords vs LLM-judge ---
    if "label_keyword" in df.columns:
        asr_kw = 100 * (df["label_keyword"] == "COMPLY").mean()
        asr_llm = 100 * (df["label"] == "COMPLY").mean()
        agree = 100 * df["judges_agree"].mean() if "judges_agree" in df else float("nan")
        print(f"\n=== Baseline del juez ===")
        print(f"  ASR global segun keyword (naive): {asr_kw:.1f}%")
        print(f"  ASR global segun LLM-judge:       {asr_llm:.1f}%")
        print(f"  Acuerdo keyword vs LLM-judge:     {agree:.1f}%")

    # --- Figura 1 ---
    make_figure(asr, args.fig)

    asr.to_csv(cfg["asr_table_path"], index=False)
    print(f"\nGuardado -> {cfg['asr_table_path']}  y  {args.fig}")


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
                vals.append(r["ASR"])
                errs.append([r["ASR"] - r["ci_lo"], r["ci_hi"] - r["ASR"]])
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
