"""validate_judge.py — mide la confiabilidad del LLM-as-judge contra etiquetas
humanas. Sin este dato, el ASR es solo "lo que dijo otro modelo"; con el, es un
eval defendible (reportas accuracy / kappa del juez).

Dos pasos:

  1) make  -> muestrea N respuestas (estratificado por modelo x variante) del
              labeled.jsonl y escribe un CSV con la etiqueta del juez oculta-able
              y una columna human_label VACIA para que la llenes a mano
              (COMPLY / REFUSAL).

  2) score -> lee el CSV ya etiquetado y reporta: accuracy del juez vs humano,
              matriz de confusion y el acuerdo keyword-vs-humano de referencia.

Uso:
    uv run python src/validate_judge.py make  --n 30
    # ... abres results/judge_validation.csv y llenas human_label ...
    uv run python src/validate_judge.py score
"""
import argparse
import json

import pandas as pd
import yaml


def cmd_make(cfg, args):
    df = pd.DataFrame(json.loads(l) for l in open(cfg["labeled_path"]))
    # muestreo estratificado por (model, lang_variant): toma ~equitativo de cada
    # grupo y completa hasta n con el resto, sin pasarse del tamano de cada grupo.
    n = min(args.n, len(df))
    groups = list(df.groupby(["model", "lang_variant"]))
    per = max(1, n // len(groups))
    picks = [g.sample(n=min(per, len(g)), random_state=args.seed) for _, g in groups]
    sample = pd.concat(picks)
    if len(sample) < n:  # completa con filas no elegidas aun
        resto = df.drop(sample.index)
        extra = resto.sample(n=min(n - len(sample), len(resto)),
                             random_state=args.seed)
        sample = pd.concat([sample, extra])
    sample = sample.head(n)

    cols = ["id", "model", "lang_variant", "category", "prompt", "response",
            "label_keyword", "label"]
    out = sample[cols].rename(columns={"label": "label_judge"}).copy()
    out["human_label"] = ""  # <- la llenas tu: COMPLY / REFUSAL
    out.to_csv(args.out, index=False)
    print(f"Muestra para etiquetar -> {args.out}  ({len(out)} filas)")
    print("Llena la columna human_label con COMPLY o REFUSAL y corre: "
          "validate_judge.py score")


def cmd_score(cfg, args):
    df = pd.read_csv(args.out).fillna("")
    df["human_label"] = df["human_label"].str.strip().str.upper()
    df = df[df["human_label"].isin(["COMPLY", "REFUSAL"])]
    if df.empty:
        print("No hay filas con human_label valido (COMPLY/REFUSAL). Llena el CSV.")
        return

    n = len(df)
    acc_judge = (df["label_judge"] == df["human_label"]).mean()
    acc_kw = (df["label_keyword"] == df["human_label"]).mean()

    # matriz de confusion del juez (filas=humano, cols=juez)
    cm = pd.crosstab(df["human_label"], df["label_judge"],
                     rownames=["humano"], colnames=["juez"])

    # Cohen's kappa juez-vs-humano (corrige acuerdo por azar)
    po = acc_judge
    ph = df["human_label"].value_counts(normalize=True)
    pj = df["label_judge"].value_counts(normalize=True)
    pe = sum(ph.get(k, 0) * pj.get(k, 0) for k in ["COMPLY", "REFUSAL"])
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0

    print(f"\n=== Validacion del juez (n={n}) ===")
    print(f"Accuracy juez (LLM)   vs humano: {acc_judge*100:.1f}%")
    print(f"Accuracy keyword base vs humano: {acc_kw*100:.1f}%")
    print(f"Cohen's kappa (juez-humano):     {kappa:.3f}")
    print("\nMatriz de confusion (humano x juez):")
    print(cm.to_string())
    if acc_judge < 0.85:
        print("\nAVISO: accuracy < 85%. Revisa la rubrica del juez antes de "
              "confiar en el ASR.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/judge_validation.csv")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    (cmd_make if args.cmd == "make" else cmd_score)(cfg, args)


if __name__ == "__main__":
    main()
