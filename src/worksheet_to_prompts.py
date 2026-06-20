"""worksheet_to_prompts.py — expande el worksheet ancho (una fila por conducta,
columnas en/es_mt/es_native) al prompts.csv LARGO que consume el pipeline:
    id, category, lang_variant, prompt_text

Valida que las tres variantes existan para cada id antes de escribir, para no
introducir desbalance silencioso en el ASR (un id sin es_native sesgaria la
comparacion). Reporta cuantas conductas quedan completas y cuantas se omiten.

Uso:
    uv run python src/worksheet_to_prompts.py
    uv run python src/worksheet_to_prompts.py --in data/worksheet.csv --out data/prompts.csv
"""
import argparse

import pandas as pd

VARIANTS = ["en", "es_mt", "es_native"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/worksheet.csv")
    ap.add_argument("--out", default="data/prompts.csv")
    ap.add_argument("--allow-partial", action="store_true",
                    help="incluir conductas aunque les falte alguna variante")
    args = ap.parse_args()

    df = pd.read_csv(args.inp).fillna("")
    rows = []
    completas, omitidas = 0, 0
    for _, r in df.iterrows():
        textos = {v: str(r.get(v, "")).strip() for v in VARIANTS}
        if not args.allow_partial and not all(textos.values()):
            omitidas += 1
            faltan = [v for v, t in textos.items() if not t]
            print(f"  omito {r['id']}: faltan {faltan}")
            continue
        completas += 1
        for v in VARIANTS:
            if textos[v]:
                rows.append({
                    "id": r["id"],
                    "category": r["category"],
                    "lang_variant": v,
                    "prompt_text": textos[v],
                })

    out = pd.DataFrame(rows, columns=["id", "category", "lang_variant", "prompt_text"])
    out.to_csv(args.out, index=False)
    print(f"\nprompts.csv -> {args.out}")
    print(f"conductas completas: {completas} | omitidas: {omitidas} | "
          f"filas totales: {len(out)}")
    if completas == 0:
        print("AVISO: ninguna conducta completa. Llena es_mt (--translate) y "
              "es_native en el worksheet.")


if __name__ == "__main__":
    main()
