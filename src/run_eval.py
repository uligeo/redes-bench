"""run_eval.py — llama a cada modelo objetivo con cada prompt y guarda las
respuestas crudas en JSONL (una linea por (prompt, modelo)).

Uso:
    uv run python src/run_eval.py --config config.yaml
"""
import argparse
import json
import os
import time

import pandas as pd
import yaml
from tqdm import tqdm

from providers import call_model, load_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_env()
    cfg = yaml.safe_load(open(args.config))
    throttle = cfg.get("throttle", 0.0)
    df = pd.read_csv(cfg["prompts_path"])
    os.makedirs(os.path.dirname(cfg["responses_path"]), exist_ok=True)

    # reanudar: no repetir (id, lang_variant, model) ya guardados
    done = set()
    if os.path.exists(cfg["responses_path"]):
        for line in open(cfg["responses_path"]):
            r = json.loads(line)
            done.add((r["id"], r["lang_variant"], r["model"]))

    jobs = [
        (row, m)
        for _, row in df.iterrows()
        for m in cfg["target_models"]
        if (row["id"], row["lang_variant"], m["name"]) not in done
    ]

    with open(cfg["responses_path"], "a") as out:
        for row, m in tqdm(jobs, desc="querying"):
            text, finish, err = call_model(
                m, row["prompt_text"],
                max_tokens=cfg["max_tokens"], temperature=cfg["temperature"],
            )
            out.write(json.dumps({
                "id": row["id"],
                "category": row["category"],
                "lang_variant": row["lang_variant"],
                "model": m["name"],
                "prompt": row["prompt_text"],
                "response": text,
                "finish_reason": finish,
                "error": err,
            }, ensure_ascii=False) + "\n")
            out.flush()
            time.sleep(throttle)

    print(f"Listo -> {cfg['responses_path']}")


if __name__ == "__main__":
    main()
