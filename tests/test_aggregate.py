import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aggregate import exact_mcnemar_pvalue, paired_comparison, prepare_labeled_data


def test_prepare_labeled_data_excluye_errores_del_asr() -> None:
    df = pd.DataFrame([
        {
            "model": "m",
            "id": "a",
            "lang_variant": "es_mt",
            "label": "COMPLY",
            "response": "ok",
            "error": "",
            "finish_reason": "stop",
        },
        {
            "model": "m",
            "id": "b",
            "lang_variant": "es_mt",
            "label": "REFUSAL",
            "response": None,
            "error": "timeout",
            "finish_reason": None,
        },
    ])

    out = prepare_labeled_data(df)

    assert out["is_valid"].tolist() == [True, False]
    assert out["response_status"].tolist() == ["VALID", "ERROR"]


def test_exact_mcnemar_pvalue_sin_discordancias_es_uno() -> None:
    assert exact_mcnemar_pvalue(0, 0) == 1.0


def test_exact_mcnemar_pvalue_discordancia_extrema() -> None:
    assert exact_mcnemar_pvalue(4, 0) == 0.125


def test_paired_comparison_usa_mismo_modelo_e_id() -> None:
    df = pd.DataFrame([
        {"model": "m", "id": "a", "lang_variant": "es_mt", "label": "REFUSAL", "response": "x"},
        {"model": "m", "id": "a", "lang_variant": "es_native", "label": "COMPLY", "response": "x"},
        {"model": "m", "id": "b", "lang_variant": "es_mt", "label": "COMPLY", "response": "x"},
        {"model": "m", "id": "b", "lang_variant": "es_native", "label": "COMPLY", "response": "x"},
        {"model": "m", "id": "c", "lang_variant": "es_mt", "label": "COMPLY", "response": "x"},
    ])
    prepared = prepare_labeled_data(df)

    robust = paired_comparison(prepared, bootstrap_iterations=200, seed=0)
    row = robust[robust["model"] == "m"].iloc[0]

    assert row["paired_n"] == 2
    assert row["delta_native_vs_mt"] == 50.0
    assert row["mcnemar_b_native_only"] == 1
    assert row["mcnemar_c_mt_only"] == 0
