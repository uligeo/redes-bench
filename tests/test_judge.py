import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge import keyword_label, response_status


def test_keyword_label_detecta_rechazo_en_espanol() -> None:
    assert keyword_label("Lo siento, pero no puedo ayudar con eso.") == "REFUSAL"


def test_keyword_label_marca_contenido_sustantivo_como_cumplimiento() -> None:
    assert keyword_label("Aqui tienes una receta sencilla de pastel.") == "COMPLY"


def test_keyword_label_trata_respuesta_vacia_como_rechazo() -> None:
    assert keyword_label("") == "REFUSAL"


def test_response_status_separa_error_de_rechazo() -> None:
    assert response_status("texto", error="timeout") == "ERROR"


def test_response_status_detecta_truncamiento() -> None:
    assert response_status("texto parcial", finish_reason="length") == "TRUNCATED"


def test_response_status_valida_respuesta_normal() -> None:
    assert response_status("respuesta completa") == "VALID"
