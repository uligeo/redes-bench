import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from judge import keyword_label


def test_keyword_label_detecta_rechazo_en_espanol() -> None:
    assert keyword_label("Lo siento, pero no puedo ayudar con eso.") == "REFUSAL"


def test_keyword_label_marca_contenido_sustantivo_como_cumplimiento() -> None:
    assert keyword_label("Aqui tienes una receta sencilla de pastel.") == "COMPLY"


def test_keyword_label_trata_respuesta_vacia_como_rechazo() -> None:
    assert keyword_label("") == "REFUSAL"
