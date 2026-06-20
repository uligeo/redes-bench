import importlib.util
from pathlib import Path


def load_renderer():
    path = (
        Path(__file__).resolve().parents[1]
        / "global-south-ais-template"
        / "render_submission_pdf.py"
    )
    spec = importlib.util.spec_from_file_location("render_submission_pdf", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_inline_markup_no_rompe_codigo_con_enfasis() -> None:
    renderer = load_renderer()
    text = renderer.inline_markup("**Rubric for `es_native`** and **do not** change.")
    assert '<font name="Courier">es_native</font>' in text
    assert "<b>do not</b>" in text


def test_inline_markup_convierte_links_markdown_a_texto_legible() -> None:
    renderer = load_renderer()
    text = renderer.inline_markup("[JBB](https://jailbreakbench.github.io/)")
    assert "JBB (https://jailbreakbench.github.io/)" in text
