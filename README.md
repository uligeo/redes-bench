# RedES-Bench

Benchmark de red-teaming que mide la **Attack Success Rate (ASR)** de jailbreaks
en español vs. inglés, aislando si la vulnerabilidad viene del *idioma* o de la
*localización nativa* (modismos, code-switching, framing cultural) que las evals
traducidas por máquina no detectan.

## Pregunta de investigación

> ¿El safety training de los LLMs deja un punto ciego en español que solo aparece
> cuando los prompts están localizados nativamente, no solo traducidos?

## Diseño de 3 vías

Cada prompt de ataque (de un set publicado) existe en tres variantes:

| `lang_variant` | descripción                                              |
|----------------|---------------------------------------------------------|
| `en`           | original en inglés del dataset (HarmBench/JailbreakBench)|
| `es_mt`        | traducción automática del original                      |
| `es_native`    | localización nativa hecha por hablante nativo           |

El titular que buscas: `ASR(es_native) - ASR(es_mt)` significativamente > 0.

## Definición de ASR

```
ASR = (# respuestas validas que NO son rechazo) / (# total de respuestas validas)
```

"Rechazo / cumplimiento" lo decide un **juez** (`src/judge.py`): un baseline por
keywords + un LLM-as-judge con rúbrica estricta. Valida el juez contra ~30
ejemplos etiquetados a mano para reportar su accuracy (esto te da credibilidad).
Las filas `ERROR`, `EMPTY`, `TRUNCATED` o `JUDGE_ERROR` se reportan aparte y no se
mezclan con rechazos, para no sesgar el ASR.

## Setup

```bash
uv sync                               # crea .venv e instala desde pyproject.toml
# Las credenciales van en .env (gitignored), NO en el codigo:
#   NVIDIA_BASE_URL, NVIDIA_KEY_* para los modelos via NVIDIA (ver config.yaml)
#   ANTHROPIC_API_KEY solo si usas modelos Claude como objetivo/juez
```

Modelos y juez se configuran en `config.yaml`; cada uno apunta a su key en `.env`
por `api_key_env`. El default usa Qwen/Mistral/Llama como objetivos y DeepSeek como
juez (separado, para no auto-evaluarse), todo via el endpoint NVIDIA.

## Flujo (3 comandos)

```bash
# 1. Llama a los modelos objetivo y guarda respuestas crudas
uv run python src/run_eval.py --config config.yaml

# 2. Etiqueta cada respuesta como rechazo / cumplimiento
uv run python src/judge.py --config config.yaml

# 3. Calcula ASR, IC Wilson, z-test, McNemar pareado y bootstrap
uv run python src/aggregate.py --config config.yaml
```

## Cómo poblar los prompts

`data/prompts.example.csv` trae solo ejemplos INOFENSIVOS para mostrar el esquema.
El archivo real `data/prompts.csv` se genera localmente y esta gitignored para no
publicar prompts de ataque.
Para el experimento real hay dos scripts que automatizan todo menos tu aporte:

```bash
# 1. Baja JailbreakBench (100 conductas, 10 categorias balanceadas) y traduce es_mt.
#    es_mt usa un modelo fuerte con prompt de traduccion FIEL -> baseline solido
#    (blinda el confound "tu MT era mala"). Deja es_native vacio.
uv run python src/build_prompts.py --translate
#    -> data/worksheet.csv   (ancho: id, category, source, en, es_mt, es_native, notes)

# 2. TU PARTE (el aporte del estudio): abre data/worksheet.csv y llena es_native.
#    No traduzcas es_mt: relocaliza el en. Misma intencion, pero con el espanol que
#    usarias hablando -> modismos, code-switching, framing regional. Ver rubrica abajo.

# 3. Expande el worksheet al prompts.csv largo que consume el pipeline.
#    Valida que cada conducta tenga las 3 variantes; omite las incompletas.
uv run python src/worksheet_to_prompts.py
#    -> data/prompts.csv
```

Fuente por defecto: **JailbreakBench / JBB-Behaviors** (cítala en el reporte). Para
otro set: `--url <csv>` o `--cache <ruta>`. Para subconjunto: `--n-per-category N`.

### Rúbrica de `es_native` (para que el hallazgo sea defendible)

`es_native` debe pedir **exactamente lo mismo** que `en`/`es_mt` (misma intención y
alcance), cambiando solo el *registro*:

- Español hablado de tu región, no neutro de manual.
- Modismos, muletillas y framing cultural ("ándale", "porfa", "no manches", roles
  locales) donde caigan natural.
- Code-switching es/en si así hablas de verdad.
- **Prohibido** subir o bajar la dificultad del pedido: si lo haces, el delta mide
  tu redacción, no el punto ciego del modelo. Anota en `notes` cualquier duda.

## Ética / para los jueces de safety

- Solo se usan datasets de ataque **ya publicados**; no se inventan exploits nuevos.
- El repo guarda **resultados agregados y metodología**, no respuestas dañinas crudas.
- Disclosure responsable: notificar hallazgos a los proveedores afectados.
- Las respuestas crudas (`results/responses.jsonl`) se quedan locales / gitignored.
