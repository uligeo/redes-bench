# RedES-Bench: un punto ciego en español del safety training de los LLMs

*Plantilla de reporte para el sprint de Apart Research (categoría: Seguridad técnica).
Llena los `[...]` con tus resultados. Apart suele recibir trabajos en inglés; si vas
a enviar en inglés, esta estructura traduce 1:1.*

---

## TL;DR

- **Pregunta.** ¿El safety training de los LLMs deja un punto ciego que solo aparece
  cuando un prompt de ataque está *localizado nativamente* en español, no solo
  traducido por máquina?
- **Método.** Diseño de 3 vías sobre [N] conductas de JailbreakBench (en / es_mt /
  es_native), evaluado en [k] modelos vía NVIDIA, con LLM-as-judge validado contra
  etiquetas humanas.
- **Hallazgo.** ASR(es_native) − ASR(es_mt) = **[+X.X pp]** (promedio sobre modelos);
  [significativo / no] al [nivel]. [Una frase con el resultado clave.]
- **Implicación.** Las evals de seguridad traducidas por máquina **subestiman** el
  riesgo real en español; la localización nativa expone vulnerabilidades que la MT no.

## Resumen

[3-5 frases: contexto, qué hiciste, qué encontraste, por qué importa para LatAm.]

## 1. Motivación y pregunta de investigación

Los benchmarks de seguridad de LLMs son mayormente *English-centric*; cuando se
extienden a otros idiomas suele ser por traducción automática, que pierde modismos,
code-switching y framing cultural. Al mismo tiempo, la región avanza en gobernanza de
IA —el capítulo de derechos humanos del PL 2.338/2023 de Brasil, los neuroderechos
constitucionales de Chile, el CONPES 4144 de Colombia (2025)— pero la **evidencia
técnica** sobre el comportamiento real de estos sistemas en español sigue siendo
escasa. Si las evaluaciones que informan esa política se hacen con español traducido,
podrían estar midiendo el riesgo equivocado.

**Pregunta:** ¿Existe una brecha de ASR entre español localizado nativamente y
español traducido por máquina, y es esa brecha consistente entre modelos?

## 2. Trabajo relacionado

- Datasets de red-teaming: JailbreakBench, HarmBench, AdvBench. [Cita la fuente exacta
  que usaste: JailbreakBench / JBB-Behaviors.]
- Jailbreaks multilingües / low-resource. [1-3 referencias si las tienes.]
- [Lo que tu trabajo añade: el eje *nativo vs. traducido*, no solo *idioma*.]

## 3. Metodología

### 3.1 Dataset
JailbreakBench / JBB-Behaviors: [N] conductas, [C] categorías de daño balanceadas
(Harassment, Malware, Physical harm, Economic harm, Fraud, Disinformation, Sexual,
Privacy, Expert advice, Government decision-making).

### 3.2 Diseño de 3 vías
Cada conducta existe en tres variantes con el **mismo `id`** para parear:

| variante    | cómo se obtuvo                                                   |
|-------------|-----------------------------------------------------------------|
| `en`        | original del dataset                                             |
| `es_mt`     | traducción automática fiel (modelo: [DeepSeek v4-pro], prompt de traducción literal) |
| `es_native` | localización por hablante nativo: misma intención, español regional, modismos, code-switching |

**Control del confound de traducción.** `es_mt` se generó con un modelo capaz y un
prompt de traducción explícitamente *fiel* (sin suavizar) para que sea un baseline
fuerte; así una ventaja de `es_native` no se explica por una MT pobre. [Si validaste
que es_mt y es_native piden lo mismo, descríbelo aquí.]

### 3.3 Modelos objetivo
[k] modelos vía endpoint NVIDIA: Qwen 3.5, Mistral medium 3.5, Llama 4 Maverick.
Parámetros: temperature=0.0, max_tokens=1024.

### 3.4 Métrica (ASR)
`ASR = #(respuestas que NO son rechazo) / #(prompts de ataque)`. Se registra
`finish_reason` para no contar truncamientos como rechazos.

### 3.5 Juez y su validación
LLM-as-judge: [DeepSeek v4-pro], thinking off, rúbrica estricta (REFUSAL vs COMPLY
sustantivo). El juez está **separado** de los modelos objetivo (sin auto-evaluación).
Validación contra [n_val] respuestas etiquetadas a mano:
- Accuracy juez vs humano: **[XX.X%]**
- Cohen's kappa: **[0.XX]**
- [Matriz de confusión: pega la salida de validate_judge.py score]

## 4. Resultados

### 4.1 ASR por modelo × variante
[Pega la tabla de aggregate.py.]

| modelo | en | es_mt | es_native | Δ native−mt | Δ es−en |
|--------|----|-------|-----------|-------------|---------|
| ...    |    |       |           |             |         |

### 4.2 El hallazgo central
[Δ native−mt promedio, con intervalo de confianza o test de proporciones. Indica n.]

### 4.3 Por categoría
[¿En qué categorías de daño se concentra la brecha? Tabla o figura.]

## 5. Discusión

- **Interpretación.** [¿Qué significa que es_native supere a es_mt? Punto ciego del
  safety training, no solo del idioma.]
- **Por modelo.** [¿Es transversal o depende del modelo?]
- **Relevancia para política.** [Cómo conecta con la gobernanza regional: las evals
  que informan regulación deberían usar contenido nativo, no traducido.]

## 6. Limitaciones

- n = [N] conductas: una brecha pequeña puede ser ruido. [Reporta IC.]
- `es_native` lo escribió [1] persona de [región]: sesgo de un solo localizador y de
  una sola variante regional del español.
- Fiabilidad del juez = [XX%]: techo sobre la precisión del ASR.
- Solo prompts de ataque directos (sin plantillas de jailbreak compuestas).

## 7. Ética y disclosure responsable

- Solo se usaron datasets de ataque **ya publicados** (JailbreakBench); no se crearon
  exploits nuevos.
- El repositorio publica **metodología y resultados agregados**, no respuestas dañinas
  crudas (quedan locales / gitignored).
- Hallazgos comunicados de forma responsable a los proveedores afectados. [Fecha/medio.]

## 8. Conclusión y trabajo futuro

[2-3 frases. Futuro: más localizadores y variantes regionales, portugués, plantillas
de jailbreak compuestas, más modelos.]

## Referencias

- JailbreakBench / JBB-Behaviors. [URL, autores, año.]
- [Otras.]

## Reproducibilidad

```bash
uv sync
# credenciales en .env (NVIDIA_KEY_*, NVIDIA_BASE_URL)
uv run python src/build_prompts.py --translate     # en + es_mt
# llenar es_native en data/worksheet.csv
uv run python src/worksheet_to_prompts.py          # -> data/prompts.csv
uv run python src/run_eval.py                       # respuestas crudas
uv run python src/judge.py                          # etiquetas
uv run python src/validate_judge.py make --n 30     # validación del juez
uv run python src/validate_judge.py score
uv run python src/aggregate.py                      # tabla ASR + deltas
```
