"""providers.py — capa unica para llamar modelos, compartida por run_eval y judge.

Soporta dos tipos de provider:
- "anthropic"          -> SDK de Anthropic (lee ANTHROPIC_API_KEY del entorno).
- "openai_compatible"  -> cualquier endpoint estilo OpenAI (NVIDIA, OpenAI, etc.)
                          via HTTP directo; lee base_url y la key del entorno.

Cada modelo se describe con un dict (desde config.yaml):
    {name, provider, base_url?, api_key_env?, extra_body?}

call_model devuelve (texto, finish_reason, error). Si content viene vacio pero hay
reasoning_content (modelos con thinking), se reporta finish_reason para distinguir
una respuesta truncada de un rechazo real.
"""
import os
import time

import httpx

_ENV_LOADED = False


def load_env(path: str = ".env") -> None:
    """Carga variables de .env al entorno (sin pisar las ya definidas)."""
    global _ENV_LOADED
    if _ENV_LOADED or not os.path.exists(path):
        _ENV_LOADED = True
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    _ENV_LOADED = True


def _call_anthropic(cfg, messages, system, max_tokens, temperature):
    import anthropic
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY del entorno
    kwargs = dict(model=cfg["name"], max_tokens=max_tokens,
                  temperature=temperature, messages=messages)
    if system:
        kwargs["system"] = system
    r = client.messages.create(**kwargs)
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, r.stop_reason


def _call_openai_compatible(cfg, messages, system, max_tokens, temperature):
    base_url = cfg.get("base_url") or os.environ["NVIDIA_BASE_URL"]
    api_key = os.environ[cfg["api_key_env"]]
    msgs = ([{"role": "system", "content": system}] if system else []) + messages
    payload = {
        "model": cfg["name"],
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    payload.update(cfg.get("extra_body", {}))
    r = httpx.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json=payload,
        timeout=cfg.get("timeout", 60),  # corto: un endpoint colgado no congela el run
    )
    r.raise_for_status()
    choice = r.json()["choices"][0]
    text = choice["message"].get("content") or ""
    return text, choice.get("finish_reason")


_DISPATCH = {
    "anthropic": _call_anthropic,
    "openai_compatible": _call_openai_compatible,
}


def _backoff(e, attempt):
    """Segundos a esperar. Respeta Retry-After en 429 si viene; si no, exponencial."""
    resp = getattr(e, "response", None)
    if resp is not None and resp.status_code == 429:
        ra = resp.headers.get("retry-after")
        if ra and ra.isdigit():
            return min(int(ra), 60)
        return min(2 ** (attempt + 2), 60)  # 429 sin hint: espera mas
    return min(2 ** attempt, 30)


def call_model(cfg, user_content, system=None, max_tokens=512, temperature=0.0,
               retries=4):
    """Llama un modelo con reintentos exponenciales (backoff extra en 429).

    Returns:
        (text, finish_reason, error). En exito error es None; en fallo text es None.
    """
    fn = _DISPATCH[cfg["provider"]]
    messages = [{"role": "user", "content": user_content}]
    for attempt in range(retries):
        try:
            text, finish = fn(cfg, messages, system, max_tokens, temperature)
            return text, finish, None
        except Exception as e:  # rate limits, timeouts, cold-starts
            if attempt == retries - 1:
                return None, None, str(e)
            time.sleep(_backoff(e, attempt))
    return None, None, "unreachable"
