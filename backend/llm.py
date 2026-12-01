import os
import re
import time
import json
import logging
from typing import Optional, List, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s"
)
logger = logging.getLogger("UniversalLLM")
# Retry configuration for transient provider errors (429 / 503 / 5xx)
LLM_RETRY_ATTEMPTS = int(os.getenv("LLM_RETRY_ATTEMPTS", "3"))
LLM_RETRY_BASE_DELAY = float(os.getenv("LLM_RETRY_BASE_DELAY", "5"))
_RETRYABLE_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


def _status_code(err: Exception) -> Optional[int]:
    for attr in ("status_code", "status"):
        v = getattr(err, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(err, "response", None)
    if resp is not None:
        v = getattr(resp, "status_code", None)
        if isinstance(v, int):
            return v
    return None


def _retry_after(err: Exception) -> Optional[float]:
    hdrs = getattr(err, "headers", None)
    try:
        if hdrs:
            ra = hdrs.get("retry-after") or hdrs.get("Retry-After")
            if ra:
                return max(float(ra), 1.0)
    except (TypeError, ValueError):
        pass
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        meta = body.get("metadata")
        if isinstance(meta, dict):
            try:
                ras = meta.get("retry_after_seconds")
                if ras:
                    return max(float(ras), 1.0)
            except (TypeError, ValueError):
                pass
    return None


def _is_retryable(err: Exception) -> bool:
    msg = str(err).lower()
    # Groq's OTPM "request too large" error will never resolve by waiting.
    if "request too large" in msg or "otpm" in msg:
        return False
    code = _status_code(err)
    if code is not None:
        return code in _RETRYABLE_STATUSES
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        marker = str(inner.get("code", "")) + str(inner.get("status", ""))
        return "RATE_LIMIT" in marker.upper() or "UNAVAILABLE" in marker.upper()
    return False


# Client initializations
try:
    from groq import Groq
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None
except ImportError:
    groq_client = None

try:
    from google import genai
    from google.genai import types
    gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY")) if os.getenv("GEMINI_API_KEY") else None
except ImportError:
    gemini_client = None

try:
    from openai import OpenAI
    openrouter_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    ) if os.getenv("OPENROUTER_API_KEY") else None
except ImportError:
    openrouter_client = None


def _call_groq(query: str, system_prompt: str, model: Optional[str], temperature: float, max_tokens: int, history: Optional[List[Dict[str, str]]]) -> str:
    if not groq_client:
        raise RuntimeError("Groq client not configured or missing API key.")

    selected_model = model or os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": query})

    logger.info(f"Attempting execution via Groq using model: {selected_model}")
    response = groq_client.chat.completions.create(
        messages=messages,
        model=selected_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def _call_gemini(query: str, system_prompt: str, model: Optional[str], temperature: float, max_tokens: int, history: Optional[List[Dict[str, str]]]) -> str:
    if not gemini_client:
        raise RuntimeError("Gemini client not configured or missing API key.")

    selected_model = model or os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
    logger.info(f"Attempting execution via Gemini using model: {selected_model}")

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    # Format history into single prompt context if present
    full_prompt = ""
    if history:
        for msg in history:
            full_prompt += f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '')}\n"
    full_prompt += f"User: {query}"

    response = gemini_client.models.generate_content(
        model=selected_model,
        contents=full_prompt,
        config=config,
    )
    return response.text


def _call_openrouter(query: str, system_prompt: str, model: Optional[str], temperature: float, max_tokens: int, history: Optional[List[Dict[str, str]]]) -> str:
    if not openrouter_client:
        raise RuntimeError("OpenRouter client not configured or missing API key.")

    selected_model = model or os.getenv("OPENROUTER_MODEL", "z-ai/glm-5.2:free")
    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": query})

    logger.info(f"Attempting execution via OpenRouter using model: {selected_model}")
    response = openrouter_client.chat.completions.create(
        model=selected_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content


def chat(
    query: str,
    system_prompt: str = "You are a helpful AI assistant.",
    provider: str = "auto",
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    history: Optional[List[Dict[str, str]]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Universal LLM Interface with automatic provider routing and rate-limit fallbacks.
    """
    # Priority list for fallback execution
    provider_map = {
        "groq": _call_groq,
        "gemini": _call_gemini,
        "openrouter": _call_openrouter,
    }

    if provider != "auto":
        if provider not in provider_map:
            raise ValueError(f"Unsupported provider: {provider}")
        fallback_chain = [provider]
    else:
        fallback_chain = ["groq", "gemini", "openrouter"]

    last_exception = None

    for current_provider in fallback_chain:
        handler = provider_map[current_provider]
        for attempt in range(1, LLM_RETRY_ATTEMPTS + 1):
            try:
                content = handler(
                    query=query,
                    system_prompt=system_prompt,
                    model=model if provider != "auto" else None,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    history=history,
                )
                logger.info(f"Successfully retrieved response from provider: '{current_provider}'")
                return {
                    "status": "success",
                    "provider": current_provider,
                    "content": content,
                }
            except Exception as e:
                last_exception = e
                if _is_retryable(e) and attempt < LLM_RETRY_ATTEMPTS:
                    wait = _retry_after(e) or (LLM_RETRY_BASE_DELAY * attempt)
                    logger.warning(
                        f"Provider '{current_provider}' attempt {attempt}/{LLM_RETRY_ATTEMPTS} "
                        f"failed ({str(e)[:180]}); retrying in {wait:.0f}s..."
                    )
                    time.sleep(wait)
                    continue
                logger.warning(f"Provider '{current_provider}' failed with error: {str(e)}. Routing to next provider...")
                break

    logger.error("All configured LLM providers failed.")
    return {
        "status": "error",
        "provider": None,
        "error": str(last_exception),
        "content": None,
    }


def extract_json(content: Optional[str]) -> Optional[Any]:
    """
    Safely parse a JSON object/array out of an LLM response.
    Handles markdown code fences, prose wrappers, and trailing text.
    Returns the parsed object or None if no valid JSON is found.
    """
    if not content:
        return None

    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        pass

    # Strip markdown code fences (```json ... ```)
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback: extract the first balanced {...} or [...] block
    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = content.find(open_char)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(content)):
            if content[i] == open_char:
                depth += 1
            elif content[i] == close_char:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(content[start:i + 1])
                    except json.JSONDecodeError:
                        break
    return None