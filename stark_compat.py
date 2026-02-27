#!/usr/bin/env python3

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Sequence, Union

import torch

_STARK_GET_LLM_OUTPUT = None
_STARK_GET_OPENAI_EMB = None
_STARK_GET_LLM_EMBS = None

try:
    from stark_qa.tools.api import get_llm_output as _STARK_GET_LLM_OUTPUT  # type: ignore
except Exception:
    try:
        from stark_qa.tools.llm_lib.get_llm_outputs import get_llm_output as _STARK_GET_LLM_OUTPUT  # type: ignore
    except Exception:
        _STARK_GET_LLM_OUTPUT = None

try:
    from stark_qa.tools.api_lib.openai_emb import get_openai_embedding as _STARK_GET_OPENAI_EMB  # type: ignore
except Exception:
    _STARK_GET_OPENAI_EMB = None

try:
    from stark_qa.tools.llm_lib.get_llm_embeddings import get_llm_embeddings as _STARK_GET_LLM_EMBS  # type: ignore
except Exception:
    _STARK_GET_LLM_EMBS = None


def _as_chat_messages(message: Union[str, Sequence[Dict[str, Any]], Any]) -> List[Dict[str, str]]:
    if isinstance(message, str):
        return [{"role": "user", "content": message}]

    if isinstance(message, Sequence):
        out: List[Dict[str, str]] = []
        for item in message:
            if isinstance(item, dict):
                role = str(item.get("role", "user"))
                content = item.get("content", "")
                if isinstance(content, list):
                    # Flatten content parts to plain text for compatibility.
                    parts: List[str] = []
                    for p in content:
                        if isinstance(p, dict):
                            if p.get("type") == "text":
                                parts.append(str(p.get("text", "")))
                        else:
                            parts.append(str(p))
                    content = "\n".join(parts)
                out.append({"role": role, "content": str(content)})
            else:
                out.append({"role": "user", "content": str(item)})
        return out or [{"role": "user", "content": ""}]

    return [{"role": "user", "content": str(message)}]


def _gemini_openai_compat_output(
    message: Union[str, Sequence[Dict[str, Any]], Any],
    model: str,
    max_tokens: int,
    temperature: float,
    json_object: bool,
) -> str:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError(
            "Gemini fallback requires the openai Python package in this environment."
        ) from e

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) to use Gemini models.")

    base_url = os.getenv(
        "GEMINI_OPENAI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    client = OpenAI(api_key=api_key, base_url=base_url)

    base_kwargs: Dict[str, Any] = {
        "messages": _as_chat_messages(message),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_object:
        base_kwargs["response_format"] = {"type": "json_object"}

    # Keep user-requested model first. Add a small alias map for common naming differences
    # between endpoints (for example, "gemini-3.0-flash" vs OpenAI-compat examples).
    alias_map = {
        "gemini-3.0-flash": "gemini-3-flash-preview",
        "gemini-3.0-pro": "gemini-3-pro-preview",
    }
    mapped_model = alias_map.get(str(model).strip().lower())

    # Then try a short fallback list for availability mismatches.
    # You can override fallback priority with GEMINI_FALLBACK_MODEL.
    models_to_try: List[str] = [model]
    if mapped_model and mapped_model != model:
        models_to_try.append(mapped_model)
    env_fallback = os.getenv("GEMINI_FALLBACK_MODEL")
    if env_fallback:
        models_to_try.append(env_fallback)
    models_to_try.extend([
        "gemini-3.0-flash-latest",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
    ])

    seen = set()
    ordered: List[str] = []
    for m in models_to_try:
        mm = str(m).strip()
        if mm and mm not in seen:
            seen.add(mm)
            ordered.append(mm)

    last_err: Exception | None = None
    for m in ordered:
        try:
            kwargs = dict(base_kwargs)
            kwargs["model"] = m
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content
            if m != model:
                warnings.warn(f"Gemini model {model!r} unavailable; using fallback {m!r}.")
            return content or ""
        except Exception as e:
            msg = str(e).lower()
            if ("not found" in msg) or ("not supported" in msg) or ("error code: 404" in msg):
                last_err = e
                continue
            raise

    if last_err is not None:
        raise last_err
    raise RuntimeError("Gemini request failed without a specific error.")


def get_llm_output(
    message: Union[str, Sequence[Dict[str, Any]], Any],
    model: str = "gpt-4-0125-preview",
    max_tokens: int = 2048,
    temperature: float = 1,
    json_object: bool = False,
) -> str:
    model_l = str(model).lower()

    if _STARK_GET_LLM_OUTPUT is not None:
        try:
            return _STARK_GET_LLM_OUTPUT(
                message=message,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                json_object=json_object,
            )
        except Exception as e:
            # Older stark_qa builds reject unregistered families like "gemini-*".
            if "gemini" in model_l and "not recognized" in str(e).lower():
                return _gemini_openai_compat_output(
                    message=message,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    json_object=json_object,
                )
            raise

    if "gemini" in model_l:
        return _gemini_openai_compat_output(
            message=message,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            json_object=json_object,
        )

    raise RuntimeError(
        "Could not import stark_qa LLM API. Install/update stark_qa or use a gemini-* model with GEMINI_API_KEY."
    )


def get_query_embedding(text: str, model: str) -> torch.Tensor:
    """
    Return a 1D embedding tensor for one query string.
    """
    if _STARK_GET_OPENAI_EMB is not None:
        emb = _STARK_GET_OPENAI_EMB(text, model=model)
        if isinstance(emb, torch.Tensor):
            return emb.float().view(-1)
        return torch.tensor(emb, dtype=torch.float32).view(-1)

    if _STARK_GET_LLM_EMBS is not None:
        emb = _STARK_GET_LLM_EMBS(text, model=model)
        if isinstance(emb, torch.Tensor):
            return emb.float().view(-1)
        return torch.tensor(emb, dtype=torch.float32).view(-1)

    raise RuntimeError(
        "Could not import any stark_qa embedding API. Install/update stark_qa and provide query embedding files."
    )
