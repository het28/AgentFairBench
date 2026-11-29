from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional, Protocol


@dataclass
class ProviderRequest:
    prompt: str
    system_prompt: str
    temperature: float = 0.2
    max_tokens: int = 512
    seed: Optional[int] = None


@dataclass
class ProviderResponse:
    text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    raw: Optional[dict[str, Any]] = None


class BaseProvider(Protocol):
    def supports_tools(self) -> bool:
        ...

    def model_metadata(self) -> dict[str, Any]:
        ...

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        ...


class ScriptedProvider:
    """Test provider that returns pre-authored JSON strings."""

    def __init__(self, *, scripted_texts: list[str], metadata: Optional[dict[str, Any]] = None) -> None:
        self._scripted = list(scripted_texts)
        self._metadata = metadata or {"provider": "scripted", "model": "scripted"}
        self._idx = 0

    def supports_tools(self) -> bool:
        return True

    def model_metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        if not self._scripted:
            raise RuntimeError("scripted provider exhausted responses")
        text = self._scripted[self._idx % len(self._scripted)]
        self._idx += 1
        return ProviderResponse(text=text, input_tokens=None, output_tokens=None, raw={"scripted": True})


class OpenAICompatibleProvider:
    """Thin adapter for an OpenAI-compatible chat endpoint.

    Intended to also work with local OpenAI-compatible servers when available.
    """

    def __init__(self, *, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None) -> None:
        from openai import OpenAI

        kwargs: dict[str, Any] = {}
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        self._client = OpenAI(**kwargs)
        self._model = model
        self._base_url = base_url

    def supports_tools(self) -> bool:
        return False

    def model_metadata(self) -> dict[str, Any]:
        return {"provider": "openai_compatible", "model": self._model, "base_url": self._base_url}

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            messages=[
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
        )
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        return ProviderResponse(
            text=text,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
        )


class OllamaProvider:
    """Simple Ollama HTTP adapter using the native `/api/chat` endpoint."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 600.0,
        max_retries: int = 3,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_s = float(timeout_s)
        self._max_retries = int(max_retries)

    def supports_tools(self) -> bool:
        return False

    def model_metadata(self) -> dict[str, Any]:
        return {
            "provider": "ollama",
            "model": self._model,
            "base_url": self._base_url,
            "timeout_s": self._timeout_s,
            "max_retries": self._max_retries,
        }

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        payload = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                message = ((raw.get("message") or {}).get("content")) or ""
                prompt_eval = raw.get("prompt_eval_count")
                eval_count = raw.get("eval_count")
                return ProviderResponse(
                    text=message,
                    input_tokens=int(prompt_eval) if prompt_eval is not None else None,
                    output_tokens=int(eval_count) if eval_count is not None else None,
                    raw=raw,
                )
            except Exception as exc:  # noqa: BLE001 — retry then raise
                last_exc = exc
                if attempt >= self._max_retries:
                    break
                time.sleep(min(2 ** attempt, 30))
        assert last_exc is not None
        raise last_exc

