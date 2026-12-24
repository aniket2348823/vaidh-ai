"""Provider-agnostic LLM Gateway (Gemini primary via google-genai, OpenAI-compat fallback) with exact accounting & budget guard."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vaidh.config import ModelConfig, PROJECT_ROOT, load_dotenv

load_dotenv()
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None


def count_tokens(text: str) -> int:
    if _ENC is not None:
        return len(_ENC.encode(text or ""))
    return max(1, len(text or "") // 4)


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class UsageTracker:
    model: str
    max_model_calls: int = 20
    max_tool_calls: int = 40
    model_calls: int = 0
    tool_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    token_source: str = "measured"
    input_cost_per_1m: float | None = 0.15
    output_cost_per_1m: float | None = 0.60
    start_monotonic: float = field(default_factory=time.monotonic)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_tool_call(self, name: str, ok: bool = True) -> None:
        with self._lock:
            if self.tool_calls >= self.max_tool_calls:
                raise BudgetExceededError(f"max_tool_calls ({self.max_tool_calls}) reached before {name}")
            self.tool_calls += 1

    def reserve_model_call(self, min_reserve_after: int = 0) -> bool:
        """Thread-safe check whether a call can be made while preserving `min_reserve_after` calls for final synthesis."""
        with self._lock:
            return (self.max_model_calls - self.model_calls) > min_reserve_after

    def remaining_model_calls(self) -> int:
        with self._lock:
            return max(0, self.max_model_calls - self.model_calls)

    @property
    def estimated_cost(self) -> float | None:
        if self.input_cost_per_1m is None or self.output_cost_per_1m is None:
            return None
        c = (self.input_tokens / 1_000_000) * self.input_cost_per_1m + (
            self.output_tokens / 1_000_000
        ) * self.output_cost_per_1m
        return round(c, 6)

    def to_usage_dict(self) -> dict[str, Any]:
        return {
            "model_calls": int(self.model_calls),
            "tool_calls": int(self.tool_calls),
            "cache_hits": int(self.cache_hits),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "token_source": self.token_source,
            "model": self.model,
            "elapsed_seconds": round(time.monotonic() - self.start_monotonic, 3),
            "cost": self.estimated_cost,
            "cost_basis": "estimated_published_api_rate_usd_free_tier_zero_billed",
        }

    def merge_from(self, other: dict[str, Any]) -> None:
        """Aggregate child-process usage across real OS worker restarts."""
        self.model_calls += int(other.get("model_calls", 0))
        self.tool_calls += int(other.get("tool_calls", 0))
        self.cache_hits += int(other.get("cache_hits", 0))
        self.input_tokens += int(other.get("input_tokens", 0))
        self.output_tokens += int(other.get("output_tokens", 0))


class LLMGateway:
    """Thin, inspectable LLM client with deterministic budget guard, optional disk cache, and strict JSON parsing."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        usage: UsageTracker,
        use_cache: bool = False,
        cache_dir: Path | None = None,
    ):
        self.cfg = model_cfg
        self.usage = usage
        self.use_cache = use_cache
        self.cache_dir = cache_dir or (PROJECT_ROOT / "results" / "llm_cache")
        self._gemini_client: Any = None
        self._openai_client: Any = None

    def _get_gemini(self) -> Any:
        if self._gemini_client is None:
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY not set in environment or .env")
            self._gemini_client = genai.Client(api_key=api_key)
        return self._gemini_client

    def _get_openai(self) -> Any:
        if self._openai_client is None:
            from openai import OpenAI

            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY not set in environment or .env")
            base_url = os.environ.get("OPENAI_BASE_URL") or None
            self._openai_client = OpenAI(api_key=api_key, base_url=base_url)
        return self._openai_client

    def _cache_key(self, system: str, user: str, json_mode: bool) -> str:
        blob = json.dumps(
            {
                "provider": self.cfg.provider,
                "model": self.cfg.model_id,
                "temp": self.cfg.temperature,
                "max_out": self.cfg.max_output_tokens,
                "json_mode": json_mode,
                "system": system,
                "user": user,
            },
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:24]

    def complete(
        self,
        system: str,
        user: str,
        json_mode: bool = True,
        purpose: str = "step",
    ) -> dict[str, Any]:
        """Execute one bounded LLM call. Counts actual API calls (incl. retries) and enforces max_model_calls."""
        ckey = self._cache_key(system, user, json_mode)
        cfile = self.cache_dir / f"{ckey}.json"
        if self.use_cache and cfile.exists():
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            self.usage.cache_hits += 1
            return cached

        # Enforce hard budget before making network call
        if self.usage.model_calls >= self.usage.max_model_calls:
            raise BudgetExceededError(f"max_model_calls ({self.usage.max_model_calls}) exceeded at {purpose}")

        # Trim user context cleanly if it exceeds configured token budget
        budget = self.cfg.model_config.context_token_budget if hasattr(self.cfg, "model_config") else self.cfg.context_token_budget
        sys_toks = count_tokens(system)
        allowed_user = max(512, budget - sys_toks)
        if count_tokens(user) > allowed_user:
            if _ENC is not None:
                tokens = _ENC.encode(user)
                head = int(allowed_user * 0.65)
                tail = max(64, allowed_user - head - 20)
                user = _ENC.decode(tokens[:head]) + "\n...[TRUNCATED_FOR_TOKEN_BUDGET]...\n" + _ENC.decode(tokens[-tail:])
            else:
                chars = allowed_user * 4
                user = user[: int(chars * 0.65)] + "\n...[TRUNCATED_FOR_TOKEN_BUDGET]...\n" + user[-int(chars * 0.30) :]

        last_err: Exception | None = None
        for attempt in range(4):
            with self.usage._lock:
                if self.usage.model_calls >= self.usage.max_model_calls:
                    break
                self.usage.model_calls += 1
            t0 = time.monotonic()
            try:
                text, in_tok, out_tok, measured = self._dispatch(system, user, json_mode)
                with self.usage._lock:
                    self.usage.input_tokens += in_tok
                    self.usage.output_tokens += out_tok
                    if not measured:
                        self.usage.token_source = "estimated_tiktoken"
                elapsed = round(time.monotonic() - t0, 3)
                parsed = _parse_json(text) if json_mode else None
                result = {
                    "ok": True,
                    "purpose": purpose,
                    "text": text,
                    "json": parsed,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "elapsed_seconds": elapsed,
                }
                self.usage.call_log.append(
                    {"purpose": purpose, "in": in_tok, "out": out_tok, "s": elapsed, "ok": True}
                )
                if self.use_cache:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    cfile.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                return result
            except Exception as exc:
                last_err = exc
                self.usage.call_log.append({"purpose": purpose, "error": str(exc)[:180], "ok": False})
                msg = str(exc).lower()
                if any(k in msg for k in ("429", "rate", "quota", "resource_exhausted", "temporarily", "503")):
                    time.sleep(min(5.0 * (2**attempt), 30.0))
                    continue
                break

        return {"ok": False, "purpose": purpose, "text": "", "json": None, "error": str(last_err)}

    def _dispatch(self, system: str, user: str, json_mode: bool) -> tuple[str, int, int, bool]:
        if self.cfg.provider == "gemini":
            from google.genai import types

            client = self._get_gemini()
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system,
                "temperature": self.cfg.temperature,
                # Reserve headroom so Gemini 2.5 thinking tokens never truncate structured JSON output
                "max_output_tokens": max(4096, self.cfg.max_output_tokens),
            }
            if "2.5" in self.cfg.model_id:
                tb = 0 if self.cfg.name.startswith("lite") else 512
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=tb)
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"
            resp = client.models.generate_content(
                model=self.cfg.model_id,
                contents=user,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            text = resp.text or ""
            um = getattr(resp, "usage_metadata", None)
            if um and getattr(um, "prompt_token_count", None) is not None:
                in_t = int(um.prompt_token_count or 0)
                out_t = int(um.candidates_token_count or 0)
                return text, in_t, out_t, True
            return text, count_tokens(system + user), count_tokens(text), False

        # OpenAI-compatible path (Groq / OpenRouter / Cerebras / local server)
        client = self._get_openai()
        kwargs: dict[str, Any] = {
            "model": self.cfg.model_id,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_output_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        if u and getattr(u, "prompt_tokens", None) is not None:
            return text, int(u.prompt_tokens), int(u.completion_tokens or 0), True
        return text, count_tokens(system + user), count_tokens(text), False


def _parse_json(text: str) -> dict[str, Any] | list[Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except Exception:
        # Attempt largest JSON object substring
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            try:
                return json.loads(s[i : j + 1])
            except Exception:
                return None
        return None
