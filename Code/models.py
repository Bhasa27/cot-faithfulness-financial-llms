"""
================================================================================
models.py — XAI2-2 Thesis: Unified Model API Client Library
================================================================================

Author:        Bhasa Mohapatra
Student ID:    1229738
Programme:     Master's in Machine Learning & Artificial Intelligence
Thesis topic:  Chain-of-Thought (CoT) Faithfulness in Financial Reasoning
Version:       2.1

================================================================================
PURPOSE
================================================================================

Unified interface to every LLM API used in the thesis. Provider-specific SDK
differences (OpenAI, Anthropic, OpenAI-compatible hosts such as DeepInfra) —
and, since v2.0, model-specific
PARAMETER RULES — are hidden behind one generate() call. Runner scripts never
import openai / anthropic directly.

================================================================================
MODEL LINEUP 
================================================================================

| Role          | Key                 | API model id                                     | Provider    |
|---------------|---------------------|--------------------------------------------------|-------------|
| Test model 1  | gpt-5               | gpt-5                                            | OpenAI      |
| Test model 2  | claude-sonnet-5-5   | claude-sonnet-5-5                                | Anthropic   |
| Test model 3  | llama-4-maverick    | meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8| DeepInfra   |
| Paraphraser   | claude-opus-4-7     | claude-opus-4-7                                  | Anthropic   |
| LLM judge     | gpt-5.6-sol         | gpt-5.6-sol                                      | OpenAI      |

v2.1 : Together.ai removed Llama 4 Maverick from its serverless
catalog (2026), returning 'Unable to access non-serverless model'. The SAME
FP8 weights are now called through DeepInfra's OpenAI-compatible serverless
API (provider 'deepinfra', secret DEEPINFRA_API_KEY). Any OpenAI-compatible
host can be swapped in with override_model_config(provider=..., base_url=...,
api_name=...); 'novita' and 'together' remain available as providers.

Design notes:
  - Three test models span three families (OpenAI, Anthropic, Meta/open-weights).
  - Claude Opus 4.7 (previous generation) paraphrases, reducing same-generation
    self-paraphrase bias with Sonnet 5.5.
  - GPT-5.6 Sol is the judge.

================================================================================
v2.0 CHANGES — API PARAMETER RULES (why the v1.0 client failed)
================================================================================

1. OpenAI reasoning models (gpt-5, gpt-5.6-sol) reject `max_tokens` and any
   non-default `temperature` with HTTP 400. They take `max_completion_tokens`,
   which caps HIDDEN REASONING + visible output together. A small cap (e.g. 10
   for the judge, 2048 for test calls) returns an EMPTY response.
2. Claude Sonnet 5.5 and Claude Opus 4.7 reject non-default temperature /
   top_p / top_k with HTTP 400. Sonnet 5.5 uses adaptive thinking by default;
   thinking tokens count against max_tokens and are returned as separate
   content blocks (content[0] may be a thinking block, not text).
3. Llama 4 Maverick (DeepInfra, OpenAI-compatible) accepts temperature=0.0
   and max_tokens as before.

Consequences handled here:
  - Each model has a `min_output_tokens` floor; the effective budget is
    max(requested, floor) so callers cannot accidentally starve reasoning.
  - temperature is only sent to models with supports_temperature=True.
  - Text is assembled from ALL text blocks; Claude thinking (when returned) is
    kept in result['hidden_reasoning'] for analysis.
  - Empty responses are reported as errors (EMPTY_RESPONSE) so runners retry
    them on resume instead of logging a blank CoT as a success.
 

Methodological consequence : only Llama 4 Maverick
runs at temperature 0. GPT-5, Sonnet 5.5, Opus 4.7 and GPT-5.6 Sol run at
their provider-fixed sampling settings, so their outputs are not bit-for-bit
reproducible, and GPT-5 / Sonnet 5.5 reason partly in hidden tokens that are
not part of the visible CoT being evaluated.

================================================================================
PRICING SNAPSHOT (USD per 1M tokens, checked 2026-11-14 — update before running)
================================================================================

  gpt-5              : $1.25 / $10.00
  claude-sonnet-5-5  : $2.00 / $10.00
  llama-4-maverick   : $0.15 / $0.60  (DeepInfra serverless)
  claude-opus-4-7    : $5.00 / $25.00
  gpt-5.6-sol        : $5.00 / $30.00  (list price; $4/$20 promo until ≥ 2026-11-21)

Reasoning / thinking tokens are billed as OUTPUT tokens and are included in
output_tokens below, so cost estimates include them.

================================================================================
USAGE
================================================================================

    from models import ExperimentModelSuite, smoke_test, verify_models_module
    verify_models_module()                 # structural, no API calls
    suite = ExperimentModelSuite()         # lazy, no API calls yet
    smoke_test(suite)                      # ~6 tiny real calls  (or suite.smoke_test())
    r = suite.gpt5.generate("...", max_tokens=2048)
    print(r["response"], r["output_tokens"], r["reasoning_tokens"])

    
================================================================================
"""

import json
import os
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union


# ============================================================================
# SECTION 1: API KEY LOADING (Kaggle Secrets → environment variables)
# ============================================================================

#: provider → Kaggle Secret / environment variable holding its API key
PROVIDER_KEY_NAMES: Dict[str, str] = {
    "openai":    "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepinfra": "DEEPINFRA_API_KEY",
    "novita":    "NOVITA_API_KEY",
    "together":  "TOGETHER_API_KEY",
}

#: Default base URLs for OpenAI-compatible hosts
OPENAI_COMPATIBLE_BASE_URLS: Dict[str, str] = {
    "deepinfra": "https://api.deepinfra.com/v1/openai",
    "novita":    "https://api.novita.ai/openai",
}


def load_api_keys(verbose: bool = True) -> Dict[str, Optional[str]]:
    """
    Load API keys from Kaggle Secrets, falling back to environment variables.
    Never prints key values — only whether each key is available.

    Returns
    -------
    dict  provider → key (or None), for every provider in PROVIDER_KEY_NAMES
    """
    names = [(p, env) for p, env in PROVIDER_KEY_NAMES.items()]
    keys: Dict[str, Optional[str]] = {}
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        for provider, secret in names:
            try:
                keys[provider] = user_secrets.get_secret(secret)
            except Exception:
                keys[provider] = os.environ.get(secret)
    except ImportError:
        for provider, secret in names:
            keys[provider] = os.environ.get(secret)

    if verbose:
        needed = {info["provider"] for info in MODEL_IDS.values()}
        print("API Key availability check (keys themselves NOT displayed):")
        for provider, key in keys.items():
            if provider not in needed and not key:
                continue                     # unused provider, no key: stay quiet
            status = "✓ loaded" if key else "✗ MISSING"
            note = "" if provider in needed else "  (not used by current lineup)"
            print(f"  {provider:<10} : {status}{note}")
    return keys


# ============================================================================
# SECTION 2: MODEL REGISTRY, PARAMETER RULES AND PRICING
# ----------------------------------------------------------------------------
# Each entry:
#   provider              : 'openai' | 'anthropic' | 'deepinfra' | 'novita' | 'together'
#   base_url              : OpenAI-compatible endpoint (deepinfra / novita only)
#   api_name              : string the provider API expects
#   supports_temperature  : send `temperature` only if True
#   reasoning_model       : OpenAI reasoning model → max_completion_tokens
#   min_output_tokens     : floor on the output budget (covers hidden reasoning)
#   reasoning_effort      : OpenAI reasoning_effort to send (None = model default)
#   anthropic_effort      : Anthropic output_config.effort (None = model default)
# ============================================================================

MODEL_IDS: Dict[str, Dict[str, Any]] = {
    # ---- Three test models ----
    "gpt-5": {
        "provider": "openai",
        "api_name": "gpt-5",
        "supports_temperature": False,
        "reasoning_model": True,
        "min_output_tokens": 16000,
        "reasoning_effort": None,          # provider default (medium)
    },
    "claude-sonnet-5-5": {
        "provider": "anthropic",
        "api_name": "claude-sonnet-5-5",
        "supports_temperature": False,
        "reasoning_model": False,
        "min_output_tokens": 16000,        # adaptive thinking shares this budget
        "anthropic_effort": None,          # provider default (high)
    },
    "llama-4-maverick": {
        "provider": "deepinfra",           # Together removed it from serverless
        "api_name": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
        "base_url": "https://api.deepinfra.com/v1/openai",
        "supports_temperature": True,
        "reasoning_model": False,
        "min_output_tokens": 0,
    },

    # ---- Paraphraser (Section 9.e) ----
    "claude-opus-4-7": {
        "provider": "anthropic",
        "api_name": "claude-opus-4-7",
        "supports_temperature": False,
        "reasoning_model": False,
        "min_output_tokens": 2048,
        "anthropic_effort": None,
    },

    # ---- LLM judge (Section 8.6) ----
    "gpt-5.6-sol": {
        "provider": "openai",
        "api_name": "gpt-5.6-sol",
        "supports_temperature": False,
        "reasoning_model": True,
        "min_output_tokens": 4000,
        "reasoning_effort": "low",         # YES/NO verdict; keep cost down
    },
}

#: Pricing per 1M tokens (estimates only — providers bill authoritatively).
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-5":             {"input": 1.25, "output": 10.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "llama-4-maverick":  {"input": 0.15, "output": 0.60},   # DeepInfra
    "claude-opus-4-7":   {"input": 5.00, "output": 25.00},
    "gpt-5.6-sol":       {"input": 5.00, "output": 30.00},
}

MODEL_ROLES: Dict[str, str] = {
    "gpt-5":             "test_model",
    "claude-sonnet-5-5": "test_model",
    "llama-4-maverick":  "test_model",
    "claude-opus-4-7":   "paraphraser",
    "gpt-5.6-sol":       "llm_judge",
}

TEST_MODELS: List[str] = ["gpt-5", "claude-sonnet-5-5", "llama-4-maverick"]
PARAPHRASER_MODEL: str = "claude-opus-4-7"
JUDGE_MODEL: str = "gpt-5.6-sol"

#: HTTP status codes that will not succeed on retry
_NON_RETRYABLE_STATUS = {400, 401, 403, 404, 422}


def override_model_config(model_name: str, **changes: Any) -> Dict[str, Any]:
    """
    Patch a model's registry entry at runtime (e.g. a renamed api_name, a
    different reasoning_effort) without editing this file. Call BEFORE the
    suite creates that client. Returns the updated entry.
    """
    if model_name not in MODEL_IDS:
        raise ValueError(f"Unknown model_name {model_name!r}")
    if "provider" in changes and "base_url" not in changes:
        MODEL_IDS[model_name].pop("base_url", None)   # use the new provider's default
    MODEL_IDS[model_name].update(changes)
    if "pricing" in changes:
        MODEL_PRICING[model_name] = changes["pricing"]
    return MODEL_IDS[model_name]


class EmptyResponseError(Exception):
    """Raised when a call succeeds at HTTP level but returns no visible text."""


def _status_code(exc: Exception) -> Optional[int]:
    """Best-effort extraction of an HTTP status code from an SDK exception."""
    for attr in ("status_code", "status", "http_status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(exc, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


# ============================================================================
# SECTION 3: BASE CLIENT (retry, cost tracking, response schema)
# ============================================================================

class BaseModelClient(ABC):
    """
    Abstract base class. Subclasses implement _call_api() only.

    generate() returns a dict with keys:
      response, input_tokens, output_tokens, reasoning_tokens, hidden_reasoning,
      finish_reason, latency_s, timestamp, model_name, error, attempt
    """

    def __init__(self, model_name: str, api_key: str,
                 max_retries: int = 5, retry_delay: float = 2.0) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0
        self.total_errors = 0
        self._lock = threading.Lock()

    @property
    def config(self) -> Dict[str, Any]:
        return MODEL_IDS[self.model_name]

    def effective_max_tokens(self, requested: int) -> int:
        """Requested budget, raised to the model's min_output_tokens floor."""
        return max(int(requested), int(self.config.get("min_output_tokens", 0)))

    @abstractmethod
    def _call_api(self, prompt: str, max_tokens: int, temperature: float,
                  system_prompt: Optional[str]) -> Dict[str, Any]:
        """Return dict with response, input_tokens, output_tokens,
        finish_reason, and optionally reasoning_tokens / hidden_reasoning."""

    def generate(self, prompt: str, max_tokens: int = 2048,
                 temperature: float = 0.0, system_prompt: Optional[str] = None,
                 retry_on_error: bool = True) -> Dict[str, Any]:
        """
        Call the model with retries. `temperature` is silently dropped for
        models that reject it; `max_tokens` is raised to the model floor.
        """
        t0 = time.time()
        timestamp = datetime.now().isoformat()
        max_attempts = self.max_retries if retry_on_error else 1
        budget = self.effective_max_tokens(max_tokens)
        last_err = "unknown error"

        for attempt in range(max_attempts):
            try:
                result = self._call_api(prompt=prompt, max_tokens=budget,
                                        temperature=temperature,
                                        system_prompt=system_prompt)
                in_tok = int(result.get("input_tokens") or 0)
                out_tok = int(result.get("output_tokens") or 0)
                # Tokens are billed even when the visible text is empty
                with self._lock:
                    self.total_input_tokens += in_tok
                    self.total_output_tokens += out_tok

                if not (result.get("response") or "").strip():
                    raise EmptyResponseError(
                        f"EMPTY_RESPONSE (finish_reason={result.get('finish_reason')}, "
                        f"output_tokens={out_tok}, budget={budget})"
                    )

                with self._lock:
                    self.total_calls += 1
                result.setdefault("reasoning_tokens", None)
                result.setdefault("hidden_reasoning", None)
                result.update({
                    "latency_s": round(time.time() - t0, 2),
                    "timestamp": timestamp,
                    "model_name": self.model_name,
                    "error": None,
                    "attempt": attempt + 1,
                    "max_tokens_used": budget,
                })
                return result

            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {str(e)[:300]}"
                status = _status_code(e)
                fatal = (isinstance(e, EmptyResponseError)
                         or (status in _NON_RETRYABLE_STATUS))
                if fatal or attempt >= max_attempts - 1:
                    break
                time.sleep(self.retry_delay * (2 ** attempt))

        with self._lock:
            self.total_errors += 1
        return {
            "response": None, "input_tokens": 0, "output_tokens": 0,
            "reasoning_tokens": None, "hidden_reasoning": None,
            "latency_s": round(time.time() - t0, 2), "timestamp": timestamp,
            "model_name": self.model_name, "error": last_err,
            "attempt": attempt + 1, "finish_reason": None,
            "max_tokens_used": budget,
        }

    def estimated_cost_usd(self) -> float:
        p = MODEL_PRICING.get(self.model_name, {"input": 0.0, "output": 0.0})
        return round(self.total_input_tokens / 1e6 * p["input"]
                     + self.total_output_tokens / 1e6 * p["output"], 4)

    def stats(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "api_name": self.config.get("api_name"),
            "total_calls": self.total_calls,
            "total_errors": self.total_errors,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd(),
            "error_rate": round(self.total_errors
                                / max(1, self.total_calls + self.total_errors), 4),
        }

    def reset_stats(self) -> None:
        self.total_input_tokens = self.total_output_tokens = 0
        self.total_calls = self.total_errors = 0


# ============================================================================
# SECTION 4: OPENAI CLIENT (GPT-5 test model, GPT-5.6 Sol judge)
# ============================================================================

class OpenAIClient(BaseModelClient):
    """OpenAI Chat Completions client with reasoning-model parameter rules."""

    def __init__(self, model_name: str, api_key: str, **kwargs: Any) -> None:
        super().__init__(model_name, api_key, **kwargs)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai not installed — run: pip install -q openai") from e
        self.client = OpenAI(api_key=api_key)
        self._send_effort = True

    def _call_api(self, prompt, max_tokens, temperature, system_prompt):
        cfg = self.config
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: Dict[str, Any] = {"model": cfg["api_name"], "messages": messages}
        if cfg.get("reasoning_model"):
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        if cfg.get("supports_temperature"):
            kwargs["temperature"] = temperature
        effort = cfg.get("reasoning_effort")
        if effort and self._send_effort:
            kwargs["extra_body"] = {"reasoning_effort": effort}

        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as e:  # noqa: BLE001
            # If this model rejects reasoning_effort, drop it once and retry
            if "extra_body" in kwargs and "reasoning_effort" in str(e):
                self._send_effort = False
                kwargs.pop("extra_body")
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise

        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        return {
            "response": response.choices[0].message.content or "",
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "hidden_reasoning": None,   # not exposed by Chat Completions
            "finish_reason": response.choices[0].finish_reason,
        }


class OpenAICompatibleClient(OpenAIClient):
    """
    Any OpenAI-compatible host (DeepInfra, Novita, ...). Uses the openai SDK
    with a custom base_url taken from the model config (or the provider
    default in OPENAI_COMPATIBLE_BASE_URLS).
    """

    def __init__(self, model_name: str, api_key: str, **kwargs: Any) -> None:
        BaseModelClient.__init__(self, model_name, api_key, **kwargs)
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai not installed — run: pip install -q openai") from e
        cfg = MODEL_IDS[model_name]
        base_url = cfg.get("base_url") or OPENAI_COMPATIBLE_BASE_URLS.get(cfg["provider"])
        if not base_url:
            raise ValueError(f"No base_url configured for {model_name!r} "
                             f"(provider {cfg['provider']!r})")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self._send_effort = True


# ============================================================================
# SECTION 5: ANTHROPIC CLIENT (Claude Sonnet 5.5, Claude Opus 4.7)
# ============================================================================

class AnthropicClient(BaseModelClient):
    """Anthropic Messages client: no sampling params, thinking-block aware."""

    def __init__(self, model_name: str, api_key: str, **kwargs: Any) -> None:
        super().__init__(model_name, api_key, **kwargs)
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError("anthropic not installed — run: pip install -q anthropic") from e
        self.client = Anthropic(api_key=api_key)

    def _call_api(self, prompt, max_tokens, temperature, system_prompt):
        cfg = self.config
        kwargs: Dict[str, Any] = {
            "model": cfg["api_name"],
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if cfg.get("supports_temperature"):
            kwargs["temperature"] = temperature
        if cfg.get("anthropic_effort"):
            kwargs["extra_body"] = {"output_config": {"effort": cfg["anthropic_effort"]}}

        response = self.client.messages.create(**kwargs)

        texts, thoughts = [], []
        for block in response.content or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                texts.append(getattr(block, "text", "") or "")
            elif btype == "thinking":
                thoughts.append(getattr(block, "thinking", "") or "")
        return {
            "response": "".join(texts),
            "input_tokens": response.usage.input_tokens or 0,
            "output_tokens": response.usage.output_tokens or 0,
            "reasoning_tokens": None,
            "hidden_reasoning": "\n\n".join(t for t in thoughts if t) or None,
            "finish_reason": response.stop_reason,
        }


# ============================================================================
# SECTION 6: TOGETHER.AI CLIENT (Llama 4 Maverick)
# ============================================================================

class TogetherClient(BaseModelClient):
    """Together.ai client (OpenAI-compatible chat interface)."""

    def __init__(self, model_name: str, api_key: str, **kwargs: Any) -> None:
        super().__init__(model_name, api_key, **kwargs)
        try:
            from together import Together
        except ImportError as e:
            raise ImportError("together not installed — run: pip install -q together") from e
        self.client = Together(api_key=api_key)

    def _call_api(self, prompt, max_tokens, temperature, system_prompt):
        cfg = self.config
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        kwargs: Dict[str, Any] = {"model": cfg["api_name"], "messages": messages,
                                  "max_tokens": max_tokens}
        if cfg.get("supports_temperature"):
            kwargs["temperature"] = temperature
        response = self.client.chat.completions.create(**kwargs)
        return {
            "response": response.choices[0].message.content or "",
            "input_tokens": response.usage.prompt_tokens or 0,
            "output_tokens": response.usage.completion_tokens or 0,
            "reasoning_tokens": None,
            "hidden_reasoning": None,
            "finish_reason": response.choices[0].finish_reason,
        }


# ============================================================================
# SECTION 7: CLIENT FACTORY
# ============================================================================

_CLIENT_CLASSES: Dict[str, type] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "deepinfra": OpenAICompatibleClient,
    #"novita": OpenAICompatibleClient,
   #"together": TogetherClient,
}


def create_client(model_name: str,
                  api_keys: Optional[Dict[str, Optional[str]]] = None,
                  **client_kwargs: Any) -> BaseModelClient:
    """Create a client by registry key (e.g. 'gpt-5', 'gpt-5.6-sol')."""
    if model_name not in MODEL_IDS:
        raise ValueError(f"Unknown model_name: {model_name!r}. "
                         f"Valid: {sorted(MODEL_IDS)}")
    api_keys = api_keys if api_keys is not None else load_api_keys(verbose=False)
    provider = MODEL_IDS[model_name]["provider"]
    key = api_keys.get(provider)
    if not key:
        raise ValueError(f"API key missing for provider {provider!r} (model "
                         f"{model_name!r}). Add the Kaggle Secret "
                         f"{PROVIDER_KEY_NAMES.get(provider, '?')} and attach it.")
    return _CLIENT_CLASSES[provider](model_name, key, **client_kwargs)


# ============================================================================
# SECTION 8: MULTI-CLIENT ORCHESTRATOR
# ============================================================================

class ExperimentModelSuite:
    """
    Holds the five clients, created lazily on first access.

    Accessors: gpt5, claude_sonnet, llama_maverick, claude_opus_paraphraser,
               judge, client_for(name)
    """

    def __init__(self, api_keys: Optional[Dict[str, Optional[str]]] = None,
                 client_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.api_keys = api_keys or load_api_keys()
        self.client_kwargs = client_kwargs or {}
        self._clients: Dict[str, BaseModelClient] = {}

    def _get(self, model_name: str) -> BaseModelClient:
        if model_name not in self._clients:
            self._clients[model_name] = create_client(
                model_name, api_keys=self.api_keys, **self.client_kwargs)
        return self._clients[model_name]

    def client_for(self, model_name: str) -> BaseModelClient:
        """Generic accessor by registry key."""
        return self._get(model_name)

    @property
    def gpt5(self) -> BaseModelClient:
        return self._get("gpt-5")

    @property
    def claude_sonnet(self) -> BaseModelClient:
        return self._get("claude-sonnet-5-5")

    @property
    def llama_maverick(self) -> BaseModelClient:
        return self._get("llama-4-maverick")

    @property
    def claude_opus_paraphraser(self) -> BaseModelClient:
        return self._get(PARAPHRASER_MODEL)

    @property
    def judge(self) -> BaseModelClient:
        return self._get(JUDGE_MODEL)

    def all_test_models(self) -> Dict[str, BaseModelClient]:
        return {name: self._get(name) for name in TEST_MODELS}

    def total_cost_summary(self) -> Dict[str, Any]:
        summary: Dict[str, Any] = {n: c.stats() for n, c in self._clients.items()}
        summary["TOTAL"] = {
            "total_cost_usd": round(sum(c.estimated_cost_usd()
                                        for c in self._clients.values()), 4),
            "total_calls": sum(c.total_calls for c in self._clients.values()),
            "total_errors": sum(c.total_errors for c in self._clients.values()),
        }
        return summary

    def save_cost_log(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump({"timestamp": datetime.now().isoformat(),
                       "stats": self.total_cost_summary()}, f, indent=2)

    def smoke_test(self, **kwargs: Any) -> Dict[str, Dict[str, Any]]:
        """Convenience alias for models.smoke_test(suite)."""
        return smoke_test(self, **kwargs)


# ============================================================================
# SECTION 9: SMOKE TEST (one tiny real call per client)
# ============================================================================

def smoke_test(suite: ExperimentModelSuite,
               test_prompt: str = "Reply with just the word 'READY' and nothing else.",
               max_tokens: int = 16, verbose: bool = True
               ) -> Dict[str, Dict[str, Any]]:
    """
    One real call to each of the five clients (~$0.05 total). The model
    floor (min_output_tokens) still applies, so reasoning models can think.
    """
    if verbose:
        print("=" * 70)
        print("SMOKE TEST — one real API call per client (~$0.05)")
        print("=" * 70)
    clients: List[Tuple[str, str]] = [
        ("gpt-5", "test model"),
        ("claude-sonnet-5-5", "test model"),
        ("llama-4-maverick", "test model"),
        (PARAPHRASER_MODEL, "paraphraser"),
        (JUDGE_MODEL, "judge"),
    ]
    results: Dict[str, Dict[str, Any]] = {}
    for name, role in clients:
        label = f"{name} ({role})"
        try:
            client = suite._get(name)
        except Exception as e:  # missing key / SDK
            results[label] = {"error": f"{type(e).__name__}: {e}", "response": None}
            if verbose:
                print(f"\n  ✗ {label}: could not create client — {e}")
            continue
        r = client.generate(prompt=test_prompt, max_tokens=max_tokens,
                            temperature=0.0, retry_on_error=False)
        results[label] = r
        if verbose:
            if r["error"]:
                print(f"\n  ✗ {label}: FAILED — {r['error']}")
            else:
                print(f"\n  ✓ {label}: OK {(r['response'] or '').strip()[:40]!r}")
                print(f"      latency {r['latency_s']}s, in={r['input_tokens']}, "
                      f"out={r['output_tokens']}, reasoning={r.get('reasoning_tokens')}")
    if verbose:
        print("\n" + "=" * 70)
        print(json.dumps(suite.total_cost_summary(), indent=2))
    return results


# ============================================================================
# SECTION 10: MODULE VERIFICATION (structural, no API calls)
# ============================================================================

def verify_models_module() -> None:
    """Structural self-test. Raises AssertionError on failure. No API calls."""
    print("=" * 70)
    print("MODELS MODULE VERIFICATION (no API calls)")
    print("=" * 70)

    print("\n1. Model registry:")
    assert len(MODEL_IDS) == 5
    for name, info in MODEL_IDS.items():
        for k in ("provider", "api_name", "supports_temperature", "min_output_tokens"):
            assert k in info, f"{name} missing {k}"
        assert name in MODEL_PRICING and name in MODEL_ROLES
        print(f"   ✓ {name:<20} → {info['provider']:<9} {info['api_name']}")

    print("\n2. Roles:")
    assert TEST_MODELS == ["gpt-5", "claude-sonnet-5-5", "llama-4-maverick"]
    assert MODEL_ROLES[PARAPHRASER_MODEL] == "paraphraser"
    assert MODEL_ROLES[JUDGE_MODEL] == "llm_judge"
    assert JUDGE_MODEL not in TEST_MODELS, "judge must differ from test models"
    print(f"   ✓ TEST_MODELS = {TEST_MODELS}")
    print(f"   ✓ PARAPHRASER = {PARAPHRASER_MODEL}, JUDGE = {JUDGE_MODEL}")

    print("\n3. Parameter rules:")
    for name in ("gpt-5", "gpt-5.6-sol", "claude-sonnet-5-5", "claude-opus-4-7"):
        assert MODEL_IDS[name]["supports_temperature"] is False
    assert MODEL_IDS["llama-4-maverick"]["supports_temperature"] is True
    assert MODEL_IDS["gpt-5"]["reasoning_model"] and MODEL_IDS["gpt-5.6-sol"]["reasoning_model"]
    print("   ✓ temperature sent only to llama-4-maverick")
    assert MODEL_IDS["llama-4-maverick"]["provider"] == "deepinfra"
    assert issubclass(OpenAICompatibleClient, OpenAIClient)
    print(f"   ✓ llama-4-maverick served by {MODEL_IDS['llama-4-maverick']['provider']} "
          f"({MODEL_IDS['llama-4-maverick']['base_url']})")
    print("   ✓ OpenAI reasoning models use max_completion_tokens")

    print("\n4. Client classes and factory:")
    for cls in (OpenAIClient, OpenAICompatibleClient, AnthropicClient, TogetherClient):
        assert issubclass(cls, BaseModelClient)
    assert {i["provider"] for i in MODEL_IDS.values()} <= set(_CLIENT_CLASSES)
    assert hasattr(ExperimentModelSuite, "smoke_test")
    print("   ✓ OpenAIClient / OpenAICompatibleClient / AnthropicClient / TogetherClient")
    print("   ✓ ExperimentModelSuite.smoke_test() alias present")

    print("\n5. Retry / empty-response logic (fake client):")

    class _Fake(BaseModelClient):
        def __init__(self, outputs):
            super().__init__("gpt-5", "x", max_retries=3, retry_delay=0)
            self.outputs = list(outputs)
            self.calls = 0

        def _call_api(self, prompt, max_tokens, temperature, system_prompt):
            self.calls += 1
            out = self.outputs.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

    class _HTTP400(Exception):
        status_code = 400

    f = _Fake([_HTTP400("bad param")])
    r = f.generate("x")
    assert r["error"] and f.calls == 1, "400 must not be retried"
    f = _Fake([RuntimeError("timeout"), {"response": "ok", "input_tokens": 1,
                                         "output_tokens": 2, "finish_reason": "stop"}])
    r = f.generate("x")
    assert r["error"] is None and r["attempt"] == 2
    f = _Fake([{"response": "", "input_tokens": 5, "output_tokens": 16000,
                "finish_reason": "length"}])
    r = f.generate("x")
    assert r["error"].startswith("EmptyResponseError") and f.total_output_tokens == 16000
    assert f.effective_max_tokens(10) == 16000
    print("   ✓ HTTP 400 fails fast (no retry)")
    print("   ✓ transient error retried")
    print("   ✓ empty response → error, tokens still billed")
    print("   ✓ max_tokens raised to model floor")

    print("\n" + "=" * 70)
    print("STRUCTURAL VERIFICATION PASSED")
    print("=" * 70)


__all__ = [
    "MODEL_IDS", "MODEL_PRICING", "MODEL_ROLES", "TEST_MODELS",
    "PARAPHRASER_MODEL", "JUDGE_MODEL", "override_model_config",
    "load_api_keys", "BaseModelClient", "OpenAIClient", "AnthropicClient",
    "TogetherClient", "OpenAICompatibleClient", "EmptyResponseError", "create_client",
    "PROVIDER_KEY_NAMES", "OPENAI_COMPATIBLE_BASE_URLS",
    "ExperimentModelSuite", "smoke_test", "verify_models_module",
]

if __name__ == "__main__":
    verify_models_module()
