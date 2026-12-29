"""Provider-neutral OpenAI-compatible adapter with DeepSeek Flash cost controls.

This module intentionally never exposes the API-key value. The key is fetched only
inside ``build_client`` and passed directly to the SDK client constructor.
"""

from __future__ import annotations

import os
import time
import json
import hashlib
import re
from uuid import uuid4
import httpx
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APITimeoutError, APIConnectionError

from .failure_attribution import BudgetExceeded, ModelCall, RunBudget, RunUsage, _check_budget, _estimate_tokens


@dataclass(frozen=True)
class Pricing:
    """Price per one million tokens, in the configured currency."""

    currency: str
    input_uncached_per_million: float
    input_cached_per_million: float
    output_per_million: float
    tier_threshold_tokens: int = 0
    input_long_per_million: float = 0.0
    output_long_per_million: float = 0.0


@dataclass(frozen=True)
class AdapterConfig:
    """Non-secret runtime configuration loaded from environment variables."""

    base_url: str
    model: str
    timeout_seconds: float
    pricing: Pricing
    budget: RunBudget
    max_cost_cny: float
    thinking_type: str
    temperature: float = 0.0
    top_p: float = 1.0
    json_mode: bool = True
    max_output_tokens: int = 4096
    max_output_tokens_ceiling: int = 16384
    credential_variable: str = 'LLM_API_KEY'
    enable_thinking: bool | None = None
    thinking_budget: int | None = None
    min_request_interval_seconds: float = 0.0
    transport_retries: int = 0
    provider_managed_tokens: bool = False


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def load_config() -> AdapterConfig:
    """Load non-secret settings. This function never reads the key variable."""
    load_dotenv(override=False)
    pricing = Pricing(
        currency=os.getenv("PRICE_CURRENCY", "CNY"),
        input_uncached_per_million=_env_float("INPUT_PRICE_CNY_PER_MILLION", 1.0),
        input_cached_per_million=_env_float("CACHED_INPUT_PRICE_CNY_PER_MILLION", 0.02),
        output_per_million=_env_float("OUTPUT_PRICE_CNY_PER_MILLION", 4.0),
    )
    return AdapterConfig(
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        model=os.getenv("LLM_MODEL", "deepseek-flash"),
        timeout_seconds=_env_float("REQUEST_TIMEOUT_SECONDS", 60.0),
        pricing=pricing,
        budget=RunBudget(
            max_requests=_env_int("MAX_API_REQUESTS", 1),
            max_prompt_tokens=_env_int("MAX_PROMPT_TOKENS", 20000),
            max_completion_tokens=_env_int("MAX_COMPLETION_TOKENS", 2500),
            max_cost_cny=0.0,
        ),
        max_cost_cny=_env_float("MAX_COST_CNY", 1.0),
        thinking_type=os.getenv("DEEPSEEK_THINKING", "disabled"),
        temperature=_env_float("MODEL_TEMPERATURE", 0.0),
        top_p=_env_float("MODEL_TOP_P", 1.0),
        json_mode=os.getenv("MODEL_OUTPUT_FORMAT", "json").lower() == "json",
        max_output_tokens=_env_int("MAX_OUTPUT_TOKENS_PER_REQUEST", 4096),
        max_output_tokens_ceiling=_env_int("MAX_OUTPUT_TOKENS_CEILING", 16384),
    )


def build_client(config: AdapterConfig) -> OpenAI:
    """Build the SDK client; the key never leaves this process or enters logs/files."""
    # Do not print, validate, mask, hash, or otherwise expose this value.
    api_key = os.environ.get(config.credential_variable)
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not configured for the runtime process.")
    return OpenAI(api_key=api_key, base_url=config.base_url, timeout=config.timeout_seconds, max_retries=0)


def _cost_cny(prompt_tokens: int, completion_tokens: int, pricing: Pricing) -> float:
    long_input = pricing.tier_threshold_tokens and prompt_tokens > pricing.tier_threshold_tokens
    return (
        prompt_tokens * (pricing.input_long_per_million if long_input else pricing.input_uncached_per_million) / 1_000_000
        + completion_tokens * (pricing.output_long_per_million if long_input else pricing.output_per_million) / 1_000_000
    )


class OutputIncomplete(RuntimeError):
    """Response cannot be scored; resume after inspecting the output limit."""


class RequestFailed(RuntimeError):
    """Sanitized transport error; never retain SDK exception text."""

    def __init__(self, message, failure_kind='unknown', retryable=False):
        super().__init__(message)
        self.failure_kind = failure_kind
        self.retryable = retryable


class RequestPaused(BudgetExceeded):
    """A pause marker stopped the next transport attempt before it started."""


def _http_diagnostic(detail, request_id):
    """Store recognized diagnostics, never the provider's raw error message."""
    diagnostic = {}
    if isinstance(request_id, str) and re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', request_id):
        diagnostic['provider_request_id'] = request_id
    message = detail.get('message')
    message = message[:8192].lower() if isinstance(message, str) else ''
    allowed = ('max_tokens', 'max_completion_tokens', 'response_format', 'messages',
               'temperature', 'top_p', 'enable_thinking', 'model')
    parameter = detail.get('param')
    diagnostic['reported_parameter'] = parameter if isinstance(parameter, str) and parameter in allowed else None
    diagnostic['mentioned_parameters'] = [name for name in allowed if re.search(r'\b'+name+r'\b', message)]
    if 'json' in message and 'message' in message and any(w in message for w in ('must', 'contain', 'include')):
        cause = 'json_message_requirement'
    elif re.search(r'context length|context window|input length|too many tokens', message):
        cause = 'context_or_input_length'
    elif re.search(r'must be (?:between|less|greater)|out of range|maximum allowed|valid range', message):
        cause = 'parameter_range'
    elif re.search(r'not supported|unsupported', message):
        cause = 'unsupported_parameter_or_value'
    else:
        cause = 'unclassified_provider_error'
    diagnostic['cause_category'] = cause
    diagnostic['provider_message_available'] = bool(message)
    return diagnostic


def make_model_call(config: AdapterConfig, usage: RunUsage | None = None, journal: Path | None = None,
                     *, attempt_journal=None, client_factory=None, pause_marker: Path | None = None,
                     omit_response_format=False, response_sink=None, prompt_reserve=None) -> ModelCall:
    """Create a tracked model callback; making a request occurs only when called."""
    tracked_usage = usage if usage is not None else RunUsage()
    request_events: list[dict[str, Any]] = []
    last_request_started = 0.0
    if config.max_output_tokens < 1 or config.max_output_tokens_ceiling < config.max_output_tokens:
        raise ValueError("Invalid per-request output limits.")
    if type(config.transport_retries) is not int or not 0 <= config.transport_retries <= 6:
        raise ValueError('Transient transport retries must be an integer from zero to six.')
    if config.pricing.currency != "CNY" or any(v < 0 for v in (
        config.pricing.input_uncached_per_million, config.pricing.input_cached_per_million,
        config.pricing.output_per_million,
        config.max_cost_cny, config.budget.max_prompt_tokens, config.budget.max_completion_tokens,
    )):
        raise ValueError("Invalid currency, pricing, or budget.")
    # All attempts are durable, including truncated responses and transport failures.
    if journal and journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            tracked_usage.requests += 1
            tracked_usage.prompt_tokens += event["prompt_tokens"]
            tracked_usage.completion_tokens += event["completion_tokens"]
            tracked_usage.estimated_cost_cny += event["estimated_cost_cny"]

    if attempt_journal is not None and journal is not None:
        raise ValueError('Configure only one request journal writer.')
    client = (client_factory or build_client)(config)
    intent = None

    def persist(event: dict[str, Any]) -> None:
        if attempt_journal is not None:
            event = attempt_journal.complete(intent, [event])[0]
        request_events.append(event)
        if journal:
            journal.parent.mkdir(parents=True, exist_ok=True)
            with journal.open("a", encoding="utf-8") as output:
                output.write(json.dumps(event, ensure_ascii=True) + "\n")
                output.flush()

    def call(prompt: str) -> str:
        return recover(prompt, config.max_output_tokens)

    def call_with_output_limit(prompt: str, output_limit: int, retry_ceiling: int | None = None) -> str:
        ceiling=retry_ceiling if retry_ceiling is not None else output_limit
        if (type(output_limit) is not int or output_limit < 1 or
                type(ceiling) is not int or ceiling < output_limit or
                ceiling > config.max_output_tokens_ceiling):
            raise ValueError('Per-stage output limit must be positive and within the configured ceiling.')
        return recover(prompt, output_limit, ceiling)

    def recover(prompt, output_limit, stage_ceiling=None):
        logical_call_id = uuid4().hex if attempt_journal is not None else None
        for recovery_attempt in range(config.transport_retries + 1):
            try:
                return attempt(prompt, output_limit, stage_ceiling, logical_call_id,
                               'retry' if recovery_attempt else 'initial')
            except RequestFailed as error:
                if not error.retryable or recovery_attempt >= config.transport_retries:
                    raise
                # Every SDK attempt is separately journaled and reserved. attempt()
                # checks all budgets again before sending the repeated request.
                time.sleep(2 ** recovery_attempt)

    def attempt(prompt, output_limit, stage_ceiling, logical_call_id, attempt_kind):
        nonlocal last_request_started, intent
        if config.json_mode and 'json' not in prompt.lower():
            prompt = 'Respond with one JSON object.\n' + prompt
        prompt_tokens_estimate = (prompt_reserve(prompt) if prompt_reserve is not None
                                  else _estimate_tokens(prompt))
        _check_budget(config.budget, tracked_usage, prompt_tokens_estimate)
        if config.budget.max_prompt_tokens and tracked_usage.prompt_tokens + prompt_tokens_estimate > config.budget.max_prompt_tokens:
            raise RuntimeError("Prompt token budget would be exceeded.")
        if config.budget.max_completion_tokens and tracked_usage.completion_tokens + output_limit > config.budget.max_completion_tokens:
            raise BudgetExceeded("Cumulative output budget cannot reserve a complete request; increase budget and resume.")
        estimated_request_cost = _cost_cny(
            prompt_tokens_estimate,
            output_limit,
            config.pricing,
        )
        if config.pricing.tier_threshold_tokens:
            # Character-based estimates cannot establish tokenizer tier membership.
            # Reserve using the highest supplied tier; actual usage is priced below.
            estimated_request_cost = max(estimated_request_cost,
                (prompt_tokens_estimate * config.pricing.input_long_per_million
                 + output_limit * config.pricing.output_long_per_million) / 1_000_000)
        cost_limits = [limit for limit in (config.max_cost_cny, config.budget.max_cost_cny) if limit]
        if cost_limits and tracked_usage.estimated_cost_cny + estimated_request_cost > min(cost_limits):
            raise BudgetExceeded("CNY cost budget would be exceeded before the request.")
        effective_ceiling = min(stage_ceiling or config.max_output_tokens_ceiling,
                                config.max_output_tokens_ceiling)
        wait_for = config.min_request_interval_seconds - (time.perf_counter() - last_request_started)
        if wait_for > 0:
            time.sleep(wait_for)
        if pause_marker is not None and pause_marker.exists():
            raise RequestPaused('Pause marker present; no new request was sent.')
        started = time.perf_counter()
        last_request_started = started
        request_kwargs = {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if not config.provider_managed_tokens:
            request_kwargs['max_tokens'] = output_limit
        sent_json_mode = config.json_mode and not omit_response_format
        if sent_json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}
        request_kwargs["temperature"] = config.temperature
        request_kwargs["top_p"] = config.top_p
        if config.thinking_type:
            request_kwargs["extra_body"] = {"thinking": {"type": config.thinking_type}}
        if config.enable_thinking is not None:
            request_kwargs['extra_body'] = {'enable_thinking': config.enable_thinking}
        if config.thinking_budget is not None:
            if type(config.thinking_budget) is not int or config.thinking_budget < 1:
                raise ValueError('Thinking budget must be a positive integer.')
            request_kwargs.setdefault('extra_body', {})['thinking_budget'] = config.thinking_budget
        if attempt_journal is not None:
            context = dict(call.request_context, output_limit=output_limit,
                           prompt_token_reserve=prompt_tokens_estimate,
                           logical_call_id=logical_call_id, attempt_kind=attempt_kind)
            if omit_response_format:
                context['response_format_omitted'] = True
            intent = attempt_journal.begin(config.model, context['stage_id'], prompt,
                                           estimated_request_cost, context)
        tracked_usage.requests += 1
        try:
            response = client.chat.completions.create(**request_kwargs)
        except APIStatusError as exc:
            tracked_usage.prompt_tokens += prompt_tokens_estimate
            tracked_usage.completion_tokens += output_limit
            tracked_usage.estimated_cost_cny += estimated_request_cost
            error_code = None
            error_type = None
            body = exc.body if isinstance(exc.body, dict) else {}
            detail = body.get('error') if isinstance(body.get('error'), dict) else body
            candidate_code = detail.get('code') if isinstance(detail, dict) else None
            candidate_type = detail.get('type') if isinstance(detail, dict) else None
            safe_pattern = re.compile(r'^[A-Za-z][A-Za-z0-9_.-]{0,63}$')
            if isinstance(candidate_code, str) and safe_pattern.fullmatch(candidate_code):
                error_code = candidate_code
            if isinstance(candidate_type, str) and safe_pattern.fullmatch(candidate_type):
                error_type = candidate_type
            persist({"request_number": tracked_usage.requests, "status": "http_error",
                     "http_status": int(exc.status_code), "error_code": error_code,
                     "provider_error_type": error_type,
                     "diagnostic": {**_http_diagnostic(detail, getattr(exc, 'request_id', None)
                                                       or body.get('request_id')
                                                       or exc.response.headers.get('x-dashscope-request-id')),
                                    'request_json_mode':sent_json_mode,
                                    'message_contains_json':'json' in prompt.lower(),
                                    'output_limit':output_limit},
                     "prompt_tokens": prompt_tokens_estimate, "completion_tokens": output_limit,
                     "estimated_cost_cny": estimated_request_cost, "usage_source": "reserved_unknown",
                     "latency_ms": round((time.perf_counter()-started)*1000, 2)})
            safe_code = error_code if error_code else 'no_allowlisted_code'
            raise RequestFailed(f"API request failed: HTTP {int(exc.status_code)} ({safe_code}).") from None
        except Exception as exc:
            # Usage on failed requests is unknown. Reserve the full request instead
            # of under-reporting it, and never serialize a potentially secret SDK error.
            tracked_usage.prompt_tokens += prompt_tokens_estimate
            tracked_usage.completion_tokens += output_limit
            tracked_usage.estimated_cost_cny += estimated_request_cost
            if isinstance(exc, (APITimeoutError, TimeoutError)):
                failure_kind = 'timeout'
            elif isinstance(exc, (APIConnectionError, ConnectionError)):
                failure_kind = 'connection'
            else:
                failure_kind = 'unclassified_sdk_error'
            # Inspect types only: never serialize exception text, URLs or headers.
            cause = exc
            transport_cause = 'unknown'
            seen_causes = set()
            cause_types = ((httpx.ConnectTimeout, 'connect_timeout'),
                           (httpx.ReadTimeout, 'read_timeout'),
                           (httpx.WriteTimeout, 'write_timeout'),
                           (httpx.PoolTimeout, 'pool_timeout'),
                           (httpx.ConnectError, 'connect_error'),
                           (httpx.ReadError, 'read_error'),
                           (httpx.WriteError, 'write_error'),
                           (httpx.RemoteProtocolError, 'remote_protocol_error'))
            for _ in range(8):
                if cause is None or id(cause) in seen_causes:
                    break
                seen_causes.add(id(cause))
                match = next((label for cls, label in cause_types if isinstance(cause, cls)), None)
                if match:
                    transport_cause = match
                    break
                cause = cause.__cause__ or cause.__context__
            persist({"request_number": tracked_usage.requests, "status": "transport_error",
                      "failure_kind": failure_kind,
                      "transport_cause": transport_cause,
                     "prompt_tokens": prompt_tokens_estimate, "completion_tokens": output_limit,
                     "estimated_cost_cny": estimated_request_cost, "usage_source": "reserved_unknown",
                     "latency_ms": round((time.perf_counter()-started)*1000, 2)})
            raise RequestFailed("API request failed; details suppressed to protect credentials.",
                                failure_kind=failure_kind,
                                retryable=failure_kind in ('timeout', 'connection')) from None
        elapsed = time.perf_counter() - started
        text = response.choices[0].message.content or ""
        api_usage = getattr(response, "usage", None)
        has_usage = api_usage is not None
        prompt_tokens = getattr(api_usage, "prompt_tokens", prompt_tokens_estimate)
        completion_tokens = getattr(api_usage, "completion_tokens", output_limit)
        request_number = tracked_usage.requests
        tracked_usage.prompt_tokens += prompt_tokens
        tracked_usage.completion_tokens += completion_tokens
        cost_cny = (_cost_cny(prompt_tokens, completion_tokens, config.pricing)
                    if has_usage else estimated_request_cost)
        tracked_usage.estimated_cost_cny += cost_cny
        finish_reason = getattr(response.choices[0], "finish_reason", "stop")
        response_metadata = {}
        if response_sink is not None and finish_reason == 'stop' and text.strip():
            response_metadata = response_sink(intent, text)
        persist({
            "request_number": request_number,
            "status": "ok" if finish_reason == "stop" else "incomplete",
            "finish_reason": finish_reason,
            "output_limit": None if config.provider_managed_tokens else output_limit,
            "output_reservation": output_limit,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "usage_source": "provider" if has_usage else "reserved_unknown",
            "output_limit_exceeded": completion_tokens > output_limit,
            **({'prompt_reserve_exceeded': prompt_tokens > prompt_tokens_estimate}
               if prompt_reserve is not None else {}),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_cny": cost_cny,
            "latency_ms": round(elapsed * 1000, 2),
            **response_metadata,
        })
        if finish_reason == "length":
            if config.provider_managed_tokens:
                raise OutputIncomplete('Provider truncated output; partial answer rejected.')
            if output_limit < effective_ceiling:
                return attempt(prompt, min(output_limit * 2, effective_ceiling), effective_ceiling,
                               logical_call_id, 'output_expansion')
            raise OutputIncomplete("Output truncated at configured ceiling; increase ceiling and resume. No prediction accepted.")
        if finish_reason != "stop" or not text.strip():
            raise OutputIncomplete("Response incomplete or empty; no prediction accepted.")
        return text

    call.tracks_usage = True
    call.usage = tracked_usage
    call.request_events = request_events
    call.config = config
    call.with_output_limit = call_with_output_limit
    call.attempt_journal = attempt_journal
    call.request_context = {}
    return call
