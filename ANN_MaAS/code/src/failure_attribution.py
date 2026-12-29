"""LLM-based failure attribution strategies and label-isolated evaluation metrics."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ModelCall = Callable[[str], str]


@dataclass(frozen=True)
class RunBudget:
    """Hard limits for a future API run; zero means no budget is granted."""

    max_requests: int = 0
    max_prompt_tokens: int = 0
    max_completion_tokens: int = 0
    max_cost_cny: float = 0.0


@dataclass
class RunUsage:
    """Cumulative usage estimated or returned by the model adapter."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_cny: float = 0.0


class BudgetExceeded(RuntimeError):
    """Raised before a request that would exceed a configured run budget."""


def _agent_name(turn: dict[str, Any]) -> str | None:
    """Extract a stable candidate agent name from either Who&When schema."""
    name = turn.get("name")
    role = turn.get("role") or ""
    candidate = str(name).strip() if name else ""
    if not candidate:
        candidate = re.sub(r"\s*\([^)]*\)\s*$", "", role).strip()
    if not candidate or candidate.lower() in {"human", "user", "computer_terminal"}:
        return None
    return candidate


def build_model_input(record: dict[str, Any]) -> dict[str, Any]:
    """Whitelist only query and trace fields; never pass labels/reference answers."""
    history = record.get("history") or []
    turns = []
    for index, turn in enumerate(history):
        turns.append(
            {
                "step": index,
                "agent": _agent_name(turn),
                "role": turn.get("role"),
                "content": turn.get("content", ""),
            }
        )
    candidates = list(dict.fromkeys(t["agent"] for t in turns if t["agent"]))
    return {"question": record.get("question", ""), "history": turns, "candidate_agents": candidates}


def _trace_text(model_input: dict[str, Any], start: int = 0, end: int | None = None) -> str:
    turns = model_input["history"]
    selected = turns[start:end]
    return "\n".join(
        f"[{turn['step']}] agent={turn['agent'] or turn['role'] or 'unknown'}\n{turn['content']}"
        for turn in selected
    )


def _parse_json_response(response: str) -> dict[str, Any]:
    """Parse a JSON object, allowing a single fenced JSON block from an LLM."""
    text = response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model response does not contain a JSON object.")
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response JSON must be an object.")
    return value


def _normalise_prediction(payload: dict[str, Any], candidate_agents: list[str]) -> dict[str, Any]:
    agent = payload.get("agent")
    step = payload.get("step")
    if agent is not None:
        agent = str(agent).strip()
        if agent not in candidate_agents:
            raise ValueError(f"Predicted agent {agent!r} is not in the trace candidates.")
    if step is not None:
        if isinstance(step, bool):
            raise ValueError("Predicted step must be a zero-based integer.")
        try:
            parsed_step = int(step)
        except (TypeError, ValueError) as exc:
            raise ValueError("Predicted step must be a zero-based integer.") from exc
        if str(parsed_step) != str(step).strip() and not isinstance(step, int):
            raise ValueError("Predicted step must be an integer, not a decimal or mixed string.")
        step = parsed_step
    return {"agent": agent, "step": step}


def _request(model_call: ModelCall, prompt: str, candidates: list[str]) -> dict[str, Any]:
    return _normalise_prediction(_parse_json_response(model_call(prompt)), candidates)


def all_at_once(record: dict[str, Any], model_call: ModelCall) -> dict[str, Any]:
    """Attribute agent and earliest decisive step from the complete trace in one call."""
    data = build_model_input(record)
    prompt = f"""You diagnose a failed multi-agent run. Identify the earliest decisive error turn and the agent responsible for introducing it.
Use only the query and trace below. Step numbering is zero-based. Trace causal provenance, not just the turn that most clearly states a wrong conclusion.
First find the earliest unsupported, incorrect, or task-violating assumption that materially causes failure. If a later agent merely repeats, approves, summarizes, or terminates after an earlier agent introduced that assumption, attribute the failure to the earlier originating turn, not the later confirmation. Do not blame a verifier solely because it failed to catch an earlier error; blame it only when its own independent action first introduces the decisive error.
Do not assume the final failed turn is the root cause. Compare the information available at each turn against the original query and earlier evidence. Candidate turns may be thoughts, tool requests, tool results, or final answers; choose the turn where the causal mistake first enters the trace.
When candidate_agents is non-empty and the trace has turns, you MUST choose one candidate agent and one in-range integer step. Do not abstain with null. Before returning, verify that the selected step is in [0, {len(data['history']) - 1}] and that the selected agent authored that turn.
Return exactly one JSON object with no markdown or explanation: {{\"agent\": string, \"step\": integer}}.

Query:
{data['question']}

Candidate agents: {json.dumps(data['candidate_agents'], ensure_ascii=False)}
Trace:
{_trace_text(data)}
"""
    prediction = _request(model_call, prompt, data["candidate_agents"])
    if data["candidate_agents"] and data["history"] and prediction["agent"] is None:
        raise ValueError("All-at-once must select a candidate agent for a non-empty trace.")
    if data["history"] and prediction["step"] is None:
        raise ValueError("All-at-once must return a step for a non-empty trace.")
    if prediction["step"] is not None and not 0 <= prediction["step"] < len(data["history"]):
        raise ValueError("Predicted step is outside the supplied trace.")
    return prediction


def step_by_step(record: dict[str, Any], model_call: ModelCall) -> dict[str, Any]:
    """Inspect turns in order and stop at the first turn judged to introduce a decisive error."""
    data = build_model_input(record)
    for index, turn in enumerate(data["history"]):
        prompt = f"""You diagnose a failed multi-agent run one turn at a time. Decide whether the CURRENT turn introduces a material error that causally leads to final failure. Do not label a merely later symptom as the root cause. Steps are zero-based.
Use only the query and trace prefix below. Return JSON only: {{\"is_error\": boolean, \"agent\": string|null}}. If true, agent must be selected exactly from candidate_agents.

Query:
{data['question']}
Candidate agents: {json.dumps(data['candidate_agents'], ensure_ascii=False)}
Current step: {index}
Trace prefix:
{_trace_text(data, end=index + 1)}
"""
        payload = _parse_json_response(model_call(prompt))
        if not isinstance(payload.get("is_error"), bool):
            raise ValueError("Step-by-step response must contain boolean is_error.")
        if payload["is_error"]:
            agent = payload.get("agent") or turn.get("agent")
            if agent not in data["candidate_agents"]:
                raise ValueError(f"Predicted agent {agent!r} is not in the trace candidates.")
            return {"agent": agent, "step": index}
    return {"agent": None, "step": None}


def binary_search(record: dict[str, Any], model_call: ModelCall) -> dict[str, Any]:
    """Localize a decisive error by repeatedly selecting the half containing its first occurrence."""
    data = build_model_input(record)
    turns = data["history"]
    if not turns:
        return {"agent": None, "step": None}
    lo, hi = 0, len(turns)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        prompt = f"""You are localizing the earliest decisive error in a failed multi-agent run. Choose which contiguous half contains the FIRST turn that introduced the root-cause error. Steps are zero-based. Return JSON only: {{\"half\": \"left\"|\"right\"}}.

Query:
{data['question']}
Current range: [{lo}, {hi})
Left half [{lo}, {mid}):
{_trace_text(data, lo, mid)}
Right half [{mid}, {hi}):
{_trace_text(data, mid, hi)}
"""
        choice = _parse_json_response(model_call(prompt)).get("half")
        if choice == "left":
            hi = mid
        elif choice == "right":
            lo = mid
        else:
            raise ValueError("Binary-search response half must be 'left' or 'right'.")

    turn = turns[lo]
    prompt = f"""The suspected decisive error is at zero-based step {lo}. Identify which candidate agent authored this turn. Choose exactly one candidate. Return JSON only: {{\"agent\": string|null}}.
Query: {data['question']}
Candidates: {json.dumps(data['candidate_agents'], ensure_ascii=False)}
Suspected turn:
{_trace_text(data, lo, lo + 1)}
"""
    payload = _parse_json_response(model_call(prompt))
    agent = payload.get("agent") or turn.get("agent")
    if agent is not None and agent not in data["candidate_agents"]:
        raise ValueError(f"Predicted agent {agent!r} is not in the trace candidates.")
    return {"agent": agent, "step": lo}


STRATEGIES: dict[str, Callable[[dict[str, Any], ModelCall], dict[str, Any]]] = {
    "all_at_once": all_at_once,
    "step_by_step": step_by_step,
    "binary_search": binary_search,
}


def score_attributions(
    examples: Iterable[tuple[dict[str, Any], dict[str, Any]]], tolerances: tuple[int, ...] = (1, 2)
) -> dict[str, Any]:
    """Score (gold record, prediction) pairs with explicit denominators for invalid gold steps."""
    pairs = list(examples)
    total = len(pairs)
    agent_valid = [(gold, pred) for gold, pred in pairs if gold.get("culprit_agent_canonical", gold.get("culprit_agent")) is not None]
    step_valid = [
        (gold, pred)
        for gold, pred in pairs
        if type(gold.get("culprit_step")) is int
        and 0 <= gold["culprit_step"] < len(gold.get("history", []))
    ]
    agent_correct = sum(
        str(pred.get("agent") or "").casefold()
        == str(gold.get("culprit_agent_canonical", gold.get("culprit_agent")) or "").casefold()
        for gold, pred in agent_valid
    )
    def valid_pred_step(gold, pred):
        return type(pred.get("step")) is int and 0 <= pred["step"] < len(gold.get("history", []))

    step_correct = sum(valid_pred_step(gold, pred) and pred["step"] == gold["culprit_step"] for gold, pred in step_valid)
    metrics: dict[str, Any] = {
        "total": total,
        "agent": {"correct": agent_correct, "valid": len(agent_valid), "accuracy": _ratio(agent_correct, len(agent_valid))},
        "step_exact": {"correct": step_correct, "valid": len(step_valid), "accuracy": _ratio(step_correct, len(step_valid))},
        "step_invalid_gold": total - len(step_valid),
    }
    metrics["step_tolerance"] = {}
    for tolerance in tolerances:
        if type(tolerance) is not int or tolerance < 0:
            raise ValueError("Step tolerance must be non-negative.")
        correct = sum(
            valid_pred_step(gold, pred)
            and abs(pred["step"] - gold["culprit_step"]) <= tolerance
            for gold, pred in step_valid
        )
        metrics["step_tolerance"][str(tolerance)] = {
            "correct": correct,
            "valid": len(step_valid),
            "accuracy": _ratio(correct, len(step_valid)),
        }
    return metrics


def run_strategy(
    strategy_name: str, records: Iterable[dict[str, Any]], model_call: ModelCall
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Run one strategy over records and return gold/prediction pairs for offline scoring."""
    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown attribution strategy: {strategy_name}")
    strategy = STRATEGIES[strategy_name]
    return [(record, strategy(record, model_call)) for record in records]


class RetryExhausted(ValueError):
    """Prediction failed validation after the initial attempt plus bounded repairs."""

    def __init__(self, attempts: int, errors: list[dict[str, str]]):
        super().__init__(f"Prediction validation failed after {attempts} attempts.")
        self.attempts = attempts
        self.errors = errors


def _safe_validation_message(error: ValueError) -> str:
    """Keep response-derived text out of prompts/checkpoints while naming the failure."""
    message = str(error)
    if message.startswith("Model response does not contain"):
        return "Response did not contain a JSON object."
    if message.startswith("Model response JSON"):
        return "Response JSON had an invalid top-level shape."
    if message.startswith("Predicted agent") or message.startswith("agent must"):
        return "Agent was missing or not an exact trace candidate."
    if message.startswith("Predicted step") or message.startswith("step must"):
        return "Step was missing or not a valid zero-based integer."
    if message.startswith("All-at-once must select"):
        return "A candidate agent is required for a non-empty trace."
    if message.startswith("All-at-once must return"):
        return "A step is required for a non-empty trace."
    if message.startswith("Predicted step is outside"):
        return "Step was outside the trace range."
    return "Response failed local validation."


def run_strategy_with_correction(
    strategy: Callable[[dict[str, Any], ModelCall], dict[str, Any]],
    record: dict[str, Any],
    model_call: ModelCall,
    max_corrections: int = 6,
) -> tuple[dict[str, Any], int, list[dict[str, str]]]:
    """Retry malformed/out-of-range predictions, feeding prior output and validation error.

    ``max_corrections=6`` means one initial attempt plus at most six repair calls.
    Transport/budget failures are not blindly retried here; adapter budgets and
    checkpoint resume govern those separately.
    """
    if max_corrections < 0:
        raise ValueError("max_corrections must be non-negative")
    model_input = build_model_input(record)
    previous_output = ""
    errors: list[dict[str, str]] = []

    for attempt_number in range(1, max_corrections + 2):
        def repair_call(prompt: str) -> str:
            nonlocal previous_output
            if errors:
                prompt += (
                    "\n\nYour previous response failed local validation. Correct that response only; "
                    "keep the original task and trace unchanged.\n"
                    f"Previous response:\n{previous_output}\n"
                    f"Validation error:\n{errors[-1]['message']}\n"
                    "Return a corrected answer in the required format."
                )
            previous_output = model_call(prompt)
            return previous_output

        repair_call.tracks_usage = getattr(model_call, "tracks_usage", False)
        repair_call.request_events = getattr(model_call, "request_events", [])
        try:
            prediction = strategy(record, repair_call)
            agent = prediction.get("agent")
            step = prediction.get("step")
            if not isinstance(agent, str) or agent not in model_input["candidate_agents"]:
                raise ValueError("agent must exactly match a candidate agent in the trace")
            if type(step) is not int or not 0 <= step < len(model_input["history"]):
                raise ValueError("step must be an in-range zero-based integer for the trace")
            return prediction, attempt_number, errors
        except BudgetExceeded:
            raise
        except ValueError as exc:
            errors.append({"attempt": attempt_number, "type": type(exc).__name__,
                           "message": _safe_validation_message(exc)})
            if attempt_number > max_corrections:
                raise RetryExhausted(attempt_number, errors) from None
    raise AssertionError("unreachable retry loop exit")


def _estimate_tokens(text: str) -> int:
    """Conservative rough estimate used when an API adapter has no tokenizer usage."""
    return max(1, (len(text) + 3) // 4)


def _check_budget(budget: RunBudget, usage: RunUsage, prompt_tokens: int) -> None:
    if budget.max_requests <= usage.requests:
        raise BudgetExceeded("Maximum API request budget reached.")
    if budget.max_prompt_tokens and usage.prompt_tokens + prompt_tokens > budget.max_prompt_tokens:
        raise BudgetExceeded("Maximum prompt-token budget would be exceeded.")
    if budget.max_cost_cny and usage.estimated_cost_cny >= budget.max_cost_cny:
        raise BudgetExceeded("Maximum estimated CNY cost budget reached.")


def run_with_checkpoint(
    strategy_name: str,
    records: Iterable[dict[str, Any]],
    model_call: ModelCall,
    output_path: Path,
    budget: RunBudget,
    resume: bool = True,
    usage: RunUsage | None = None,
    strategy_fn: Callable[[dict[str, Any], ModelCall], dict[str, Any]] | None = None,
    max_corrections: int = 0,
) -> dict[str, Any]:
    """Run records with JSONL checkpoints; intended for an explicitly approved API adapter."""
    if strategy_name not in STRATEGIES:
        raise ValueError(f"Unknown attribution strategy: {strategy_name}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed: dict[tuple[str | None, str], dict[str, Any]] = {}
    if resume and output_path.exists():
        with output_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid checkpoint JSON at line {line_number}.") from exc
                if item.get("status") == "ok":
                    completed[(item.get("source_subset"), item["question_id"])] = item

    usage = usage if usage is not None else RunUsage()
    newly_completed = 0
    failures = 0
    strategy = strategy_fn or STRATEGIES[strategy_name]
    with output_path.open("a", encoding="utf-8", newline="\n") as output:
        for record in records:
            question_id = record.get("question_id")
            source_subset = record.get("source_subset")
            if (source_subset, question_id) in completed:
                continue
            prompt_input = json.dumps(build_model_input(record), ensure_ascii=False)
            prompt_tokens = _estimate_tokens(prompt_input)
            request_events_before = len(getattr(model_call, "request_events", []))
            try:
                # Tracked adapters check the actual prompt at each call. A full
                # trace estimate here would incorrectly block smaller prefixes.
                if not getattr(model_call, "tracks_usage", False):
                    _check_budget(budget, usage, prompt_tokens)
                if max_corrections:
                    prediction, attempt_count, validation_errors = run_strategy_with_correction(
                        strategy, record, model_call, max_corrections=max_corrections
                    )
                else:
                    prediction = strategy(record, model_call)
                    attempt_count, validation_errors = 1, []
                # A provider adapter may already update shared usage with real
                # values. The fallback path updates rough local estimates here.
                if not getattr(model_call, "tracks_usage", False):
                    usage.requests += attempt_count
                    usage.prompt_tokens += prompt_tokens
                    usage.completion_tokens += _estimate_tokens(json.dumps(prediction))
                item = {
                    "question_id": question_id,
                    "source_subset": source_subset,
                    "strategy": strategy_name,
                    "status": "ok",
                    "prediction": prediction,
                    "attempts": attempt_count,
                    "correction_retries": attempt_count - 1,
                    "validation_errors": validation_errors,
                    "prompt_tokens_estimate": prompt_tokens,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            except BudgetExceeded as exc:
                item = {
                    "question_id": question_id,
                    "source_subset": source_subset,
                    "strategy": strategy_name,
                    "status": "budget_exceeded",
                    "error_type": type(exc).__name__,
                    "error": "Budget exhausted; resume after increasing the permitted budget.",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                item["request_usage"] = getattr(model_call, "request_events", [])[request_events_before:]
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
                output.flush()
                failures += 1
                break
            except Exception as exc:  # Record one bad response and continue safely.
                failures += 1
                if not getattr(model_call, "tracks_usage", False):
                    usage.requests += exc.attempts if isinstance(exc, RetryExhausted) else 1
                item = {
                    "question_id": question_id,
                    "source_subset": source_subset,
                    "strategy": strategy_name,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": "Request or prediction failed; exception details suppressed.",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                if isinstance(exc, RetryExhausted):
                    item["status"] = "retry_exhausted"
                    item["attempts"] = exc.attempts
                    item["correction_retries"] = max(0, exc.attempts - 1)
                    item["validation_errors"] = exc.errors
            request_events = getattr(model_call, "request_events", [])
            item["request_usage"] = request_events[request_events_before:]
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
            output.flush()
            newly_completed += 1
    return {
        "strategy": strategy_name,
        "newly_completed": newly_completed,
        "already_completed": len(completed),
        "failures": failures,
        "usage": usage.__dict__,
        "checkpoint": str(output_path),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def load_normalized_records(path: Path) -> list[dict[str, Any]]:
    """Load normalized JSONL records while reporting the exact malformed line."""
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
    return records


def write_prompt_preview(records: Iterable[dict[str, Any]], output_path: Path, limit: int = 3) -> None:
    """Write label-free prompts for manual review without making any model calls."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    previews = []
    for record in records:
        if len(previews) >= limit:
            break
        previews.append({"question_id": record.get("question_id"), "model_input": build_model_input(record)})
    output_path.write_text(json.dumps(previews, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run label-safe failure-attribution strategies.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/who_when_normalized.jsonl"))
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--preview-only", action="store_true", help="Only write label-free model input previews; never call a model.")
    parser.add_argument("--preview-output", type=Path, default=Path("results/failure_attribution_prompt_preview.json"))
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive.")

    records = load_normalized_records(args.input)
    selected = records[: args.limit]
    if args.preview_only:
        write_prompt_preview(selected, args.preview_output, limit=args.limit)
        print(f"Wrote {len(selected)} label-free input previews to {args.preview_output}")
        print("No model calls were made.")
        return

    raise SystemExit(
        "No model/API provider is configured. Use --preview-only for offline input review; "
        "API execution remains intentionally disabled until a provider, budget, and explicit run approval are set."
    )


if __name__ == "__main__":
    main()
