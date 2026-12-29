"""Who&When Appendix G prompt profile and strict text response parsers."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .failure_attribution import build_model_input

PROFILE_NAME = "who_when_appendix_g_v1"


def serialize_log(turns: list[dict[str, Any]]) -> str:
    """Serialize each source turn as one ordered agent/message entry."""
    entries = []
    for turn in turns:
        speaker = turn.get("agent") or turn.get("name") or turn.get("role") or "unknown"
        entries.append(f'"{speaker}": "{turn.get("content", "")}"')
    return "{\n" + ",\n".join(entries) + "\n}"


def build_all_at_once_prompt(record: dict[str, Any]) -> str:
    data = build_model_input(record)
    return (
        "You are an AI assistant tasked with analyzing a multi-agent conversation history when solving a real world problem.\n"
        f"The problem is:{data['question']}.\n"
        "Identify which agent made an error, at which step, and explain the reason for the error.\n"
        f"Here’s the conversation:{serialize_log(data['history'])}\n"
        "Based on this conversation, please predict the following:\n"
        "1. The name of the agent who made a mistake that should be directly responsible for the wrong solution to the real world problem. "
        "If there are no agents that make obvious mistakes, decide one single agent in your mind. Directly output the name of the Expert.\n"
        "2. In which step the mistake agent first made mistake. For example, in a conversation structured as follows:\n"
        "{\n”agent a”: ”xx”,\n”agent b”: ”xxxx”,\n”agent c”: ”xxxxx”,\n”agent a”: ”xxxxxxx”\n},\n"
        "each entry represents a ’step’ where an agent provides input. The ’x’ symbolizes the speech of each agent. "
        "If the mistake is in agent c’s speech, the step number is 2. If the second speech by ’agent a’ contains the mistake, "
        "the step number is 3, and so on. Please determine the step number where the first mistake occurred.\n"
        "3. The reason for your prediction. Please answer in the format:\n"
        "Agent Name: (Your prediction)\nStep Number: (Your prediction)\nReason for Mistake: (Your reason)\n"
    )


def build_step_by_step_prompt(record: dict[str, Any], upto: int) -> str:
    data = build_model_input(record)
    if not 0 <= upto < len(data["history"]):
        raise ValueError("upto must identify an existing zero-based turn.")
    return (
        "You are an AI assistant tasked with evaluating the correctness of each step in an ongoing multi-agent conversation aimed at solving a real-world problem.\n"
        f"The problem being addressed is:{data['question']}.\n"
        f"Here is the conversation history up to the current step:{serialize_log(data['history'][:upto + 1])}.\n"
        "Your task is to determine whether the most recent agent’s action contains an error that could hinder the problem-solving process. "
        "Please respond with ’Yes’ or ’No’ and provide a clear explanation for your judgment.\n"
        "Note: Please avoid being overly critical in your evaluation.\n"
        "Attention: Respond in the format:\n1. Yes/No. 2. Reason for the judgment.\n"
    )


def build_binary_search_prompt(record: dict[str, Any], low: int, high: int) -> tuple[str, int]:
    data = build_model_input(record)
    turns = data["history"]
    if not 0 <= low < high <= len(turns):
        raise ValueError("Binary-search range must be a non-empty half-open trace interval.")
    mid = (low + high) // 2
    # Appendix G's upper/lower ranges refer to the split segment; provide both
    # halves explicitly so the model can choose, while preserving the original wording.
    sliced_log = serialize_log(turns[low:mid])
    prompt = (
        "You are an AI assistant tasked with analyzing a segment of a multi-agent conversation. Multiple agents are collaborating to address a user query, with the goal of resolving the query through their collective dialogue.\n"
        "Your primary task is to identify location of the most critical mistake, and determine the single step in the conversation where this error occurs, ultimately leading to the failure in resolving the user’s query.\n"
        f"The problem to address is as follows:{data['question']}.\n"
        f"Review the following conversation range lower half range:{low}-{mid}; upper half range:{mid}-{high}:{sliced_log}.\n"
        "Based on your analysis, predict whether the error is more likely to be located in the upper or lower half of the segment.\n"
        "Please simply output either ’upper half’ or ’lower half’. You should not output anything else.\n"
    )
    return prompt, mid


def parse_all_at_once_response(text: str, history_length: int) -> dict[str, Any]:
    agent = re.search(r"Agent Name:\s*(.+)", text, re.IGNORECASE)
    step = re.search(r"Step Number:\s*(\d+)", text, re.IGNORECASE)
    reason = re.search(r"Reason for Mistake:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if not agent or not step or not reason:
        raise ValueError("Response does not match Appendix G all-at-once format.")
    index = int(step.group(1))
    if not 0 <= index < history_length:
        raise ValueError("Parsed step is outside the supplied trace.")
    return {"agent": agent.group(1).strip(), "step": index, "reason": reason.group(1).strip()}


def parse_step_by_step_response(text: str) -> dict[str, Any]:
    match = re.match(r"\s*1\.\s*(yes|no)\b\s*\.\s*2\.\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError("Response does not match Appendix G step-by-step format.")
    return {"is_error": match.group(1).lower() == "yes", "reason": match.group(2).strip()}


def parse_binary_search_response(text: str) -> str:
    match = re.fullmatch(r"\s*['\"]?(upper half|lower half)['\"]?\s*[.!]?\s*", text, re.IGNORECASE)
    if not match:
        raise ValueError("Response must be either 'upper half' or 'lower half'.")
    return match.group(1).lower()


def template_hash(method: str) -> str:
    sample = {"question": "<PROBLEM>", "history": [{"step": 0, "name": "<AGENT>", "role": "<ROLE>", "content": "<TURN>"}]}
    builders = {
        "all_at_once": lambda: build_all_at_once_prompt(sample),
        "step_by_step": lambda: build_step_by_step_prompt(sample, 0),
        "binary_search": lambda: build_binary_search_prompt(sample, 0, 1)[0],
    }
    if method not in builders:
        raise ValueError(f"Unknown prompt method: {method}")
    return hashlib.sha256(builders[method]().encode("utf-8")).hexdigest()


def paper_faithful_strategy(method: str, record: dict[str, Any], model_call):
    """Execute an Appendix G method using its native text response protocol."""
    data = build_model_input(record)
    history = data["history"]
    if method == "all_at_once":
        parsed = parse_all_at_once_response(model_call(build_all_at_once_prompt(record)), len(history))
        # Only casing aliases are canonicalized; do not silently remap other names.
        agent = next((candidate for candidate in data["candidate_agents"]
                      if candidate.casefold() == parsed["agent"].casefold()), None)
        if agent is None:
            raise ValueError("Paper prompt returned an agent absent from the trace.")
        return {"agent": agent, "step": parsed["step"], "reason": parsed["reason"]}
    if method == "step_by_step":
        for i, turn in enumerate(history):
            parsed = parse_step_by_step_response(model_call(build_step_by_step_prompt(record, i)))
            if parsed["is_error"]:
                return {"agent": turn.get("agent"), "step": i, "reason": parsed["reason"]}
        return {"agent": None, "step": None, "reason": "No error identified."}
    if method == "binary_search":
        low, high = 0, len(history)
        while high - low > 1:
            prompt, mid = build_binary_search_prompt(record, low, high)
            answer = parse_binary_search_response(model_call(prompt))
            # Appendix G's algorithm asks about the sliced lower segment [low, mid).
            # If that segment contains the error, move high; otherwise move low rightward.
            if answer == "lower half":
                high = mid
            else:
                low = mid
        turn = history[low]
        return {"agent": turn.get("agent"), "step": low, "reason": "Located by Appendix G binary search."}
    raise ValueError(f"Unknown paper-faithful method: {method}")
