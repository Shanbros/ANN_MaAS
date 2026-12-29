"""Prepare reproducible dataset manifests without modifying raw files."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
SEED = 42
ADAPTATION_SIZE = 40
VALIDATION_SIZE = 20
TEST_SIZE = 50


def _sha256(path: Path) -> str:
    """Return a file digest so manifests identify their exact source files."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_present(record: dict[str, Any], *keys: str) -> Any:
    """Choose the first available schema alias without discarding source fields."""
    for key in keys:
        if key in record:
            return record[key]
    return None


def normalize_who_when_record(record: dict[str, Any], subset: str) -> dict[str, Any]:
    """Map both published Who&When schemas to a shared, explicit record shape."""
    history = record.get("history") or []
    normalized_history = []
    # The Who&When annotation guideline indexes decisive steps from zero.
    for turn_index, turn in enumerate(history):
        normalized_history.append(
            {
                "step": turn_index,
                "name": turn.get("name"),
                "role": turn.get("role"),
                "content": turn.get("content", ""),
            }
        )

    raw_step = record.get("mistake_step")
    try:
        culprit_step = int(raw_step) if raw_step is not None else None
    except (TypeError, ValueError):
        culprit_step = None

    # Preserve the source label while providing a case-insensitive canonical
    # form for harmless casing variants such as Websurfer / WebSurfer.
    raw_agent = record.get("mistake_agent")
    canonical_agent = str(raw_agent).strip() if raw_agent is not None else None
    if canonical_agent:
        for turn in normalized_history:
            candidate = turn.get("name") or turn.get("role")
            if candidate:
                candidate = str(candidate).split(" (")[0].strip()
            if candidate and candidate.casefold() == canonical_agent.casefold():
                canonical_agent = candidate
                break

    return {
        "source_subset": subset,
        "question_id": record.get("question_ID"),
        "question": record.get("question", ""),
        "reference_answer": _first_present(record, "ground_truth", "groundtruth"),
        "history": normalized_history,
        "culprit_agent": raw_agent,
        "culprit_agent_canonical": canonical_agent,
        # Preserve the original label so malformed or truncated traces remain auditable.
        "culprit_step": culprit_step,
        "culprit_step_raw": raw_step,
        "failure_reason": record.get("mistake_reason"),
        "failure_type": record.get("mistake_type"),
        # The two source correctness fields may differ in meaning. Keep them separate.
        "source_is_correct": record.get("is_correct"),
        "source_is_corrected": record.get("is_corrected"),
    }


def normalize_who_when(data_root: Path = RAW_ROOT) -> list[dict[str, Any]]:
    """Read both Who&When exports and normalize records in their original order."""
    datasets = [
        ("Algorithm-Generated", data_root / "who_when" / "Algorithm-Generated.parquet"),
        ("Hand-Crafted", data_root / "who_when" / "Hand-Crafted.parquet"),
    ]
    output: list[dict[str, Any]] = []
    for subset, path in datasets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing Who&When dataset file: {path}")
        table = pq.read_table(path)
        output.extend(normalize_who_when_record(row, subset) for row in table.to_pylist())
    return output


def find_out_of_range_steps(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return attribution labels that cannot index their stored, zero-based trace."""
    return [
        record
        for record in records
        if record["culprit_step"] is not None
        and not 0 <= record["culprit_step"] < len(record["history"])
    ]


def make_gsm8k_split(seed: int = SEED, raw_root: Path = RAW_ROOT) -> dict[str, Any]:
    """Create fixed adaptation/validation/test ID lists; never mix official test into updates."""
    train_path = raw_root / "gsm8k" / "main" / "train-00000-of-00001.parquet"
    test_path = raw_root / "gsm8k" / "main" / "test-00000-of-00001.parquet"
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing GSM8K data file: {path}")

    train_rows = pq.read_table(train_path, columns=["question", "answer"]).to_pylist()
    test_rows = pq.read_table(test_path, columns=["question", "answer"]).to_pylist()
    if len(train_rows) < ADAPTATION_SIZE + VALIDATION_SIZE:
        raise ValueError("GSM8K train split is too small for the requested protocol.")
    if len(test_rows) < TEST_SIZE:
        raise ValueError("GSM8K test split is too small for the requested protocol.")

    rng = random.Random(seed)
    train_indices = list(range(len(train_rows)))
    test_indices = list(range(len(test_rows)))
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    adaptation_indices = train_indices[:ADAPTATION_SIZE]
    validation_indices = train_indices[ADAPTATION_SIZE : ADAPTATION_SIZE + VALIDATION_SIZE]
    final_test_indices = test_indices[:TEST_SIZE]

    # Hash exact content as stable IDs rather than relying only on row positions.
    def entries(rows: list[dict[str, str]], indices: list[int], split: str) -> list[dict[str, Any]]:
        result = []
        for index in indices:
            row = rows[index]
            stable_id = hashlib.sha256(row["question"].encode("utf-8")).hexdigest()
            result.append({"id": stable_id, "source_row": index, "split": split})
        return result

    train_selected = entries(train_rows, adaptation_indices + validation_indices, "train")
    # Check identities, not only row indices, to catch duplicate questions crossing splits.
    adaptation_ids = {item["id"] for item in train_selected[:ADAPTATION_SIZE]}
    validation_ids = {item["id"] for item in train_selected[ADAPTATION_SIZE:]}
    test_entries = entries(test_rows, final_test_indices, "test")
    test_ids = {item["id"] for item in test_entries}
    if adaptation_ids & validation_ids or adaptation_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Question IDs overlap across adaptation, validation, and test splits.")

    return {
        "dataset": "openai/gsm8k",
        "config": "main",
        "seed": seed,
        "policy": "40 adaptation + 20 validation sampled from official train; 50 sampled from official test",
        "source_files": {
            str(train_path.relative_to(PROJECT_ROOT)): _sha256(train_path),
            str(test_path.relative_to(PROJECT_ROOT)): _sha256(test_path),
        },
        "adaptation": train_selected[:ADAPTATION_SIZE],
        "validation": train_selected[ADAPTATION_SIZE:],
        "test": test_entries,
        "answer_extraction": "Use text following the final #### marker; reject missing or empty final answers.",
    }


def make_gsm8k_heldout(seed: int, size: int, output_path: Path,
                       raw_root: Path = RAW_ROOT,
                       exclusion_manifests: tuple[Path,...] = ()) -> dict[str, Any]:
    """Freeze a fresh official-test sample without opening or returning its gold answers."""
    if type(seed) is not int or size < 1:
        raise ValueError('Held-out seed and size must be positive integers.')
    train_path = raw_root / 'gsm8k' / 'main' / 'train-00000-of-00001.parquet'
    test_path = raw_root / 'gsm8k' / 'main' / 'test-00000-of-00001.parquet'
    for path in (train_path, test_path):
        if not path.is_file():
            raise FileNotFoundError('GSM8K source file is missing.')
    test_questions = pq.read_table(test_path, columns=['question']).column('question').to_pylist()
    exclusion_paths=(PROCESSED_ROOT/'gsm8k_main_seed42_manifest.json',)+tuple(Path(x) for x in exclusion_manifests)
    previously_seen=set()
    for exclusion_path in exclusion_paths:
        exclusion=json.loads(exclusion_path.read_text(encoding='utf-8'))
        if 'adaptation' in exclusion:
            previously_seen.update(item['id'] for split in ('adaptation','validation','test')
                                   for item in exclusion.get(split,[]))
        else:
            previously_seen.update(item['id'] for item in exclusion.get('test',[]))
    eligible = [(index, q, hashlib.sha256(q.encode('utf-8')).hexdigest())
                for index, q in enumerate(test_questions)]
    eligible = [row for row in eligible if row[2] not in previously_seen]
    if len(eligible) < size:
        raise ValueError('Not enough never-before-used GSM8K official-test questions for new held-out.')
    random.Random(seed).shuffle(eligible)
    selected = eligible[:size]
    manifest = {
        'dataset': 'openai/gsm8k', 'config': 'main', 'seed': seed,
        'policy': f'{size} newly sampled official-test questions, excluding all IDs in prior exposure manifests',
        'source_files': {str(train_path.relative_to(PROJECT_ROOT)): _sha256(train_path),
                         str(test_path.relative_to(PROJECT_ROOT)): _sha256(test_path)},
        'exclusion_manifest_sha256': [_sha256(path) for path in exclusion_paths],
        'exclusion_manifests': [str(path) for path in exclusion_paths],
        'heldout_is_official_test_split': True,
        'heldout_frozen_once': True,
        'evaluation_policy': 'Do not inspect targets or run evaluation until protocol is frozen; evaluate once.',
        'test': [{'id': stable_id, 'source_row': index, 'split': 'test'}
                 for index, _, stable_id in selected],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return manifest


def extract_gsm8k_final_answer(answer: str) -> str:
    """Extract the GSM8K target after its final #### marker for exact-match scoring."""
    matches = list(re.finditer(r"####\s*([^\r\n]+)", answer))
    if not matches:
        raise ValueError("GSM8K answer has no #### final-answer marker.")
    final_answer = matches[-1].group(1).strip()
    if not final_answer:
        raise ValueError("GSM8K final answer is empty.")
    return final_answer


def write_manifests(output_root: Path = PROCESSED_ROOT) -> tuple[Path, Path]:
    """Write reproducible GSM8K split IDs and normalized Who&When JSONL."""
    output_root.mkdir(parents=True, exist_ok=True)
    gsm_manifest = output_root / "gsm8k_main_seed42_manifest.json"
    who_when_jsonl = output_root / "who_when_normalized.jsonl"

    gsm_manifest.write_text(
        json.dumps(make_gsm8k_split(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    records = normalize_who_when()
    out_of_range = find_out_of_range_steps(records)
    with who_when_jsonl.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Who&When step labels outside stored trace: {len(out_of_range)}")
    return gsm_manifest, who_when_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-manifests",
        action="store_true",
        help="Write fixed split IDs and normalized Who&When JSONL under data/processed/.",
    )
    args = parser.parse_args()
    if not args.write_manifests:
        parser.error("No action selected. Pass --write-manifests to prepare data manifests.")
    gsm_path, who_when_path = write_manifests()
    print(f"Wrote GSM8K split manifest: {gsm_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote normalized Who&When records: {who_when_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
