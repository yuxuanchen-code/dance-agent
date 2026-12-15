"""Validate and summarize paired responses for the dance evaluation."""

import csv
from collections import Counter
from pathlib import Path


_COLUMNS = ("rater_id", "case_id", "task", "left_condition", "right_condition", "choice")
_PAIRS = {"style": ("B", "C1"), "switch": ("C1", "C2")}
_CHOICES = {"left", "right", "tie"}


def _summarize_counts(votes, task):
    counts = {condition: votes[condition] for condition in (*_PAIRS[task], "tie")}
    total = sum(counts.values())
    summary = {
        "vote_count": total,
        "counts": counts,
        "vote_shares": {choice: count / total if total else None for choice, count in counts.items()},
    }
    if task == "switch":
        summary["correct"] = counts["C1"]
        summary["incorrect"] = counts["C2"]
        summary["correct_rate"] = counts["C1"] / total if total else None
    return summary


def summarize_votes(path, cases):
    """Read a ratings CSV and summarize votes by task and case.

    Pass the evaluation manifest's list of cases. The summary lists every
    eligible case, including cases with zero votes. Rater, case, and clip
    counts cover only responses present in the CSV. A clip is a case and
    condition pair. Switch votes are scored against the case's C1 prompt.
    """
    case_ids = {case["id"] for case in cases}
    switch_case_ids = {case["id"] for case in cases if "C2" in case.get("prompts", {})}
    case_votes = {
        "style": {case_id: Counter() for case_id in sorted(case_ids)},
        "switch": {case_id: Counter() for case_id in sorted(switch_case_ids)},
    }
    task_raters = {task: set() for task in _PAIRS}
    rated_clips = set()
    seen = set()

    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        try:
            fieldnames = reader.fieldnames or []
            missing = sorted(set(_COLUMNS) - set(fieldnames))
            if missing:
                raise ValueError(f"Ratings CSV missing columns: {', '.join(missing)}")
            if len(fieldnames) != len(set(fieldnames)):
                raise ValueError("Ratings CSV contains duplicate column names")

            for row in reader:
                line = reader.line_num
                if None in row:
                    raise ValueError(f"Ratings CSV line {line}: too many fields")
                fields = {key: (row[key] or "").strip() for key in _COLUMNS}
                for key, value in fields.items():
                    if not value:
                        raise ValueError(f"Ratings CSV line {line}: missing {key}")

                rater_id = fields["rater_id"]
                case_id = fields["case_id"]
                task = fields["task"]
                left = fields["left_condition"]
                right = fields["right_condition"]
                choice = fields["choice"]
                if case_id not in case_ids:
                    raise ValueError(f"Ratings CSV line {line}: unknown case {case_id!r}")
                if task not in _PAIRS:
                    raise ValueError(f"Ratings CSV line {line}: unknown task {task!r}")
                if case_id not in case_votes[task]:
                    raise ValueError(f"Ratings CSV line {line}: {case_id} has no C2 prompt")
                if {left, right} != set(_PAIRS[task]):
                    expected = " and ".join(_PAIRS[task])
                    raise ValueError(f"Ratings CSV line {line}: {task} requires {expected}")
                if choice not in _CHOICES:
                    raise ValueError(f"Ratings CSV line {line}: choice must be left, right, or tie")

                response_key = (rater_id, case_id, task)
                if response_key in seen:
                    raise ValueError(f"Ratings CSV line {line}: duplicate response for {response_key!r}")
                seen.add(response_key)
                selected = {"left": left, "right": right, "tie": "tie"}[choice]
                case_votes[task][case_id][selected] += 1
                task_raters[task].add(rater_id)
                rated_clips.update(((case_id, left), (case_id, right)))
        except csv.Error as error:
            raise ValueError(f"Ratings CSV line {reader.line_num}: {error}") from error

    summary = {
        "vote_count": len(seen),
        "rater_count": len(set().union(*task_raters.values())),
        "case_count": len({case_id for case_id, _ in rated_clips}),
        "clip_count": len(rated_clips),
    }
    for task, votes_by_case in case_votes.items():
        total = Counter()
        for votes in votes_by_case.values():
            total.update(votes)
        rated_case_count = sum(bool(votes) for votes in votes_by_case.values())
        summary[task] = {
            **_summarize_counts(total, task),
            "rater_count": len(task_raters[task]),
            "case_count": rated_case_count,
            "clip_count": rated_case_count * len(_PAIRS[task]),
            "per_case": {
                case_id: _summarize_counts(votes, task) for case_id, votes in votes_by_case.items()
            },
        }
    return summary
