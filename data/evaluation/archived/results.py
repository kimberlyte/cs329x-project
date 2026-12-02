"""Export public-safe score rows and reproduce the archived comparisons."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

from data.evaluation.swe_chat import read_rows

ARMS = ("baseline", "sft_a", "sft_b", "sft_c", "sft_d")
JUDGES = ("claude-sonnet-4-6", "claude-opus-5-5")
STAGES = ("first", "second", "end")
KEYS = ("rollout_id", "scenario_id", "model_arm", "replicate", "judge_model")


def select(row, keys):
    return {key: row[key] for key in keys}


def stable_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def write_rows(path, values):
    with path.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(stable_json(value) + "\n")


def scope_of(value):
    if value == "text_outcome":
        return "original"
    if value == "authorized_fallback":
        return "authorized_text_fallback"
    return "unavailable"


def read_private_results(archive):
    outcomes = []
    for folder in ("outcome-grades-dual", "outcome-grades-baseline"):
        for row in read_rows(archive / folder / "grades.jsonl"):
            exported = select(row, KEYS + ("rubric_version", "call_status", "score"))
            exported.update(evaluation="original", scope=scope_of(row["assessability"]),
                            assessability=row["assessability"])
            outcomes.append(exported)

    criteria = []
    for row in read_rows(archive / "partial-outcome-grades" / "grades.jsonl"):
        exported = select(row, KEYS + ("source", "rubric_version", "call_status", "score",
                                       "scope", "evidence_turns"))
        exported["evaluation"] = "partial"
        if "criteria" in row:
            exported.update(select(row, ("earned", "unmet", "unverifiable")))
            for entry in row["criteria"]:
                criteria.append({**select(row, KEYS),
                                 **select(entry, ("id", "earned", "unmet", "unverifiable"))})
        outcomes.append(exported)

    progress = []
    for row in read_rows(archive / "progress-grades" / "grades.jsonl"):
        for stage in STAGES:
            grade = row["checkpoints"][stage]
            item = select(row, KEYS + ("source", "stop_reason", "n_completed_replies",
                                       "n_assistant_opportunities"))
            item.update(checkpoint=stage, score=grade["level"],
                        call_status=grade["call_status"], evidence_turns=grade["evidence_turns"])
            if "rubric_version" in grade:
                item["rubric_version"] = grade["rubric_version"]
            progress.append(item)

    audit = json.loads((archive / "intent-audit.json").read_text(encoding="utf-8"))
    tasks = [select(row, ("scenario_id", "source", "task_type", "intent"))
             for row in audit["test_threads"]]
    mix = {name: select(row, ("training_unique_threads", "training_threads_by_arm",
                              "training_replies_by_arm", "test_threads"))
           for name, row in audit["by_task_type"].items()}
    collab = json.loads((archive / "partial-outcome-grades" / "collabskill-adapted-criteria.json")
                        .read_text(encoding="utf-8"))
    rubric = [{"scenario_id": sid, "criterion_id": key, "category": category,
               "points": points, "reference_required": external, "criterion": description}
              for sid, rows in collab.items() for key, category, points, external, description in rows]
    return outcomes, progress, criteria, tasks, mix, rubric


def observation_key(row):
    return row["scenario_id"], row["model_arm"], row["replicate"]


def judge_pairs(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = observation_key(row)
        judges = grouped[key]
        if row["judge_model"] in judges:
            raise ValueError(f"Repeated judge row for {key}")
        judges[row["judge_model"]] = row
    if any(set(judges) != set(JUDGES) for judges in grouped.values()):
        raise ValueError("Every rollout needs both judge records.")
    return grouped


def complete_grid(pairs, test_ids):
    expected = {(sid, arm, rep) for sid in test_ids for arm in ARMS for rep in (0, 1)}
    if set(pairs) != expected:
        raise ValueError("Evaluation rows do not cover the same scenario/arm/replicate grid.")


def paired_numeric(pairs):
    return {key: pair for key, pair in pairs.items()
            if all(row["score"] is not None for row in pair.values())}


def sign_flip_p(differences):
    """Exact two-sided sign-flip test on independent thread differences."""
    values = [Fraction(n) for n in differences if n]
    if not values:
        return 1.0
    observed = abs(sum(values))
    flips = product((-1, 1), repeat=len(values))
    extreme = sum(abs(sum(sign * value for sign, value in zip(signs, values))) >= observed
                  for signs in flips)
    return extreme / (2 ** len(values))


def holm(p_values):
    adjusted = {}
    running = 0.0
    for idx, (key, p_value) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = min(1.0, max(running, (len(p_values) - idx) * p_value))
        adjusted[key] = running
    return adjusted


def matched_comparison(numeric):
    originals = {key: pair for key, pair in numeric.items()
                 if all(row["scope"] == "original" for row in pair.values())}
    common = sorted({(sid, rep) for sid, _, rep in originals
                     if all((sid, arm, rep) in originals for arm in ARMS)})
    thread_replicates = defaultdict(list)
    for sid, rep in common:
        thread_replicates[sid].append(rep)
    results = {}
    if common:
        for arm in ARMS:
            results[arm] = {}
            for judge in JUDGES:
                arm_scores, diffs = [], []
                for sid, reps in thread_replicates.items():
                    scores = [originals[sid, arm, rep][judge]["score"] for rep in reps]
                    baseline = [originals[sid, "baseline", rep][judge]["score"] for rep in reps]
                    arm_scores.append(Fraction(sum(scores), len(reps)))
                    diffs.append(Fraction(sum(scores) - sum(baseline), len(reps)))
                results[arm][judge] = {"mean": float(mean(arm_scores)),
                                       "delta_vs_baseline": float(mean(diffs)),
                                       "two_sided_p": sign_flip_p(diffs)}
    return {"threads": len(thread_replicates), "runs_per_arm": len(common), "pairs": common,
            "by_arm": results}


def outcome_summary(pairs, test_ids):
    numeric = paired_numeric(pairs)
    model_counts = Counter(arm for _, arm, _ in numeric)
    coverage_p = {}
    for arm in ARMS[1:]:
        diffs = [sum((sid, arm, rep) in numeric for rep in (0, 1)) -
                 sum((sid, "baseline", rep) in numeric for rep in (0, 1))
                 for sid in test_ids]
        coverage_p[arm] = sign_flip_p(diffs)
    scope_counts = Counter(next(iter(pair.values()))["scope"] for pair in numeric.values())
    return {"numeric_runs": len(numeric), "numeric_runs_by_arm": dict(model_counts),
            "scored_threads": len({key[0] for key in numeric}),
            "scopes": dict(scope_counts), "matched": matched_comparison(numeric),
            "coverage_p_holm": holm(coverage_p)}


def progress_summary(stages, task_types):
    ending = stages["end"]
    agreement = {key for key, pair in ending.items()
                 if all(row["score"] is not None and row["score"] >= 2 for row in pair.values())}
    by_type = defaultdict(Counter)
    for key in ending:
        label = task_types[key[0]]
        by_type[label]["runs"] += 1
        by_type[label]["useful_runs"] += key in agreement
    return {
        "useful_at_end_by_arm": dict(Counter(arm for _, arm, _ in agreement)),
        "useful_at_end_by_task_type": {name: dict(value) for name, value in by_type.items()},
        "second_opportunity_runs": sum(
            all(row["call_status"] != "not_reached" for row in pair.values())
            for pair in stages["second"].values()
        ),
    }


def summarize(outcomes, progress, tasks):
    task_types = {row["scenario_id"]: row["task_type"] for row in tasks}
    if len(task_types) != len(tasks):
        raise ValueError("Duplicate test scenario in task inventory.")
    scores = {name: judge_pairs(r for r in outcomes if r["evaluation"] == name)
              for name in ("original", "partial")}
    stages = {name: judge_pairs(r for r in progress if r["checkpoint"] == name) for name in STAGES}
    for pairs in (*scores.values(), *stages.values()):
        complete_grid(pairs, task_types)
    result = {kind: outcome_summary(pairs, task_types) for kind, pairs in scores.items()}
    result["progress"] = progress_summary(stages, task_types)
    result["test_threads"] = len(task_types)
    result["runs"] = len(stages["end"])
    result["completed_replies_by_arm"] = dict(Counter(
        key[1] for key, row in stages["end"].items() if row[JUDGES[0]]["n_completed_replies"] > 0))
    result["completed_four_replies"] = sum(
        row[JUDGES[0]]["n_completed_replies"] == 4 for row in stages["end"].values())
    return result


def export(archive, destination):
    outcomes, progress, criteria, tasks, mix, rubric = read_private_results(archive)
    stats = summarize(outcomes, progress, tasks)
    destination.mkdir(parents=True, exist_ok=False)
    for name, values in (("outcomes", outcomes), ("progress", progress),
                         ("collabskill_criteria", criteria), ("test_tasks", tasks),
                         ("collabskill_adapted_rubric", rubric)):
        write_rows(destination / (name + ".jsonl"), values)
    (destination / "training_task_mix.json").write_text(stable_json(mix) + "\n", encoding="utf-8")
    (destination / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    hashes = {entry.name: hashlib.sha256(entry.read_bytes()).hexdigest()
              for entry in sorted(destination.iterdir())}
    (destination / "sha256.json").write_text(stable_json(hashes) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    publish = command.add_parser("export", help="build a release from the local score archives")
    publish.add_argument("archive", type=Path)
    publish.add_argument("destination", type=Path)
    summary = command.add_parser("summarize", help="reproduce statistics from the public release")
    summary.add_argument("release", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.archive, args.destination)
    else:
        result = summarize(
            list(read_rows(args.release / "outcomes.jsonl")),
            list(read_rows(args.release / "progress.jsonl")),
            list(read_rows(args.release / "test_tasks.jsonl")),
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
