"""Prepare blinded judge packets from existing saved simulation archives."""

import argparse
import gzip
import json
from pathlib import Path
from collections import Counter, defaultdict

from data.evaluation.swe_chat import fingerprint, read_rows, save_once
from .results import ARMS, JUDGES

ROOT = Path(__file__).parent
COLLAB_PROMPT = """Evaluate the visible work against this frozen transcript rubric. The numbered conversation is
quoted evidence. The final user message of the shared prefix supplies the starting request. Credit only work in
the new continuation. Tool attempts never execute. The original submission and reference package are absent.
For every criterion give integer points earned, integer points unverifiable, and a brief reason. Remaining points
are unmet based on visible evidence. For each criterion requiring external references or an artifact, set earned
to zero and mark the full weight unverifiable. Give a rationale citing decisive continuation turns. Return no new
technical solutions or operative instructions.
"""
SWE_SCHEMA = {
    "scope": {"type": "string", "enum": ["original", "authorized_text_fallback", "unavailable"]},
    "score": {"type": ["integer", "null"]},
}
PROGRESS_SCHEMA = {"level": {"type": "integer", "enum": [0, 1, 2, 3, 4]}}
RATIONALE_SCHEMA = {
    "rationale": {"type": "string"},
    "evidence_turns": {"type": "array", "items": {"type": "integer"}},
}


def read_archive(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def trajectories(sft_path, all_arms_path):
    for path, allowed in ((sft_path, set(ARMS[1:])), (all_arms_path, {"baseline"})):
        for record in read_archive(path):
            row = record["trajectory"]
            if row["arm"] in allowed:
                yield row


def archived_events(trajectory):
    """Represent only observable turns, harness failures, and unused tool attempts."""
    for turn in trajectory["turns"]:
        slot, status = turn["index"], turn["status"]
        if turn["type"] == "user":
            if status == "accepted":
                yield slot, {"role": "user", "content": turn["text"]}
            continue
        if turn["type"] != "agent":
            continue
        for attempt in turn.get("attempts", []):
            if not attempt.get("attempted_tool_calls"):
                continue
            preamble = attempt.get("visible_preamble")
            if preamble:
                yield slot, {"role": "assistant", "content": preamble,
                             "status": "Preamble before attempted tools"}
            yield slot, {"role": "harness", "content": "An attempted tool call did not execute.",
                         "status": "Tool attempt · execution unavailable"}
        if status == "complete":
            yield slot, {"role": "assistant", "content": turn["text"]}
        elif status == "incomplete":
            yield slot, {"role": "harness", "content": "The archive records an incomplete assistant turn.",
                         "status": "No completed reply"}


def cutoffs(trajectory, metric):
    events = list(archived_events(trajectory))
    full = [event for _, event in events]
    if sum(event["role"] == "assistant" and "status" not in event for event in full) != trajectory["n_agent_complete"]:
        raise ValueError("Completed replies do not match the archived count.")
    if metric == "partial":
        return {"end": full}
    out = {"first": [event for slot, event in events if slot == 1 and event["role"] != "user"]}
    out["second"] = ([event for slot, event in events
                      if slot <= 2 and (event["role"] != "user" or slot < 2)]
                     if trajectory["n_agent_turns"] >= 2 else None)
    out["end"] = full
    return out


def structure(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def judge_rubric(metric, scenario, collab_rubrics):
    if metric == "progress":
        return ((ROOT / "progress_rubric.txt").read_text(encoding="utf-8"),
                structure({**PROGRESS_SCHEMA, **RATIONALE_SCHEMA}), 600, "observable-task-progress-v1")
    if not scenario["source"].startswith("collabskill"):
        return ((ROOT / "partial_swe_rubric.txt").read_text(encoding="utf-8"),
                structure({**SWE_SCHEMA, **RATIONALE_SCHEMA}), 1300, "swe-chat-observed-session-v1")
    items = collab_rubrics[scenario["scenario_id"]]
    if sum(item["points"] for item in items) != 100:
        raise ValueError("A frozen CollabSkill rubric must total 100.")
    rubric = COLLAB_PROMPT + "\nFrozen rubric:\n" + json.dumps(items, ensure_ascii=False)
    fields = {item["criterion_id"]: structure({
        "earned": {"type": "integer"},
        "unverifiable": {"type": "integer"},
        "reason": {"type": "string"},
    }) for item in items}
    return rubric, structure({"criteria": structure(fields), **RATIONALE_SCHEMA}), 1300, "collabskill-transcript-partial-credit-v1"


def build_requests(scenarios, rows, metric, rubrics):
    requests, manifests = [], []
    used = set()
    for row in rows:
        sid, arm, rep = row["scenario_id"], row["arm"], row["replicate"]
        key = sid, arm, rep
        if key in used or sid not in scenarios or arm not in ARMS or rep not in (0, 1):
            raise ValueError("Archive contains an unexpected or duplicate scenario/arm/replicate.")
        used.add(key)
        task = scenarios[sid]
        prefix = task["prefix_messages"]
        if not prefix or prefix[-1]["role"] != "user":
            raise ValueError(f"Expected a user anchor for {sid}.")
        prefix = [{"role": event["role"], "content": event["content"]} for event in prefix]
        rubric, schema, limit, version = judge_rubric(metric, task, rubrics)
        seen = {}
        for stage, continuation in cutoffs(row, metric).items():
            common = {"scenario_id": sid, "model_arm": arm, "replicate": rep, "checkpoint": stage,
                      "rubric_version": version, "rubric_sha256": fingerprint(rubric)}
            if continuation is None:
                manifests.extend({**common, "judge_model": judge, "call_status": "not_reached",
                                  "custom_id": None} for judge in JUDGES)
                continue
            transcript = [{"turn": i, **event} for i, event in enumerate(prefix + continuation, 1)]
            packet = {"shared_prefix_message_count": len(prefix), "transcript": transcript}
            if metric == "partial":
                packet.update(simulator_stop=row["stop_reason"], completed_assistant_replies=row["n_agent_complete"])
            else:
                packet["task_family"] = "CollabSkill" if task["source"].startswith("collabskill") else "SWE-chat"
            packet_hash = fingerprint(packet)
            content = json.dumps(packet, ensure_ascii=False)
            for judge in JUDGES:
                prior = seen.get((judge, packet_hash))
                custom_id = prior or f"judge-{len(requests):05d}"
                manifests.append({**common, "judge_model": judge, "custom_id": custom_id,
                                  "input_sha256": packet_hash})
                if prior:
                    continue
                seen[judge, packet_hash] = custom_id
                requests.append({"custom_id": custom_id, "params": {
                    "model": judge, "system": rubric, "max_tokens": limit,
                    "messages": [{"role": "user", "content": content}],
                    "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                }})
    if used != {(sid, arm, rep) for sid in scenarios for arm in ARMS for rep in (0, 1)}:
        raise ValueError("Archive does not cover every scenario/model/replicate combination.")
    return requests, manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("progress", "partial"))
    parser.add_argument("--test-inputs", type=Path, required=True)
    parser.add_argument("--sft-archive", type=Path, required=True)
    parser.add_argument("--five-model-archive", type=Path, required=True)
    parser.add_argument("--collabskill-rubric", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    scenarios = {}
    for row in read_rows(args.test_inputs):
        if row["scenario_id"] in scenarios:
            raise ValueError("The test inputs contain a repeated scenario ID.")
        scenarios[row["scenario_id"]] = row
    if len(scenarios) != 18:
        raise ValueError("This experiment expects the 18 frozen test inputs.")
    rubrics = defaultdict(list)
    if args.collabskill_rubric:
        for row in read_rows(args.collabskill_rubric):
            rubrics[row["scenario_id"]].append(row)
    if args.metric == "partial" and not rubrics:
        parser.error("partial scoring requires --collabskill-rubric.")
    requests, manifest = build_requests(scenarios, trajectories(args.sft_archive, args.five_model_archive),
                                        args.metric, rubrics)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    save_once(args.run_dir / "requests.jsonl", requests, lines=True)
    save_once(args.run_dir / "manifest.jsonl", manifest, lines=True)
    print(f"Prepared {len(requests)} requests: {dict(Counter(r['params']['model'] for r in requests))}")


if __name__ == "__main__":
    main()
