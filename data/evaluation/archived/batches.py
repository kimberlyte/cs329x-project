"""Submit or retrieve blinded Anthropic batches using the authenticated ant CLI."""

import argparse
import json
import subprocess
from pathlib import Path

from data.evaluation.swe_chat import fingerprint, read, read_rows, save_once


def ant(*arguments, payload=None, output="json"):
    result = subprocess.run(["ant", "--format", output, "messages:batches", *arguments],
                            input=payload, encoding="utf-8", capture_output=True, timeout=120, check=False)
    if result.returncode:
        raise RuntimeError(f"ant {arguments[0]} failed ({result.returncode}). Check CLI credentials and status.")
    return result.stdout


def submit(run_dir):
    request_file = run_dir / "requests.jsonl"
    rows = list(read_rows(request_file))
    if not rows or len({row["custom_id"] for row in rows}) != len(rows):
        raise ValueError("Expected nonempty, uniquely keyed batch requests.")
    batch_file = run_dir / "batch.json"
    marker = run_dir / "submission.json"
    if batch_file.exists() or marker.exists():
        raise RuntimeError("This run was already submitted or attempted. Inspect the saved batch or Console.")
    payload = json.dumps({"requests": rows}, ensure_ascii=False)
    if len(payload.encode("utf-8")) > 250_000_000:
        raise ValueError("This packet exceeds the safe batch size. Use smaller isolated batches.")
    save_once(marker, {"request_sha256": fingerprint(rows), "count": len(rows)})
    batch = json.loads(ant("create", payload=payload))
    save_once(batch_file, batch)
    print("Batch handle saved. Run collect against the same directory after it ends.")


def collect(run_dir):
    rows = list(read_rows(run_dir / "requests.jsonl"))
    if fingerprint(rows) != read(run_dir / "submission.json")["request_sha256"]:
        raise ValueError("The submitted request file changed.")
    batch_id = read(run_dir / "batch.json")["id"]
    args = ("--message-batch-id", batch_id)
    state = json.loads(ant("retrieve", *args))
    if state["processing_status"] != "ended":
        print(f"Batch status: {state['processing_status']}")
        return
    raw = ant("results", "--max-items=-1", *args, output="jsonl")
    results = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if sorted(r["custom_id"] for r in rows) != sorted(r["custom_id"] for r in results):
        raise ValueError("Received result IDs differ from the submitted IDs.")
    save_once(run_dir / "responses.jsonl", results, lines=True)
    print(f"Saved {len(results)} provider result records locally.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("submit", "collect"))
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    {"submit": submit, "collect": collect}[args.command](args.run_dir)


if __name__ == "__main__":
    main()
