# Archived five-model outcome and progress evaluation

The archive contains 18 independent test threads and two replicates for each of five model arms. The four SFT continuations come from the four-model archive. The baseline continuations come from the separate five-model report. This preserves the SFT continuations used in the original grading work. The five-model supplement contains a replacement for one SFT run.

The [v4 results on Hugging Face](https://huggingface.co/datasets/nyartist/cs329x-project/tree/main/v4/archived-outcome-evaluation-v1) contain numeric scores, availability, score scope, rubric identifiers, and numbered evidence references where recorded. The transcripts, free-text judge responses, and personal annotations are outside the results export.

## Reproduce the reported statistics

Download the v4 results subfolder and run this from the repository root. This step is offline and makes no evaluator requests.

```sh
python -m data.evaluation.archived.results summarize <downloaded-release-folder>
```

The summary counts a run as scoreable when both judges supplied numbers. It includes a scenario and replicate in the matched comparison when both judges supplied original-scope numeric grades for all five arms. A thread can contribute one or two such replicates. Average those replicates within a thread, then average threads equally. Each p-value is conditional on this matched subset and uses the exact two-sided sign-flip distribution across threads. The separately reported coverage tests use all 18 threads and a Holm adjustment across the four comparisons with baseline.

The three result types remain distinct:

- **Original outcome:** the frozen 0–100 rules yielded 36 scoreable runs.
- **Partial outcome:** observed SWE-chat results or adapted CollabSkill points, with 116 scoreable runs. CollabSkill criterion points are separately marked earned, unmet, or unverifiable.
- **Progress:** the 0–4 scale at the first and second assistant opportunities and at the last visible turn. Useful progress requires a level of at least 2 from each judge. Runs that stopped before the second opportunity have an explicit unavailable checkpoint.

To export a release from the maintained local grade archives, provide the directory containing the original, baseline, partial-outcome, and progress grade folders, plus the intent audit. Use a new output directory:

```sh
python -m data.evaluation.archived.results export <local-grade-archive> <new-results-folder>
```

## Prepare a new grading run

Use the following inputs, keeping them local:

- [Frozen v5.1 test inputs](https://huggingface.co/datasets/nyartist/cs329x-project/tree/main/evaluation/simulation-test-v5.1), file `test_scenarios_18.jsonl`.
- [SFT A–D source archive](https://huggingface.co/datasets/nyartist/cs329x-project/tree/main/v4/sft-abcd-eval-v1), file `simulation_results_144.jsonl.gz`.
- [Five-model source archive](https://huggingface.co/datasets/nyartist/cs329x-project/tree/main/evaluation/claude-five-model-report-v1), file `data/simulation_results_180.jsonl.gz`. The packet builder reads baseline records from this file.
- `collabskill_adapted_rubric.jsonl` from the new v4 results for partial grading.

```sh
python -m data.evaluation.archived.packets partial \
  --test-inputs <test-scenarios-jsonl> \
  --sft-archive <sft-results-jsonl-gz> \
  --five-model-archive <five-model-results-jsonl-gz> \
  --collabskill-rubric <collabskill-adapted-rubric-jsonl> \
  --run-dir <new-private-run-directory>
```

Use mode `progress` for the three checkpoints. The packet builder uses saved turns, strips metadata from the judge inputs, labels tool attempts as unexecuted, and prepares identical checkpoint excerpts only once per judge. The separate manifest maps opaque provider request IDs back to the archived experiment keys. The original outcome prompt is included for provenance, with trailing whitespace normalized.

Preparing packets is offline. The following commands use the authenticated Anthropic `ant` CLI. Submission sends blinded transcript evidence to Anthropic and bills the account. Run files contain transcript text and must stay in a private workspace.

```sh
python -m data.evaluation.archived.batches submit <private-run-directory>
python -m data.evaluation.archived.batches collect <private-run-directory>
```

New judgments need evidence and scope validation before use. The archived release incorporates rechecks for evidence references, unsupported execution claims, and explicitly authorized fallbacks. New calls can differ from the frozen scores. Use the offline summary command to reproduce the release values.
