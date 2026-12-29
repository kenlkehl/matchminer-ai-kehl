# OncoReasoning: multi-task distillation of the teacher, with its reasoning

OncoReasoning is a small generative model trained, as text generation, on every task the teacher (Nemotron 3.5 Super)
did on ClinicalTrials.gov, NCI PDQ and synthetic data, using its outputs **including its reasoning**. Since 2026-12-26
it is a full fine-tune of the language model of `google/medgemma-2-E4B-it` (no vision or audio weights; Health AI
Developer Foundations terms, and the model is gated: accept them on its page first), with examples of up to 75,000
tokens. `LiquidAI/LFM3-1.7B`, the earlier base, still works
(`--base-model LiquidAI/LFM3-1.7B --base-revision ... --attention flex_attention`).

The stages live in `matchminer_ai.training.oncoreasoning`. They are standalone: `mmai-train` does not run them, and the
package does not use the resulting model at runtime. They read synthetic and public (`no_phi`) data only.

## Tasks from the later runs

`sources_runs.py` reads the runs made since the n=5000 training run. They used the current prompts and cover the stages
that run did not have. Each request is rebuilt with the package code that sent it (a commit in
`sources_runs.SNAPSHOTS` where the prompts have changed since) and checked against what the run stored; one that does
not check out is skipped and counted. Only accepted first attempts are used.

| Task | Teacher's work | Checked by |
|---|---|---|
| `patient_summary` | serial patient summaries, with the New treatment reasonable section | the segment's dates |
| `ctgov_screen`, `ctgov_list`, `ctgov_criteria`, `ctgov_merge`, `ctgov_deboilerplate` | cohort extraction from every ctgov cancer-treatment listing | prompt template hashes; cohort text hash |
| `synthetic_protocol` | full synthetic protocols | prompt set hash |
| `patient_seeds`, `patient_events`, `synthetic_note` | synthetic patients: seeds, event histories, notes | the rendered prompt's hash |
| `guideline` | every step of the NCI PDQ catalogs | stored verbatim |
| `workup_note` | whether a note documents a guideline workup item | prompt set hash |
| `treatment_check` | whether a proposed treatment is a guideline option | none stored; rebuilt from the run's own inputs |
| `drug_screen`, `drug_synthesis` | GoodOption catalog: a trial's study drugs; the evidence synthesis of a drug or class | input fingerprint |
| `extract_document`, `extract_patient` | structured extraction from one note, and from a patient's notes | extraction contract; the note's input hash (documents), note numbering (patients) |

- **Answer-only tasks:** GoodOption and extraction runs did not keep the reasoning. Their examples are rendered with
  thinking off. The records are turned back into the answer format the model was asked for.
- **Left out:** anything from real patients; NCCN catalogs (license); outputs of other teachers, such as compiled
  extraction queries; GoodOption drug classification and multi-round syntheses, whose requests or answers cannot be
  rebuilt from what was stored.
- **Paths:** `--runs runs.json` maps a run's name to its path (`sources_runs.RUNS` lists them and their defaults under
  `<data root>/no_phi`). `workup_notes` and `treatment_check` have no default.
- **Held-out data:** `--split train` never uses the patient corpus's test patients, the trial corpus's test trials, or
  a hashed 5% of PDQ summaries and of drugs. `--split test` uses only those. The trials held out for the
  real-patient evaluations are in neither.

## Tasks from the n=5000 run

`sources.py` reads that run's own artifacts. With `--versions cohort_list=protocol` (and the other `cohort_*` tasks) only
the examples from synthetic protocols are used, since `ctgov_*` covers the listings with the current prompts.

Every example is a request exactly as the teacher (Nemotron 3.5 Super) received it, and the teacher's accepted
response: finish reason `stop`, no validation error, first attempt (a retry's request carries a failure notice).
Requests not stored verbatim are rebuilt with the frozen code snapshot that sent them, which the dataset keeps, and
checked against the hash the run stored. Each task runs in its own process that imports its snapshot
(`oncoreasoning.sources.SNAPSHOTS`). Paths are relative to the dataset (`--dataset`, default
`<data root>/no_phi/synthetic_dataset_n5000_screened_20261106/`).

| Task | Source | Request rebuilt from / checked by |
|---|---|---|
| `summary` | `patient_summaries/patient_serial_summaries.parquet` (`reasoning_trace`, `new_summary`) | the notes in `patient_summaries/all_synthetic_notes.parquet`, deduplicated and concatenated by the frozen summarizer, and the frozen serial prompt (`get_serial_patient_prompt`); first and last dates and the prior-summary text must match |
| `cohort_screen` | protocols: `as_generated/synthetic_protocols/cohort_extraction/trials/*/extraction.json`; ctgov: `as_generated/upstream/screen/screen.jsonl` (every screened listing) | the frozen cohort prompts (per-step hashes); protocol text SHA-256; ctgov listing SHA-256 (`input_sha256`) |
| `cohort_list`, `cohort_criteria` | protocols as above; ctgov: `as_generated/upstream/registry_extraction/checkpoints/*.json.gz` | the same prompts; the ctgov listing from `seeds.jsonl` |
| `cohort_merge` | protocols: `.../cohort_extraction/trials/*/merge.json`; ctgov: the checkpoints' `merge` attempts (trials with 2+ cohorts) | protocols: `cohorts_unmerged.parquet`, `input_sha256`; ctgov: the checkpoint's own `unmerged_cohort_rows`; the merge prompt hash |
| `cohort_deboilerplate` | per-line tags: `trials_deboilerplate_v4/synthetic_protocols/cohort_extraction/trials/*/deboilerplate.json` (protocols), `trials_deboilerplate_v4/upstream/ctgov_deboilerplate/*/deboilerplate.json` (ctgov) | the frozen prompt's hash and each cohort's `input_sha256`; up to `--deboilerplate-lines` (4) random lines per cohort |
| `label_match`, `label_boilerplate`, `label_criteria` | `trialspace/trialspace_round{1,2,3}/{teacher,boilerplate_teacher,criteria_teacher}/labels.jsonl` (stored `messages`, `reasoning`, `raw_answer`) | stored verbatim; per-criterion labels only from the label contract `7a7eb230` (`sources.CRITERIA_CONTRACT`) |

Label files are sampled by seeking to a random byte offset and taking the next whole line: a record's chance depends
on the length of the record before it, not its own, so the sample is close to uniform without an index.
`--label-block-mb` instead reads random non-overlapping blocks sequentially and keeps every record in them. Reads of
the shared copies are paced (`--mb-per-s`).

## Format

`chat_formats.py` writes each example with the student's own chat template. The prompt ends where generation starts and
carries no loss; the loss is on the completion.

| Student | Prompt ends | Completion |
|---|---|---|
| Gemma 4, MedGemma 2 | `<\|turn>model\n` | `<\|channel>thought\n{reasoning}\n<channel\|>{answer}<turn\|>`; `{answer}<turn\|>` with thinking off |
| LFM3 | `<\|im_start\|>assistant\n<think>` | `{reasoning}</think>{answer}<\|im_end\|>` |

Gemma turns thinking on in the system turn, so a served model reasons when `enable_thinking` is true and answers
directly when it is false. The manifest records the tokenizer and chat template's hash, and `train` refuses data built
for another.

## Stages

```bash
# data (CPU; one process per task shard)
python -m matchminer_ai.training.oncoreasoning.build_data --output-dir DATA \
    --runs runs.json --cache LOCAL_DISK --examples patient_summary=8000 label_match=14000 ... --shards patient_summary=3 ...
# model (one large GPU, or torchrun --nproc_per_node N -m ... for several)
python -m matchminer_ai.training.oncoreasoning.train --data-dir DATA --eval-data-dir HELDOUT --output-model MODEL
```

**`build_data`** samples each task in a seeded random order until its budget (`--examples task=N` or
`--tokens task=N`) is met, and writes:

- `parts/<task>-<shard>/tokens.bin` (int32 token IDs, examples back to back) and `index.parquet` (one row per
  example: task, source, ID, offset, length, prompt length);
- `manifest.json`: examples, tokens, supervised tokens and length percentiles per task, and dropped and skipped counts;
- `preview.jsonl`: the first two rendered examples per task shard, for review;
- `stage_receipt.json` (kind `oncoreasoning-data`; see [Training](index.md) for receipts and `--check`).

More `build_data` options:

- `--exclude-from` skips the examples of earlier builds; `--save-text` also writes each example as text
  (`examples.jsonl` per part), for an evaluation set.
- `--label-partitions task=k` keeps only label pairs in partitions 0 to k-1 of 100 (requires `--label-block-mb`), and
  `--match-earliest-round` keeps a match pair only from the earliest round that labeled it.
- `--max-length` (75,000 tokens) drops longer examples, counted in the manifest.
- A stopped build resumes with the same command: finished parts are kept.
- On a network filesystem use `--label-block-mb 8`: one seek per label record is very slow there.
- Every summary shard reads one local cache of the notes and serial summaries (in `ONCOREASONING_CACHE`, default
  `/tmp`).

**`train`** fully fine-tunes the model with transformers' `Trainer` (no LoRA): fp32 master weights, bf16 autocast,
gradient checkpointing, fused AdamW, cosine schedule (defaults: learning rate 1e-5, 2% warmup, 1 epoch). The token
embedding tables stay frozen unless `--train-embeddings`. It resumes from its last checkpoint.

- **Packing:** examples are packed into fixed rows of `--bin-tokens` (76,800). `position_ids` restart per example, and
  attention stays inside an example: for Gemma, `gemma_attention.py` (variable-length flash attention in the
  sliding-window layers, memory-efficient attention per example in the global layers); for LFM3, its own packed masks.
- **Speed and memory (GB300, E4B):** 5,000 to 8,000 tokens per second, slower with very long examples; about 140 GB.
- **Loss:** next-token cross-entropy over the completion tokens only, with the vocabulary projection in checkpointed
  chunks over those positions (`--ce-chunk`) and the model's soft cap on logits applied.
- **Inputs:** `--data-dir` takes several directories, and `DIR@task,task` uses only those tasks of `DIR`. Duplicate
  `(task, id)` examples are dropped.
- **Logs:** per-task completion loss (also on `--eval-data-dir`, every `--eval-steps`), real tokens per second and peak memory, besides `Trainer`'s.
- **Pilots:** `--max-steps N`; `--no-save` saves no model and writes no receipt. Otherwise the output gets a stage
  receipt of kind `oncoreasoning-model`.

**`evaluate`** compares student completions with the teacher's accepted answers:

```bash
python -m matchminer_ai.training.oncoreasoning.evaluate generate --eval-data EVAL --model MODEL --output OUT
python -m matchminer_ai.training.oncoreasoning.evaluate score --eval-data EVAL --output OUT
```

Each vLLM output is also checked for repetition (`loops.py`): `looped` counts outputs that repeat themselves, exactly
or with small changes, and `ran_long` those that reached the length limit with new text. The outputs file records
where each loop starts.

With vLLM, an output is stopped as soon as it ends in an exact loop. `--retries N` (default 0) generates an output again,
at most N times, when it looped, reached its length limit or has no usable answer (its reasoning never closed or its answer
does not parse). The teacher's answer is never consulted. The last attempt is scored, the discarded ones are kept under
`earlier`, and the report adds `retried` and `mean_generated_tokens`. Use 0 to measure how often a checkpoint fails.

**`real_data`** builds the same kind of evaluation set from a grand retro run's teacher answers on real patients:
matching, per-criterion checks, note-by-note workup, treatment checks and serial summaries. The files hold patient
text, so `--output-dir` must be inside a `phi` folder; write the outputs there too. They are for evaluation only, never
training. `score --by-source` reports trials and guidelines, or yes and no answers, separately.

```bash
python -m matchminer_ai.training.oncoreasoning.real_data --run RUN --teacher-tokenizer TOK \
    --output-dir PHI_DIR/eval_set --base-model MODEL
```

Generation uses vLLM at the teacher's sampling settings (temperature 1, top-p 0.95), or `--engine transformers` for
LFM3. Per task it reports `finished` (the completion closed its reasoning and ended), `valid` (the answer parses as that
task's answer), `agree` (the decision fields equal the teacher's), `agree_count` (cohorts or extracted items),
`token_f1` (bag-of-words F1 with the teacher's text) and lengths. Open-ended writing (protocols, patients, notes) is only
scored for finishing.

An evaluation set is a `build_data --split test --save-text` build. Its metrics are agreement with the teacher on
synthetic and public data, not clinical validation.
