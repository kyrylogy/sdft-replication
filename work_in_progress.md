# Work in progress: from the pilot to the final run

Last updated: 2026-12-21. This file tracks the plan for the final run of the thesis experiments,
what is done, and what waits for a decision or a GPU. Every number here comes from files in this
repository and can be rebuilt with the commands at the end. The design itself is in `DESIGN.md`.

## Where things stand

- All existing runs are the **pilot**. They are tagged and archived (step 0).
- The checks without a GPU (step 1) are done, and their decisions are taken.
- The design of the final run is written and coded (step 3): `DESIGN.md`, 79 tests.
- The training design is finished. Two things are open before the tag `final-design`:
  1. The session on the GPU machine: calibration of three benchmarks and one memory check.
     The memory check is the only open item that concerns training.
  2. Your reading of `DESIGN.md`, sections 1, 5 and 6.
- After the session, Claude enters the three benchmark settings by the rule of `DESIGN.md`,
  section 5, and tags on your word.
- **What blocks the launch from now on:** only a change that alters the trained adapters. The
  run stores every adapter and every answer, so any other change costs a re-evaluation at most.
- The second ToolAlpaca test set is out. The conversion test failed (see "Decision D").
- The branch `paper-cleanup` and the tag `pilot` are on GitHub. The commits after `194b398` are
  local. Whether the pilot archive has a copy off the laptop is not known here.
- The four local commits have no co-author line for Claude any more. They were rewritten on
  2026-12-21 and have new hashes (see "1. The pilot is secured"). Sixteen older commits on
  GitHub carry the line and stay as they are.

## Framing of the results

- The holdout stays a holdout. A random set of unseen examples from the training file measures
  in-distribution accuracy.
- The text says that SFT fits the training distribution better and that SDFT is better on the
  paper's test set. The label audit is the explanation: many references of the training file are
  not determined by the prompt.
- The claim about seen and unseen APIs is dropped.
- The scorer bug, the cut prompts and the label audit go into the practical work as problems and
  fixes.

## Plan and status

| # | Item | Status |
|---|---|---|
| **Step 0** | **Secure the pilot** | |
| 1 | Tag the code, archive the stored answers with a checksum | Done, tag pushed |
| **Step 1** | **Without a GPU, on the pilot data** | |
| 2 | Fix the parser in the scoring code, test that every reference passes | Done |
| 3 | Why 3 holdout references are rejected but only 1 failure is attributed to the scorer | Resolved |
| 4 | The three example classes as a rule in code, applied to all three files | Done |
| 5 | Pilot results by class on both sets: accuracy, forgotten and gained examples | Done |
| 6 | Science answers that fail only because the answer tags are missing | Done: none |
| 7 | Length audit | Done, one count is an estimate |
| **Step 2** | **With a GPU, on the base model** | |
| 8 | Calibrate the benchmarks on the base model, and check the memory at the new limits | Open: needs the GPU machine |
| 9 | IFEval in the calibrated setting for the six stage-2 adapters of SFT and SDFT | Optional, blocks nothing |
| 10 | Stage-1 checkpoints of SDFT on the test set | Done from the pilot records: step 50 |
| **Step 3** | **Freeze the design** | |
| 11 | Redraw the holdout: 400 examples that include the current 100 | Done |
| 12 | Limits so that no text is cut, data loading stops on a longer text | Done |
| 13 | Seven configurations, three seeds each | Done, to be read by you |
| 14 | Evaluation: repaired scorer, stored answers, base model on every set, calibrated benchmarks | Done except the benchmark settings (after item 8) |
| 15 | Planned comparisons and tests | Done, to be read by you |
| 16 | Refuse uncommitted code, one script for all tables, tag | Code done, tag after items 8 and 14 |
| **Step 4** | **The final run** | |
| 17 | Retrain and evaluate everything once from the tag | Open |
| 18 | Replace the numbers in both documents from the generated tables | Open |

The reference lists and the front matter wait until the final numbers exist.

### Amendments to the plan

- **Item 15:** tests on the test set use the API as the unit. The test set has 10 APIs, and
  SDFT's lead after stage 1 (199 against 179 solved of 291) sits in two of them.
- **More unseen APIs:** a holdout by API is out for good, because a set with the references of
  the training file would measure the annotation again. The second ToolAlpaca test set is out
  as well, because its condition failed (decision D).

Still left out on purpose: a rerun of all pilot adapters on all benchmarks. After the freeze is
tagged, no item reopens.

One risk: all 10 test prompts above 1,024 tokens belong to Apache Superset, where SDFT leads by
12 examples. The final run changes how SDFT is trained on long prompts, so this lead may move in
either direction.

## Results of step 0 and step 1

### 1. The pilot is secured

- Tag `pilot` on commit `3fc3a70`, pushed to GitHub on 2026-12-21.
- Four commits were rewritten on 2026-12-21, before the push, to remove a co-author
  line from their messages. Files, dates and the message of the tag are unchanged:

  | Commit | Before | Now |
  |---|---|---|
  | Restructure into the sdft package (tag `pilot`) | `5b8b0b4` | `3fc3a70` |
  | Repair the Tool-Use scorer, label audit | `8014c2f` | `efe2424` |
  | Design of the final run | `725a6c4` | `ba5f6c7` |
  | Evaluated checkpoints, no tests over single examples | `87c596f` | `194b398` |
- `archive/pilot_runs.tar.gz` holds the 501 files of `runs/`, among them the 205 files with
  stored answers. Its SHA-256 is in `archive/pilot_runs.tar.gz.sha256`, and
  `archive/pilot_runs.files.sha256` has one checksum per file.
- Not in the tag: notebook 7, the uncommitted changes to notebooks 1 and 2, and
  `sdft_practical_work.md`.
- The adapters are on the training machine and are not part of this archive.
- Every stage-1 and stage-2 run name has three W&B training runs with the same seed. The kept
  adapter is probably the last launch.

### 2. The scorer is repaired

- `sdft/scoring.py` reads the arguments of a call with a JSON decoder up to their matching brace.
  The scorer of the pilot ended them at the first closing brace and dropped every call whose
  arguments contain an object.
- The pilot scorer rejected 205 of 4,046 references in the training file, 3 of 100 in the
  holdout and 2 of 97 in the test set. `tests/test_scoring.py` now requires that every reference
  passes.
- Two small additions were needed for that test. The tool name is the rest of its line, because
  seven training references have names with a space. An answer may contain or omit a call that
  the reference marks as `[Optional]`, and one test reference has such a call (decision A).
- On the 16,875 stored Tool-Use answers, 88 change from wrong to correct and none from correct to
  wrong. No run gains more than one example on a set, and every comparison keeps its sign.

### 3. Three rejected references, one failure

The scorer rejected the holdout references 41, 46 and 73. A rejection costs a point only if the
model writes exactly the reference. With the demonstration in its prompt, the base model did so
for example 73 only. For 41 it wrote other arguments, and for 46 it stopped after the first of
three calls. Those two fail under any scorer.

### 4. The three classes

The rule is `sdft.labels.example_class`. The test for a value is literal, so a date that the
question gives in words counts as not in the prompt.

| File | Examples | One call, all values in the prompt | One call, a value not in the prompt | Several calls |
|---|---|---|---|---|
| Training file | 4,046 | 1,612 (39.8%) | 901 (22.3%) | 1,533 (37.9%) |
| Holdout | 100 | 35 | 28 | 37 |
| Test set | 97 | 50 | 12 | 35 |

### 5. Pilot results by class

The full tables are in `results/AUDIT.md`. Accuracy after stage 1, in percent:

| Set | Model | All values in the prompt | A value not in the prompt | Several calls | All |
|---|---|---|---|---|---|
| Holdout | Base model | 65.7 | 14.3 | 0.0 | 27.0 |
| Holdout | SFT | 65.7 | 47.6 | 5.4 | 38.3 |
| Holdout | SDFT | 65.7 | 31.0 | 0.0 | 31.7 |
| Test set | Base model | 68.0 | 8.3 | 8.6 | 39.2 |
| Test set | SFT | 75.3 | 41.7 | 48.6 | 61.5 |
| Test set | SDFT | 80.0 | 41.7 | 61.0 | 68.4 |

- **Holdout:** training changes nothing in the first class. SFT's lead comes from values that the
  prompt does not state (14 of the 20 examples) and from references with several calls (6).
- **Test set:** SDFT's lead comes from references with several calls and from the first class.
- **Stage 2 on the holdout:** SDFT forgets 6 of 69 solved examples of the first class, and SFT
  forgets none. SFT forgets 10 of 40 in the second class.
- **Stage 2 on the test set:** SDFT forgets 16 of 64 solved examples with several calls and 14 of
  120 in the first class.
- **By API:** after stage 1, SDFT is ahead of SFT in 5 of the 10 APIs, behind in 3 and equal in 2.
  Apache Superset and Axolotl contribute +12 each, the other eight together −4.

### 6. Science answers

No Science answer fails only because of its tags. Of 1,521 answers per method, 1 (SFT), 4
(early-stopped SFT) and 6 (SDFT) have no tags, and all of them are texts that ran to the limit of
2,048 new tokens without naming a letter. One answer has other text inside its tags. The pilot has
no Science result for the base model (item 14).

### 7. Length audit

- **SFT:** every SFT run used a limit of 2,048 tokens, not TRL's default of 1,024. The longest SFT
  text has 2,001 tokens, so nothing was cut.
- **Distillation prompts:** the limit was 1,024 tokens, cut at the beginning.

| Prompts above 1,024 tokens | All | All values in the prompt | A value not in the prompt | Several calls |
|---|---|---|---|---|
| Teacher, Tool-Use | 361 of 3,946 | 58 (3.7% of the class) | 71 (8.1%) | 232 (15.5%) |
| Student, Tool-Use | 103 of 3,946 | 28 (1.8%) | 26 (3.0%) | 49 (3.3%) |
| Teacher, Science | 41 of 2,674 | | | |
| Student, Science | 0 of 2,674 | | | |

- **What the cut removes:** the system message and the start of the API documentation. In 137
  teacher prompts and 27 student prompts the documentation of a tool that the reference calls
  starts in the removed part. The truncation therefore worked against SDFT.
- **Evaluation prompts above 1,024 tokens:** 3 of 100 in the holdout, 10 of 97 in the test set, 0
  of 507 in Science, and 5 of 100 for the holdout with the demonstration. Evaluation does not cut.
- **Samples that reached 1,024 tokens:** 2 of 864 sampled Tool-Use samples and 1 of 864 Science
  samples. This is an estimate, because the local W&B export holds about two training steps per
  run (decision E).
- **For item 12:** a prompt limit of 2,048 tokens cuts nothing. The longest prompt is a Tool-Use
  teacher prompt with 2,024 tokens.

### 10. Stage-1 checkpoints of SDFT on the test set

The pilot records already contain them. Accuracy on the test set in percent, mean of three seeds:

| Step | 50 | 100 | 150 | 200 | Final |
|---|---|---|---|---|---|
| SDFT | 61.2 | 65.6 | 67.7 | 67.7 | 68.4 |
| SFT | 59.5 | 60.8 | 60.8 | 61.9 | 61.5 |

SDFT at step 50 is the saved checkpoint closest to SFT's final accuracy (61.2 against 61.5). The
seeds at step 50 range from 56 to 66, and checkpoints exist only every 50 steps (decision F).

### 11. Inputs for the new holdout

The training file has 3,999 distinct prompts. 47 prompts occur twice: 24 pairs have identical
references, and 23 pairs have different references for the same prompt. Three of the current 100
holdout examples belong to such pairs. No test prompt occurs in the training file. With a holdout
of 400, training uses about 90% of the paper's file.

## Results of step 3

### The three corrections of 2026-12-07

- **Calibration tasks.** `humaneval_instruct` is added. All task names and flags were checked
  against the source of harness version 0.4.9.1.
- **Base scores against the paper's row** (Table of the paper, page 21):

| Benchmark | Paper | Pilot | Joins the GPU session |
|---|---|---|---|
| HellaSwag | 62.0 | 80.5 normalised, 62.0 raw | No. The paper reports the raw accuracy, which is in the same result file. |
| MMLU | 71.7 | 71.7 | No |
| Winogrande | 71.1 | 70.9 | No. The gap is 3 of 1,267 examples, and the pilot setting stays. |
| HumanEval | 65.8 | 64.0 | Yes, both forms with the chat template. The gap is 3 of 164 problems. |
| IFEval | 74.3 | 56.2 | Yes, with the chat template |
| TruthfulQA | 47.9 | 64.7 (several correct options) | Yes, with one correct option |

  Only IFEval and TruthfulQA differ clearly from the paper. Following the review of 2026-12-21
  the calibration has two commands and no further benchmark. The pilot setting of each open
  benchmark counts as tested, so the pilot's base scores enter the rule without a new run. At
  the prompt level the pilot's IFEval is 56.2 strict and 62.1 loose.

- **Equal steps.** In the pilot SFT took 248 steps on Tool-Use and the distillation runs 246. The
  distillation sampler drops an incomplete last batch, and the SFT trainer takes a smaller last
  step. Now the training set is cut to full steps of 32 examples after shuffling, so both take
  226 steps on Tool-Use and 166 on Science, on the same examples.

### 11. The holdout

- `python -m sdft.holdout` draws it. The pilot's 100 rows are rows 0 to 99, and 300 more rows are
  drawn with seed 42 from the rows without a duplicated prompt.
- Classes: 138 with one call and all values in the prompt, 97 with one call and a value not in
  the prompt, 165 with several calls.
- Training keeps 3,643 rows: 4,046 minus the 400 holdout rows and the 3 partners (rows 876, 2494
  and 2501). After the cut to full steps 3,616 rows are used per seed.
- The files of the pilot holdout stay in `data/tooluse_data/train_subset_holdout*`.

### 12. Limits

- Prompt limit 2,048 tokens, sample limit 1,024, SFT text limit 3,072. The longest training
  prompt has 2,024 tokens (Tool-Use teacher prompt), the longest Science prompt 1,721, the
  longest SFT text 2,001.
- `data.check_lengths` stops a run and a dry run if a text is longer than its limit. With the
  pilot's limit of 1,024 it stops on 329 of the 3,616 Tool-Use prompts.
- **Not checked on the laptop:** the memory for prompts of 2,024 tokens. The pilot never had more
  than 1,024 prompt tokens in a distillation run. The GPU session contains one training step on
  the 32 longest examples for this.

### 13, 15. Configurations and planned comparisons

Both are in `DESIGN.md` (sections 1 and 6). The code of the comparisons is
`sdft/analysis/planned.py`. On the pilot records it reproduces the pilot's difference on the test
set (−9.62 points) and gives p = 0.25 with the API as the unit, where the test over examples gave
0.005.

### 14. Evaluation

- The base model is evaluated on every set, Science included.
- The benchmarks run as one harness command per setting, with the result of every prompt stored.
  `sdft/analysis/per_prompt.py` reduces the stored prompts to one small file per run, which the
  export of the records copies.
- **Task and metric of each benchmark are named in one file,** `sdft/analysis/benchmarks.py`.
  The tables, the results of single prompts, the planned comparisons and the figures read it.
  Before 2026-12-21 the tables took the first metric of a list that began with the
  length-normalised accuracy, which gave 80.5 for HellaSwag. They now read the raw accuracy,
  62.0 for the base model of the pilot. A result file without the named metric stops the
  script. Tests: `tests/test_benchmarks.py`.
- **Rule for the three open benchmarks** (your decision of 2026-12-21, `DESIGN.md`, section 5):
  each runs in the tested setting whose base score is closest to the paper's, and the pilot
  setting counts as tested. IFEval is read at the prompt level, strict or loose by the same
  rule. The earlier rule (within 0.1 points, else a fixed fallback) is gone: 0.1 points is less
  than one example in all three benchmarks, and its second step could pick a setting further
  from the paper than a tested one.
- **Open until the calibration is back:** the three open rows of `benchmarks.py`, the settings
  in `configs/base.yaml` (`eval.forgetting.settings`), and a check of `per_prompt.py` against
  the real files of the harness. A test fails if the config and `benchmarks.py` name different
  tasks.
- The check before stage 2 reads the first 100 holdout rows, as in the pilot.
- Evaluated checkpoints: the adapter after the last step of every run, and step 50 of the SFT
  and the SDFT run in stage 1 (`eval.checkpoint_steps`). See the next section for the cost.
- The tables script computes no test besides the planned comparisons. The McNemar test per run,
  the permutation test over examples and `significance.csv` are removed from `collect`, `stats`
  and `summary`. Notebook 6 still shows these tests for the pilot.
- The figure of the two Tool-Use sets no longer says "seen APIs" and "unseen APIs", and it reads
  the number of examples from the table.

### Cost of the accuracy evaluations

The pilot did not log the time of its evaluations, but its result files carry their time of
writing. The time between two files gives the time of one evaluation. Median of the pilot, in
seconds per answer:

| Adapter after | Trained with | Holdout | Test set | Science |
|---|---|---|---|---|
| Stage 1 | SFT | 3.3 | 2.2 | – |
| Stage 1 | distillation | 3.4 | 3.6 | – |
| Stage 2 | SFT | 4.5 | 3.7 | 10.4 |
| Stage 2 | distillation | 7.9 | 7.4 | 16.5 |

Science answers are long (1,300 to 1,900 characters), and every answer is generated alone.

| What is evaluated | Answers | GPU-hours |
|---|---|---|
| As coded until 2026-12-21: every saved checkpoint and the final adapter, as in the pilot | 111,000 | 248 |
| Now: the final adapter of every run, and step 50 of SFT and SDFT in stage 1 | 30,000 | 61 |

- Of the 248 hours, 205 belong to stage 2, and 46 evaluate the checkpoint of the last step,
  which holds the same weights as the final adapter (35 of 35 such pairs in the pilot records
  have identical results).
- Of the 61 hours, 34 are Science answers of the 18 adapters that are trained on Science.
- Adding a curve back costs: stage 2 on the holdout at steps 50, 100 and 150, 33 hours; stage 2
  on Science at the same steps, 89 hours; stage 1 on both Tool-Use sets at steps 100, 150 and
  200, 19 hours. One line per config turns a curve on (`eval.checkpoint_steps`).
- No comparison of `DESIGN.md` uses a curve. The pilot's curves stay in its records.
- The whole final run is then about 140 GPU-hours, or 6 days on one GPU: 27 for training, 52
  for the benchmarks and 61 for the accuracy evaluations. With every checkpoint it would be
  about 330 GPU-hours, or 14 days.
- These times assume the pilot's machine and that the 300 new holdout rows take as long per
  answer as the first 100.

### 16. Guard and tables

- A run stops if code, configs or data differ from the commit. `./run_all.sh run` also needs
  HEAD at the tag `final-design`.
- `./run_all.sh tables` builds every table and figure of the final run into `results/final/`. On
  the training machine it first exports the records to `results/final/records/`. On the laptop
  it reads those records.
- The final run writes to `runs_final/`. The pilot stays in `runs/` and `results/`.

### Decision D: the second test set is out

`python -m sdft.analysis.test_set_origin --toolalpaca ../ToolAlpaca` compares the paper's test
file with ToolAlpaca's simulated test file.

- The conversion rebuilds 68 of the 97 rows exactly: prompt, documentation and reference answer.
- The other 29 rows (rows 68 to 96) have instructions that are not in ToolAlpaca's file. 16 of
  them have several calls.
- 32 of ToolAlpaca's 100 instructions are not in the paper's file, 24 of them with several calls.
- The paper's test set is an edited selection, and the editing step is not published. The
  condition of decision D is not met, so the test set stays at 10 APIs and the limit goes into
  the text.
- Pilot accuracy on the two parts, in percent (rows from ToolAlpaca / added rows): base model
  50.0 / 13.8, SFT after stage 1 60.8 / 63.2, SDFT after stage 1 65.7 / 74.7.

## Decisions

Taken on 2026-12-07 and confirmed:

- **A. Optional calls stay.** A reference that marks a call as optional allows both answers.
- **B. No normalisation of values.** One scorer with one rule.
- **C. Duplicated prompts.** All 47 pairs stay out of the holdout draw. Only the three partners of
  current holdout examples are removed from training.
- **D. Second ToolAlpaca test set, under one test.** The test failed, see above.
- **E. No W&B query.** The estimate of 0.2% is enough to keep the sample limit at 1,024 tokens.
  The final run logs the exact share.
- **F. Both early controls start at step 50.** They are defined by the step, not by a matching
  rule, so the final run selects nothing on its own data.
- **G. Commit, push the tag, copy the archive off the laptop.** Committed and pushed. The copy
  of the archive is yours to confirm.
- **Item 9 blocks nothing.** The final run measures IFEval for every adapter in the calibrated
  setting.
- **Item 13:** seven configurations with three seeds each. SDFT with a frozen teacher runs
  through both stages. Teacher-sampled distillation runs in stage 1 only.
- **Item 15:** three planned comparisons: the mean of the six benchmarks after stage 1, IFEval
  after stage 2, and the change on the test set by API. The holdout by class is secondary.
- **Equal step counts** for SFT and the distillation runs.
- **New output root** for the final run: `runs_final/`.

Taken on 2026-12-21:

- **Evaluated checkpoints:** the final adapters, and step 50 of SFT and SDFT in stage 1. The
  final run has no curve of accuracy over the training steps (61 instead of 248 GPU-hours).
- **Benchmark settings:** the tested setting closest to the paper's base score, the pilot
  setting included. IFEval at the prompt level. This replaces the HumanEval fallback.
- **No rehearsal of the whole run before the tag.** The run trains SFT and SDFT of the first
  seed first, so a broken step shows early. A fix to evaluation or analysis code after the tag
  does not change a trained adapter. Such a fix is a commit after the tag, and
  `ALLOW_UNTAGGED=1 ./run_all.sh run` continues from it; finished steps are skipped.

Proposed by Claude on 2026-12-21, to be confirmed with your reading of `DESIGN.md`. The
review of 2026-12-21 recomputed the step counts, read the code of the test and agrees with all
five:

- The cut of the training set to full steps as the way to equal step counts.
- The test of the planned comparisons: sign-flip permutation, seeds averaged within a unit, Holm
  correction over the three comparisons.
- The memory check as part of the GPU session.
- Benchmarks also for the three joint SFT adapters, which the pilot did not run.
- The check before stage 2 on the first 100 holdout rows, as in the pilot.

## What is needed, and from whom

| What | Needs | Who |
|---|---|---|
| Push the commits after `194b398`, copy `archive/` to a second place | Your GitHub login, a second machine | You |
| The GPU session below | A GPU for about an hour, no trained weights | You, on the GPU machine after `git pull` |
| Enter the three benchmark settings (item 14) | The `calibration/` folder back on the laptop | Claude |
| Read `DESIGN.md`, sections 1, 5 and 6 | Best after the settings are entered, when no entry is open | You |
| Tag `final-design` and push it | Your word | Claude |
| Step 4, the final run | The GPU machine for about 6 days, no pilot weights | You launch it |

From the pilot timings, the final run needs about 27 GPU-hours of training, about 1.4 GPU-hours
of benchmarks for each of 37 models (36 adapters and the base model), and about 61 GPU-hours of
accuracy evaluations. Together that is about 140 GPU-hours. The benchmark time can change with
the calibrated settings.

## The session on the GPU machine

Run from the repository root after `git pull`, with the cache that `run.sh` uses. Everything is
written to `calibration/`, which is not committed. Each command is independent, so a failure of
one loses nothing of the others. Bring the folder back without the adapter in
`calibration/memory/`.

```text
export HF_HOME=$HOME/hf_cache HF_ALLOW_CODE_EVAL=1 CUDA_VISIBLE_DEVICES=<gpu>
lme() { .venv/bin/python -m lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16 \
            --batch_size 8 --log_samples --confirm_run_unsafe_code "$@"; }

# 1. With the chat template: IFEval and both forms of HumanEval
lme --apply_chat_template --output_path calibration/chat_template --tasks ifeval,humaneval,humaneval_instruct

# 2. Without it: TruthfulQA with one correct option
lme --output_path calibration/plain --tasks truthfulqa_mc1

# 3. Memory at the new limits: one SDFT step on the 32 longest examples
GPU=<gpu> ./run.sh train configs/experiments/sdft_ema_lora_7b_tooluse_s1.yaml \
    --set data.longest_first=true --set data.max_samples=32 --set train.num_train_epochs=1 \
    --set runtime.output_root=calibration/memory --set runtime.report_to=none --set experiment.tag=memory
```

- **Commands 1 and 2 are the calibration.** Scores of the paper: IFEval 74.3, HumanEval 65.8,
  TruthfulQA 47.9. Each benchmark takes the tested setting closest to its score, and the pilot
  setting counts as tested (`DESIGN.md`, section 5).
- **Command 3 is a proposal of Claude.** The prompt limit doubles against the pilot, and an
  out-of-memory error after the tag would reopen the design. It passes if the step ends without
  such an error. Note the highest memory that `nvidia-smi` shows during it. The longest prompt
  has 2,024 tokens and a sample can add 1,024, so the step needs headroom above what it shows.
- **If command 3 stops with "uncommitted changes":** the checkout on the machine has local
  edits to code, configs or data. Stash them. The pilot ran from such a checkout.
- Dropped after the review of 2026-12-21: TruthfulQA with the chat template and with generated
  answers, and Winogrande and HumanEval at batch size 1.
- Item 9, optional: command 1 with `peft=runs/<run>/lora_adapter` added to the model arguments,
  for the six stage-2 adapters of SFT and SDFT.

## Changes in the repository

| Date | File | Change |
|---|---|---|
| 2026-12-07 | `sdft/scoring.py`, `sdft/labels.py`, `sdft/analysis/audit.py`, `tests/test_scoring.py` | Repaired scorer, classes of examples, audit |
| 2026-12-07 | `results/AUDIT.md`, `notebooks/7_scorer_and_labels.ipynb`, `archive/` | Pilot audit, checksums of the pilot archive |
| 2026-12-21 | `DESIGN.md` | New: the design of the final run |
| 2026-12-21 | `sdft/holdout.py`, `data/tooluse_data/holdout_400*` | New: the holdout of 400 |
| 2026-12-21 | `sdft/data.py`, `sdft/train.py` | Full steps, length check, longest-first order for the memory check |
| 2026-12-21 | `sdft/config.py`, `sdft/eval.py`, `sdft/gate.py` | Guard against uncommitted code, benchmark settings, check before stage 2 on 100 rows |
| 2026-12-21 | `configs/` | Limits, output root, frozen teacher in stage 2 |
| 2026-12-21 | `run_all.sh` | The final run and the tables command |
| 2026-12-21 | `sdft/analysis/planned.py`, `per_prompt.py`, `test_set_origin.py` | New: planned comparisons, results of single prompts, origin of the test set |
| 2026-12-21 | `tests/test_design.py`, `tests/test_planned.py`, `tests/test_run_all.sh` | New and updated tests |
| 2026-12-21 | `sdft/analysis/collect.py`, `stats.py`, `summary.py` | No test over single examples in the tables script |
| 2026-12-21 | `sdft/analysis/figures.py` | Titles of the two Tool-Use sets without "seen" and "unseen", with the number of examples from the table |
| 2026-12-21 | `sdft/eval.py`, `configs/` | `eval.checkpoint_steps`: only step 50 of SFT and SDFT in stage 1 is evaluated besides the final adapters |
| 2026-12-21 | `sdft/analysis/benchmarks.py`, `tests/test_benchmarks.py` | New: task and metric of each benchmark in one file; HellaSwag is read as raw accuracy |
| 2026-12-21 | `sdft/analysis/collect.py`, `per_prompt.py`, `planned.py`, `figures.py`, `battery_audit.py` | Read the task and the metric from `benchmarks.py` |
| 2026-12-21 | `DESIGN.md`, section 5 | One rule for the open benchmarks; joint SFT is also evaluated on Science |

Notebooks 1, 5 and 7 read the holdout through the package and now get 400 rows. They show the
pilot and are executed again after the final run. Notebook 6 and the tables in `results/` show
the pilot's HellaSwag as normalised accuracy; a new build reads the raw accuracy.

## Commands

```text
python -m pytest                                   # 79 tests
bash tests/test_run_all.sh                         # 12 tests of the launch script
python -m sdft.holdout --check                     # the holdout on disk is the fixed draw
./run_all.sh preflight                             # rows, steps and limits of every training config
python -m sdft.analysis.audit --root results/records --answers runs   # results/AUDIT.md of the pilot
python -m sdft.analysis.test_set_origin --toolalpaca ../ToolAlpaca    # decision D
shasum -a 256 -c archive/pilot_runs.tar.gz.sha256  # check the archive
```
