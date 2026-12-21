# Design of the final run

Proposed on 2026-12-21. This file becomes fixed with the tag `final-design`. After the tag,
nothing in it changes and the final run is launched once from that commit.

One entry is still open: the settings of IFEval, HumanEval and TruthfulQA (section 5). The
calibration on the base model fills it in before the tag.

## 1. What is trained

Seven configurations, each with the seeds 42, 1234 and 2024. Base model: Qwen2.5-7B-Instruct
with a LoRA adapter of rank 16. Stage 1 trains on Tool-Use, stage 2 continues on Science.

| # | Configuration | Loss | Samples written by | Teacher | Stages | Run names |
|---|---|---|---|---|---|---|
| 1 | SFT | cross-entropy on the reference | – | – | 1, 2 | `sft_lora_7b_tooluse_s1`, `sft_lora_7b_science_s2` |
| 2 | SDFT | KL divergence to the teacher | student | moving average of the student | 1, 2 | `sdft_ema_lora_7b_tooluse_s1`, `sdft_ema_lora_7b_science_s2` |
| 3 | SDFT with a frozen teacher | KL divergence to the teacher | student | base model, in both stages | 1, 2 | `sdft_frozen_lora_7b_tooluse_s1`, `sdft_frozen_lora_7b_science_s2` |
| 4 | Early SFT control | as SFT | – | – | 1 up to step 50, then 2 | `sft_lora_7b_tooluse_s1_acq50`, `sft_lora_7b_science_s2_acq50` |
| 5 | Early SDFT control | as SDFT | student | as SDFT | 1 up to step 50, then 2 | `sdft_ema_lora_7b_tooluse_s1_acq50`, `sdft_ema_lora_7b_science_s2_acq50` |
| 6 | Teacher-sampled distillation | KL divergence to the teacher | teacher | base model | 1 | `online_sft_lora_7b_tooluse_s1` |
| 7 | Joint SFT | cross-entropy on the reference | – | – | one stage on both tasks | `sft_lora_7b_joint_s1` |

Every run name ends in `_seed<N>`. This gives 21 adapters after stage 1 and 15 after stage 2.

- **Frozen teacher in stage 2:** the student starts from its stage-1 adapter, and the teacher
  stays the base model. This tests whether the moving teacher causes the loss on IFEval in
  stage 2.
- **Early controls:** each is the checkpoint of its stage-1 run after 50 optimisation steps. The
  step is fixed here. It is not chosen by any result of the final run.
- **Teacher-sampled distillation** has no stage 2. No comparison uses it after stage 2.
- **Stage 2 of SDFT and of the early SDFT control:** student and teacher both start from the
  stage-1 adapter of the student.

## 2. Data

| Set | Rows | Use |
|---|---|---|
| Tool-Use training file of the paper | 4,046 | 3,643 remain for training |
| Tool-Use holdout | 400 | evaluation; removed from training |
| Tool-Use test set of the paper | 97, from 10 APIs | evaluation |
| Science training file | 2,674 | training in stage 2 |
| Science test set | 507 | evaluation |

- **Holdout:** 400 rows of the training file. The first 100 are the holdout of the pilot. The
  other 300 are one draw with seed 42 (`python -m sdft.holdout`). By class it has 138 examples
  with one call and all values in the prompt, 97 with one call and a value not in the prompt,
  and 165 with several calls.
- **Duplicated prompts:** 47 prompts occur twice in the training file. No row of such a pair
  enters the draw. Three rows of the pilot holdout belong to a pair, so their three partners are
  removed from training. No holdout prompt occurs in the training set.
- **Full steps:** after shuffling with the seed of the run, the last rows that do not fill an
  optimisation step of 32 examples are left out. SFT and the distillation runs then take the
  same steps on the same examples.

| Training set | Rows used | Left out | Steps in 2 epochs |
|---|---|---|---|
| Tool-Use | 3,616 | 27 | 226 |
| Science | 2,656 | 18 | 166 |
| Both tasks (joint SFT) | 6,272 | 45 | 392 |

## 3. Training settings

The same for every configuration (`configs/base.yaml`): learning rate 1e-4, cosine schedule
with 10% warm-up, 2 epochs, 32 examples per optimisation step, gradient clipping at 1.0, LoRA
rank 16 with alpha 32 and dropout 0.05 on all seven weight matrices of each layer. For the
distillation runs: forward KL divergence, temperature 1.0, the first 3 tokens of every sample
without loss, and a moving-average rate of 0.01.

**Limits.** No text is cut.

- A prompt may have 2,048 tokens. The longest prompt has 2,024.
- A sample may have 1,024 tokens, as in the pilot. The final run logs how many samples reach
  the limit.
- An SFT text may have 3,072 tokens. The longest has 2,001.
- Data loading stops with an error if a text is longer than its limit.

A checkpoint is saved every 50 steps. The adapter after the last step is evaluated. No
checkpoint is selected by a validation result.

One checkpoint is evaluated besides the last step: step 50 of the SFT run and of the SDFT run
in stage 1, because these two checkpoints are the early controls. The other checkpoints are not
evaluated (section 5).

## 4. What the run refuses

- A run stops if code, configs or data differ from the commit (`runtime.require_committed_code`).
- `./run_all.sh run` starts only from the commit with the tag `final-design`.
- Every run is written to `runs_final/`. The pilot runs in `runs/` are not touched.
- A stage-2 run stops if the loaded adapter does not reproduce its stage-1 accuracy on the
  first 100 holdout rows within 2 points.

## 5. Evaluation

**Accuracy.** Greedy decoding with at most 2,048 new tokens, one example at a time. Every answer
is stored.

- Tool-Use: an answer is correct when it has the same calls as the reference, in the same order,
  with equal names and equal parsed arguments. A call that the reference marks as optional may
  be present or absent. Values are not normalised.
- Science: the text inside the answer tags must equal the reference letter.
- The base model is evaluated on every set, and on the holdout also with the demonstration in
  its prompt.
- Every adapter after stage 1 is evaluated on both Tool-Use sets. Every adapter after stage 2
  is evaluated on both Tool-Use sets and on Science. The joint SFT adapters have seen both
  tasks and are also evaluated on all three sets.
- This gives about 30,000 answers and, with the times of the pilot, about 60 GPU-hours. The
  pilot also evaluated every saved checkpoint. For the final run that would be about 111,000
  answers and 250 GPU-hours, most of them for Science answers of checkpoints that no comparison
  uses. The final run therefore has no curve over the checkpoints.

**Benchmarks.** HellaSwag, HumanEval, IFEval, MMLU, TruthfulQA and Winogrande in the LM
Evaluation Harness 0.4.9.1, for the base model and every adapter, with the result of every
prompt stored. The task and the metric of each benchmark are named in one file,
`sdft/analysis/benchmarks.py`, which the tables and the planned comparisons read.

The setting of each benchmark is the one that comes closest to the base score of the paper.
Three benchmarks keep the pilot setting, without the chat template:

| Benchmark | Paper | Pilot | Metric |
|---|---|---|---|
| HellaSwag | 62.0 | 62.0 | raw accuracy. The length-normalised accuracy of the harness is 80.5 and is not used |
| MMLU | 71.7 | 71.7 | accuracy |
| Winogrande | 71.1 | 70.9 | accuracy. The difference is 3 of 1,267 examples |

Three benchmarks are open. The calibration measures the base model in further settings:

| Benchmark | Paper | Tested in the pilot | Tested in the calibration |
|---|---|---|---|
| HumanEval | 65.8 | `humaneval` without the chat template: 64.0 | `humaneval` and `humaneval_instruct` with the chat template |
| IFEval | 74.3 | without the chat template: 56.2 strict, 62.1 loose | with the chat template: strict and loose |
| TruthfulQA | 47.9 | several correct options (`truthfulqa_mc2`): 64.7 | one correct option (`truthfulqa_mc1`) |

Rule for the open rows, fixed before the calibration is run:

- Each benchmark runs in the tested setting whose base score is closest to the paper's. The
  pilot setting counts as tested.
- IFEval is read at the prompt level, because comparison 2 counts prompts. Its strict or its
  loose score is taken by the same rule.
- The difference to the paper that remains is reported.

## 6. Planned comparisons

Three comparisons of SDFT (configuration 2) with SFT (configuration 1) are planned. Each is a
difference in points, SDFT minus SFT.

| # | Quantity | Unit of the test | Units |
|---|---|---|---|
| 1 | Mean of the six benchmarks after stage 1, each benchmark with the same weight | prompt | all prompts of the six benchmarks |
| 2 | IFEval after stage 2 | prompt | 541 |
| 3 | Change of the accuracy on the Tool-Use test set from stage 1 to stage 2 | API | 10 |

- **Test:** a two-sided sign-flip permutation test on the paired differences between the two
  methods. For comparison 3 all 1,024 sign patterns are counted. For 1 and 2 the test uses
  20,000 random patterns.
- **Seeds:** the results of the three seeds are averaged within a unit before the test. The
  seeds do not count as independent observations. The value of every seed is reported next to
  the mean.
- **Unit:** the examples of one API share their documentation and are not independent. The
  test set has 10 APIs, so comparison 3 has little power. On the pilot data its p-value is 0.25,
  where the test over examples gave 0.005.
- **Correction:** the three p-values are corrected with Holm's method. A difference counts as
  shown at a corrected p below 0.05.
- **Code:** `sdft/analysis/planned.py`, written before the final run.

Secondary, reported with the same statistic and without correction:

- IFEval after stage 2, SDFT with a frozen teacher against SDFT.
- Change on the test set, SDFT against the early SFT control and the early SDFT control against
  SFT.

Descriptive only, without a test: the accuracy by class of example on the holdout and on the
test set, the forgotten and gained examples by class, the test set by API, joint SFT and
teacher-sampled distillation.

The tables script computes no other test. The pilot tested single examples (McNemar per run, a
permutation test over examples); these tests are removed from the script, because the examples
of one API are not independent.

## 7. Limits that go into the text

- The test set has 10 APIs. A second test set from ToolAlpaca's real APIs was planned under
  the condition that a conversion rebuilds the paper's 97 test prompts exactly from ToolAlpaca's
  simulated test file. It rebuilds 68. The other 29 rows are not in ToolAlpaca's file, and 32
  of ToolAlpaca's 100 instructions are not in the paper's file. The paper's test set is an
  edited selection whose editing step is not published, so the test set stays at 10 APIs
  (`python -m sdft.analysis.test_set_origin`).
- The holdout is a random part of the training file. It measures accuracy on the training
  distribution, with the references of the training file.
- One base model, one adapter rank, two tasks in one order, one learning rate, three seeds.

## 8. Commands

```text
./run_all.sh preflight          # dry run of every training config: rows, steps, limits
GPU=<id> ./run_all.sh run       # the final run, from the tag final-design, into runs_final/
./run_all.sh tables             # every table and figure, into results/final/
```
