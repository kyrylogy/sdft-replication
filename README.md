# Self-Distillation Fine-Tuning with LoRA

Reimplementation of Self-Distillation Fine-Tuning (SDFT; Shenfeld et al., 2026) for LoRA adapters, on top of the trainer that the authors released. The practical work report `sdft_practical_work.md` describes the method and the Tool-Use results. The bachelor's thesis uses this code to study forgetting over two tasks.

## Layout

```text
sdft/                  the method
  reference/           trainer released with the paper: loss and generation loop, as released
  data.py              datasets, student prompt, teacher prompt, SFT text, holdout
  lora.py              adapters of student and teacher, moving average of the teacher
  distill.py           settings of the SDFT training step
  sft.py               supervised baseline: loss on the answer tokens only
  gate.py              check before stage 2 that the stage-1 skill was loaded
  train.py             python -m sdft.train --config <config>
  scoring.py           Tool-Use and Science scorers, Wilson interval
  labels.py            classes of Tool-Use examples by what their reference requires
  eval.py              python -m sdft.eval --config <config>
  config.py            merges the configs and writes the record of a run
  analysis/            tables, statistical tests, update norms, figures, audit by class and API
configs/               base.yaml holds every shared setting; an experiment states what differs
data/                  Tool-Use and Science data of the paper's release, and the holdout
notebooks/             one isolated experiment per block of the method
results/               tables, figures and the run records they are built from
tests/                 tests of the analysis and launch scripts
run.sh, run_all.sh     one run, and every run of the thesis
```

## Details that differ from the text of the paper

| Detail | This work | Code | Notebook |
|---|---|---|---|
| Direction of the KL divergence | forward KL, teacher's distribution first | `sdft.kl_alpha: 0` in `configs/base.yaml`, `sdft/distill.py` | 3 |
| Tokens without loss | first 3 tokens of every sample | `sdft.num_loss_tokens_to_skip` | 3 |
| Correction for the inference engine | one weight per sample, at most 2 | `vllm.importance_sampling_correction` | 3 |
| Teacher weights | moving average with rate 0.01 over each LoRA matrix | `sdft/lora.py` | 4 |
| Sample length in training | 1,024 tokens | `train.max_completion_length` | 1 |
| SFT loss | answer tokens only | `sdft/sft.py` | 2 |
| Scoring | same calls in the same order, greedy decoding, 2,048 new tokens | `sdft/scoring.py`, `sdft/eval.py` | 5 |

## Setup

With a CUDA GPU, for training and evaluation:

```text
pip install -r requirements.txt && pip install -e .
```

Without a GPU, for the notebooks, the tests and the analysis:

```text
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-cpu.txt -e .
```

## Running

```text
GPU=0 ./run.sh train configs/experiments/sdft_ema_lora_7b_tooluse_s1.yaml   # one run
GPU=0 ./run.sh eval  configs/experiments/sdft_ema_lora_7b_tooluse_s1.yaml
GPU=0 ./run_all.sh run                                                      # every run of the thesis
```

A run writes its adapter, its checkpoints and its record to `runs/<name>/`. The record `resolved_config.yaml` holds the complete configuration, the commit of the code and the library versions. The three `smoke_*` configs run the same pipeline with a 0.5B model on a laptop.

## Results

`results/records/` contains the record and the per-example results of every reported run. The tables are rebuilt from them with:

```text
python -m sdft.analysis.collect --root results/records --out results
python -m sdft.analysis.stats   --root results/records --out results
python -m sdft.analysis.figures
python -m sdft.analysis.summary
python -m sdft.analysis.audit   --root results/records
```

`results/SUMMARY.md` lists every number on one page. `results/AUDIT.md` splits the Tool-Use results by class of example and by API; its sections on the scorer and on the Science answers need the stored answers in `runs/`.

## Notebooks

Each notebook tests one block with the code of this package. Notebooks 2 to 5 load Qwen2.5-0.5B-Instruct.

1. `1_data_and_prompts` – examples, holdout and test set, student and teacher prompt, steps per run
2. `2_sft_baseline` – masking of the prompt, cross-entropy on the answer
3. `3_sdft_training_step` – samples, the KL loss recomputed by hand, direction, skipped tokens, correction
4. `4_lora_and_teacher` – adapter, moving average, merging for the inference engine, stage 2, update norm
5. `5_evaluation` – scorer, generation, Wilson interval, Tables 2 and 3 of the report from the records
6. `6_forgetting_metrics` – backward transfer, McNemar and permutation tests, benchmark changes
7. `7_scorer_and_labels` – scorer of the pilot and its repair, classes of examples, setting of the benchmark runs; reads the stored answers in `runs/`

## Tests

```text
python -m pytest
bash tests/test_run_all.sh
```
