# Pretraining a ~400M-parameter language model from scratch

A decoder-only transformer (~400M parameters), pretrained from scratch on **10.7B tokens** of educational web text
and synthetic textbooks, on **4 × NVIDIA L4 GPUs**. This repository contains the model code, the training script,
the dataset preparation scripts, and a set of reports analysing the run: loss, gradients, weights, throughput and
hardware efficiency.

**Start here:** [`0_pretraining_summary.ipynb`](0_pretraining_summary.ipynb), a one-page summary of the
run with the key charts.

**Training logs:** the public Weights & Biases project
[SLM-Pretraining](https://forge.coreweave.com/wandb/nirajhforg-na/SLM-Pretraining/overview). The runs that make up
the final model are listed under [W&B runs](#wb-runs).

**Next stage:** this model was subsequently instruction-tuned in
[SLM_Finetuning](https://github.com/NH53-write/SLM_Finetuning).

## Results

| | |
|---|---|
| Training | 48,500 optimizer steps, 10.65B tokens, 221,184 tokens per step |
| Final validation loss | **2.364** (perplexity 10.6), still falling at the end of training |
| Throughput (main run) | 35,060 tokens/s on 4 × L4 (6.31 s per step) |
| Model FLOPs utilization | 20% of the L4 spec sheet (121 TFLOPS), **43% of the measured sustained ceiling** (57 TFLOPS) |
| Compute | 88 hours of training, ~354 GPU-hours |
| After optimization | **+24% throughput** (43,400 tokens/s) by removing activation checkpointing; ~65 fewer GPU-hours for the same run |

Things the reports found:

- **One serious loss spike** (step 13,500) hit every layer at once. The model recovered within the next evaluation.
- **Weight outliers** concentrate in the FFN down-projection of layers 10–13 (largest weight ~68× the matrix's standard
  deviation) and the attention output projection of layers 0–2.
- **Removing activation checkpointing** gave +24% throughput. The GPU's arithmetic rate stayed the same; it stopped
  spending a quarter of it recomputing the forward pass.
- **The L4 is power-limited.** Under sustained load it hits its 72 W limit and runs at ~1 GHz instead of its 2 GHz boost
  clock. A matmul benchmark measured 57 TFLOPS against the 121 TFLOPS on the spec sheet, so MFU is reported against both.

## Model

| | |
|---|---|
| Architecture | Decoder-only transformer, pre-norm |
| Layers / width | 24 layers, emb_dim 1152 |
| Attention | 18 query heads, 6 key/value heads (grouped-query attention), RoPE, PyTorch flash attention |
| Feed-forward | SwiGLU, hidden size 3072 |
| Normalization | RMSNorm |
| Embeddings | Tied input embedding and output head |
| Parameters | ~340M in transformer blocks + 58M embedding ≈ 398M |
| Context length | 1,152 tokens |
| Tokenizer | [`HuggingFaceTB/cosmo2-tokenizer`](https://huggingface.co/HuggingFaceTB/cosmo2-tokenizer) (vocabulary padded to 50,304) |

## Data

Two subsets of [SmolLM-Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus):

- **Cosmopedia v2:** synthetic textbooks and stories
- **FineWeb-Edu (deduplicated):** educational web pages

Each document is tokenized, an end-of-text token is appended, and the token arrays are written to WebDataset `.tar`
shards (`tokens.npy` per sample). During training, shards are streamed, shuffled, and packed into fixed rows of
1,153 tokens (1,152 inputs plus one shifted target). A separate set of shards is held out for validation.

## Training setup

| | |
|---|---|
| Hardware | 4 × NVIDIA L4 (24 GB each), single node |
| Parallelism | PyTorch DDP, gradient accumulation with `no_sync` |
| Precision and compilation | BF16 autocast, `torch.compile` |
| Optimizer | AdamW (fused), weight decay 0.1, gradient clipping at 1.0 |
| Learning rate | Linear warmup to 4e-4, constant, then linear decay to 4e-5 over the final steps (warmup-stable-decay) |
| Batch | 192 sequences × 1,152 tokens per optimizer step |
| Checkpointing | Asynchronous checkpoint writes; automatic resume from the latest checkpoint |
| Logging | Weights & Biases: loss, learning rate, per-layer parameter and gradient statistics, throughput timings |

### Infrastructure

1. **Initial runs: Google Cloud.** Vertex AI custom jobs on `g2-standard-48` machines (4 × L4) using **spot VMs**,
   with the training code packaged as a Docker container (`feature/initial_run`).
2. **Main run: RunPod.** A 4 × L4 pod with the dataset on a network volume. The run was split across 9 W&B runs
   (resumes from checkpoints), with ~5 hours idle between them in total.
3. **Performance pass.** After profiling, activation checkpointing was removed, dropout set to 0 and
   `optimize_ddp` enabled. The 300-step test is analysed in `9_throughput_comparison.ipynb`.

### W&B runs

The final model comes from these 9 runs, from 11 to 15 September 2026. Each run resumed from the latest checkpoint
of the one before it. Other runs in the project, including an earlier attempt that was restarted from scratch, are
not part of this model.

| # | W&B run | Run ID | Start step | End step |
|---|---|---|---|---|
| 1 | [`visionary-resonance-32`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/qswthfs9) | `qswthfs9` | 0 | 1,000 |
| 2 | [`tough-surf-33`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/g3tshdml) | `g3tshdml` | 1,000 | 2,000 |
| 3 | [`logical-monkey-34`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/v3d5p3qf) | `v3d5p3qf` | 2,000 | 3,000 |
| 4 | [`driven-spaceship-35`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/ezndr1xt) | `ezndr1xt` | 3,000 | 16,000 |
| 5 | [`blooming-butterfly-40`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/3uuvkate) | `3uuvkate` | 16,000 | 22,000 |
| 6 | [`spring-firebrand-42`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/o9lfhdi8) | `o9lfhdi8` | 22,000 | 28,000 |
| 7 | [`lemon-field-43`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/lsixbtvj) | `lsixbtvj` | 28,000 | 41,000 |
| 8 | [`graceful-serenity-46`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/tj2uymd3) | `tj2uymd3` | 41,000 | 47,000 |
| 9 | [`jolly-dragon-53`](https://wandb.ai/nirajhforg-na/SLM-Pretraining/runs/5tqkc44m) | `5tqkc44m` | 47,000 | 48,500 |

Most runs logged a few steps past their end step (at most 75) before stopping. The next run resumed from the
checkpoint at the end step and repeated those steps, so `2_data_consolidation.ipynb` keeps only the resumed run's
copy of them.

## Repository layout

The repository is organised by branch:

| Branch | Contents |
|---|---|
| **`main`** (this branch) | Final model (`model_objects.py`, no activation checkpointing), final training script with the performance changes (`training_script.py`), and the report summary notebook |
| [`feature/main_run`](../../tree/feature/main_run) | The training script used for the main run (including performance changes), with extensive explanatory comments (`training_script_w_comments.py`), its model file, and the terminal commands used to initiate the run. |
| [`feature/reports`](../../tree/feature/reports) | All analysis notebooks (see below) |
| [`feature/dataset_preparation`](../../tree/feature/dataset_preparation) | Scripts that convert Cosmopedia v2 and FineWeb-Edu into tokenized WebDataset shards (multi-core and single-core versions) |
| [`feature/initial_run`](../../tree/feature/initial_run) | The original GCP setup: Dockerfile, requirements, Vertex AI job submission script (`submit_training_job.py`), and reports from the first two runs (`pretraining_run_reports/R1`, `R2`) |

### Reports (`feature/reports`)

Run the notebooks in order. Outputs are saved in the notebooks, so they can be read on GitHub without running anything.

| Notebook | What it covers |
|---|---|
| `0_pretraining_summary.ipynb` | One-page summary of all the reports |
| `1_data_pull.ipynb` | Downloads the run histories from Weights & Biases |
| `2_data_consolidation.ipynb` | Merges the 9 runs, resolves the overlapping steps where one run resumed another, and splits metrics by type |
| `3_checkpoint_diagnostics.ipynb` | Weight distributions and outliers for every matrix, read from saved checkpoints |
| `4_loss_vis.ipynb` | Training and validation loss, loss spikes, and the learning-rate schedule |
| `5_params_vis.ipynb` | Parameter norms, spread and extremes per layer over training |
| `6_gradients_vis.ipynb` | Gradient norms per layer and gradient-to-weight ratios |
| `7_grad_param_diagnostics.ipynb` | Global gradient norm, which spikes hit the whole network vs single layers, and outlier ratios |
| `8_throughput_vis.ipynb` | Tokens/s, MFU, wall-clock overhead, run timeline, profiler breakdown, and the L4 power-limit measurement |
| `9_throughput_comparison.ipynb` | Main run vs the performance test: model vs hardware TFLOPS and where the gain came from |

> **Note on the gradient and parameter reports:** during the main run, per-layer statistics were logged under one
> key per component, so each tensor overwrote the previous one. "Attention" in that data is the attention output
> projection only, and "FFN" is the FFN down-projection only. The notebooks are labelled accordingly. The logging is
> fixed in the training script on `main`, and the checkpoint analysis reads full weights, so it is unaffected.

## Running the training script

Requires PyTorch 2.x with CUDA, plus `transformers`, `webdataset` and `wandb`. Run on a single machine with 4 GPUs:

```bash
export WANDB_API_KEY=...            # or run `wandb login` once

torchrun --standalone --nproc_per_node=4 training_script.py \
  --training_data_path /path/to/shards \
  --save_model_to_path /path/to/checkpoints \
  --max_steps 48500 \
  --batch_size 6 \
  --accumulation_steps 8 \
  --eval_freq_steps 250
```

- `--training_data_path` should contain the WebDataset shards, with validation shards in a `validation/` subfolder.
- Without activation checkpointing, 6 sequences per GPU per microbatch uses ~20 GB of the L4's 24 GB.
- Training resumes automatically from the latest checkpoint in `--save_model_to_path`.
- The main run set `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1`, a common setting on cloud machines where direct
  GPU-to-GPU copies are unreliable.

## Potential improvements

- Overlap the gradient all-reduce with the backward pass (still ~1 s of a 5.1 s step).
- Log the training loss averaged over all microbatches, not just the last one.
- Resume by indexing into the data instead of reading through every batch already seen.
- Evaluate on all GPUs instead of one, and add downstream benchmarks (done after SFT), since validation
  loss is currently the only quality measure.
