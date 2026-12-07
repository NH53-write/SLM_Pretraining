"""
This file contains almost the same code as the training script on the feature/main_run branch. 
The main differences are that the profiler code and preemption handler have been removed, 
along with the lengthy explanatory comments.
To improve throughput, the following changes were implemented in this and the model_objects file:
1. Gradient checkpointing is removed, since that recomputes some of the forward pass.
2. Dropouts are set to zero, since the model is trained for less than one epoch.
3. Optimize DDP is turned on. 

"""

import os
import io
import re
import glob
import random
import logging
import math
import argparse
import threading
import contextlib
import traceback
import time
import numpy as np
from datetime import date, timedelta

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
import wandb
import webdataset as wds
import itertools
from functools import partial

from model_objects import GPTModel


import torch._dynamo
# Gradient checkpointing breaks dynamo's DDP optimizer; let standard DDP handle gradient syncing
# Enabling optimize_ddp here, as checkpointing is not being used
torch._dynamo.config.optimize_ddp = True

logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# 1. Dataset, DataLoader (Distributed Sampling), and Checkpointing
# ---------------------------------------------------------------------------

def pack_tokens(src, context_length):
    """Packs variable-length token arrays into fixed chunks of context_length + 1 tokens."""
    buffer = []
    target_length = context_length + 1

    for sample in src:
        buffer.extend(sample[0].tolist())

        while len(buffer) >= target_length:
            chunk = buffer[:target_length]
            buffer = buffer[target_length:]
            yield (np.array(chunk, dtype=np.int64),)


def skip_batches(loader, n_to_skip, global_rank):
    if n_to_skip <= 0:
        return iter(loader)
    if global_rank == 0:
        logging.info(f"Fast-forwarding dataloader by {n_to_skip} batches to resume...")
    it = iter(loader)
    for _ in itertools.islice(it, n_to_skip):
        pass
    return it


def create_streaming_dataloader(data_path, batch_size=2, num_workers=4, is_val=False,
                                context_length=1024, epoch_length_batches=None):
    """
    Creates a WebDataset DataLoader reading .tar shards under data_path.
    Train uses every shard except those under validation/; is_val=True uses only validation/.
    """

    val_dir = os.path.join(data_path, "validation")

    if is_val:
        pattern = os.path.join(val_dir, "**", "*.tar")
        all_shards = glob.glob(pattern, recursive=True)
    else:
        val_prefix = val_dir + os.sep
        all_shards = [
            p for p in glob.glob(os.path.join(data_path, "**", "*.tar"), recursive=True)
            if not p.startswith(val_prefix)
        ]

    logging.info(f"Total shards found in ({'validation' if is_val else 'train'}) set: {len(all_shards)}")

    if not all_shards:
        raise ValueError(
            f"No .tar shards found for the {'validation' if is_val else 'train'} set under {data_path}. "
            f"Verify the network volume is attached and the data was copied there."
        )

    random.seed(123)
    random.shuffle(all_shards)

    dataset = (
        wds.WebDataset(
            all_shards,
            nodesplitter=wds.split_by_node,
            workersplitter=wds.split_by_worker
        )
        .shuffle(1000)
        .decode()
        .to_tuple("tokens.npy")
        .compose(partial(pack_tokens, context_length=context_length))
        .batched(batch_size, partial=False)
    )

    if epoch_length_batches is not None:
        dataset = dataset.with_epoch(epoch_length_batches)  # applies per DataLoader worker

    dataloader = DataLoader(
        dataset,
        batch_size=None,  # WebDataset handles batching
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=8
    )

    return dataloader


checkpoint_threads = []

def save_checkpoint_async_local(state_dict, checkpoint_dir, relative_path):
    # Serialize synchronously, then write to disk in a background thread
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)

    destination_path = os.path.join(checkpoint_dir, relative_path)

    def write_to_disk():
        try:
            os.makedirs(os.path.dirname(destination_path), exist_ok=True)

            buffer.seek(0)

            # Write to temp file then atomically rename
            tmp_path = destination_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(buffer.read())
            os.replace(tmp_path, destination_path)

            logging.info(f"\n[Async Saver] Successfully wrote checkpoint to {destination_path}")

        except Exception as e:
            logging.error(f"\n[Async Saver] Error saving checkpoint to {destination_path}: {e}")

    thread = threading.Thread(target=write_to_disk)
    thread.start()
    checkpoint_threads.append(thread)


_CHECKPOINT_STEP_PATTERN = re.compile(r"model_step_(\d+)\.pt$")

def find_latest_checkpoint(checkpoint_dir):
    """Returns the path of the highest-step checkpoint across checkpoints_<date> folders, or None."""
    if not os.path.isdir(checkpoint_dir):
        return None

    pattern = os.path.join(checkpoint_dir, "checkpoints_*", "model_step_*.pt")

    best_path = None
    best_step = -1

    for path in glob.glob(pattern):
        match = _CHECKPOINT_STEP_PATTERN.search(path)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_path = path

    return best_path


def resolve_resume_path(args):
    """Uses --resume_from if set; otherwise auto-detects the latest checkpoint."""
    if args.resume_from:
        logging.info(f"Using explicitly provided --resume_from: {args.resume_from}")
        return args.resume_from

    latest = find_latest_checkpoint(args.save_model_to_path)
    if latest:
        logging.info(f"No --resume_from given; auto-detected latest checkpoint: {latest}")
    else:
        logging.info("No --resume_from given and no existing checkpoints found; starting fresh.")
    return latest


# ---------------------------------------------------------------------------
# 2. Weights Initialization and LR Warmup + Decay
# ---------------------------------------------------------------------------

_LAYER_PARAM_PATTERN = re.compile(r"trf_blocks\.(\d+)\.")


def _classify_param(name):
    """Maps a parameter name to (layer_label, component) for grouped logging."""
    layer_match = _LAYER_PARAM_PATTERN.search(name)
    layer_label = f"layer{layer_match.group(1)}" if layer_match else "global"

    if ".att." in name:
        component = "attention"
    elif ".ff." in name:
        component = "ffn"
    elif "norm" in name:
        component = "norm"
    elif "tok_emb" in name:
        component = "embedding"
    elif "out_head" in name:
        component = "lm_head"
    else:
        component = "other"

    return layer_label, component


def log_param_and_grad_stats(raw_model, global_step, log_histograms=False):
    """
    Logs per-layer, per-component param and grad stats to wandb, pooled over every
    parameter in the group (e.g. attention = W_query + W_key + W_value + out_proj).
    Call after backward() and before zero_grad(), on rank 0 only.
    """
    groups = {}   # (kind, prefix) -> running sums

    def accumulate(kind, prefix, t):
        t = t.detach()              
        g = groups.setdefault((kind, prefix), {"n": 0, "sum": 0.0, "sumsq": 0.0, "absmax": 0.0})
        g["n"] += t.numel()
        g["sum"] = g["sum"] + t.sum().double()
        g["sumsq"] = g["sumsq"] + torch.linalg.vector_norm(t).double() ** 2
        g["absmax"] = torch.maximum(torch.as_tensor(g["absmax"], device=t.device),
                                    torch.linalg.vector_norm(t, ord=float("inf")))

    log_dict = {"global_step": global_step}

    for name, param in raw_model.named_parameters():
        layer_label, component = _classify_param(name)
        prefix = f"{layer_label}/{component}"

        accumulate("params", prefix, param.data)
        if param.grad is not None:
            accumulate("grads", prefix, param.grad)

        if log_histograms:
            # float64: near-constant tensors (e.g. RMSNorm weights ~1.0 early on) break 64 bins in float32.
            # try/except: a logging problem (NaN/inf, odd range) must never kill the training run.
            for key, t in ((f"params_hist/{name}", param.data), (f"grads_hist/{name}", param.grad)):
                if t is None:
                    continue
                try:
                    log_dict[key] = wandb.Histogram(t.detach().double().cpu().numpy())
                except ValueError as e:
                    logging.warning(f"Skipping histogram {key} at step {global_step}: {e}")

    for (kind, prefix), g in groups.items():
        n = g["n"]
        mean = g["sum"] / n
        var = (g["sumsq"] / n - mean * mean).clamp_min(0.0)
        log_dict[f"{kind}/{prefix}/mean"] = mean.item()
        log_dict[f"{kind}/{prefix}/std"] = var.sqrt().item()
        log_dict[f"{kind}/{prefix}/abs_max"] = g["absmax"].item()
        log_dict[f"{kind}/{prefix}/norm"] = g["sumsq"].sqrt().item()   # L2 norm of the whole group

    wandb.log(log_dict)


def init_weights_by_name(model, n_layers, base_std=0.02):
    residual_std = base_std / math.sqrt(2 * n_layers)

    for name, param in model.named_parameters():
        if "weight" in name:
            if "out_proj" in name or "w_down" in name:
                nn.init.normal_(param, mean=0.0, std=residual_std)
            elif "norm" in name:
                nn.init.ones_(param)
            else:
                nn.init.normal_(param, mean=0.0, std=base_std)
        elif "bias" in name:
            nn.init.zeros_(param)


def get_lr_wsd(step, max_steps, peak_lr, warmup_steps, decay_steps, min_lr_ratio=0.1, decay_style="linear"):
    # Warmup-Stable-Decay LR schedule

    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = max(warmup_steps, max_steps - decay_steps)

    if step < decay_start:
        return peak_lr

    progress = (step - decay_start) / max(1, max_steps - decay_start)
    progress = min(progress, 1.0)
    min_lr = peak_lr * min_lr_ratio

    if decay_style == "cosine":
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (peak_lr - min_lr) * cosine_factor

    else:  # linear
        return peak_lr - (peak_lr - min_lr) * progress


# ---------------------------------------------------------------------------
# 3. Evaluation & Loss Calculations
# ---------------------------------------------------------------------------
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_batch)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_batch.flatten()
        )

    return loss


def evaluate_model(model, val_loader, device, eval_num_batches):
    model.eval()
    total_loss = 0.0
    batches_evaluated = 0

    with torch.no_grad():
        for i, (tokens,) in enumerate(val_loader):
            if i >= eval_num_batches:
                break
            tokens = torch.as_tensor(tokens, dtype=torch.int64)
            input_batch = tokens[:, :-1].to(device)
            target_batch = tokens[:, 1:].to(device)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
            batches_evaluated += 1

    model.train()
    return total_loss / max(1, batches_evaluated)


def generate_samples(model, tokenizer, device, start_context="Every effort", max_new_tokens=30):
    model.eval()
    eos_id = tokenizer.eos_token_id
    context_tokens = torch.tensor(tokenizer.encode(start_context, add_special_tokens=False)).unsqueeze(0).to(device)

    samples = []

    with torch.no_grad():
        current_tokens = context_tokens
        for _ in range(max_new_tokens):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(current_tokens)

            probs = torch.softmax(logits[:, -1, :].float() / 0.8, dim=-1)       # temperature 0.8; added float() as bf16 logits contain very few decimal points and
            # don't work well with softmax; using float() converts them to fp32, which makes it easier to spot higher-probability tokens after softmax
            next_token = torch.multinomial(probs, num_samples=1)
            current_tokens = torch.cat((current_tokens, next_token), dim=1)

            if next_token.item() == eos_id:
                break

        logging.info(f"Number of tokens generated: {len(current_tokens[0])}")
        logging.info(f"Was EOS token a part of the output? {tokenizer.eos_token_id in current_tokens[0].tolist()}")

        decoded = tokenizer.decode(current_tokens.squeeze(0).tolist(), skip_special_tokens=False)
        samples.append(decoded)

    model.train()
    return samples


# ---------------------------------------------------------------------------
# 4. Training Loop with DDP & Gradient Accumulation
# ---------------------------------------------------------------------------
def train_model_distributed(model, raw_model, train_loader, val_loader, optimizer, device,
                            tokenizer, args, global_rank, date_today, context_length,
                            start_step = 0, tokens_consumed_init = 0):

    model.train()

    global_step = start_step
    tokens_consumed = tokens_consumed_init

    # Skip data already seen before resuming
    n_to_skip = start_step * args.accumulation_steps
    train_iter = skip_batches(train_loader, n_to_skip, global_rank)

    world_size = dist.get_world_size()
    tokens_per_step = args.batch_size * context_length * world_size * args.accumulation_steps

    rolling_step_times = []
    rolling_token_counts = []
    rolling_window = max(1, args.throughput_window_steps)

    try:
        dataloader_wait_s = 0.0
        h2d_s = 0.0
        step_start = time.perf_counter()
        h2d_events = []
        gpu_start_event = None
        grad_norm_max = 0.0         # Initializing to capture the highest gradient size before clipping

        wait_start = time.perf_counter()
        for i, (tokens,) in enumerate(train_iter):

            dataloader_wait_s += time.perf_counter() - wait_start

            is_accumulating = (i + 1) % args.accumulation_steps != 0
            first_microbatch = (i % args.accumulation_steps == 0)

            # ---- Host -> GPU transfer ----
            h2d_start_event = torch.cuda.Event(enable_timing=True)
            h2d_end_event = torch.cuda.Event(enable_timing=True)
            h2d_start_event.record()

            tokens = torch.as_tensor(tokens, dtype=torch.int64)
            input_batch = tokens[:, :-1].to(device, non_blocking=True)
            target_batch = tokens[:, 1:].to(device, non_blocking=True)

            h2d_end_event.record()
            h2d_events.append((h2d_start_event, h2d_end_event))

            if first_microbatch:
                gpu_start_event = torch.cuda.Event(enable_timing=True)
                gpu_start_event.record()

            # Skip gradient all-reduce while accumulating
            with model.no_sync() if is_accumulating else contextlib.nullcontext():
                loss = calc_loss_batch(input_batch, target_batch, model, device)
                loss = loss / args.accumulation_steps

                loss.backward()

            if not is_accumulating:
                lr = get_lr_wsd(global_step, args.max_steps, args.lr, args.warmup_steps,
                                args.decay_steps, args.min_lr_ratio, args.decay_style)

                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr

                # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                grad_norm_max = max(grad_norm_max, grad_norm.item())        # Getting the max grad norm, as logging is done only once in 10 steps
                # Calling item() here is fine, as there is a torch.cuda.synchronize() later in this branch
                
                optimizer.step()

                if global_rank == 0 and global_step % args.param_log_freq_steps == 0:
                    log_param_and_grad_stats(
                        raw_model,
                        global_step,
                        log_histograms=(global_step % args.param_hist_freq_steps == 0),
                    )

                optimizer.zero_grad()
                global_step += 1
                tokens_consumed += tokens_per_step

                gpu_end_event = torch.cuda.Event(enable_timing=True)
                gpu_end_event.record()
                torch.cuda.synchronize(device)

                gpu_compute_s = gpu_start_event.elapsed_time(gpu_end_event) / 1000.0

                h2d_s = sum(start.elapsed_time(end) / 1000.0 for start, end in h2d_events)

                step_s = time.perf_counter() - step_start

                if global_rank == 0:
                    rolling_step_times.append(step_s)
                    rolling_token_counts.append(tokens_per_step)

                    if len(rolling_step_times) > rolling_window:
                        rolling_step_times.pop(0)
                        rolling_token_counts.pop(0)

                    rolling_wall_s = sum(rolling_step_times)
                    rolling_tokens = sum(rolling_token_counts)
                    rolling_tokens_per_sec = (
                        rolling_tokens / max(rolling_wall_s, 1e-9)
                    )
                    step_tokens_per_sec = tokens_per_step / max(step_s, 1e-9)

                    log_dict = {}

                    if global_step % 10 == 0:
                        log_dict.update({
                            "train/loss": loss.item() * args.accumulation_steps,
                            "train/lr": lr,
                            "train/tokens_consumed": tokens_consumed,
                            "train/grad_norm": grad_norm.item(),
                            "train/grad_norm_max10": grad_norm_max,     # This is a new addition, as is the calculation of this value
                            # Since logging happens only once every 10 steps, the above value captures the highest gradient in these 10 steps
                            "global_step": global_step,
                        })

                    if global_step % args.perf_log_freq_steps == 0:
                        logging.info(
                            f"[Perf] step={global_step} "
                            f"wall={step_s:.3f}s "
                            f"dataloader_wait={dataloader_wait_s:.3f}s "
                            f"h2d={h2d_s:.3f}s "
                            f"gpu={gpu_compute_s:.3f}s "
                            f"tok/s={step_tokens_per_sec:.0f} "
                            f"rolling_tok/s={rolling_tokens_per_sec:.0f}"
                        )
                        log_dict.update({
                            "perf/step_time_s": step_s,
                            "perf/dataloader_wait_s": dataloader_wait_s,
                            "perf/h2d_s": h2d_s,
                            "perf/gpu_compute_s": gpu_compute_s,
                            "perf/tokens_per_sec": step_tokens_per_sec,
                            "perf/rolling_tokens_per_sec": rolling_tokens_per_sec,
                            "perf/gpu_compute_fraction": gpu_compute_s / max(step_s, 1e-9),
                            "perf/dataloader_wait_fraction": dataloader_wait_s / max(step_s, 1e-9),
                            "perf/h2d_fraction": h2d_s / max(step_s, 1e-9),
                            "perf/tokens_per_step": tokens_per_step,
                            "global_step": global_step,
                        })

                    if log_dict:
                        wandb.log(log_dict)
                        grad_norm_max = 0.0

            # --- 1. Evaluation & W&B Sampling ---
            # Use raw_model (not DDP/compiled) so rank 0 alone can run forward without deadlocking
            if not is_accumulating and ((global_step % args.eval_freq_steps == 0) or (global_step in [5, 10, 25, 50, 75])) and global_rank == 0:
                val_loss = evaluate_model(raw_model, val_loader, device, eval_num_batches=args.eval_num_batches)
                val_perplexity = math.exp(val_loss) if not math.isnan(val_loss) else float("nan")

                prompts = [
                    "Every effort",
                    "The universe is composed of",
                    "In computer science, an algorithm"
                ]
                table_data = []
                for prompt in prompts:
                    sample = generate_samples(raw_model, tokenizer, device, start_context=prompt, max_new_tokens=150)[0]
                    table_data.append([global_step, prompt, sample])

                wandb.log({
                    "eval/val_loss": val_loss,
                    "eval/val_perplexity": val_perplexity,
                    "eval/samples": wandb.Table(
                        columns=["Global Step", "Prompt", "Generated Output"],
                        data=table_data
                    ),
                    "global_step": global_step
                })

            # --- 2. Async Checkpoint ---
            if not is_accumulating and global_step % args.save_freq_steps == 0 and global_rank == 0:

                state_dict = {
                    'global_step': global_step,
                    'tokens_consumed': tokens_consumed,
                    'model_state_dict': raw_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }

                save_checkpoint_async_local(
                    state_dict=state_dict,
                    checkpoint_dir=args.save_model_to_path,
                    relative_path=f"checkpoints_{date_today}/model_step_{global_step}.pt"
                )

            if global_step >= args.max_steps:
                if global_rank == 0:
                    state_dict = {
                        'global_step': global_step,
                        'tokens_consumed': tokens_consumed,
                        'model_state_dict': raw_model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }
                    destination_path = os.path.join(
                        args.save_model_to_path,
                        f"checkpoints_{date_today}",
                        f"model_step_{global_step}_final.pt"
                    )
                    os.makedirs(os.path.dirname(destination_path), exist_ok=True)
                    tmp_path = destination_path + ".tmp"
                    torch.save(state_dict, tmp_path)
                    os.replace(tmp_path, destination_path)
                    logging.info(f"Final checkpoint saved at step {global_step}.")
                break

            if not is_accumulating:
                dataloader_wait_s = 0.0
                h2d_s = 0.0
                step_start = time.perf_counter()
                h2d_events = []
                gpu_start_event = None

            wait_start = time.perf_counter()

    except Exception as e:
        logging.error(f"An error occurred while performing distributed model training:\n{e}")
        traceback.print_exc()
        raise e


# ================

def parse_args():
    parser = argparse.ArgumentParser(description="SLM Pretraining on RunPod")
    parser.add_argument("--lr", type=float, default=0.0004, help="Learning rate")
    parser.add_argument("--accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--max_steps", type=int, default=10000,
                        help="The maximum number of steps for which model training will be performed")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU batch size")

    parser.add_argument("--eval_num_batches", type=int, default=100, help="Number of batches to evaluate for val loss")
    parser.add_argument("--eval_freq_steps", type=int, default=250, help="Run evaluation every N steps")
    parser.add_argument("--save_freq_steps", type=int, default=1000, help="Save model checkpoint every N steps")

    parser.add_argument("--training_data_path", type=str, default="/workspace/shards",
                        help="Local filesystem path (on the RunPod network volume) containing the dataset folders (e.g. cosmopedia/, fineweb/, validation/)")
    parser.add_argument("--save_model_to_path", type=str, default="/workspace/checkpoints",
                        help="Local filesystem path (on the RunPod network volume) to which model checkpoints will be saved")

    parser.add_argument("--context_length", type=int, default=1152, help="Context length used to load data")
    parser.add_argument("--num_gpu_workers", type=int, default=4, help="Number of GPU workers")

    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to a checkpoint to resume from (an absolute local path, e.g. /workspace/checkpoints/checkpoints_2026-09-01/model_step_5000.pt)")

    parser.add_argument("--warmup_steps", type=int, default=200, help="Linear warmup steps")
    parser.add_argument("--decay_steps", type=int, default=1000, help="Length of the final LR decay window")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1,
                        help="Final LR as a fraction of peak LR")
    parser.add_argument("--decay_style", type=str, default="linear",
                        choices=["linear", "cosine"])

    parser.add_argument("--param_log_freq_steps", type=int, default=100,
                        help="Log per-layer param/grad scalar stats (mean/std/abs_max/norm) every N steps")
    parser.add_argument("--param_hist_freq_steps", type=int, default=1000,
                        help="Log full param/grad histograms every N steps (more expensive than scalar stats)")

    parser.add_argument("--throughput_window_steps", type=int, default=50,
                        help="Number of optimizer steps used for rolling tokens/sec")
    parser.add_argument("--perf_log_freq_steps", type=int, default=10,
                        help="Log performance timing details to stdout every N optimizer steps")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 5. Main Entrypoint & Initialization
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.info("Initializing training environment")
    args = parse_args()
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    torch.set_float32_matmul_precision("high")

    logging.info(f"Established network connection with {dist.get_world_size()} GPUs. \
                Number of GPUs visible to the local machine: {torch.cuda.device_count()}")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    GPT_CONFIG = {
        "vocab_size": 50304,
        "context_length": args.context_length,
        "emb_dim": 1152,
        "n_heads": 18,
        "n_kv_heads": 6,
        "n_layers": 24,
        "drop_rate": 0,     # Setting zero drop out rate, as the model trains for less than one epoch
        "qkv_bias": False
    }

    if global_rank == 0:
        wandb.init(project="SLM-Pretraining", config={**GPT_CONFIG, **vars(args)})

    torch.manual_seed(123)
    tokenizer = AutoTokenizer.from_pretrained("/workspace/tokenizer_cache/cosmo2-tokenizer", local_files_only=True)

    data_path = args.training_data_path

    logging.info(f"Creating dataloaders that read from: \n{data_path}")

    total_batches_needed = args.max_steps * args.accumulation_steps + 100
    per_worker_epoch_len = math.ceil(total_batches_needed / args.num_gpu_workers)

    train_loader = create_streaming_dataloader(
        data_path=data_path,
        batch_size=args.batch_size,
        num_workers=args.num_gpu_workers,
        is_val=False,
        context_length=GPT_CONFIG['context_length'],
        epoch_length_batches=per_worker_epoch_len
    )

    val_loader = create_streaming_dataloader(
        data_path=data_path,
        batch_size=args.batch_size,
        num_workers=args.num_gpu_workers,
        is_val=True,
        context_length=GPT_CONFIG['context_length'],
        epoch_length_batches=math.ceil((args.eval_num_batches + 10) / args.num_gpu_workers)
    )

    logging.info("Successfully created dataloaders")

    raw_model = GPTModel(GPT_CONFIG).to(device)

    start_step = 0
    tokens_consumed_init = 0
    optimizer_state = None

    # Rank 0 resolves the resume path and broadcasts it to all ranks
    if global_rank == 0:
        resume_path = resolve_resume_path(args)
    else:
        resume_path = None

    resume_path_holder = [resume_path]
    dist.broadcast_object_list(resume_path_holder, src=0)
    resume_path = resume_path_holder[0]

    if resume_path:
        ckpt_path = resume_path
        logging.info(f"Resuming from checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device)

        state_dict = {
            k.replace("_orig_mod.", ""): v
            for k, v in checkpoint["model_state_dict"].items()
        }

        raw_model.load_state_dict(state_dict)

        start_step = checkpoint["global_step"]
        tokens_consumed_init = checkpoint.get("tokens_consumed", 0)
        optimizer_state = checkpoint["optimizer_state_dict"]

    else:
        init_weights_by_name(raw_model, n_layers=GPT_CONFIG["n_layers"])

        logging.info(f"Successfully initialized model weights")


    model = DDP(raw_model, device_ids=[local_rank], broadcast_buffers=False)
    model = torch.compile(model)

    model = torch.compile(raw_model)
    model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)


    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, fused=True)

    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    logging.info("Initialized model architecture")

    try:
        logging.info(f"Starting model training")

        train_model_distributed(
            model=model,
            raw_model=raw_model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            tokenizer=tokenizer,
            args=args,
            global_rank=global_rank,
            date_today=date.today(),
            context_length=GPT_CONFIG['context_length'],
            start_step=start_step,
            tokens_consumed_init=tokens_consumed_init
        )
        logging.info("Model training completed successfully")

    except Exception as e:
        logging.error(f"Error encountered in training execution: \n{e}")
        traceback.print_exc()
        raise e

    finally:
        if global_rank == 0 and checkpoint_threads:
            logging.info(f"Waiting on {len(checkpoint_threads)} pending checkpoint upload(s)...")
            for t in checkpoint_threads:
                t.join(timeout=600)
                if t.is_alive():
                    logging.error("A checkpoint upload thread did not finish in time — may be lost.")

        # Keep ranks alive until rank 0 finishes joining checkpoint threads
        dist.barrier()

        dist.destroy_process_group()
        if global_rank == 0:
            wandb.finish()
