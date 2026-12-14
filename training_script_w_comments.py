"""
This is the same training script as the one on the main branch, with two additions
and explanatory comments throughout. The additions are:

1. PyTorch profiler: records CPU and CUDA activity, including how long each CUDA
   kernel takes, over a chosen number of optimizer steps. Each rank writes its own
   Chrome trace. Profiling is off by default; turn it on with --profile_start_step.
2. Preemption handler: when the process receives SIGTERM (a preemption notice), it
   finishes the current step, saves the model and optimizer state as a checkpoint,
   and exits.
   
"""

import os
import io
import re
import glob
import random
import signal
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
from torch.profiler import profile, ProfilerActivity, record_function
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
#import tiktoken
from transformers import AutoTokenizer
import wandb
import webdataset as wds
import itertools
from functools import partial

from model_objects import GPTModel


import torch._dynamo
torch._dynamo.config.optimize_ddp = False
# The dynamo compiler crashes as it finds a higher order operation (gradient checkpointing) in the graph
# Not optimizing DDP so that torch.compile compiles the transformer blocks and lets standard DDP handle the cross-GPU gradient syncing

logging.basicConfig(level=logging.INFO)

preemption_requested = False
def sigterm_handler(signum, frame):
    global preemption_requested
    logging.warning("\n[Spot Preemption] SIGTERM received! Will save checkpoint and exit at the end of the current step.")
    preemption_requested = True

# Register the handler
# unlike Vertex AI, RunPod does not document a guaranteed pre-termination signal for interruptible/Spot Pods
signal.signal(signal.SIGTERM, sigterm_handler)


# ---------------------------------------------------------------------------
# 1. Dataset, DataLoader (Distributed Sampling), and Checkpointing
# ---------------------------------------------------------------------------

def pack_tokens(src, context_length):
    """
    Consumes variable-length token arrays and yields fixed-size chunks.
    Requires context_length + 1 tokens to allow for next-token prediction shifting.
    """
    buffer = []
    target_length = context_length + 1          # The +1 is the target token that is to be predicted
    
    for sample in src:
        # sample is a tuple: (tokens_array,)
        buffer.extend(sample[0].tolist())           # Use collections instead of list?
        
        while len(buffer) >= target_length:         # The tokens returned need to be as long as the context length
            chunk = buffer[:target_length]
            buffer = buffer[target_length:] # Keep the remainder for the next chunk
            
            # Yield as a tuple containing a PyTorch-ready int64 array
            yield (np.array(chunk, dtype=np.int64),)


def skip_batches(loader, n_to_skip, global_rank):
    if n_to_skip <= 0:
        return iter(loader)
    if global_rank == 0:
        logging.info(f"Fast-forwarding dataloader by {n_to_skip} batches to resume...")
    it = iter(loader)
    for _ in itertools.islice(it, n_to_skip):       # itertools.islice(iterable, stop) slices an iterable lazily without loading it to memory
        pass
    return it       # Returns an iterator over the DataLoader that has been moved forward by n_to_skip batches


def create_streaming_dataloader(data_path, batch_size=2, num_workers=4, is_val=False, 
                                context_length=1024, epoch_length_batches=None):
    """
    Creates a WebDataset DataLoader reading .tar shards from a local filesystem path
    (e.g. a RunPod network volume mounted at /workspace, or a subfolder on it).

    Expects `data_path` to directly contain the dataset folders -- e.g. cosmopedia/,
    fineweb/, validation/ -- each holding .tar shards anywhere within its own tree.
    Training reads every .tar shard under data_path except those under validation/;
    is_val=True reads only shards under validation/. This way it doesn't matter how
    many train-side folders there are or what they're named -- only the validation/
    folder name is significant.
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

    # 2. Shuffle the global list of shards so the datasets are mixed
    random.seed(123)
    random.shuffle(all_shards)

    dataset = (
        wds.WebDataset(
            all_shards, 
            nodesplitter=wds.split_by_node,     # Splits shards across GPUs/ranks. It reads rank and world size from torch.distributed (dist)
            workersplitter=wds.split_by_worker   # Splits each rank's shards (again) across its DataLoader worker processes, using torch.utils.data.get_worker_info().
        )
        .shuffle(1000)                      # This keeps a local buffer of 1000 samples and shuffles them. Note that this shuffle is not seeded and has some variation whenever the training is resumed.
        .decode()                           # Converts raw bytes into Python objects
        .to_tuple("tokens.npy")             # To read .tar shards that contain dictionaries of raw bytes and returns a tuple; tokens.npy and __key__ were dictionary keys used while creating the dataset
        # Replace the lambda with partial (lambda functions cannot be pickled, whereas partial(function_call) can be pickled):
        .compose(partial(pack_tokens, context_length=context_length))       # compose is required to transform one sample into one output. While packing, a long document can become many chunks, and many short docs can be merged into one chunk
        .batched(batch_size, partial=False)         # Discards short batches
    )
    # The compose() is packing on the fly. It concatenates documents and cuts them into context_length chunks. It concatenates documents and cuts them into context_length chunks.
    # The shuffle(1000) can only shuffle across 1000 samples. To achieve better shuffling (across the dataset), random.shuffle(all_shards) is run earlier. 
    # Since compose() comes after shuffle(), the samples within a batch are shuffled. 

    if epoch_length_batches is not None:
        dataset = dataset.with_epoch(epoch_length_batches)   # fixes the length; the length is the number of 
        # with_epoch applies per DataLoader worker. Each DataLoader worker gets a copy of the wds.WebDataset pipeline, and the above lines stops each copy after items=epoch_length_batches

    # 4. Wrap in a standard PyTorch DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=None,  # Must be None because WebDataset handles the batching
        num_workers=num_workers,      # In the function call, num_workers = args.num_gpu_workers, which is 4. This is epoch length per GPU.
        pin_memory=True,
        prefetch_factor=8       # This keeps 8 batches loaded (per worker). With num_workers=4, this leads to 32 batches in page-locked CPU memory (with int64, 32 batches is ~17 MB)
        # The dataloader runs on the CPU; with pin_memory=True and prefetch_factor=8, batches of data are made available to be copied to the GPU
    )
    # Each DataLoader worker on each rank has its own buffer of 1000 samples

    return dataloader


checkpoint_threads = []

def save_checkpoint_async_local(state_dict, checkpoint_dir, relative_path):
    # 1. Serialize synchronously to an in-memory buffer (follows a "snapshot the state, then write in the background" behavior 
    # so training isn't blocked on the disk write)
    buffer = io.BytesIO()           # This creates an in-memory buffer
    torch.save(state_dict, buffer)      # The contents of state_dict are serialized into the buffer; as a result, the model weights are copied from GPU to CPU

    destination_path = os.path.join(checkpoint_dir, relative_path)

    # 2. Define the background write to the network volume
    def write_to_disk():
        try:
            os.makedirs(os.path.dirname(destination_path), exist_ok=True)

            # Reset buffer pointer to the beginning before reading
            buffer.seek(0)

            # Write to a temp file first, then atomically rename -- avoids leaving a truncated/corrupt
            # checkpoint behind if the pod is killed mid-write.
            tmp_path = destination_path + ".tmp"
            with open(tmp_path, "wb") as f:
                f.write(buffer.read())
            os.replace(tmp_path, destination_path)

            logging.info(f"\n[Async Saver] Successfully wrote checkpoint to {destination_path}")

        except Exception as e:
            logging.error(f"\n[Async Saver] Error saving checkpoint to {destination_path}: {e}")

    # 3. Launch the thread
    thread = threading.Thread(target=write_to_disk)         # This function writes the model state to disk
    thread.start()
    checkpoint_threads.append(thread)   # Tracking the threads that are writing to disk; these are checked by rank 0 before any rank destroys the process group


_CHECKPOINT_STEP_PATTERN = re.compile(r"model_step_(\d+)\.pt$")

def find_latest_checkpoint(checkpoint_dir):
    """
    Scans save_model_to_path for the highest-step checkpoint across all
    checkpoints_<date> run folders, and returns its local path (or None if
    no checkpoints exist yet).
    """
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
    """
    Decides which checkpoint (if any) to resume from.
    - If --resume_from is explicitly set, that exact path wins (manual override,
      e.g. to deliberately roll back to an earlier checkpoint).
    - Otherwise, auto-detect the most recent checkpoint in save_model_to_path.
      This is what lets a preempted/restarted job come back and keep going on its
      own: you can restart the pod (or a fresh pod pointed at the same network
      volume) with the same (empty) --resume_from every time, and the script will
      go find the latest checkpoint itself rather than being told where it is.
    """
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
    """
    Buckets a parameter name into (layer_label, component) for grouped
    param/grad logging, matching the attention/ffn/norm taxonomy used in
    reporting. e.g. "trf_blocks.5.att.W_query.weight" -> ("layer5", "attention")
    """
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

    # def accumulate(kind, prefix, t):
        #     t = t.detach().double()         # The double() here and (t * t) below both make fp64 copies of every tensor
        #     g = groups.setdefault((kind, prefix), {"n": 0, "sum": 0.0, "sumsq": 0.0, "absmax": 0.0})
        #     g["n"] += t.numel()
        #     g["sum"] = g["sum"] + t.sum()
        #     g["sumsq"] = g["sumsq"] + (t * t).sum()
        #     g["absmax"] = torch.maximum(torch.as_tensor(g["absmax"], device=t.device), t.abs().max())
    ##$ Replaced the above commented-out method with the below method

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
            # histograms stay per parameter: key by the full name so nothing is overwritten
            log_dict[f"params_hist/{name}"] = wandb.Histogram(param.data.float().cpu().numpy())
            if param.grad is not None:
                log_dict[f"grads_hist/{name}"] = wandb.Histogram(param.grad.float().cpu().numpy())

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
    residual_std = base_std / math.sqrt(2 * n_layers)       # Contributions from residual connections in each layer can become large
    # To mitigate this, the projection weights are scaled
    
    for name, param in model.named_parameters():
        if "weight" in name:
            if "out_proj" in name or "w_down" in name:
                # Scale residual output layers
                nn.init.normal_(param, mean=0.0, std=residual_std)
            elif "norm" in name:
                # Normalization weights start at 1.0
                nn.init.ones_(param)
            else:
                # All other weights (embeddings, QKV, gate/up projections)
                nn.init.normal_(param, mean=0.0, std=base_std)
        elif "bias" in name:
            nn.init.zeros_(param)


def get_lr_wsd(step, max_steps, peak_lr, warmup_steps, decay_steps, min_lr_ratio=0.1, decay_style="linear"):
    # WSD: Warmup-Stable-Decay Learning Rate

    # Phase 1: linear warmup
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = max(warmup_steps, max_steps - decay_steps)

    # Phase 2: stable — flat at peak_lr for the bulk of training
    if step < decay_start:
        return peak_lr

    # Phase 3: decay to min_lr over the final decay_steps
    progress = (step - decay_start) / max(1, max_steps - decay_start)       # Since step >= decay_start, the numerator is the number of steps since 
    # decay started. The denominator is the number of decay steps or 1.
    progress = min(progress, 1.0)               # If step every exceeds max_steps, this holds the LR at min_lr
    min_lr = peak_lr * min_lr_ratio             # Min LR is a percentage of the peark LR, with the default being 10%

    if decay_style == "cosine":
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))      # cosine_factor = 0.5 * (1 + cos(π · progress)) goes from 1 down to 0 as 
        # progress goes from 0 to 1, along a smooth S-curve. It has the same endpoints as linear, but falls slowly at first, faster in the middle,
        # and slowly again near the end.
        return min_lr + (peak_lr - min_lr) * cosine_factor
    
    else:  # linear
        return peak_lr - (peak_lr - min_lr) * progress      # Straight line fall in LR


# ---------------------------------------------------------------------------
# 3. Evaluation & Loss Calculations
# ---------------------------------------------------------------------------
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Using mixed precision (AMP) for the forward pass and loss calculation (torch.autocast is doing this)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_batch)                     # The activations are calculated in bf16, since they're twice as fast as fp32
        loss = torch.nn.functional.cross_entropy(           # Loss calculation still happens in fp32 (autocast has a built-in list of ops that always run in fp32)
            logits.flatten(0, 1), target_batch.flatten()
        )
        # Why the two flattens? The cross_entropy function expects predictions of shape (N, C), where N is the batch size and C is the number of classes
        # However, the logits tensor has the dims (batch_size, context_length, vocab_size) 
        # and the target_batch tensor has the dims (batch_size, context_length) 
        # flatten(0, 1) merges the first two dims, and the two tensors have the output dims: (batch_size * context_length, vocab_size)

    return loss         # The loss is returned and loss.backward() is done outside autocast, which means backward() uses the same dtype that forward() used

# Why do the two tensors above (logits and target_batch) have batch_size * context_length? 
# Suppose the batch_size is 2. This means there are two sequences in the batch, both of length context_length (let's say that's 4)
# batch_size * context_length = 2 * 4 = 8. This means 8 next-token predictions. 
# In training (unlike inference), the model doesn't predict one word at a time. The causal mask hides the target tokens in a sentence, and 
# in a single forward pass, the model simultaneously predicts the next token at every position of a sequence. 
# This is called teacher forcing, and it's why training is parallel and fast.


def evaluate_model(model, val_loader, device, eval_num_batches):
    model.eval()                # This is raw_model, but it points to the same model params
    total_loss = 0.0
    batches_evaluated = 0

    with torch.no_grad():           # Turning off autograd, since model.eval() doesn't do that
        for i, (tokens,) in enumerate(val_loader):
            if i >= eval_num_batches:
                break
            # tokens = torch.from_numpy(tokens).to(torch.int64)
            tokens = torch.as_tensor(tokens, dtype=torch.int64)
            input_batch = tokens[:, :-1].to(device)
            target_batch = tokens[:, 1:].to(device)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
            batches_evaluated += 1

    model.train()                   # Switching back to train mode
    return total_loss / max(1, batches_evaluated)
    # Note: The val_loader is created by calling create_streaming_dataloader(). Due to shuffle(1000) on the webdataset in that function, the eval set differs every time evaluate_model() is called.


def generate_samples(model, tokenizer, device, start_context="Every effort", max_new_tokens=30):
    model.eval()                            # Switching on eval mode
    eos_id = tokenizer.eos_token_id
    # Modifying the below line, since HF's cosmopedia tokenizer will be used instead of the gpt-2 tokenizer
    context_tokens = torch.tensor(tokenizer.encode(start_context, add_special_tokens=False)).unsqueeze(0).to(device)    # Tokenizing start_context, since it is a text string
    # context_tokens = torch.tensor(tokenizer.encode(start_context)).unsqueeze(0).to(device)
    
    samples = []
    
    with torch.no_grad():                   # Using torch.no_grad() since the eval mode doesn't automatically turn off gradient calculations
        # A simplistic greedy generation loop for demonstration
        current_tokens = context_tokens
        for _ in range(max_new_tokens): 
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):          # Using mixed precision (see calc_loss_batch function)
                logits = model(current_tokens)

            # Why argmax decoding can lead to repeated sentences: Holtzman et al., "The Curious Case of Neural Text Degeneration"
            probs = torch.softmax(logits[:, -1, :] / 0.8, dim=-1)       # temperature 0.8
            next_token = torch.multinomial(probs, num_samples=1)        # torch.multinomial() samples a random index from the given probability distribution
            # next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)         # This picks the token with the highest probability
            current_tokens = torch.cat((current_tokens, next_token), dim=1)             # Appending the generated token to the sequence
            
            ##$ Note: Would've been better to use the below line, which converts the logits to fp32 (they're in bf16) before calculating softmax, since bf16 has only 3 significant decimal digits
            # Since softmax outputs numbers between 0 and 1, performing the operation in bf16 could round off probabilities to the same values
            # probs = torch.softmax(logits[:, -1, :].float() / 0.8, dim=-1)

            if next_token.item() == eos_id:
                break

        # Checking if the model is stopping after max_new_tokens tokens, or if it is outputting EOS token early
        logging.info(f"Number of tokens generated: {len(current_tokens[0])}")          # did it reach max_new_tokens+len(prompt), or stop earlier?
        logging.info(f"Was EOS token a part of the output? {tokenizer.eos_token_id in current_tokens[0].tolist()}")   # did EOS ever get sampled?
        
        # Modifying for the switch from gpt-2 to HF cosmo tokenizer
        decoded = tokenizer.decode(current_tokens.squeeze(0).tolist(), skip_special_tokens=False)
        # decoded = tokenizer.decode(current_tokens.squeeze(0).tolist())
        samples.append(decoded)
            
    model.train()                            # Switching back to eval mode
    return samples


# ---------------------------------------------------------------------------
# 4. Training Loop with DDP & Gradient Accumulation
# ---------------------------------------------------------------------------
def train_model_distributed(model, raw_model, train_loader, val_loader, optimizer, device,
                            tokenizer, args, global_rank, date_today, context_length,
                            start_step = 0, tokens_consumed_init = 0):
    
    model.train()       # Switching to training mode; enables dropouts (no dropouts in eval mode); calculates and updates batch norms (no difference in RMSNorm behaviour between train and eval modes)
    
    global_step = start_step         # Initialize step counter; this tracks the number of optimizer updates.
    tokens_consumed = tokens_consumed_init         # Initialize tokens consumed; this variable is used only for logging

    n_to_skip = start_step * args.accumulation_steps                # Identifies the number of data shards/batches to skip
    train_iter = skip_batches(train_loader, n_to_skip, global_rank)     # This is to skip data that the model has already seen when training resumes

    # Calculate tokens processed per global step (across all 4 GPUs)
    world_size = dist.get_world_size()      # 4 GPUs; this retrieves the world size from the initialized process group (dist.init_process_group)
    tokens_per_step = args.batch_size * context_length * world_size * args.accumulation_steps           # Including accumulation_steps here as 
    # an update step runs only after every accumulation_steps

    # Rolling performance window. We keep the last N optimizer steps and
    # calculate throughput from total tokens / total wall-clock time.
    rolling_step_times = []
    rolling_token_counts = []
    rolling_window = max(1, args.throughput_window_steps)

    # Profiler state, initialized once before the loop so it's always defined -- the loop only ever *sets* these to 
    # real values inside the profile_start_step branch, but *reads* them on every single iteration.
    profiler = None
    profiler_active = False
    profiler_stop_after_step = None

    try:
        # Initialize timers and event trackers for the first optimizer step
        dataloader_wait_s = 0.0
        h2d_s = 0.0
        step_start = time.perf_counter()    # perf_counter() provides the highest available resolution (on the OS), allowing for good performance calculation
        h2d_events = []
        gpu_start_event = None
        grad_norm_max = 0.0         # Initializing to capture the highest gradient size before clipping
        
        wait_start = time.perf_counter()
        for i, (tokens,) in enumerate(train_iter):      # One step of this loop is one microbatch of data
        # tokens is a 2-D tensor of shape (batch_size, context_length + 1)

            # Accumulate the time spent waiting for this specific batch
            dataloader_wait_s += time.perf_counter() - wait_start

            is_accumulating = (i + 1) % args.accumulation_steps != 0
            first_microbatch = (i % args.accumulation_steps == 0)       # Checks if this is the first microbatch after an update step

            # Start profiling exactly at the beginning of an optimizer step.
            if (
                args.profile_start_step >= 0
                and first_microbatch
                and not profiler_active
                and global_step == args.profile_start_step
            ):
                os.makedirs(args.profile_dir, exist_ok=True)
                profiler = profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                )
                profiler.start()
                profiler_active = True
                profiler_stop_after_step = args.profile_start_step + args.profile_num_steps
                logging.info(
                    f"[Profiler] Started on rank {global_rank} at optimizer step "
                    f"{global_step}; capturing {args.profile_num_steps} optimizer step(s)."
                )
            
            # ---- Host -> GPU transfer ----
            h2d_start_event = torch.cuda.Event(enable_timing=True)
            h2d_end_event = torch.cuda.Event(enable_timing=True)
            h2d_start_event.record()
            
            # WebDataset yields numpy arrays. Convert to PyTorch Int64 tensor and slice.
            tokens = torch.as_tensor(tokens, dtype=torch.int64)
            input_batch = tokens[:, :-1].to(device, non_blocking=True)          # Everything but the final token, since that's always a target token
            target_batch = tokens[:, 1:].to(device, non_blocking=True)          # Everything but the first token, since that's always an input token
            # Since device has been set to cuda:local_rank, calling .to(device) copies that variable to GPU memory. 
            # With non_blocking=True, the variable is copied from the page-locked CPU memory to the GPU and the CPU is freed from waiting for the copy operation

            # By default, a CUDA stream (which is a queue of GPU work) has the following steps: 
            # [copy batch N] → [forward N] → [backward N] → [optimizer N] → [copy batch N+1] → [forward N+1] ...
            # The n+1 batch's copy operation should be moved to a second stream for faster data loading; but this isn't necessary for text since the copy operation takes 0.1% of each step
            
            h2d_end_event.record()
            h2d_events.append((h2d_start_event, h2d_end_event))

            if first_microbatch:            # Calling it a microbatch since we're using gradient accumulation
                gpu_start_event = torch.cuda.Event(enable_timing=True)
                gpu_start_event.record()
            
            with model.no_sync() if is_accumulating else contextlib.nullcontext():
                # Don't sync if accumulating, else contextlib.nullcontext() (which does nothing and therefore allows sync)
                # With sync, the all reduce operation for averaging gradients across GPUs will run
                # When the model is not accumulating, the sync operation is allowed--so the gradients are averaged, which prepares for the optimizer's update step

                with record_function("TRAIN_FORWARD"):
                    loss = calc_loss_batch(input_batch, target_batch, model, device)
                    loss = loss / args.accumulation_steps

                with record_function("TRAIN_BACKWARD"):
                    loss.backward()
            
            # Increment global_step only when weights actually update
            if not is_accumulating:                                                             # Not accumulating; this is the update step
                lr = get_lr_wsd(global_step, args.max_steps, args.lr, args.warmup_steps,        # Warmup-Stable-Decay LR
                                args.decay_steps, args.min_lr_ratio, args.decay_style)
                
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr                          # Setting the learning rate in the optimizer param group

                with record_function("GRADIENT_CLIPPING"):
                    # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)        # Clipping gradients to a maximum of one
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    grad_norm_max = max(grad_norm_max, grad_norm.item())        # Getting the max grad norm, as logging is done only once in 10 steps
                    # Calling item() here is fine, as there is a torch.cuda.synchronize() later in this branch

                with record_function("OPTIMIZER_STEP"):
                    optimizer.step()                                # Updating model parameters
                
                # Log after optimizer.step() (so these reflect the post-clip gradients that
                # actually got applied) but BEFORE zero_grad() clears .grad.
                if global_rank == 0 and global_step % args.param_log_freq_steps == 0:
                    log_param_and_grad_stats(
                        raw_model,
                        global_step,
                        log_histograms=(global_step % args.param_hist_freq_steps == 0),
                    )

                optimizer.zero_grad()       # Clearing gradients after updating weights
                global_step += 1            # Tracking the number of optimizer step. The number of forward/backward passes is this * accumulation_steps
                tokens_consumed += tokens_per_step       # Track cumulative tokens

                # End GPU timing after all CUDA work belonging to this update has been queued.
                gpu_end_event = torch.cuda.Event(enable_timing=True)
                gpu_end_event.record()
                torch.cuda.synchronize(device)          # The synchronize blocks the CPU until the GPU has finished all the queued work
                # CUDA work is asynchronous. When the CPU runs optimizer.step(), or any GPU operation, it only adds kernels to the GPU's queue and moves on.
                # gpu_end_event.record() is also asynchronous. The GPU timestamps the marker when it reaches that point.
                # Adding a synchronize block allows the elapsed_time() calculation to run. Without the synchronize block, the elapsed_time() line 
                # raises an error, as there's no timestamp in gpu_end_event yet.

                gpu_compute_s = gpu_start_event.elapsed_time(gpu_end_event) / 1000.0

                h2d_s = sum(start.elapsed_time(end) / 1000.0 for start, end in h2d_events)
                # The above line records the time spent copying microbatches to GPU. h2d_start_event and h2d_end_event are placed around 
                # .to(device, non_blocking=True) calls. With 8 accumulation steps, the above line is calculating the time taken to copy 
                # eight microbatches to the GPU. Dividing by 1000 converts the unit to seconds. 
                # The synchronize block is allowing us to calculate this now.
                

                step_s = time.perf_counter() - step_start           # This is calculating time taken for the entire step (including weight updates)
                # It includes: waiting for the batches from the DataLoader, all the forward and backward passes, the all-reduce, and optimizer.step()
                
                if global_rank == 0:                                # Only rank 0 is used for logging
                    rolling_step_times.append(step_s)               # Recording current step time
                    rolling_token_counts.append(tokens_per_step)    # tokens_per_step include world_size in their calculation, so this is tokens consumed 
                    # in one step by all 4 GPUs put together (*in one update step, since we're using gradient accumulation)

                    if len(rolling_step_times) > rolling_window:
                        rolling_step_times.pop(0)                   # The oldest entries are dropped from the sliding window of rolling times/counts
                        rolling_token_counts.pop(0)

                    rolling_wall_s = sum(rolling_step_times)
                    rolling_tokens = sum(rolling_token_counts)
                    rolling_tokens_per_sec = (
                        rolling_tokens / max(rolling_wall_s, 1e-9)      # The max() prevents division by zero
                    )
                    step_tokens_per_sec = tokens_per_step / max(step_s, 1e-9)

                    # Dynamic log dictionary creation based on the step counts
                    log_dict = {}
                    
                    # 1. Train Loss and LR (Every 10 steps)
                    if global_step % 10 == 0:
                        log_dict.update({
                            "train/loss": loss.item() * args.accumulation_steps,    # loss.item() forces a sync as it extracts the loss number from
                            # the GPU. The .item() crosses the GPU-CPU boundary, which forces the CPU to wait for the GPUs to complete the operation
                            "train/lr": lr,
                            "train/tokens_consumed": tokens_consumed,
                            "global_step": global_step,
                        })

                    # 2. Performance Instrumentation (Every 100 steps)
                    if global_step % args.perf_log_freq_steps == 0:
                        ##$ The torch.cuda.synchronize step can be moved here, since it's a blocker and need not be run on every step.
                        # The values that it calculates are only used in this logging branch.
                        # However, it'll mean measuring performance after every 10 steps. It's also a very small performance gain.
                        logging.info(
                            f"[Perf] step={global_step} "
                            f"wall={step_s:.3f}s "
                            f"dataloader_wait={dataloader_wait_s:.3f}s "
                            f"h2d={h2d_s:.3f}s "
                            f"gpu={gpu_compute_s:.3f}s "
                            f"tok/s={step_tokens_per_sec:.0f} "
                            f"rolling_tok/s={rolling_tokens_per_sec:.0f}"
                        )
                        # Also update the data to be logged to wandb
                        log_dict.update({
                            "perf/step_time_s": step_s,                     # Wall-clock time for one optimizer step (all micro-batches + optimizer), measured on the CPU
                            "perf/dataloader_wait_s": dataloader_wait_s,    # Time the training loop spent waiting for the DataLoader to hand over micro-batches this step
                            "perf/h2d_s": h2d_s,                            # GPU time spent copying this step's micro-batches from CPU (pinned) memory to the GPU
                            "perf/gpu_compute_s": gpu_compute_s,            # GPU time from the first micro-batch's forward pass to the end of the optimizer step (includes idle gaps)
                            "perf/tokens_per_sec": step_tokens_per_sec,     # Throughput for this step alone, across all GPUs (tokens_per_step / step_time_s)
                            "perf/rolling_tokens_per_sec": rolling_tokens_per_sec,      # Throughput smoothed over the last rolling_window steps (total tokens / total time)
                            "perf/gpu_compute_fraction": gpu_compute_s / max(step_s, 1e-9),     # Share of the step's wall time covered by the GPU timing window; near 1.0 means the GPU is the bottleneck
                            "perf/dataloader_wait_fraction": dataloader_wait_s / max(step_s, 1e-9),     # Share of the step's wall time spent waiting on data; well above 0 means the input pipeline is the bottleneck
                            "perf/h2d_fraction": h2d_s / max(step_s, 1e-9),                     # Share of the step's wall time spent on CPU-to-GPU copies; should be close to 0
                            "perf/tokens_per_step": tokens_per_step,                            # Tokens per optimizer step across all GPUs (batch_size × context_length × world_size × accumulation_steps)
                            "global_step": global_step,                                         # Number of optimizer steps completed; the x-axis that lines these metrics up in W&B
                        })
                        # The following three overlap: h2d_s, dataloader_wait_s, and gpu_compute_s
                    
                    # Push to WandB if there is data to log this step
                    if log_dict:
                        wandb.log(log_dict)
                        grad_norm_max = 0.0         # Resetting to calculate max grad norm for the next ten steps


            # Advance profiler once per microbatch. With accumulation_steps=4,
            # this makes no_sync() microbatches distinct from the final NCCL step.
            if profiler_active:
                profiler.step()

                if not is_accumulating and global_step >= profiler_stop_after_step:     # The profiler only runs for the specified number of steps
                    profiler.stop()
                    trace_path = os.path.join(
                        args.profile_dir,
                        f"trace_rank{global_rank}_step{args.profile_start_step}_to_{global_step}.json"
                    )
                    profiler.export_chrome_trace(trace_path)
                    logging.info(
                        f"[Profiler] Finished on rank {global_rank}; trace saved to {trace_path}"
                    )
                    profiler = None
                    profiler_active = False
                    profiler_stop_after_step = None
            
            # --- 1. Evaluation & W&B Sampling ---
            if not is_accumulating and ((global_step % args.eval_freq_steps == 0) or (global_step in [5, 10, 25, 50, 75])) and global_rank == 0:
            # In the above line, the global_rank == 0 condition ensures that only the first GPU calculates val loss and logs it to wandb (instead of all four doing this together)

            # IMPORTANT: use raw_model (uncompiled, un-DDP-wrapped) here, not model.
            # model is DDP-wrapped, and DDP's forward() broadcasts buffers (eg buffers: causal mask, BatchNorm running mean and variance) from rank 0 on every forward() call 
            # by default -- calling it on rank 0 alone (which is exactly what happens here) requires a matching call from every other rank to avoid a deadlock. 
            # At the very last step, ranks 1..N have already exited the loop and will never call forward() again, so evaluate_model() hangs until the 30-minute NCCL timeout.
            # raw_model has no DDP wrapper, so it needs no cross-rank agreement at all -- pure local computation, safe regardless of what other ranks are doing.
            # Also, using model (which is compiled) might trigger a recompile whenever the model generates a token and the sequence length grows by one. raw_model is better for eval and generation.
                val_loss = evaluate_model(raw_model, val_loader, device, eval_num_batches=args.eval_num_batches)
                val_perplexity = math.exp(val_loss) if not math.isnan(val_loss) else float("nan")
                # Perplexity is exponential of the cross-entropy loss
                # It is the effective number of tokens the model is choosing between at each step.
                # A perplexity of 20 means the model is (on average) as uncertain as if it were picking uniformly among 20 equally likely tokens
                # val_loss of 10.8 = perplexity of 50k, which is the number of tokens in the vocab. The model is choosing over the entire vocab and is untrained.
                # val_loss of 3.0 ~= perplexity of 20, and val_loss of 2.5 ~= perplexity of 12
                # Perplexities can be compared only when they're measured with the same token and eval data. It is measured per token.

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
            
            # --- 2. Async Checkpoint Condition (e.g., Every 2000 Steps) ---
            if not is_accumulating and global_step % args.save_freq_steps == 0 and global_rank == 0:
                
                state_dict = {
                    'global_step': global_step,
                    'tokens_consumed': tokens_consumed,
                    'model_state_dict': raw_model.state_dict(),   # plain keys, no wrapper prefixes, ever
                    'optimizer_state_dict': optimizer.state_dict(),
                }
                ## raw_model.state_dict() contains: 1. model params (including RMSNorm weights), 2. persistent buffers (causal mask \
                # created with register_buffer and RoPE cache). It doesn't contain gradients or model architecture.
                ## optimizer.state_dict() contains the 1. state, which is the optimizer data for each parameter. For AdamW that's exp_avg (momentum) \
                # and exp_avg_sq (running avg of squared gradients) and a step count. Both averages are full-size fp32 copies of every parameter. \
                # For a 400M model that's about 1.6 GB each, so the optimizer state is roughly twice the size of the weights.
                # 2. It also contains param_groups. These are hyperparams for lr, weight_decay, etc.

                save_checkpoint_async_local(
                    state_dict=state_dict, 
                    checkpoint_dir=args.save_model_to_path, 
                    relative_path=f"checkpoints_{date_today}/model_step_{global_step}.pt"
                )

            # --- 3. Spot Preemption Emergency Save ---
            global preemption_requested
            if preemption_requested:

                # Only rank 0 needs to save the state
                if global_rank == 0:
                    logging.info(f"Executing emergency synchronous save at step {global_step} before spot VM preemption")

                    state_dict = {
                        'global_step': global_step,
                        'tokens_consumed': tokens_consumed,
                        'model_state_dict': raw_model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }
                    
                    # Do NOT use the async saver here. We need this to block and finish 
                    # before the script exits and the pod is reclaimed.
                    destination_path = os.path.join(
                        args.save_model_to_path,
                        f"checkpoints_{date_today}",
                        f"model_step_{global_step}_preempted.pt"
                    )
                    os.makedirs(os.path.dirname(destination_path), exist_ok=True)

                    tmp_path = destination_path + ".tmp"
                    torch.save(state_dict, tmp_path)
                    os.replace(tmp_path, destination_path)  # atomic rename
                    logging.info("Emergency save complete. Exiting gracefully.")
                
                # Break the loop so the script can tear down DDP and exit
                break
            
            # Define a hard stop condition if you want to end training after N steps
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
                # Reset per-update timers for the next optimizer step
                dataloader_wait_s = 0.0
                h2d_s = 0.0
                step_start = time.perf_counter()
                h2d_events = []
                gpu_start_event = None
                
            # Reset wait_start to time the fetch of the NEXT batch
            wait_start = time.perf_counter()

        # Finalize an active capture if training ends before profile_num_steps.
        if profiler_active and profiler is not None:
            try:
                profiler.stop()
                trace_path = os.path.join(
                    args.profile_dir,
                    f"trace_rank{global_rank}_step{args.profile_start_step}_to_end.json"
                )
                profiler.export_chrome_trace(trace_path)
                logging.info(f"[Profiler] Final trace saved to {trace_path}")
            except Exception:
                logging.exception("[Profiler] Failed to finalize profiler trace")
            profiler = None
            profiler_active = False
    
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

    # PyTorch Profiler: disabled by default.
    parser.add_argument("--profile_start_step", type=int, default=-1,
                        help="Optimizer step at which to start PyTorch Profiler; -1 disables profiling")
    parser.add_argument("--profile_num_steps", type=int, default=3,
                        help="Number of optimizer steps to capture with PyTorch Profiler")
    parser.add_argument("--profile_dir", type=str, default="/workspace/profiler_traces",
                        help="Directory for rank-specific Chrome traces")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 5. Main Entrypoint & Initialization
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.info("Initializing training environment")
    args = parse_args() # Execute argument parser
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))          # Initializes a distributed process group
    # NCCL (Nvidia Collective Communications Library) is optimized for GPU-to-GPU communication
    # The timeout specifies how long a distributed operation can wait before raising an error

    # Enables TF32 tensor cores for float32 matmuls (Ampere+ GPUs, including L4/Ada). Controls FP32 matmul precision
    # Primarily affects FP32 matmuls outside the BF16 autocast region
    torch.set_float32_matmul_precision("high")          # The max precision is "highest", which uses full fp32. "high" uses TF32 (TensorFloat-32) or a BF16x3 trick, depending on the hardware.
    
    logging.info(f"Established network connection with {dist.get_world_size()} GPUs. \
                Number of GPUs visible to the local machine: {torch.cuda.device_count()}")
    
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    
    torch.cuda.set_device(local_rank)       # This is being done before the dataloader is created, which ties the pinning thread to the right GPU
    # Running set_device() before any collective operation such as dist.barrier() or dist.all_reduce() (all_reduce is called during loss.backward(), so that every GPU has identical, averaged parameter gradients)
    # is important, so that each rank points at its own GPU and all ranks don't create a CUDA context on GPU 0
    device = torch.device(f"cuda:{local_rank}")
    
    GPT_CONFIG = {
        "vocab_size": 50304,        # Changed from 50257; a multiple of 64 leads to kernel efficiencies
        "context_length": args.context_length,      # will be 1152
        "emb_dim": 1152,
        "n_heads": 18,
        "n_kv_heads": 6,      # This must divide evenly into n_heads. 6 gives a 3:1 grouping (3 query heads per K/V head)
        "n_layers": 24,
        "drop_rate": 0.1,
        "qkv_bias": False
    }

    if global_rank == 0:
        wandb.init(project="SLM-Pretraining", config=GPT_CONFIG)

    torch.manual_seed(123)
    #tokenizer = tiktoken.get_encoding("gpt2")
    tokenizer = AutoTokenizer.from_pretrained("/workspace/tokenizer_cache/cosmo2-tokenizer", local_files_only=True)
    # Switched from the gpt2 tokenizer to the cosmo tokenizer, since that was used to tokenize the train set and write it to shards
    
    # Path where train data is stored on network volume (when runpod is used)
    data_path = args.training_data_path
    
    logging.info(f"Creating dataloaders that read from: \n{data_path}")

    # total batches any single rank could ever need across the whole run, plus margin
    total_batches_needed = args.max_steps * args.accumulation_steps + 100               # max_steps ~= 48500, and accumulation_step = 4, so total_batches_needed ~= 194,100
    per_worker_epoch_len = math.ceil(total_batches_needed / args.num_gpu_workers)       # with num_gpu_workers = 4, per_worker_epoch_len ~= 48,525
    # The above calculation on epoch length per worker should be done with number of workers and number of GPUs in mind; in this case, num_workers = num_gpu_workers, which is fine.
    
    # torchrun starts one process per GPU, and each process runs this entire script; this leads to one dataloader per GPU
    train_loader = create_streaming_dataloader(         
        data_path=data_path,
        batch_size=args.batch_size,
        num_workers=args.num_gpu_workers,
        is_val=False,
        context_length=GPT_CONFIG['context_length'],
        epoch_length_batches=per_worker_epoch_len
    )
    # Note: The dataloader starts reading the same data every time a training run starts (or restarts). So it sends the same data to the model.
    # However, the train_model_distributed() function calls the skip_batches() function to avoid pretraining on the same data. 
    # With the same seed being set every time, this should be effective at skipping data that the model has already seen.

    # Validation reads only from the validation/ subfolder; see create_streaming_dataloader
    val_loader = create_streaming_dataloader(
        data_path=data_path, 
        batch_size=args.batch_size,
        num_workers=args.num_gpu_workers,
        is_val=True,
        context_length=GPT_CONFIG['context_length'],
        epoch_length_batches=math.ceil((args.eval_num_batches + 10) / args.num_gpu_workers)
    )

    logging.info("Successfully created dataloaders")

    # Instantiate model
    raw_model = GPTModel(GPT_CONFIG).to(device)

    start_step = 0
    tokens_consumed_init = 0
    optimizer_state = None

    # Only rank 0 scans the network volume to decide the resume path, then broadcasts the
    # result so every rank agrees on the exact same checkpoint (avoids N redundant
    # directory scans, and any tiny risk of ranks disagreeing).
    if global_rank == 0:
        resume_path = resolve_resume_path(args)
    else:
        resume_path = None

    resume_path_holder = [resume_path]
    dist.broadcast_object_list(resume_path_holder, src=0)       # This is the broadcast step that sends the resume path to other ranks
    resume_path = resume_path_holder[0]

    # Load model state if a checkpoint was found/given; else, initialize the model weights
    if resume_path:
        ckpt_path = resume_path  # already an absolute local path on the network volume
        logging.info(f"Resuming from checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device)
        
        # checkpoint = torch.load(
        #     ckpt_path,
        #     map_location="cpu",       # This would've loaded the model to the CPU instead of a GPU
        #     weights_only=False,       # Since it's not just the model state that's being saved now
        # )

        state_dict = {                      # Rebuilding the state dictionary that was saved ()
            k.replace("_orig_mod.", ""): v
            for k, v in checkpoint["model_state_dict"].items()
        }
        
        raw_model.load_state_dict(state_dict)
        
        start_step = checkpoint["global_step"]                          # Setting the start step as the previous run's final step
        tokens_consumed_init = checkpoint.get("tokens_consumed", 0)
        optimizer_state = checkpoint["optimizer_state_dict"]
    
    else:
        # Initializing model weights since the pretraining is starting from scratch
        init_weights_by_name(raw_model, n_layers=GPT_CONFIG["n_layers"])

        logging.info(f"Successfully initialized model weights")

    
    # Compile and wrap in DDP (Distributed Data Parallel)
    model = torch.compile(raw_model)
    model = DDP(model, device_ids=[local_rank])
    ## Compiling traces the model's code to a graph and generates optimized GPU kernels for that graph.
    # It leads to fewer kernels (which means fewer data reads and writes to GPU memory). This also means the \
    # CPU spends less time launching kernels. Compiling leads to speedups of 1.3-2x in transformer training.
    # Both raw_model and model point to the same set of weights, but raw_model skips both wrappers, so it is \
    # fine for checkpointing and evaluation, but not for training.
    
    ##$ It would've been better to wrap raw_model in DDP first and then compile it. Note: Or maybe not. That order might lead to additional recompiles. The existing order is used in nanoGPT.
    # This would've grouped params (from many layers) into buckets and averaged (via all-reduce) those layers' gradients.
    # The all-reduce would've run parallely with the gradient calculation of the earlier layers.
    # The model weight updation (optimizer.step()) is only possible when all gradients have been calculated.
    # In the current setup, all-reduce runs after every accumulation_steps (which is 4). So the impact of the above change is 4x lesser.

    ##$ It also would've been better to set broadcast_buffers=False in the DDP wrapper.
    # In DDP, buffers are broadcast from rank 0 just before every forward() pass. Rank 0 waits for all the other ranks to reach the 
    # broadcast operation, making it an implicit synchronization.  The causal mask that was registered as buffer will be broadcast, and 
    # the value from rank 0 will overwrite the values in the other ranks (all ranks have the same values, since this doesn't change).
    # This model uses RMSNorm and not BatchNorm. Neither RMSNorm, LayerNorm, or RoPE caches need to be broadcast.


    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, fused=True)
    # With fused=True, one kernel does updates all weights. This leads to fewer kernel launches (similar to compiling the model).
    

    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    logging.info("Initialized model architecture")
    
    if global_rank == 0:
        # wandb.watch() is intentionally not used here -- its hooks are
        # unreliable on a torch.compile'd + DDP-wrapped model (this is what
        # produced zero gradient observations and only one incidental
        # parameter snapshot in the previous run). Manual logging via
        # log_param_and_grad_stats() inside the training loop replaces it.
        pass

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
            args=args, # Pass the args object here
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
                t.join(timeout=600)   # generous timeout; log if one hangs
                if t.is_alive():
                    logging.error("A checkpoint upload thread did not finish in time — may be lost.")

        # All ranks wait here (below line) until rank 0 finishes joining its checkpoint threads. 
        # Without this, ranks 1..N reach destroy_process_group() immediately, tear down, and exit 
        # -- so by the time rank 0 gets there, its peers are already gone and it hangs waiting for a
        # collective response nobody's left to send, until its own NCCL watchdog times out
        dist.barrier()

        dist.destroy_process_group()
        if global_rank == 0:
            wandb.finish()
