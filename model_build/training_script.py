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
import numpy as np
from datetime import date, timedelta

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
import tiktoken
import wandb
import webdataset as wds
from google.cloud import storage
import itertools
from functools import partial

from model_objects import GPTModel


import torch._dynamo
torch._dynamo.config.optimize_ddp = False
# The dynamo compiler crashes as it finds a higher order operation (gradient checkpointing) in the graph
# Not optimizing DDP so that torch.compile compiles the transformer blocks and lets standard DDP handle the cross-GPU gradient syncing

logging.basicConfig(level=logging.INFO)


# ---------------------------------------------------------------------------
# 1. Dataset, DataLoader (Distributed Sampling), and Checkpointing
# ---------------------------------------------------------------------------

def pack_tokens(src, context_length):
    """
    Consumes variable-length token arrays and yields fixed-size chunks.
    Requires context_length + 1 tokens to allow for next-token prediction shifting.
    """
    buffer = []
    target_length = context_length + 1 
    
    for sample in src:
        # sample is a tuple: (tokens_array,)
        buffer.extend(sample[0].tolist())
        
        while len(buffer) >= target_length:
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
    for _ in itertools.islice(it, n_to_skip):
        pass
    return it


def create_streaming_dataloader(gcs_fuse_path, batch_size=2, num_workers=4, is_val=False, 
                                context_length=1024, epoch_length_batches=None):
    """
    Creates a WebDataset DataLoader reading from GCS FUSE mounted paths (/gcs/bucket_name/...).
    """

    subfolder = "shards/validation" if is_val else "shards"

    # 1. Get list of tar files in relevant folders
    fineweb_pattern = os.path.join(gcs_fuse_path, subfolder, "fineweb_shards", "**", "*.tar")
    cosmo_pattern = os.path.join(gcs_fuse_path, subfolder, "cosmopedia_shards", "**", "*.tar")
    
    fineweb_shards = glob.glob(fineweb_pattern, recursive=True)
    cosmo_shards = glob.glob(cosmo_pattern, recursive=True)
    
    all_shards = fineweb_shards + cosmo_shards
    
    logging.info(f"Total shards found in ({'validation' if is_val else 'train'}) set: {len(all_shards)}")
    
    if not all_shards:
        raise ValueError(f"No .tar shards found at {gcs_fuse_path}/{subfolder}. Verify GCS mount.")

    # 2. Shuffle the global list of shards so the datasets are mixed
    random.seed(123)
    random.shuffle(all_shards)

    # 3. Build the WebDataset pipeline
    # dataset = (
    #     wds.WebDataset(
    #         all_shards, 
    #         nodesplitter=wds.split_by_node,     # Handles the 4 L4 GPUs
    #         workersplitter=wds.split_by_worker  # Handles the DataLoader CPU workers
    #     )
    #     .shuffle(1000)  # In-memory buffer shuffle (mixes rows within the loaded shards)
    #     .decode()
    #     .to_tuple("tokens.npy")  # Extract the numpy array we saved during conversion
    #     .compose(lambda src: pack_tokens(src, context_length=context_length))
    #     .batched(batch_size, partial=False)
    # )

    dataset = (
        wds.WebDataset(
            all_shards, 
            nodesplitter=wds.split_by_node,
            workersplitter=wds.split_by_worker
        )
        .shuffle(1000)
        .decode()
        .to_tuple("tokens.npy")
        # Replace the lambda with partial:
        .compose(partial(pack_tokens, context_length=context_length)) 
        .batched(batch_size, partial=False)
    )

    if epoch_length_batches is not None:
        dataset = dataset.with_epoch(epoch_length_batches)   # fixes the length

    # 4. Wrap in a standard PyTorch DataLoader
    dataloader = DataLoader(
        dataset, 
        batch_size=None,  # Must be None because WebDataset handles the batching
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2
    )
    
    return dataloader


checkpoint_threads = []

def save_checkpoint_async_gcs(state_dict, bucket_name, destination_blob_name):
    # 1. Serialize synchronously to an in-memory buffer
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)

    # 2. Define the background API upload
    def write_to_gcs():
        try:
            # Initialize client inside the thread
            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(destination_blob_name)

            # Reset buffer pointer to the beginning before reading
            buffer.seek(0)

            # Upload directly from RAM to GCS
            blob.upload_from_file(buffer)
            logging.info(f"\n[Async Saver] Successfully uploaded checkpoint to gs://{bucket_name}/{destination_blob_name}")

        except Exception as e:
            logging.error(f"\n[Async Saver] Error saving checkpoint to GCS: {e}")

    # 3. Launch the thread
    thread = threading.Thread(target=write_to_gcs)
    thread.start()
    checkpoint_threads.append(thread)   # Tracking the threads that are writing to GCS


_CHECKPOINT_STEP_PATTERN = re.compile(r"model_step_(\d+)\.pt$")

def find_latest_checkpoint(bucket_name):
    """
    Scans save_model_to_bucket for the highest-step checkpoint across all
    checkpoints_<date> run folders, and returns its gs:// path (or None if
    no checkpoints exist yet).
    """
    client = storage.Client()
    blobs = client.list_blobs(bucket_name, prefix="checkpoints_")

    best_blob_name = None
    best_step = -1

    for blob in blobs:
        match = _CHECKPOINT_STEP_PATTERN.search(blob.name)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_blob_name = blob.name

    if best_blob_name is None:
        return None

    return f"gs://{bucket_name}/{best_blob_name}"


def resolve_resume_path(args):
    """
    Decides which checkpoint (if any) to resume from.
    - If --resume_from is explicitly set, that exact path wins (manual override,
      e.g. to deliberately roll back to an earlier checkpoint).
    - Otherwise, auto-detect the most recent checkpoint in save_model_to_bucket.
      This is what lets a Spot-preempted job come back and keep going on its
      own: Vertex reruns this job with the same (empty) --resume_from every
      time it restarts, so the script has to go find the latest checkpoint
      itself rather than being told where it is.
    """
    if args.resume_from:
        logging.info(f"Using explicitly provided --resume_from: {args.resume_from}")
        return args.resume_from

    latest = find_latest_checkpoint(args.save_model_to_bucket)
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
    Logs per-layer, per-component parameter and gradient statistics to wandb.

    Call this AFTER loss.backward() (so .grad is populated for the fully
    accumulated step) and BEFORE optimizer.zero_grad() clears it. Reads
    straight off raw_model -- the uncompiled, un-DDP-wrapped reference --
    rather than via wandb.watch()'s hooks. Hooks registered on a
    torch.compile'd + DDP-wrapped model are unreliable here (this is why the
    previous run logged zero gradient observations and only one incidental
    parameter snapshot): dynamo's graph tracing and DDP's own
    gradient-reduction hooks both compete for the same tensors, and can
    silently drop wandb's hooks. This function has no such dependency --
    it's just a direct, synchronous read of already-synced tensors.

    Grads are already the DDP all-reduced (averaged) values by the time
    backward() returns, so this only needs to run on rank 0 to get the
    correct global picture.
    """
    log_dict = {"global_step": global_step}

    for name, param in raw_model.named_parameters():
        layer_label, component = _classify_param(name)
        prefix = f"{layer_label}/{component}"

        data = param.data.detach()
        log_dict[f"params/{prefix}/mean"] = data.mean().item()
        log_dict[f"params/{prefix}/std"] = data.std().item()
        log_dict[f"params/{prefix}/abs_max"] = data.abs().max().item()
        log_dict[f"params/{prefix}/norm"] = data.norm().item()

        if log_histograms:
            log_dict[f"params_hist/{prefix}"] = wandb.Histogram(data.cpu().numpy())

        if param.grad is not None:
            grad = param.grad.detach()
            log_dict[f"grads/{prefix}/mean"] = grad.mean().item()
            log_dict[f"grads/{prefix}/std"] = grad.std().item()
            log_dict[f"grads/{prefix}/abs_max"] = grad.abs().max().item()
            log_dict[f"grads/{prefix}/norm"] = grad.norm().item()

            if log_histograms:
                log_dict[f"grads_hist/{prefix}"] = wandb.Histogram(grad.cpu().numpy())

    wandb.log(log_dict)


def init_weights_by_name(model, n_layers, base_std=0.02):
    residual_std = base_std / math.sqrt(2 * n_layers)
    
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
    # Phase 1: linear warmup
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = max(warmup_steps, max_steps - decay_steps)

    # Phase 2: stable — flat at peak_lr for the bulk of training
    if step < decay_start:
        return peak_lr

    # Phase 3: decay to min_lr over the final decay_steps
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

    # Using mixed precision (AMP) for the forward pass and loss calculation
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(input_batch)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), target_batch.flatten()
        )
    
    return loss


def evaluate_model(model, val_loader, device, eval_iter):
    model.eval()
    total_loss = 0.0
    batches_evaluated = 0

    with torch.no_grad():
        for i, (tokens,) in enumerate(val_loader):
            if i >= eval_iter:
                break
            # tokens = torch.from_numpy(tokens).to(torch.int64)
            tokens = torch.as_tensor(tokens, dtype=torch.int64)
            input_batch = tokens[:, :-1].to(device)
            target_batch = tokens[:, 1:].to(device)

            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
            batches_evaluated += 1

    model.train()
    return total_loss / max(1, batches_evaluated)


def generate_samples(model, tokenizer, device, num_samples=1, start_context="Every effort"):
    model.eval()
    context_tokens = torch.tensor(tokenizer.encode(start_context)).unsqueeze(0).to(device)
    samples = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # A simplistic greedy generation loop for demonstration
            current_tokens = context_tokens
            for _ in range(30): 
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(current_tokens)
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                current_tokens = torch.cat((current_tokens, next_token), dim=1)
            
            decoded = tokenizer.decode(current_tokens.squeeze(0).tolist())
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
    
    global_step = start_step         # Initialize step counter; this tracks the number of optimizer updates
    tokens_consumed = tokens_consumed_init         # Initialize tokens consumed

    n_to_skip = start_step * args.accumulation_steps                # Identifies the number of data shards/batches to skip
    train_iter = skip_batches(train_loader, n_to_skip, global_rank)     # This is to skip data that the model has already seen when training resumes

    # Calculate tokens processed per global step (across all 4 GPUs)
    world_size = dist.get_world_size() # 4 GPUs
    tokens_per_step = args.batch_size * context_length * world_size * args.accumulation_steps


    try:
        for i, (tokens,) in enumerate(train_iter):
        # for i, (tokens,) in enumerate(train_loader):
            # WebDataset yields numpy arrays. Convert to PyTorch Int64 tensor and slice.
            #tokens = torch.from_numpy(tokens).to(torch.int64)
            tokens = torch.as_tensor(tokens, dtype=torch.int64)
            input_batch = tokens[:, :-1].to(device)
            target_batch = tokens[:, 1:].to(device)
            
            is_accumulating = (i + 1) % args.accumulation_steps != 0
            
            with model.no_sync() if is_accumulating else contextlib.nullcontext():
                loss = calc_loss_batch(input_batch, target_batch, model, device)
                loss = loss / args.accumulation_steps
                loss.backward()
            
            # Increment global_step only when weights actually update
            if not is_accumulating:
                lr = get_lr_wsd(global_step, args.max_steps, args.lr, args.warmup_steps,
                                 args.decay_steps, args.min_lr_ratio, args.decay_style)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)        # Gradient clipping
                optimizer.step()

                # Log after optimizer.step() (so these reflect the post-clip gradients that
                # actually got applied) but BEFORE zero_grad() clears .grad.
                if global_rank == 0 and global_step % args.param_log_freq_steps == 0:
                    log_param_and_grad_stats(
                        raw_model,
                        global_step,
                        log_histograms=(global_step % args.param_hist_freq_steps == 0),
                    )

                optimizer.zero_grad()
                global_step += 1 
                tokens_consumed += tokens_per_step       # Track cumulative tokens
                
                if global_rank == 0:
                    wandb.log({
                        "train/loss": loss.item() * args.accumulation_steps, 
                        "train/lr": lr,
                        "train/tokens_consumed": tokens_consumed,
                        "global_step": global_step
                    })

            # --- 1. Evaluation & W&B Sampling ---
            if not is_accumulating and ((global_step % args.eval_freq_steps == 0) or (global_step in [5, 10, 25, 50, 75])) and global_rank == 0:
            # In the above line, the global_rank == 0 condition ensures that only the first GPU calculates val loss and logs it to wandb (instead of all four doing this together)

            # IMPORTANT: use raw_model (uncompiled, un-DDP-wrapped) here, not model.
            # model is DDP-wrapped, and DDP's forward() broadcasts buffers from rank 0 on every call by default -- calling it on rank 0 alone
            # (which is exactly what happens here) requires a matching call from every other rank to avoid a deadlock. At the very last step, ranks
            # 1..N have already exited the loop and will never call forward() again, so this used to hang until the 30-minute watchdog fired.
            # raw_model has no DDP wrapper, so it needs no cross-rank agreement at all -- pure local computation, safe regardless of what other
            # ranks are doing.
                val_loss = evaluate_model(raw_model, val_loader, device, eval_iter=args.eval_iter)
                val_perplexity = math.exp(val_loss) if not math.isnan(val_loss) else float("nan")
                
                prompts = ["Every effort", "The universe is composed of", "In computer science, an algorithm"]
                table_data = []
                for prompt in prompts:
                    sample = generate_samples(raw_model, tokenizer, device, num_samples=1, start_context=prompt)[0]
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
                
                save_checkpoint_async_gcs(
                    state_dict=state_dict, 
                    bucket_name=args.save_model_to_bucket, 
                    destination_blob_name=f"checkpoints_{date_today}/model_step_{global_step}.pt"
                )
                
            # Define a hard stop condition if you want to end training after N steps
            if global_step >= args.max_steps:
                break

    except Exception as e:
        logging.error(f"An error occurred while performing distributed model training:\n{e}")
        traceback.print_exc()
        raise e


# ================

def parse_args():
    parser = argparse.ArgumentParser(description="SLM Pretraining on GCP")
    parser.add_argument("--lr", type=float, default=0.0004, help="Learning rate")
    parser.add_argument("--accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--max_steps", type=int, default=10000, 
                        help="The maximum number of steps for which model training will be performed")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-GPU batch size")

    parser.add_argument("--eval_iter", type=int, default=100, help="Number of batches to evaluate for val loss")
    parser.add_argument("--eval_freq_steps", type=int, default=250, help="Run evaluation every N steps")
    parser.add_argument("--save_freq_steps", type=int, default=1000, help="Save model checkpoint every N steps")

    parser.add_argument("--training_data_bucket", type=str, default="smollm_datasets", 
                        help="GCS bucket where training data is stored")
    parser.add_argument("--save_model_to_bucket", type=str, default="model_chkpts", 
                        help="The GCS bucket to which the model will be saved")

    parser.add_argument("--context_length", type=int, default=1152, help="Context length used to load data")
    parser.add_argument("--num_gpu_workers", type=int, default=4, help="Number of GPU workers")

    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to a checkpoint to resume from (gs://bucket/blob or /gcs/bucket/blob)")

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

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 5. Main Entrypoint & Initialization
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.info("Initializing training environment")
    args = parse_args() # Execute argument parser
    dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))

    logging.info(f"Established network connection with {dist.get_world_size()} GPUs. \
                Number of GPUs visible to the local machine: {torch.cuda.device_count()}")
    
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    global_rank = int(os.environ.get("RANK", 0))
    
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    
    GPT_CONFIG = {
        "vocab_size": 50257,
        "context_length": args.context_length,      # will be 1152
        "emb_dim": 1152,
        "n_heads": 18,
        "n_layers": 24,
        "drop_rate": 0.1,
        "qkv_bias": False
    }

    if global_rank == 0:
        wandb.init(project="SLM-Pretraining", config=GPT_CONFIG)

    torch.manual_seed(123)
    tokenizer = tiktoken.get_encoding("gpt2")
    
    # # Use the GCS fuse path for WebDataset
    # gcs_bucket_path = os.environ.get("GCS_DATA_PATH", "/gcs/your-bucket-name")

    # Mount point automatically provided by Vertex AI FUSE
    gcs_fuse_path = f"/gcs/{args.training_data_bucket}"

    logging.info(f"Creating dataloaders that read from: \n{gcs_fuse_path}")

    # total batches any single rank could ever need across the whole run, plus margin
    total_batches_needed = args.max_steps * args.accumulation_steps + 100
    per_worker_epoch_len = math.ceil(total_batches_needed / args.num_gpu_workers)
    
    train_loader = create_streaming_dataloader(
        gcs_fuse_path=gcs_fuse_path,
        batch_size=args.batch_size,  # Or pass args.batch_size if added to argparse
        num_workers=args.num_gpu_workers,
        is_val=False,
        context_length=GPT_CONFIG['context_length'],
        epoch_length_batches=per_worker_epoch_len
    )
    
    # For validation, you ideally want a separate bucket/folder of holdout shards
    val_loader = create_streaming_dataloader(
        gcs_fuse_path=gcs_fuse_path, 
        batch_size=args.batch_size,
        num_workers=args.num_gpu_workers,
        is_val=True,
        context_length=GPT_CONFIG['context_length'],
        epoch_length_batches=math.ceil((args.eval_iter + 10) / args.num_gpu_workers)
    )

    logging.info("Successfully created dataloaders")

    # Instantiate model
    raw_model = GPTModel(GPT_CONFIG).to(device)

    start_step = 0
    tokens_consumed_init = 0
    optimizer_state = None

    # Only rank 0 talks to GCS to decide the resume path, then broadcasts the
    # result so every rank agrees on the exact same checkpoint (avoids N
    # redundant bucket listings, and any tiny risk of ranks disagreeing).
    if global_rank == 0:
        resume_path = resolve_resume_path(args)
    else:
        resume_path = None

    resume_path_holder = [resume_path]
    dist.broadcast_object_list(resume_path_holder, src=0)
    resume_path = resume_path_holder[0]

    # Load model state if a checkpoint was found/given; else, initialize the model weights
    if resume_path:
        ckpt_path = resume_path.replace("gs://", "/gcs/", 1)  # FUSE-mounted path
        logging.info(f"Resuming from checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device)

        state_dict = {k.replace("_orig_mod.", ""): v
                    for k, v in checkpoint["model_state_dict"].items()}
        raw_model.load_state_dict(state_dict)

        start_step = checkpoint["global_step"]
        tokens_consumed_init = checkpoint.get("tokens_consumed", 0)
        optimizer_state = checkpoint["optimizer_state_dict"]
    
    else:
        # Initializing model weights since the pretraining is starting from scratch
        init_weights_by_name(raw_model, n_layers=GPT_CONFIG["n_layers"])

        logging.info(f"Successfully initialized model weights")

    
    # Compile and wrap in DDP
    model = torch.compile(raw_model)
    model = DDP(model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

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

        # All ranks wait here until rank 0 finishes joining its checkpoint threads. 
        # Without this, ranks 1..N reach destroy_process_group() immediately, tear down, and exit 
        # -- so by the time rank 0 gets there, its peers are already gone and it hangs waiting for a
        # collective response nobody's left to send, until its own NCCL watchdog times out and SIGABRTs. 
        # This is what produced the 10-minute BROADCAST timeout.
        dist.barrier()

        dist.destroy_process_group()
        if global_rank == 0:
            wandb.finish()


##$ Need to pass WANDB_API_KEY while defining container_spec env in custom job config
# "env": [{"name": "WANDB_API_KEY", "value": "your_wandb_api_key"}]

##$ tie weights? i.e., set output head weights equal to embedding weights?
