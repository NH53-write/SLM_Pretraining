import os
import glob
import webdataset as wds
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
import multiprocessing
from datetime import datetime

def process_single_file(worker_args):
    """Processes exactly ONE file, writes a checkpoint, then process dies to free RAM."""
    # ---------------------------------------------------------
    # Start timer for this specific Parquet file
    # ---------------------------------------------------------
    start_time = datetime.now()
    
    task_id, pq_file, output_dir, vm_prefix, checkpoint_dir = worker_args
    base_name = os.path.basename(pq_file)
    checkpoint_path = os.path.join(checkpoint_dir, f"{base_name}.done")
    
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/cosmo2-tokenizer")
    eos_id = tokenizer.eos_token_id
    
    # Unique shard pattern based on the file ID and VM
    pattern = os.path.join(output_dir, f"shard-{vm_prefix}-f{task_id:04d}-%04d.tar")
    
    global_index = 0
    
    with wds.ShardWriter(pattern, maxsize=int(1e9), maxcount=10000) as sink:
        parquet_file = pq.ParquetFile(pq_file)
        
        for batch in parquet_file.iter_batches(batch_size=1000, columns=["text"]):
            texts = batch["text"].to_pylist()
            tokenized_docs = tokenizer(texts, add_special_tokens=False)["input_ids"]
            
            for doc_tokens in tokenized_docs:
                doc_tokens.append(eos_id)
                sample = {
                    "__key__": f"{vm_prefix}_f{task_id:04d}_{global_index:09d}",
                    "tokens.npy": np.array(doc_tokens, dtype=np.uint16)
                }
                sink.write(sample)
                global_index += 1
    
    # Checkpoint creation
    with open(checkpoint_path, "w") as f:
        f.write(f"Completed {global_index} samples.")
        
    # ---------------------------------------------------------
    # Calculate elapsed time for this file and return the log
    # ---------------------------------------------------------
    elapsed = datetime.now() - start_time
    return f"[{vm_prefix.upper()} - {datetime.now().strftime('%H:%M:%S')}] Finished: {base_name} | Samples: {global_index} | Time taken: {elapsed}"

if __name__ == '__main__':
    input_dir = "/home/jupyter/local_processing/fineweb-edu-dedup"
    output_dir = "/home/jupyter/local_processing/fineweb_shards"
    checkpoint_dir = os.path.join(output_dir, "_checkpoints")
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    vm_prefix = "vm1" 
    
    all_parquet_files = sorted(glob.glob(os.path.join(input_dir, "**/*.parquet"), recursive=True))
    
    # ---------------------------------------------------------
    # SLICING LOGIC: Files 10 to 140
    # ---------------------------------------------------------
    if len(all_parquet_files) > 10:
        parquet_files = all_parquet_files[10:140]
    else:
        parquet_files = all_parquet_files

    # RESUME LOGIC: Filter out already completed files
    pending_files = []
    for i, pq_file in enumerate(parquet_files):
        base_name = os.path.basename(pq_file)
        if not os.path.exists(os.path.join(checkpoint_dir, f"{base_name}.done")):
            # Passing `i` as the task_id ensures shard names map consistently 
            # to the position in the sliced array.
            pending_files.append((i, pq_file, output_dir, vm_prefix, checkpoint_dir))
    
    print(f"Total files in slice: {len(parquet_files)} | Pending: {len(pending_files)}")
    
    if len(pending_files) == 0:
        print("All files in this slice have been successfully processed!")
    else:
        num_workers = max(1, multiprocessing.cpu_count() - 2)
        print(f"Starting memory-safe Pool with {num_workers} workers...")
        
        # ---------------------------------------------------------
        # Start global timer for the entire batch
        # ---------------------------------------------------------
        script_start_time = datetime.now()
        
        # maxtasksperchild=1 ensures 100% of RAM is dumped after every single file
        with multiprocessing.Pool(processes=num_workers, maxtasksperchild=1) as pool:
            for res in pool.imap_unordered(process_single_file, pending_files):
                # This prints the completed file string containing the elapsed time
                print(res)
                
        total_script_time = datetime.now() - script_start_time
        print(f"\n{vm_prefix.upper()} sharding complete!")
        print(f"Total processing time for {len(pending_files)} files: {total_script_time}")
