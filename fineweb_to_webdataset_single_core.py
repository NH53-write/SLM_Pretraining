import os
import glob
import webdataset as wds
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from datetime import datetime
from tqdm import tqdm


# 1. Define Paths
input_dir = "/home/jupyter/local_processing/fineweb-edu-dedup"
output_dir = "/home/jupyter/local_processing/fineweb_shards"
checkpoint_file = os.path.join(output_dir, "progress_checkpoint.txt")
os.makedirs(output_dir, exist_ok=True)

pattern = os.path.join(output_dir, "shard-%06d.tar")

# 2. Setup Tokenizer
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/cosmo2-tokenizer")
eos_id = tokenizer.eos_token_id

parquet_files = sorted(glob.glob(os.path.join(input_dir, "**/*.parquet"), recursive=True))

# 3. Read Checkpoint to Resume Automatically
start_file_idx = 0
global_index = 0

if os.path.exists(checkpoint_file):
    with open(checkpoint_file, "r") as f:
        data = f.read().strip().split(",")
        if len(data) == 2:
            start_file_idx = int(data[0]) + 1 # Start at the NEXT file
            global_index = int(data[1])
            print(f"Resuming from Parquet file index {start_file_idx} and global sample index {global_index}")

start_time = datetime.now()

# Initialize ShardWriter. 
# wds.ShardWriter automatically looks at the existing files in the directory 
# and continues numbering from the highest shard it finds.
with wds.ShardWriter(pattern, maxsize=int(1e9), maxcount=10000) as sink:
    
    for file_idx, pq_file in enumerate(tqdm(parquet_files[:140], desc="Processing Parquet files")):
        
        pq_file = parquet_files[file_idx]
        
        print(f"[{datetime.now()}] Processing file {file_idx + 1}/140: {os.path.basename(pq_file)}")
        
        # STREAM the Parquet file using PyArrow instead of Pandas to prevent OOM
        parquet_file = pq.ParquetFile(pq_file)
        
        # Read in memory-safe chunks of 1,000 rows
        for batch in parquet_file.iter_batches(batch_size=1000, columns=["text"]):
            texts = batch["text"].to_pylist()
            
            # Batch encode
            tokenized_docs = tokenizer(texts, add_special_tokens=False)["input_ids"]
            
            for doc_tokens in tokenized_docs:
                doc_tokens.append(eos_id)
                token_array = np.array(doc_tokens, dtype=np.uint16)
                
                sample = {
                    "__key__": f"sample_{global_index:09d}",
                    "tokens.npy": token_array  
                }
                
                sink.write(sample)
                global_index += 1
                
        # Write checkpoint after finishing the entire Parquet file
        with open(checkpoint_file, "w") as f:
            f.write(f"{file_idx},{global_index}")

print(f"Sharding complete! Total documents processed: {global_index}")

