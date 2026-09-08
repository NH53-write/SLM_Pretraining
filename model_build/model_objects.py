import torch.nn as nn
import torch
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F


# RMS Norm
# https://www.ceramic.ai/blog/revisiting-layernorm
# https://machinelearningmastery.com/layernorm-and-rms-norm-in-transformer-models/
# https://2020machinelearning.medium.com/deep-dive-into-deep-learning-layers-rmsnorm-and-batch-normalization-b2423552be9f

class RMSNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
    
    def forward(self, x):
        # Calculate the mean of the squared values along the embedding dimension
        # keepdim=True ensures the tensor shape is (batch, seq_len, 1) for proper broadcasting
        mean_squared = x.pow(2).mean(dim=-1, keepdim=True)

        # Calculate the RMS and normalize
        # rsqrt calculates the reciprocal of the square root for each element in a tensor
        norm_x = x * torch.rsqrt(mean_squared + self.eps)

        return self.scale * norm_x


class FeedForward(nn.Module):
    def __init__(self, cfg, ffn_bias:bool=False):
        super().__init__()

        # Calculate hidden dim once and cast to integer
        hidden_dim = int(8 * cfg["emb_dim"] / 3)

        self.w_gate = nn.Linear(cfg["emb_dim"], hidden_dim, bias = ffn_bias)
        self.w_up = nn.Linear(cfg["emb_dim"], hidden_dim, bias = ffn_bias)
        self.w_down = nn.Linear(hidden_dim, cfg["emb_dim"], bias = ffn_bias)
        self.w_down.is_residual_proj = True  # Tag for residual scaling

    def forward(self, x):
        x_gate = self.w_gate(x)
        x_gate_swish = nn.functional.silu(x_gate)           # SiLU does z/(1+e^(-z)) or z*sigmoid(z); SiLU stands for Sigmoid Linear Unit
        x_up = self.w_up(x)

        # The standard * operator does the same thing that torch.mul does
        return self.w_down(torch.mul(x_gate_swish, x_up))


def rotate_half(x):
    # Splitting into two tensors along the last dimension
    x1, x2 = x.chunk(2, dim=-1)

    # Negating the second half and putting it in front of the first half
    return torch.cat([-x2, x1], dim=-1)


# Details in Ch 3 - 4_Multi...ipynb and Ch 3 - 3_Causal...ipynb
# view, transpose, shape, and stride
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out,
                context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads          # Reduces the projection dim to match the desired output dim
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out, bias=False)         # Uses a Linear layer to combine head outputs; bias=True is the default
        self.out_proj.is_residual_proj = True           # Tag for residual scaling
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

        # Compute positions and dim indices for the MAXIMUM possible context length
        positions = torch.arange(context_length).float()
        dim_indices = torch.arange(0, self.head_dim, 2).float()     # Stepping by 2, as the dimensions are paired
    
        # Compute frequencies and the full outer-product matrix of angles
        frequencies = 10000.0 ** -(dim_indices / self.head_dim)          # Results in a vector of size head_dim // 2
        angles = torch.outer(positions, frequencies)        # Shape: [num_tokens, head_dim // 2]

        # Duplicating the angles so every feature pair shares the same angle
        # By concatenating the matrix to itself, we get a matrix of size: num_tokens x head_dim
        angles_full = torch.cat([angles, angles], dim=-1)
    
        # Calculating sine and cosine
        cos_cached = torch.cos(angles_full)
        sin_cached = torch.sin(angles_full)

        # Registering the below variables as buffers ensures that they're not trainable and they are moved to the GPU when model.to('cuda') is called
        self.register_buffer("cos_cached", cos_cached)
        self.register_buffer("sin_cached", sin_cached)

    
    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)            # Tensor shape: [b, num_tokens, d_out]
        queries = self.W_query(x)
        values = self.W_value(x)
        
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        
        keys = keys.transpose(1, 2)     # Transposes from shape (b, num_tokens, num_heads, head_dim) to (b, num_heads, num_tokens, head_dim)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Fetching the cosine and sine values
        cos = self.cos_cached[:num_tokens, :]       # Shape: [num_tokens, head_dim]
        sin = self.sin_cached[:num_tokens, :]       # Shape: [num_tokens, head_dim]

        # Apply the rotation (using the values cached in the register buffer makes the below calculation faster)
        queries = (queries * cos) + (rotate_half(queries) * sin)
        keys = (keys * cos) + (rotate_half(keys) * sin)
        
        # # Calculating attention scores
        # attn_scores = queries @ keys.transpose(2, 3)
        # mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        # attn_scores.masked_fill_(mask_bool, -torch.inf)        

        # # Scaled dot-product attention to get attention 'weights'
        # attn_weights = torch.softmax(
        #     attn_scores / keys.shape[-1]**0.5, dim=-1)
        # attn_weights = self.dropout(attn_weights)

        # Replaces manual attention matrix + masking + softmax with FlashAttention/SDPA
        context_vec = F.scaled_dot_product_attention(
            queries, 
            keys, 
            values, 
            is_causal=True, 
            dropout_p=self.dropout.p if self.training else 0.0
        )

        # context_vec = (attn_weights @ values).transpose(1, 2)    # output dim: (b, num_tokens, num_heads, head_dim)
        context_vec = context_vec.transpose(1, 2)
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )
        context_vec = self.out_proj(context_vec)         # Adds an optional linear projection
        
        return context_vec


# Details in Ch 4 - 4_Transf...ipynb
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"])
        self.norm2 = RMSNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)         # Output dims: (b, num_tokens, d_in)          Note that emd_dim = d_in = d_out
        x = self.att(x)           # Output dims: (b, num_tokens, d_out)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x                    # Output dims: (b, num_tokens, d_out)


# Details in Ch 4 - 4_Transf...ipynb and Ch 4 - 5_Gen...ipynb
# gradients and backprop
class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        
        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )
    
    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape      # in_idx is a batch of input text
        tok_embeds = self.tok_emb(in_idx)       # PyTorch looks up the emb_dim vector for every single token in this batch
        
        x = tok_embeds
        x = self.drop_emb(x)
        # x = self.trf_blocks(x)           # Output dims: (b, num_tokens, d_out)
        
        # Pass each block through activation checkpointing during training (gradient checkpointing)
        for block in self.trf_blocks:
            if self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        
        x = self.final_norm(x)           # same dims as above
        logits = self.out_head(x)         # Output dims: (b, num_tokens, vocab_size)
        return logits
