"""
This is a transformer forward pass.
Shape legend used in the comments:
  b        = batch size
  T        = num_tokens (sequence length)
  d        = emb_dim
  h        = n_heads
  hd       = head_dim = d // h
  V        = vocab_size
"""

import torch
from torch import nn

MODEL_CONFIGS = {
    "vocab_size" : 50257,
    "context_length" : 1024,
    "emb_dim" : 768,
    "n_heads" : 12,
    "n_layers" : 12,
    "drop_rate" : 0.1,
    "qkv_bias" : False
} # GPT-2


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))  # (d, )
        self.shift = nn.Parameter(torch.zeros(emb_dim)) # (d, )
    
    def forward(self, x):
        # shape of x: (b, T, d)
        mean = x.mean(dim=-1, keepdim=True) # (b, T, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False) # (b, T, 1)
        norm_x = (x - mean) / torch.sqrt(var + self.eps) # (b, T, d)

        return self.scale * norm_x + self.shift # (b, T, d)


class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x retains shape
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(config["emb_dim"], 4 * config["emb_dim"]), # project from d to 4d
            GELU(),
            nn.Linear(4 * config["emb_dim"], config["emb_dim"])  # contract from 4d to d
        )

    def forward(self, x):
        # x: (b, T, d)
        return self.layers(x) # (b, T, d)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length,
                 dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length),
                       diagonal=1)
        )

    def forward(self, x):
        # x: (b, T, d)
        b, num_tokens, _d_in = x.shape

        # build query key value
        keys = self.W_key(x) # (b, T, d)
        queries = self.W_query(x) # (b, T, d)
        values = self.W_value(x) # (b, T, d)

        # split into heads
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim) # (b, T, h, hd)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim) # (b, T, h, hd)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim) # (b, T, h, hd)

        # move heads to next batch
        keys = keys.transpose(1, 2) # (b, h, T, hd)
        queries = queries.transpose(1, 2) # (b, h, T, hd)
        values = values.transpose(1, 2) # (b, h, T, hd)

        # attention score calc
        attn_scores = queries @ keys.transpose(2, 3) # (b, h, T, hd) @ (b, h, hd, T) = (b, h, T, T)
        
        # causal mask
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]   # (T, T)
        attn_scores.masked_fill_(mask_bool, -torch.inf) # (b, h, T, T)
        
        # scaled softmax
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights) # (b, h, T, T)

        # calculate context vector
        context_vec = attn_weights @ values # (b, h, T, T) @ (b, h, T, hd) = (b, h, T, hd)
        context_vec = context_vec.transpose(1, 2) # (b, T, h, hd)
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        ) # (b, T, h * hd) = (b, T, d)
        
        # output projection
        context_vec = self.out_proj(context_vec) # (b, T, d)
        
        return context_vec


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=config["emb_dim"],
            d_out=config["emb_dim"],
            context_length=config["context_length"],
            dropout=config["drop_rate"],
            num_heads=config["n_heads"],
            qkv_bias=config["qkv_bias"]
        )
        self.ff = FeedForward(config)
        self.norm1 = LayerNorm(config["emb_dim"])
        self.norm2 = LayerNorm(config["emb_dim"])
        self.drop_shortcut = nn.Dropout(config["drop_rate"])

    def forward(self, x):
        # x: (b, T, d)
        residual = x
        x = self.norm1(x) # (b, T, d)
        x = self.att(x) # (b, T, d)
        x = self.drop_shortcut(x) # (b, T, d)
        x = x + residual

        residual = x
        x = self.norm2(x) # (b, T, d)
        x = self.ff(x) # (b, T, d)
        x = self.drop_shortcut(x)
        x = x + residual # (b, T, d)

        return x

# GPT model
class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(config["vocab_size"], config["emb_dim"]) # (V, d)
        self.pos_emb = nn.Embedding(config["context_size"], config["emb_dim"]) # (T, d), context window
        self.drop_emb = nn.Dropout(config["drop_rate"])

        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config["n_layers"])]
        )

        self.final_norm = LayerNorm(config["emb_dim"])
        self.out_head = nn.Linear(
            config["emb_dim"], config["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        _batch_size, seq_length = in_idx.shape # (b, T) tok ids
        tok_embeds = self.tok_emb(in_idx) # (b, T, d)
        pos_embeds = self.pos_emb(
            torch.arange(seq_length, device=in_idx.device)
        ) # (T, d)

        x = tok_embeds + pos_embeds # (b, T, d)
        x = self.drop_emb(x)
        # dims as in Transformer Block, Multihead Attention classes
        for block in self.trf_blocks:
            x = block(x)
        x = self.final_norm(x) # (b, T, d)
        logits = self.out_head(x) # (b, T, d) @ (d, V) = (b, T, V)

        return logits
