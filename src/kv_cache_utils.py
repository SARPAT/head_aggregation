"""KV cache build/access helpers for Qwen3-8B (transformers DynamicCache API)."""
import torch


def build_body_cache(model, tok, body_text, device="cuda:0"):
    """Run body text through the model, return (past_key_values, seq_len)."""
    ids = tok(body_text, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model(**ids, use_cache=True)
    return out.past_key_values, ids["input_ids"].shape[1]


def cache_layer_kv(cache, layer_idx):
    """Return (keys, values) for a layer: shape (batch, kv_heads, seq_len, head_dim)."""
    layer = cache.layers[layer_idx]
    return layer.keys, layer.values
