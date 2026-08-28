"""Ground-truth KV-deviation and Sparse-Q scoring for one VT sample.

Verified: causal-masked Sparse-Q, GQA-aware, matches Qwen3Attention's
exact q_norm/k_norm/RoPE recipe (see modeling_qwen3.Qwen3Attention.forward).
"""
import torch, math
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def build_full_and_body_cache(model, tok, prefix, body, suffix, device="cuda:0"):
    pre_ids = tok(prefix, return_tensors="pt", add_special_tokens=True)["input_ids"]
    body_ids = tok(body, return_tensors="pt", add_special_tokens=False)["input_ids"]
    suf_ids = tok(suffix, return_tensors="pt", add_special_tokens=False)["input_ids"]
    n_pre, n_body, n_suf = pre_ids.shape[1], body_ids.shape[1], suf_ids.shape[1]
    full_ids = torch.cat([pre_ids, body_ids, suf_ids], dim=1).to(device)

    with torch.no_grad():
        out_full = model(full_ids, use_cache=True)
    kv_full = out_full.past_key_values

    pos_ids = torch.arange(n_pre, n_pre + n_body, device=device).unsqueeze(0)
    with torch.no_grad():
        out_body = model(body_ids.to(device), position_ids=pos_ids, use_cache=True)
    kv_body = out_body.past_key_values

    return full_ids, kv_full, kv_body, n_pre, n_body, n_suf


def kv_deviation(kv_full, kv_body, layer, n_pre, n_body):
    k_full = kv_full.layers[layer].keys[0, :, n_pre:n_pre+n_body, :]
    k_body = kv_body.layers[layer].keys[0]
    dev = (k_full - k_body).norm(dim=-1).mean(dim=0)  # mean over kv heads -> (n_body,)
    return dev


def sparse_q_scores(model, full_ids, layer, n_pre, n_body, n_suf, device="cuda:0"):
    """Returns (s_max_body, s_mean_body) — causal-masked, GQA-aware Sparse-Q scores."""
    T = full_ids.shape[1]
    captured = {}
    def fn(module, args, kwargs, output):
        captured["hidden_in"] = kwargs["hidden_states"].detach()
        captured["pos_emb"] = kwargs["position_embeddings"]
    h = model.model.layers[layer].self_attn.register_forward_hook(fn, with_kwargs=True)
    with torch.no_grad():
        model(full_ids, use_cache=False)
    h.remove()

    attn_mod = model.model.layers[layer].self_attn
    hs = captured["hidden_in"]
    cos, sin = captured["pos_emb"]
    head_dim = attn_mod.head_dim

    with torch.no_grad():
        q = attn_mod.q_norm(attn_mod.q_proj(hs).view(1, T, -1, head_dim)).transpose(1, 2)
        k = attn_mod.k_norm(attn_mod.k_proj(hs).view(1, T, -1, head_dim)).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        n_q_heads, n_kv_heads = q.shape[1], k.shape[1]
        group = n_q_heads // n_kv_heads
        k_rep = k.repeat_interleave(group, dim=1)

        nr_idx = torch.tensor(
            list(range(0, n_pre)) + list(range(n_pre+n_body, n_pre+n_body+n_suf)),
            device=device
        )
        q_sq = q[:, :, nr_idx, :]

        scale = 1.0 / math.sqrt(head_dim)
        scores = torch.matmul(q_sq, k_rep.transpose(2, 3)) * scale

        key_pos = torch.arange(T, device=device).view(1, 1, 1, T)
        query_pos = nr_idx.view(1, 1, -1, 1)
        mask = key_pos > query_pos
        scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores.float(), dim=-1)
        s_per_head = attn.sum(dim=2)[0]
        s_max = s_per_head.max(dim=0).values
        s_mean = s_per_head.mean(dim=0)

    return s_max[n_pre:n_pre+n_body], s_mean[n_pre:n_pre+n_body]
