"""Shared helpers for GRPO trainers (memory-bounded token logprobs)."""
import torch
import torch.nn.functional as F


def completion_logprobs(model, ids, comp_len, chunk=32):
    """ids: [1, L]; last comp_len tokens are generated. Returns [1, comp_len] logprobs (float32).

    Uses logits_to_keep so the LM head only runs on the completion span, and computes
    log-softmax in chunks to avoid a [1, T, V] float tensor.
    """
    T = comp_len
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=T + 1, use_cache=False).logits
    tgt = ids[:, -T:]
    outs = []
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        seg = logits[:, a:b, :].float()
        lp = seg.gather(-1, tgt[:, a:b].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(seg, dim=-1)
        outs.append(lp)
    return torch.cat(outs, dim=1)


def span_logprobs(model, ids, start, length, chunk=128):
    """Logprobs for positions [start, start+length) predicting tokens [start+1, start+length+1)."""
    T = length
    total = ids.shape[1]
    # keep only logits for the window we need: positions start..start+T
    keep = total - start
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=keep, use_cache=False).logits
    tgt = ids[:, start + 1:start + T + 1]
    outs = []
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        seg = logits[:, a:b, :].float()
        lp = seg.gather(-1, tgt[:, a:b].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(seg, dim=-1)
        outs.append(lp)
    return torch.cat(outs, dim=1)
