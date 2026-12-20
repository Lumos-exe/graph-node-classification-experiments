"""Generated-token GRPO terms with bounded intermediate memory."""
import torch
from torch.utils.checkpoint import checkpoint


def advantages(rewards):
    x = torch.as_tensor(rewards, dtype=torch.float32)
    if x.ndim != 2 or x.size(1) < 2:
        raise ValueError('GRPO needs at least two samples per question')
    return ((x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)).numpy()


def schedule(optimizer, total_batches):
    warmup = max(1, int(total_batches * .285))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda b: min(1., b / warmup))


def _stats(logits, targets):
    dist = logits.float().log_softmax(-1)
    selected = dist.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return selected, -(dist.exp() * dist).sum(-1)


def completion_stats(model, ids, length, entropy=False, chunk=32):
    if not 0 < length < ids.size(1):
        raise ValueError('Expected a nonempty prefix and completion')
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   logits_to_keep=length + 1, use_cache=False).logits[:, :-1]
    targets = ids[:, -length:]
    scores, entropies = [], []
    for x, y in zip(logits.split(chunk, 1), targets.split(chunk, 1), strict=True):
        if entropy:
            lp, h = checkpoint(_stats, x, y, use_reentrant=False)
            entropies.append(h)
        else:
            lp = x.float().log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        scores.append(lp)
    return torch.cat(scores, 1), torch.cat(entropies, 1) if entropy else None


def denominators(states):
    # The reference splits 64 trajectories over eight ranks. Equal weight per microbatch.
    groups = [states[i:i+8] for i in range(0, len(states), 8)]
    for group in groups:
        tokens = sum(len(t['ids']) for s in group for t in s['turns'])
        if not tokens:
            raise ValueError('Empty generation microbatch')
        yield from [tokens * len(groups)] * len(group)


def token_loss(new, old, ref, entropy, advantage, clip, kl):
    ratio = (new - old).exp()
    pg = -torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage)
    delta = ref - new
    return pg + kl * (delta.exp() - delta - 1).clamp(-10, 10) - .001 * entropy
