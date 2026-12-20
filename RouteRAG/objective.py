"""RouteRAG GRPO objective adapted to streaming single-device updates."""
import torch
from torch.utils.checkpoint import checkpoint


def advantages(rewards):
    x = torch.as_tensor(rewards, dtype=torch.float32)
    return torch.cat([(group - group.mean()) / (group.std() + 1e-6) for group in x])


def token_stats(logits, targets):
    logp = logits.float().log_softmax(-1)
    return logp.gather(1, targets[:, None]).flatten(), -(logp.exp() * logp).sum(-1)


def policy_stats(logits, targets):
    # Recompute the vocabulary-sized intermediate arrays during backward.
    parts = [checkpoint(token_stats, x, y, use_reentrant=False)
             for x, y in zip(logits.split(32), targets.split(32))]
    return tuple(torch.cat(group) for group in zip(*parts))


def token_loss(new, entropy, old, ref, advantage):
    ratio = (new - old).exp()
    pg = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
    delta = ref - new
    kl = (delta.exp() - delta - 1).clamp(-10, 10)
    return pg - .001 * entropy + .001 * kl


def denominators(window):
    # Upstream microbatch = 32 trajectories across four ranks. Average
    # generated tokens within each local microbatch, then average microbatches.
    groups = [window[i:i+8] for i in range(0, len(window), 8)]
    for group in groups:
        count = sum(len(t['action_ids']) for s in group for t in s['turns'])
        if not count:
            raise ValueError('No generated tokens in update microbatch')
        yield from [count * len(groups)] * len(group)


def warmup(optimizer, batches):
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., step / batches))
