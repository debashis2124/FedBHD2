\
import copy
import random
import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clone_state_dict(state):
    return {k: v.detach().clone() for k, v in state.items()}


def state_sub(a, b):
    return {k: a[k] - b[k] for k in a}


def state_add(base, update, scale=1.0):
    return {k: base[k] + scale * update[k] for k in base}


def state_scale(update, s):
    return {k: v * s for k, v in update.items()}


def state_weighted_sum(updates, weights):
    out = {k: torch.zeros_like(updates[0][k]) for k in updates[0]}
    for upd, w in zip(updates, weights):
        for k in out:
            out[k] += upd[k] * float(w)
    return out


def flatten_state(update):
    chunks = [v.detach().reshape(-1).float().cpu() for v in update.values()]
    return torch.cat(chunks) if chunks else torch.empty(0)


def cosine_states(a, b, eps=1e-12):
    va = flatten_state(a)
    vb = flatten_state(b)
    denom = (va.norm() * vb.norm()).item()
    if denom < eps:
        return 0.0
    return float(torch.dot(va, vb).item() / denom)


def l2_state(a):
    return float(flatten_state(a).norm().item())


def softmax_np(x, temperature=1.0):
    x = np.asarray(x, dtype=np.float64) / max(float(temperature), 1e-8)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)
