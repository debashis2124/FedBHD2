import copy
import math
import numpy as np
import torch

from .utils import (
    flatten_state, state_weighted_sum, cosine_states,
    softmax_np, state_add, state_scale, state_sub, l2_state,
)
from .metrics import mean_loss, prediction_distribution, accuracy_only
from .data import js_divergence


def fedavg(updates, sizes):
    w = np.asarray(sizes, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    return state_weighted_sum(updates, w), w


def coordinate_median(updates):
    out = {}
    for k in updates[0]:
        stacked = torch.stack([u[k] for u in updates], dim=0)
        out[k] = torch.median(stacked, dim=0).values
    return out, np.repeat(1.0 / len(updates), len(updates))


def trimmed_mean(updates, trim_ratio=0.2):
    n = len(updates)
    b = int(math.floor(trim_ratio * n))
    if 2 * b >= n:
        raise ValueError("trim_ratio too large")
    out = {}
    for k in updates[0]:
        stacked = torch.stack([u[k] for u in updates], dim=0)
        sorted_vals, _ = torch.sort(stacked, dim=0)
        out[k] = sorted_vals[b:n-b].mean(dim=0)
    return out, np.repeat(1.0 / n, n)


def multi_krum(updates, f=2, m=None):
    """Select m lowest Krum-score updates and average them. Requires n > 2f+2."""
    n = len(updates)
    if n <= 2 * f + 2:
        raise ValueError(f"Multi-Krum requires n > 2f+2, got n={n}, f={f}")
    vecs = torch.stack([flatten_state(u) for u in updates])
    dist = torch.cdist(vecs, vecs, p=2).pow(2)
    nb_count = n - f - 2
    scores = []
    for i in range(n):
        d = torch.cat([dist[i, :i], dist[i, i+1:]])
        smallest = torch.topk(d, k=nb_count, largest=False).values
        scores.append(float(smallest.sum().item()))
    if m is None:
        m = n - f
    chosen = np.argsort(scores)[:m]
    weights = np.zeros(n, dtype=np.float64)
    weights[chosen] = 1.0 / len(chosen)
    agg = state_weighted_sum([updates[i] for i in chosen], np.repeat(1.0/len(chosen), len(chosen)))
    return agg, weights


def _candidate_model(global_model, global_state, update):
    candidate = copy.deepcopy(global_model)
    candidate.load_state_dict(state_add(global_state, update))
    return candidate


def _candidate_loss(global_model, global_state, update, public_loader, device):
    candidate = _candidate_model(global_model, global_state, update)
    return mean_loss(candidate, public_loader, device)


def _candidate_accuracy(global_model, global_state, update, public_loader, device):
    candidate = _candidate_model(global_model, global_state, update)
    return accuracy_only(candidate, public_loader, device)


def _candidate_metrics(global_model, global_state, update, public_loader, device,
                       base_loss, global_pred_dist):
    candidate = _candidate_model(global_model, global_state, update)
    candidate_loss = mean_loss(candidate, public_loader, device)
    candidate_dist = prediction_distribution(candidate, public_loader, device)
    improvement = base_loss - candidate_loss
    novelty = js_divergence(candidate_dist, global_pred_dist)
    return improvement, novelty


def _state_dot(a, b):
    total = 0.0
    for k in a:
        total += float((a[k].float() * b[k].float()).sum().item())
    return total


def _state_add2(a, b):
    return {k: a[k] + b[k] for k in a}


def _state_zero_like(a):
    return {k: torch.zeros_like(v) for k, v in a.items()}


def _sigmoid_scalar(x):
    x = float(np.clip(x, -40.0, 40.0))
    return 1.0 / (1.0 + math.exp(-x))


# -----------------------------------------------------------------------------
# Proposed FedBHD2
# -----------------------------------------------------------------------------
def fedbhd2_aggregate(global_model, global_state, updates, public_loader, device,
                      prev_updates=None, prev_utilities=None, utility_ema=0.75,
                      contrib_scale=4.0, novelty_scale=0.75, align_scale=0.75,
                      harm_scale=2.0, instability_scale=0.5, temperature=0.5):
    """FedBHD2 research prototype: beneficial-harmful deviation decomposition.

    Each client update u_i is decomposed relative to a robust coordinate-median
    reference r into a parallel component and an orthogonal/residual component.
    The component opposed to r is assigned to the harmful part. The residual is
    split between beneficial/harmful parts by a gate derived from validation
    contribution, prediction novelty and temporal stability. This gives an exact
    vector decomposition u_i = B_i + H_i. Only B_i is aggregated, using a
    temporally regularized utility weight.

    This is the proposed method under investigation; it is not a reproduction of
    a published algorithm.
    """
    base_loss = mean_loss(global_model, public_loader, device)
    global_pred_dist = prediction_distribution(global_model, public_loader, device)
    ref_update, _ = coordinate_median(updates)
    ref_norm2 = max(_state_dot(ref_update, ref_update), 1e-12)

    rows, utilities, beneficial_updates = [], [], []
    rho = float(np.clip(utility_ema, 0.0, 0.999))

    for i, upd in enumerate(updates):
        contribution, novelty = _candidate_metrics(
            global_model, global_state, upd, public_loader, device,
            base_loss, global_pred_dist,
        )
        cos_ref = cosine_states(upd, ref_update)
        alpha = _state_dot(upd, ref_update) / ref_norm2
        parallel = state_scale(ref_update, alpha)
        residual = state_sub(upd, parallel)

        positive_parallel = state_scale(ref_update, max(alpha, 0.0))
        negative_parallel = state_scale(ref_update, min(alpha, 0.0))

        instability = 0.0
        if prev_updates is not None and prev_updates[i] is not None:
            instability = max(0.0, 1.0 - cosine_states(upd, prev_updates[i]))

        benefit_evidence = (
            contrib_scale * contribution
            + novelty_scale * novelty
            + align_scale * max(cos_ref, 0.0)
        )
        harm_evidence = (
            harm_scale * max(-contribution, 0.0)
            + harm_scale * max(-cos_ref, 0.0)
            + instability_scale * instability
        )
        residual_gate = _sigmoid_scalar(benefit_evidence - harm_evidence)

        beneficial_residual = state_scale(residual, residual_gate)
        harmful_residual = state_scale(residual, 1.0 - residual_gate)
        beneficial = _state_add2(positive_parallel, beneficial_residual)
        harmful = _state_add2(negative_parallel, harmful_residual)

        bnorm = l2_state(beneficial)
        hnorm = l2_state(harmful)
        decomposition_margin = math.log((bnorm + 1e-9) / (hnorm + 1e-9))
        raw_utility = benefit_evidence - harm_evidence + 0.25 * decomposition_margin

        prev_u = None if prev_utilities is None else prev_utilities[i]
        if prev_u is None or not np.isfinite(prev_u) or rho <= 0:
            utility = raw_utility
        else:
            utility = rho * float(prev_u) + (1.0 - rho) * raw_utility

        beneficial_updates.append(beneficial)
        utilities.append(utility)
        rows.append({
            "client_id": i,
            "contribution": float(contribution),
            "novelty": float(novelty),
            "cosine_to_robust_reference": float(cos_ref),
            "projection_coefficient": float(alpha),
            "temporal_instability": float(instability),
            "benefit_evidence": float(benefit_evidence),
            "harm_evidence": float(harm_evidence),
            "residual_beneficial_gate": float(residual_gate),
            "beneficial_component_norm": float(bnorm),
            "harmful_component_norm": float(hnorm),
            "decomposition_margin": float(decomposition_margin),
            "raw_utility": float(raw_utility),
            "utility": float(utility),
        })

    weights = softmax_np(utilities, temperature=temperature)
    agg = state_weighted_sum(beneficial_updates, weights)
    for row, w in zip(rows, weights):
        row["aggregation_weight"] = float(w)
    return agg, weights, rows


# -----------------------------------------------------------------------------
# MeritFed: paper-aligned zero-order validation-loss optimization over simplex
# -----------------------------------------------------------------------------
def meritfed_aggregate(global_model, global_state, updates, public_loader, device,
                       md_iters=5, md_lr=0.1, zo_mu=0.05, seed=42):
    n = len(updates)
    if n == 1:
        return updates[0], np.ones(1), [{"client_id": 0, "aggregation_weight": 1.0}]

    rng = np.random.default_rng(seed)
    logits = np.zeros(n, dtype=np.float64)

    def objective(z):
        w = softmax_np(z, temperature=1.0)
        agg = state_weighted_sum(updates, w)
        return _candidate_loss(global_model, global_state, agg, public_loader, device)

    for _ in range(max(1, int(md_iters))):
        direction = rng.normal(size=n)
        direction -= direction.mean()
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            continue
        direction /= norm
        fp = objective(logits + zo_mu * direction)
        fm = objective(logits - zo_mu * direction)
        grad_est = ((fp - fm) / max(2.0 * zo_mu, 1e-12)) * direction
        logits -= float(md_lr) * grad_est

    weights = softmax_np(logits, temperature=1.0)
    agg = state_weighted_sum(updates, weights)
    rows = [{"client_id": i, "merit_logit": float(logits[i]), "aggregation_weight": float(weights[i])}
            for i in range(n)]
    return agg, weights, rows


# -----------------------------------------------------------------------------
# FLAURA: independent paper-aligned implementation
# -----------------------------------------------------------------------------
def _find_final_linear(model):
    if hasattr(model, "fc2") and isinstance(model.fc2, torch.nn.Linear):
        return model.fc2
    if hasattr(model, "fc") and isinstance(model.fc, torch.nn.Linear):
        return model.fc
    # Fallback: final Linear module in traversal order.
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    if not linears:
        raise RuntimeError("Could not locate a final linear layer for penultimate representations")
    return linears[-1]


@torch.no_grad()
def _penultimate_features(model, loader, device, max_samples=64):
    model.eval()
    target = _find_final_linear(model)
    captured = []

    def hook(_module, inputs):
        x = inputs[0].detach().float().cpu()
        captured.append(x)

    handle = target.register_forward_pre_hook(hook)
    seen = 0
    try:
        for x, _ in loader:
            if seen >= max_samples:
                break
            x = x.to(device)
            _ = model(x)
            seen += x.shape[0]
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Auxiliary loader yielded no penultimate representations")
    z = torch.cat(captured, dim=0)[:max_samples].numpy()
    if z.ndim > 2:
        z = z.reshape(z.shape[0], -1)
    return z.astype(np.float64, copy=False)


def _geometric_median(points, max_iter=64, eps=1e-6):
    x = np.mean(points, axis=0)
    for _ in range(max_iter):
        d = np.linalg.norm(points - x[None, :], axis=1)
        if np.any(d < eps):
            return points[np.argmin(d)]
        w = 1.0 / np.maximum(d, eps)
        x_new = np.sum(points * w[:, None], axis=0) / np.sum(w)
        if np.linalg.norm(x_new - x) < eps:
            return x_new
        x = x_new
    return x


def _rff_mmd_means(feature_sets, rff_dim=64, seed=42):
    pooled = np.concatenate(feature_sets, axis=0)
    rng = np.random.default_rng(seed)
    # Robust bandwidth from a capped pooled sample.
    cap = pooled[rng.choice(len(pooled), size=min(256, len(pooled)), replace=False)]
    if len(cap) > 1:
        d2 = np.sum((cap[:, None, :] - cap[None, :, :]) ** 2, axis=2)
        tri = d2[np.triu_indices_from(d2, k=1)]
        sigma2 = float(np.median(tri[tri > 0])) if np.any(tri > 0) else 1.0
    else:
        sigma2 = 1.0
    sigma2 = max(sigma2, 1e-8)
    d = pooled.shape[1]
    W = rng.normal(0.0, 1.0 / math.sqrt(sigma2), size=(d, rff_dim))
    b = rng.uniform(0.0, 2.0 * math.pi, size=(rff_dim,))
    scale = math.sqrt(2.0 / rff_dim)
    means = []
    for X in feature_sets:
        Z = scale * np.cos(X @ W + b)
        means.append(Z.mean(axis=0))
    means = np.stack(means, axis=0)
    diff = means[:, None, :] - means[None, :, :]
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=2), 0.0))


def _knee_neighbor_count(sorted_dist):
    m = len(sorted_dist)
    if m <= 2:
        return m
    y = np.asarray(sorted_dist, dtype=np.float64)
    yr = y.max() - y.min()
    if yr < 1e-12:
        return max(1, m // 2)
    yn = (y - y.min()) / yr
    x = np.linspace(0.0, 1.0, m)
    # Distance from the chord joining the first and last point; a robust elbow proxy.
    chord = yn[0] + (yn[-1] - yn[0]) * x
    curvature = chord - yn
    k = int(np.argmax(np.abs(curvature))) + 1
    return int(np.clip(k, 1, m))


def _adaptive_trust_threshold(trust):
    t = np.sort(np.asarray(trust, dtype=np.float64))
    if len(t) <= 2:
        return float(t.min() - 1e-12)
    gaps = np.diff(t)
    k = int(np.argmax(gaps))
    # Only split if the largest gap is meaningful relative to the trust spread.
    spread = max(t[-1] - t[0], 1e-12)
    if gaps[k] < 0.10 * spread:
        med = np.median(t)
        mad = np.median(np.abs(t - med)) + 1e-12
        return float(max(t.min() - 1e-12, med - 1.5 * mad))
    return float(0.5 * (t[k] + t[k + 1]))


def flaura_aggregate(global_model, global_state, updates, public_loader, device,
                     aux_samples=64, rff_dim=64, seed=42):
    feature_sets = []
    for upd in updates:
        candidate = _candidate_model(global_model, global_state, upd).to(device)
        feature_sets.append(_penultimate_features(candidate, public_loader, device, max_samples=aux_samples))

    means = np.stack([x.mean(axis=0) for x in feature_sets], axis=0)
    center = _geometric_median(means)
    gd = np.linalg.norm(means - center[None, :], axis=1)
    gscale = max(float(np.median(gd[gd > 0])) if np.any(gd > 0) else 1.0, 1e-8)
    global_trust = np.exp(-gd / gscale)

    mmd = _rff_mmd_means(feature_sets, rff_dim=rff_dim, seed=seed)
    off = mmd[~np.eye(len(updates), dtype=bool)]
    lscale = max(float(np.median(off[off > 0])) if np.any(off > 0) else 1.0, 1e-8)
    local_trust = []
    neigh_counts = []
    for i in range(len(updates)):
        d = np.sort(np.delete(mmd[i], i))
        k = _knee_neighbor_count(d)
        neigh_counts.append(k)
        local_trust.append(math.exp(-float(np.mean(d[:k])) / lscale) if len(d) else 1.0)
    local_trust = np.asarray(local_trust, dtype=np.float64)
    trust = np.sqrt(np.maximum(global_trust * local_trust, 0.0))
    threshold = _adaptive_trust_threshold(trust)
    retained = trust >= threshold
    if retained.sum() < max(2, int(math.ceil(0.25 * len(updates)))):
        order = np.argsort(trust)[::-1]
        retained[:] = False
        retained[order[:max(2, len(updates)//2)]] = True

    weights = np.where(retained, trust, 0.0)
    if weights.sum() <= 1e-12:
        weights = retained.astype(np.float64)
    weights /= weights.sum()
    agg = state_weighted_sum(updates, weights)
    rows = []
    for i in range(len(updates)):
        rows.append({
            "client_id": i,
            "global_trust": float(global_trust[i]),
            "local_trust": float(local_trust[i]),
            "composite_trust": float(trust[i]),
            "trust_threshold": float(threshold),
            "retained": int(retained[i]),
            "neighbor_count": int(neigh_counts[i]),
            "aggregation_weight": float(weights[i]),
        })
    return agg, weights, rows


# -----------------------------------------------------------------------------
# Shared Monte-Carlo Shapley utility for FedSSV / FedVSA
# -----------------------------------------------------------------------------
def monte_carlo_shapley(global_model, global_state, updates, public_loader, device,
                        permutations=10, seed=42):
    n = len(updates)
    rng = np.random.default_rng(seed)
    sv = np.zeros(n, dtype=np.float64)
    base_acc = accuracy_only(global_model, public_loader, device)
    perms = max(1, int(permutations))

    for _ in range(perms):
        perm = rng.permutation(n)
        coalition = []
        prev_utility = base_acc
        for idx in perm:
            coalition.append(int(idx))
            w = np.repeat(1.0 / len(coalition), len(coalition))
            agg = state_weighted_sum([updates[j] for j in coalition], w)
            utility = _candidate_accuracy(global_model, global_state, agg, public_loader, device)
            sv[idx] += utility - prev_utility
            prev_utility = utility
    return sv / perms


def fedssv_aggregate(global_model, global_state, updates, public_loader, device,
                     permutations=10, penalization_k=1000.0,
                     negative_threshold=-0.01, seed=42):
    sv = monte_carlo_shapley(
        global_model, global_state, updates, public_loader, device,
        permutations=permutations, seed=seed,
    )
    rep = np.empty_like(sv)
    for i, value in enumerate(sv):
        exponent = value * penalization_k if value < negative_threshold else value
        rep[i] = math.exp(float(np.clip(exponent, -50.0, 50.0)))
    weights = rep / max(rep.sum(), 1e-12)
    agg = state_weighted_sum(updates, weights)
    rows = [{
        "client_id": i,
        "shapley_value": float(sv[i]),
        "reputation": float(rep[i]),
        "penalized": int(sv[i] < negative_threshold),
        "aggregation_weight": float(weights[i]),
    } for i in range(len(updates))]
    return agg, weights, rows


# -----------------------------------------------------------------------------
# FedVSA: independent paper-aligned implementation for partial participation
# -----------------------------------------------------------------------------
def fedvsa_aggregate(global_model, global_state, updates, public_loader, device,
                     inference_losses, previous_mean_inference_loss=None,
                     temperature=1.0, anomaly_relative_threshold=0.05,
                     shapley_permutations=5, seed=42):
    losses = np.asarray(inference_losses, dtype=np.float64)
    if len(losses) != len(updates):
        raise ValueError("FedVSA inference_losses must align with updates")

    # Value-sensitive aggregation: larger inference loss receives more attention.
    value_weights = softmax_np(losses, temperature=max(temperature, 1e-6))
    mean_loss_now = float(np.mean(losses))
    anomaly = False
    if previous_mean_inference_loss is not None and np.isfinite(previous_mean_inference_loss):
        baseline = max(abs(float(previous_mean_inference_loss)), 1e-8)
        rel = (mean_loss_now - float(previous_mean_inference_loss)) / baseline
        anomaly = rel > float(anomaly_relative_threshold)
    else:
        rel = np.nan

    shapley = np.full(len(updates), np.nan, dtype=np.float64)
    weights = value_weights.copy()
    if anomaly:
        shapley = monte_carlo_shapley(
            global_model, global_state, updates, public_loader, device,
            permutations=shapley_permutations, seed=seed,
        )
        keep = shapley >= 0.0
        if keep.sum() == 0:
            keep[np.argmax(shapley)] = True
        weights = np.where(keep, value_weights, 0.0)
        weights /= max(weights.sum(), 1e-12)

    agg = state_weighted_sum(updates, weights)
    rows = []
    for i in range(len(updates)):
        rows.append({
            "client_id": i,
            "inference_loss": float(losses[i]),
            "mean_inference_loss": mean_loss_now,
            "previous_mean_inference_loss": float(previous_mean_inference_loss) if previous_mean_inference_loss is not None else np.nan,
            "relative_mean_loss_change": float(rel) if np.isfinite(rel) else np.nan,
            "anomaly_triggered": int(anomaly),
            "shapley_value": float(shapley[i]) if np.isfinite(shapley[i]) else np.nan,
            "aggregation_weight": float(weights[i]),
        })
    return agg, weights, rows, mean_loss_now
