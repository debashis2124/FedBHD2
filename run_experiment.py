import argparse
import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from fedbhd2.utils import (
    seed_everything, clone_state_dict, state_sub, state_add,
    l2_state, cosine_states,
)
from fedbhd2.model import build_model
from fedbhd2.data import prepare_federated_data, identify_beneficial_from_histograms, canonical_name
from fedbhd2.attacks import apply_attack
from fedbhd2.metrics import evaluate, MAIN_METRICS, mean_loss
from fedbhd2.aggregators import (
    fedavg, coordinate_median, trimmed_mean, multi_krum,
    fedbhd2_aggregate, meritfed_aggregate, flaura_aggregate,
    fedvsa_aggregate, fedssv_aggregate,
)
from fedbhd2.plotting import plot_round_metrics, plot_communication_metrics, plot_fedbhd2_weights, plot_detection

METHODS = ["FedAvg", "Median", "TrimmedMean", "MultiKrum", "MeritFed", "FLAURA", "FedVSA", "FedSSV", "FedBHD2"]
NETWORK_METADATA_OVERHEAD_BYTES = {
    "FedAvg": 1024,
    "Median": 1536,
    "TrimmedMean": 1536,
    "MultiKrum": 2048,
    "MeritFed": 3072,
    "FLAURA": 6144,
    "FedVSA": 4096,
    "FedSSV": 4096,
    "FedBHD2": 4096,
}


def parse_args():
    p = argparse.ArgumentParser(description="FedBHD2 unified clean/adversarial comparison runner")
    p.add_argument("--dataset", required=True,
                   choices=["mnist", "fashionmnist", "pathmnist", "ciciov2024"])
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--rounds", type=int, default=10)

    # A fixed 100-client underlying population is recommended by matrix_runner.py.
    p.add_argument("--total-clients", type=int, default=100)
    p.add_argument("--clients-per-round", type=int, default=10)
    p.add_argument("--participation-sampling", choices=["uniform", "balanced", "stratified"], default="balanced")

    p.add_argument("--malicious-frac", type=float, default=0.0,
                   help="Fraction of the TOTAL client pool that is malicious, e.g. 0.05")
    p.add_argument("--malicious", type=int, default=None,
                   help="Optional exact malicious count; overrides --malicious-frac")
    p.add_argument("--malicious-selection", choices=["random", "last"], default="random")
    p.add_argument("--beneficial-k", type=int, default=None,
                   help="How many strongly heterogeneous benign clients are tagged for diagnostic BCR. Default: 10%% of pool.")

    p.add_argument("--alpha", type=float, default=0.30)
    p.add_argument("--min-client-samples", type=int, default=20)
    p.add_argument("--public-per-class", type=int, default=20)
    p.add_argument("--public-per-client", type=int, default=2)
    p.add_argument("--ciciov-max-per-class", type=int, default=10000,
                   help="Maximum records used per CICIoV2024 class; 0 uses all records.")
    p.add_argument("--ciciov-test-fraction", type=float, default=0.20)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--test-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="sgd")
    p.add_argument("--max-local-batches", type=int, default=0,
                   help="0 means all local batches. Useful only for optional speed-limited experiments.")

    p.add_argument("--attack", choices=["none", "sign_flip", "scaled_sign_flip", "gaussian", "model_replacement"],
                   default="none")
    p.add_argument("--attack-strength", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--methods", default=",".join(METHODS))

    p.add_argument("--shakespeare-seq-len", type=int, default=80)
    p.add_argument("--shakespeare-embedding-dim", type=int, default=128)
    p.add_argument("--shakespeare-hidden-dim", type=int, default=256)
    p.add_argument("--shakespeare-layers", type=int, default=2)
    p.add_argument("--cifar-arch", choices=["compact_resnet", "resnet18_gn"], default="compact_resnet")

    p.add_argument("--uplink-mbps", type=float, default=80.0)
    p.add_argument("--downlink-mbps", type=float, default=120.0)
    p.add_argument("--base-rtt-ms", type=float, default=25.0)

    # Proposed FedBHD2.
    p.add_argument("--fedbhd2-contrib", type=float, default=4.0)
    p.add_argument("--fedbhd2-novelty", type=float, default=0.75)
    p.add_argument("--fedbhd2-align", type=float, default=0.75)
    p.add_argument("--fedbhd2-harm", type=float, default=2.0)
    p.add_argument("--fedbhd2-instability", type=float, default=0.5)
    p.add_argument("--fedbhd2-temp", type=float, default=0.5)
    p.add_argument("--fedbhd2-utility-ema", type=float, default=0.75)

    # Recent comparison baselines.
    p.add_argument("--meritfed-md-iters", type=int, default=5)
    p.add_argument("--meritfed-md-lr", type=float, default=0.1)
    p.add_argument("--meritfed-zo-mu", type=float, default=0.05)
    p.add_argument("--flaura-aux-samples", type=int, default=64)
    p.add_argument("--flaura-rff-dim", type=int, default=64)
    p.add_argument("--fedvsa-temperature", type=float, default=1.0)
    p.add_argument("--fedvsa-anomaly-rel-threshold", type=float, default=0.05)
    p.add_argument("--fedvsa-shapley-permutations", type=int, default=5)
    p.add_argument("--fedssv-mc-permutations", type=int, default=10)
    p.add_argument("--fedssv-penalization-k", type=float, default=1000.0)
    p.add_argument("--fedssv-negative-threshold", type=float, default=-0.01)
    return p.parse_args()


def choose_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def round_lr(base_lr, round_idx, total_rounds, schedule, min_ratio):
    if schedule == "constant" or total_rounds <= 1:
        return base_lr
    progress = (round_idx - 1) / max(total_rounds - 1, 1)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def train_local(global_model, loader, device, epochs, lr, momentum, optimizer_name,
                weight_decay, max_local_batches=0):
    model = copy.deepcopy(global_model).to(device)
    model.train()
    if optimizer_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    for _ in range(epochs):
        for batch_idx, (x, y) in enumerate(loader):
            if max_local_batches and batch_idx >= max_local_batches:
                break
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
    return clone_state_dict(model.state_dict())


def model_size_bytes(state_dict):
    return int(sum(v.numel() * v.element_size() for v in state_dict.values()))


def communication_profile(method, n_active, model_bytes, previous_cumulative_mb, args):
    metadata = NETWORK_METADATA_OVERHEAD_BYTES.get(method, 1024) * n_active
    upload_bytes = n_active * model_bytes + metadata
    download_bytes = n_active * model_bytes + metadata
    total_bytes = upload_bytes + download_bytes
    total_mb = total_bytes / 1_000_000.0
    up = (upload_bytes * 8) / (max(args.uplink_mbps, 1e-8) * 1_000_000) + args.base_rtt_ms / 1000.0
    down = (download_bytes * 8) / (max(args.downlink_mbps, 1e-8) * 1_000_000) + args.base_rtt_ms / 1000.0
    return {
        "model_size_mb": model_bytes / 1_000_000.0,
        "comm_upload_mb": upload_bytes / 1_000_000.0,
        "comm_download_mb": download_bytes / 1_000_000.0,
        "comm_total_mb": total_mb,
        "comm_cumulative_mb": previous_cumulative_mb + total_mb,
        "uplink_latency_s": up,
        "downlink_latency_s": down,
        "round_trip_latency_s": up + down,
    }


def nested_malicious_ids(total_clients, malicious_count, seed, selection):
    """Return deterministic/nested malicious sets across 5/10/20/30% runs."""
    if malicious_count <= 0:
        return []
    if selection == "last":
        order = np.arange(total_clients - 1, -1, -1)
    else:
        rng = np.random.default_rng(seed + 2026)
        order = rng.permutation(total_clients)
    return sorted(int(x) for x in order[:malicious_count])


def _balanced_malicious_counts(rounds, clients_per_round, malicious_fraction, seed):
    """Distribute requested malicious exposure over rounds without false rounding.

    Example: 10 rounds x 10 active x 5% = exactly five malicious participation
    slots over the whole run, rather than incorrectly forcing one malicious client
    into every round (which would be 10%).
    """
    total_slots = rounds * clients_per_round
    total_mal_slots = int(round(total_slots * malicious_fraction))
    counts = []
    for r in range(rounds):
        a = math.floor((r + 1) * total_mal_slots / rounds)
        b = math.floor(r * total_mal_slots / rounds)
        counts.append(a - b)
    rng = np.random.default_rng(seed + 9191)
    rng.shuffle(counts)
    return counts


def build_participation_schedule(total_clients, clients_per_round, rounds, malicious_ids, mode, seed):
    if not (1 <= clients_per_round <= total_clients):
        raise ValueError("--clients-per-round must be between 1 and --total-clients")
    rng = np.random.default_rng(seed + 777)
    all_ids = np.arange(total_clients, dtype=int)
    mal_set = set(malicious_ids)
    mal = np.asarray(sorted(mal_set), dtype=int)
    benign = np.asarray([i for i in all_ids if i not in mal_set], dtype=int)
    frac = len(mal) / total_clients if total_clients else 0.0

    if mode in {"balanced", "stratified"} and len(mal) > 0:
        mal_counts = _balanced_malicious_counts(rounds, clients_per_round, frac, seed)
    else:
        mal_counts = [None] * rounds

    schedule = []
    for r in range(rounds):
        if mode in {"balanced", "stratified"} and len(mal) > 0:
            n_mal = int(mal_counts[r])
            n_mal = min(n_mal, len(mal), clients_per_round)
            n_ben = clients_per_round - n_mal
            if n_ben > len(benign):
                n_ben = len(benign)
                n_mal = clients_per_round - n_ben
            a = rng.choice(mal, size=n_mal, replace=False) if n_mal else np.asarray([], dtype=int)
            b = rng.choice(benign, size=n_ben, replace=False) if n_ben else np.asarray([], dtype=int)
            active = np.concatenate([a, b])
            rng.shuffle(active)
        else:
            active = rng.choice(all_ids, size=clients_per_round, replace=False)
        schedule.append([int(x) for x in active])
    return schedule


def detection_scores(weights, beneficial_local_ids, malicious_local_ids):
    n = len(weights)
    threshold = 0.5 / max(n, 1)
    bcr = np.mean([weights[i] >= threshold for i in beneficial_local_ids]) if beneficial_local_ids else np.nan
    msr = np.mean([weights[i] < threshold for i in malicious_local_ids]) if malicious_local_ids else np.nan
    dqs = np.nan if np.isnan(bcr) or np.isnan(msr) or (bcr + msr) == 0 else 2 * bcr * msr / (bcr + msr)
    return float(bcr), float(msr), float(dqs)


def aggregate(method, global_model, global_state, updates, sizes, public_loader, device,
              prev_updates, prev_utilities, assumed_f, args, round_idx,
              inference_losses=None, fedvsa_previous_mean=None):
    n = len(updates)
    seed = args.seed + 10007 * int(round_idx)
    if method == "FedAvg":
        agg, w = fedavg(updates, sizes); return agg, w, None, None
    if method == "Median":
        agg, w = coordinate_median(updates); return agg, w, None, None
    if method == "TrimmedMean":
        agg, w = trimmed_mean(updates, trim_ratio=(assumed_f / n if n else 0.0)); return agg, w, None, None
    if method == "MultiKrum":
        if n <= 2 * assumed_f + 2:
            raise ValueError(f"MultiKrum invalid for n={n}, configured f={assumed_f}; need n > 2f+2")
        agg, w = multi_krum(updates, f=assumed_f); return agg, w, None, None
    if method == "MeritFed":
        agg, w, rows = meritfed_aggregate(
            global_model, global_state, updates, public_loader, device,
            md_iters=args.meritfed_md_iters, md_lr=args.meritfed_md_lr,
            zo_mu=args.meritfed_zo_mu, seed=seed,
        )
        return agg, w, rows, None
    if method == "FLAURA":
        agg, w, rows = flaura_aggregate(
            global_model, global_state, updates, public_loader, device,
            aux_samples=args.flaura_aux_samples, rff_dim=args.flaura_rff_dim, seed=seed,
        )
        return agg, w, rows, None
    if method == "FedVSA":
        agg, w, rows, new_mean = fedvsa_aggregate(
            global_model, global_state, updates, public_loader, device,
            inference_losses=inference_losses,
            previous_mean_inference_loss=fedvsa_previous_mean,
            temperature=args.fedvsa_temperature,
            anomaly_relative_threshold=args.fedvsa_anomaly_rel_threshold,
            shapley_permutations=args.fedvsa_shapley_permutations, seed=seed,
        )
        return agg, w, rows, new_mean
    if method == "FedSSV":
        agg, w, rows = fedssv_aggregate(
            global_model, global_state, updates, public_loader, device,
            permutations=args.fedssv_mc_permutations,
            penalization_k=args.fedssv_penalization_k,
            negative_threshold=args.fedssv_negative_threshold, seed=seed,
        )
        return agg, w, rows, None
    if method == "FedBHD2":
        agg, w, rows = fedbhd2_aggregate(
            global_model, global_state, updates, public_loader, device,
            prev_updates=prev_updates, prev_utilities=prev_utilities,
            utility_ema=args.fedbhd2_utility_ema,
            contrib_scale=args.fedbhd2_contrib, novelty_scale=args.fedbhd2_novelty,
            align_scale=args.fedbhd2_align, harm_scale=args.fedbhd2_harm,
            instability_scale=args.fedbhd2_instability, temperature=args.fedbhd2_temp,
        )
        return agg, w, rows, None
    raise ValueError(method)


def main():
    args = parse_args()
    ds = canonical_name(args.dataset)
    total_clients = int(args.total_clients)
    clients_per_round = int(args.clients_per_round)

    if args.malicious is not None:
        malicious_count = int(args.malicious)
    else:
        malicious_count = int(round(total_clients * max(0.0, args.malicious_frac)))
    if args.attack == "none":
        malicious_count = 0
    malicious_count = min(max(malicious_count, 0), total_clients)
    malicious_fraction = malicious_count / total_clients if total_clients else 0.0

    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")

    seed_everything(args.seed)
    device = choose_device(args.device)
    outdir = Path(args.output_dir)
    figdir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    bundle = prepare_federated_data(
        ds,
        args.data_dir,
        total_clients=total_clients,
        alpha=args.alpha,
        public_per_class=args.public_per_class,
        public_per_client=args.public_per_client,
        min_client_samples=args.min_client_samples,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        shakespeare_seq_len=args.shakespeare_seq_len,
        shakespeare_embedding_dim=args.shakespeare_embedding_dim,
        shakespeare_hidden_dim=args.shakespeare_hidden_dim,
        shakespeare_layers=args.shakespeare_layers,
        ciciov_max_per_class=args.ciciov_max_per_class,
        ciciov_test_fraction=args.ciciov_test_fraction,
    )

    client_loaders = bundle["client_loaders"]
    public_loader = bundle["public_loader"]
    test_loader = bundle["test_loader"]
    sizes = bundle["client_sizes"]
    histograms = bundle["client_histograms"]
    client_names = bundle["client_names"]
    model_meta = dict(bundle["model_meta"])
    domain = bundle.get("domain", "")
    task = bundle.get("task", "")
    class_names = bundle.get("class_names", model_meta.get("class_names", []))

    malicious_ids = nested_malicious_ids(total_clients, malicious_count, args.seed, args.malicious_selection)
    beneficial_k = args.beneficial_k if args.beneficial_k is not None else max(2, int(round(0.10 * total_clients)))
    beneficial_ids = identify_beneficial_from_histograms(histograms, malicious_ids, k=beneficial_k)
    mal_set = set(malicious_ids)
    ben_set = set(beneficial_ids)

    schedule = build_participation_schedule(
        total_clients, clients_per_round, args.rounds, malicious_ids,
        args.participation_sampling, args.seed,
    )

    init_model = build_model(ds, model_meta)
    init_state = clone_state_dict(init_model.state_dict())
    model_bytes = model_size_bytes(init_state)
    class_coverage = int(np.sum(np.asarray(histograms).sum(axis=0) > 0))

    metadata = {
        **vars(args),
        "dataset_canonical": ds,
        "domain": domain,
        "task": task,
        "class_names": class_names,
        "source_audit": bundle.get("source_audit", {}),
        "device_resolved": str(device),
        "partition_type": bundle["partition_type"],
        "total_clients_resolved": total_clients,
        "clients_per_round_resolved": clients_per_round,
        "malicious_count_resolved": malicious_count,
        "malicious_fraction_resolved": malicious_fraction,
        "malicious_percent_resolved": 100.0 * malicious_fraction,
        "malicious_ids_zero_based": malicious_ids,
        "beneficial_k_resolved": beneficial_k,
        "beneficial_heterogeneous_ids_zero_based": beneficial_ids,
        "client_names": client_names,
        "client_sizes": sizes,
        "class_coverage_in_client_pool": class_coverage,
        "model_meta": model_meta,
        "model_size_bytes": model_bytes,
        "model_size_mb": model_bytes / 1_000_000.0,
        "main_metrics": MAIN_METRICS,
        "note": "All methods share the same client pool, participation schedule, local training budget and attacks. Malicious/beneficial ground-truth labels are diagnostics only and are not inputs to FedBHD2 or baselines.",
    }
    (outdir / "config.json").write_text(json.dumps(metadata, indent=2))

    # Client pool audit.
    client_rows = []
    for cid in range(total_clients):
        client_rows.append({
            "client_id": cid,
            "client_name": str(client_names[cid]),
            "samples": int(sizes[cid]),
            "is_malicious": int(cid in mal_set),
            "is_beneficial_heterogeneous": int(cid in ben_set),
        })
    pd.DataFrame(client_rows).to_csv(outdir / "client_pool.csv", index=False)

    # Participation audit. The realized CLIENT fraction is intentionally exact on average
    # over the 10-round run, including the 5% / 10-active-client case.
    schedule_rows = []
    for rnd, active in enumerate(schedule, start=1):
        active_mal = [cid for cid in active if cid in mal_set]
        active_total_samples = max(sum(sizes[cid] for cid in active), 1)
        active_mal_samples = sum(sizes[cid] for cid in active_mal)
        schedule_rows.append({
            "round": rnd,
            "active_client_ids": ",".join(map(str, active)),
            "active_clients": len(active),
            "active_malicious_clients": len(active_mal),
            "active_malicious_client_fraction": len(active_mal) / len(active),
            "active_malicious_sample_fraction": active_mal_samples / active_total_samples,
            "requested_malicious_fraction": malicious_fraction,
        })
    schedule_df = pd.DataFrame(schedule_rows)
    schedule_df.to_csv(outdir / "participation_schedule.csv", index=False)

    print(f"Dataset={ds} | partition={bundle['partition_type']} | device={device}")
    print(f"Client pool={total_clients}; clients/round={clients_per_round}; rounds={args.rounds}")
    print(f"Attack={args.attack}; malicious pool={malicious_count}/{total_clients} ({100*malicious_fraction:.1f}%)")
    print(f"Realized mean malicious participation={100*schedule_df['active_malicious_client_fraction'].mean():.2f}%")
    print(f"Class coverage in client pool={class_coverage}")

    round_rows, score_rows, detect_rows, diagnostic_rows, audit_rows = [], [], [], [], []

    for method in methods:
        print(f"\n=== {method} ===")
        global_model = build_model(ds, model_meta).to(device)
        global_model.load_state_dict(init_state)
        prev_updates_global = [None] * total_clients
        prev_utilities_global = [None] * total_clients
        fedvsa_previous_mean = None
        cumulative_mb = 0.0

        t_eval0 = time.time()
        m0 = evaluate(global_model, test_loader, device)
        eval0 = time.time() - t_eval0
        comm0 = communication_profile(method, clients_per_round, model_bytes, cumulative_mb, args)
        round_rows.append({
            "dataset": ds,
            "domain": domain,
            "task": task,
            "method": method,
            "round": 0,
            "total_clients": total_clients,
            "clients_per_round": clients_per_round,
            "attack": args.attack,
            "malicious_fraction": malicious_fraction,
            "malicious_percent": 100.0 * malicious_fraction,
            **m0,
            **comm0,
            "learning_rate": args.lr,
            "active_clients": 0,
            "active_malicious_clients": 0,
            "active_malicious_client_fraction": 0.0,
            "active_malicious_sample_fraction": 0.0,
            "local_training_seconds": 0.0,
            "aggregation_seconds": 0.0,
            "evaluation_seconds": eval0,
            "round_seconds": eval0,
        })

        for rnd in range(1, args.rounds + 1):
            round_start = time.time()
            active_ids = schedule[rnd - 1]
            global_state = clone_state_dict(global_model.state_dict())
            lr_now = round_lr(args.lr, rnd, args.rounds, args.lr_schedule, args.min_lr_ratio)

            updates, active_sizes, inference_losses = [], [], []
            train_start = time.time()
            for cid in active_ids:
                if method == "FedVSA":
                    inference_losses.append(mean_loss(global_model, client_loaders[cid], device))
                local_state = train_local(
                    global_model, client_loaders[cid], device,
                    args.local_epochs, lr_now, args.momentum,
                    args.optimizer, args.weight_decay, args.max_local_batches,
                )
                clean_update = state_sub(local_state, global_state)
                submitted = clean_update
                if cid in mal_set and args.attack != "none":
                    submitted = apply_attack(clean_update, args.attack, args.attack_strength)
                updates.append(submitted)
                active_sizes.append(sizes[cid])

                # Audit only attacked updates. Flattening every benign model update
                # would add substantial CPU/memory overhead to large client-count runs.
                if cid in mal_set and args.attack != "none":
                    audit_rows.append({
                        "dataset": ds,
                        "domain": domain,
                        "task": task,
                        "method": method,
                        "round": rnd,
                        "client_id": cid,
                        "is_malicious": 1,
                        "attack": args.attack,
                        "clean_update_norm": l2_state(clean_update),
                        "submitted_update_norm": l2_state(submitted),
                        "clean_to_submitted_cosine": cosine_states(clean_update, submitted),
                    })
            local_seconds = time.time() - train_start

            active_mal_positions = [j for j, cid in enumerate(active_ids) if cid in mal_set]
            active_beneficial_positions = [j for j, cid in enumerate(active_ids) if cid in ben_set]
            active_mal_count = len(active_mal_positions)
            active_mal_client_frac = active_mal_count / len(active_ids)
            active_mal_sample_frac = (
                sum(active_sizes[j] for j in active_mal_positions) / max(sum(active_sizes), 1)
            )

            # Baselines are configured with the requested Byzantine upper bound, not
            # hidden identities. ceil() correctly handles 5% with 10 active clients.
            assumed_f = int(math.ceil(clients_per_round * malicious_fraction)) if malicious_count else 0
            prev_local = [prev_updates_global[cid] for cid in active_ids]
            prev_u_local = [prev_utilities_global[cid] for cid in active_ids]

            agg_start = time.time()
            agg_update, weights, component_rows, method_state = aggregate(
                method, global_model, global_state, updates, active_sizes,
                public_loader, device, prev_local, prev_u_local,
                assumed_f, args, rnd,
                inference_losses=inference_losses if method == "FedVSA" else None,
                fedvsa_previous_mean=fedvsa_previous_mean,
            )
            if method == "FedVSA" and method_state is not None:
                fedvsa_previous_mean = float(method_state)
            aggregation_seconds = time.time() - agg_start

            global_model.load_state_dict(state_add(global_state, agg_update))
            eval_start = time.time()
            metrics = evaluate(global_model, test_loader, device)
            evaluation_seconds = time.time() - eval_start
            round_seconds = time.time() - round_start

            comm = communication_profile(method, len(active_ids), model_bytes, cumulative_mb, args)
            cumulative_mb = comm["comm_cumulative_mb"]
            round_rows.append({
                "dataset": ds,
                "domain": domain,
                "task": task,
                "method": method,
                "round": rnd,
                "total_clients": total_clients,
                "clients_per_round": clients_per_round,
                "attack": args.attack,
                "malicious_fraction": malicious_fraction,
                "malicious_percent": 100.0 * malicious_fraction,
                **metrics,
                **comm,
                "learning_rate": lr_now,
                "active_clients": len(active_ids),
                "active_malicious_clients": active_mal_count,
                "active_malicious_client_fraction": active_mal_client_frac,
                "active_malicious_sample_fraction": active_mal_sample_frac,
                "local_training_seconds": local_seconds,
                "aggregation_seconds": aggregation_seconds,
                "evaluation_seconds": evaluation_seconds,
                "round_seconds": round_seconds,
            })

            if component_rows:
                for r in component_rows:
                    pos = int(r["client_id"])
                    cid = int(active_ids[pos])
                    rr = dict(r)
                    rr.update({
                        "dataset": ds,
                        "domain": domain,
                        "task": task,
                        "method": method,
                        "round": rnd,
                        "client_id": cid,
                        "client_name": str(client_names[cid]),
                        "is_malicious": int(cid in mal_set),
                        "is_beneficial_heterogeneous": int(cid in ben_set),
                    })
                    diagnostic_rows.append(rr)
                    if method == "FedBHD2":
                        score_rows.append(rr)
                        prev_utilities_global[cid] = float(r["utility"])

            if method == "FedBHD2":
                bcr, msr, dqs = detection_scores(weights, active_beneficial_positions, active_mal_positions)
                detect_rows.append({
                    "dataset": ds,
                    "domain": domain,
                    "task": task,
                    "round": rnd,
                    "bcr": bcr,
                    "msr": msr,
                    "dqs": dqs,
                    "active_malicious_clients": active_mal_count,
                    "active_malicious_client_fraction": active_mal_client_frac,
                })

            for cid, upd in zip(active_ids, updates):
                prev_updates_global[cid] = {k: v.detach().clone() for k, v in upd.items()}

            print(
                f"Round {rnd:02d}/{args.rounds} | "
                f"acc={metrics['accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
                f"prec={metrics['macro_precision']:.4f} rec={metrics['macro_recall']:.4f} "
                f"auroc={metrics['auroc']:.4f} auprc={metrics['auprc']:.4f} "
                f"mcc={metrics['mcc']:.4f} loss={metrics['loss']:.4f} "
                f"mal={active_mal_count}/{len(active_ids)} time={round_seconds:.1f}s"
            )

    results_df = pd.DataFrame(round_rows)
    scores_df = pd.DataFrame(score_rows)
    detect_df = pd.DataFrame(detect_rows)
    diagnostics_df = pd.DataFrame(diagnostic_rows)
    audit_df = pd.DataFrame(audit_rows)

    results_df.to_csv(outdir / "round_metrics.csv", index=False)
    audit_df.to_csv(outdir / "attack_audit.csv", index=False)
    if not scores_df.empty:
        scores_df.to_csv(outdir / "fedbhd2_client_scores.csv", index=False)
    if not detect_df.empty:
        detect_df.to_csv(outdir / "fedbhd2_detection_metrics.csv", index=False)
    if not diagnostics_df.empty:
        diagnostics_df.to_csv(outdir / "aggregation_diagnostics.csv", index=False)

    # Final-round table.
    final_df = results_df[results_df["round"] == args.rounds].copy()
    final_df.to_csv(outdir / "final_summary.csv", index=False)

    # Last-three-round mean/std is more stable than a single endpoint in a 10-round pilot.
    late = results_df[results_df["round"] >= max(1, args.rounds - 2)].copy()
    agg_spec = {}
    for metric in MAIN_METRICS:
        agg_spec[f"{metric}_mean"] = (metric, "mean")
        agg_spec[f"{metric}_std"] = (metric, "std")
    last3 = late.groupby("method").agg(**agg_spec).reset_index()
    last3.insert(0, "dataset", ds)
    last3.insert(1, "domain", domain)
    last3.insert(2, "task", task)
    last3.insert(3, "clients_per_round", clients_per_round)
    last3.insert(4, "malicious_percent", 100.0 * malicious_fraction)
    last3.insert(5, "attack", args.attack)
    last3.to_csv(outdir / "last3_round_summary.csv", index=False)

    plot_round_metrics(results_df, str(figdir / "metrics"))
    plot_communication_metrics(results_df, str(figdir / "systems"))
    plot_fedbhd2_weights(scores_df, str(figdir / "fedbhd2"))
    plot_detection(detect_df, str(figdir / "fedbhd2"))

    print("\nFinal-round summary:")
    print(final_df[["method"] + MAIN_METRICS].to_string(index=False))
    print(f"\nSaved results to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
