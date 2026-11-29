#!/usr/bin/env python3
import argparse
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DATASETS = ["mnist", "fashionmnist", "pathmnist", "ciciov2024"]
CLIENT_COUNTS = [10, 20, 30, 40, 50]
MALICIOUS_PCTS = [5, 10, 20, 30]
METHODS = "FedAvg,Median,TrimmedMean,MultiKrum,MeritFed,FLAURA,FedVSA,FedSSV,FedBHD2"

DOMAINS = {
    "mnist": "General Vision",
    "fashionmnist": "General Vision",
    "pathmnist": "Healthcare",
    "ciciov2024": "Cybersecurity / V2X",
}

# Same local-training budget for all aggregation methods within each dataset.
PROFILES = {
    "mnist": dict(alpha=0.30, min_client_samples=50, public_per_class=20,
                  local_epochs=2, batch_size=64, test_batch_size=256,
                  lr=0.02, optimizer="sgd", weight_decay=0.0,
                  fedbhd2_utility_ema=0.75, max_local_batches=0),
    "fashionmnist": dict(alpha=0.30, min_client_samples=50, public_per_class=20,
                         local_epochs=2, batch_size=64, test_batch_size=256,
                         lr=0.02, optimizer="sgd", weight_decay=0.0,
                         fedbhd2_utility_ema=0.75, max_local_batches=0),
    "pathmnist": dict(alpha=0.30, min_client_samples=50, public_per_class=30,
                      local_epochs=2, batch_size=64, test_batch_size=256,
                      lr=0.001, optimizer="adamw", weight_decay=1e-4,
                      fedbhd2_utility_ema=0.75, max_local_batches=0),
    "ciciov2024": dict(alpha=0.30, min_client_samples=20, public_per_class=50,
                       local_epochs=2, batch_size=128, test_batch_size=512,
                       lr=0.001, optimizer="adamw", weight_decay=1e-5,
                       fedbhd2_utility_ema=0.75, max_local_batches=0),
}


def parse_csv_ints(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_csv_strings(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_args():
    p = argparse.ArgumentParser(description="Run the FedBHD2 four-domain 10-round matrix")
    p.add_argument("--mode", choices=["clean", "attack", "full"], default="full")
    p.add_argument("--attack", choices=["sign_flip", "scaled_sign_flip", "gaussian", "model_replacement"], default="sign_flip")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--client-counts", default=",".join(map(str, CLIENT_COUNTS)))
    p.add_argument("--malicious-pcts", default=",".join(map(str, MALICIOUS_PCTS)))
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--total-clients", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--methods", default=METHODS)
    p.add_argument("--output-root", default="outputs/FedBHD2_4DATA_10R")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--ciciov-max-per-class", type=int, default=10000)
    p.add_argument("--ciciov-test-fraction", type=float, default=0.20)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def scenario_path(root, ds, clients, pct, attack):
    leaf = "M00_clean" if pct == 0 else f"M{pct:02d}_{attack}"
    return Path(root) / ds / f"C{clients:02d}" / leaf


def build_command(args, ds, clients, pct):
    profile = PROFILES[ds]
    attack = "none" if pct == 0 else args.attack
    out = scenario_path(args.output_root, ds, clients, pct, args.attack)
    cmd = [
        sys.executable, "run_experiment.py",
        "--dataset", ds,
        "--data-dir", args.data_dir,
        "--output-dir", str(out),
        "--rounds", str(args.rounds),
        "--total-clients", str(args.total_clients),
        "--clients-per-round", str(clients),
        "--participation-sampling", "balanced",
        "--malicious-frac", str(pct / 100.0),
        "--attack", attack,
        "--seed", str(args.seed),
        "--methods", args.methods,
        "--beneficial-k", str(max(2, round(args.total_clients * 0.10))),
        "--lr-schedule", "cosine",
        "--min-lr-ratio", "0.10",
        "--alpha", str(profile["alpha"]),
        "--min-client-samples", str(profile["min_client_samples"]),
        "--public-per-class", str(profile["public_per_class"]),
        "--local-epochs", str(profile["local_epochs"]),
        "--batch-size", str(profile["batch_size"]),
        "--test-batch-size", str(profile["test_batch_size"]),
        "--lr", str(profile["lr"]),
        "--optimizer", profile["optimizer"],
        "--weight-decay", str(profile["weight_decay"]),
        "--fedbhd2-utility-ema", str(profile["fedbhd2_utility_ema"]),
        "--max-local-batches", str(profile["max_local_batches"]),
        "--ciciov-max-per-class", str(args.ciciov_max_per_class),
        "--ciciov-test-fraction", str(args.ciciov_test_fraction),
    ]
    return cmd, out


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "domain", "dataset", "clients_per_round", "malicious_percent", "attack",
        "rounds", "status", "output_dir", "log_file", "updated_at"
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main():
    args = parse_args()
    datasets = parse_csv_strings(args.datasets)
    clients = parse_csv_ints(args.client_counts)
    malicious = parse_csv_ints(args.malicious_pcts)

    bad_ds = set(datasets) - set(DATASETS)
    if bad_ds:
        raise SystemExit(f"Unknown datasets: {sorted(bad_ds)}")
    bad_c = [x for x in clients if x not in CLIENT_COUNTS]
    if bad_c:
        raise SystemExit(f"Client counts must be from {CLIENT_COUNTS}; got {bad_c}")
    bad_p = [x for x in malicious if x not in MALICIOUS_PCTS]
    if bad_p:
        raise SystemExit(f"Malicious percentages must be from {MALICIOUS_PCTS}; got {bad_p}")
    if max(clients) > args.total_clients:
        raise SystemExit("A client count exceeds --total-clients")

    pcts = []
    if args.mode in {"clean", "full"}: pcts.append(0)
    if args.mode in {"attack", "full"}: pcts.extend(malicious)

    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "scenario_manifest.csv"
    manifest_rows = []
    scenarios = [(ds, c, p) for ds in datasets for c in clients for p in pcts]

    print(f"Planned scenarios: {len(scenarios)}")
    print("Dataset categories:")
    print("  General Vision      : MNIST, Fashion-MNIST")
    print("  Healthcare          : PathMNIST")
    print("  Cybersecurity / V2X : CICIoV2024")
    print(f"Datasets: {datasets}")
    print(f"Clients/round: {clients}")
    print(f"Malicious %: {pcts}")
    print(f"Rounds/scenario: {args.rounds}")
    print(f"Underlying client pool: {args.total_clients}")

    for idx, (ds, c, p) in enumerate(scenarios, start=1):
        cmd, out = build_command(args, ds, c, p)
        out.mkdir(parents=True, exist_ok=True)
        log_file = out / "run.log"
        final_file = out / "final_summary.csv"
        attack = "none" if p == 0 else args.attack
        row = {
            "domain": DOMAINS[ds], "dataset": ds, "clients_per_round": c,
            "malicious_percent": p, "attack": attack, "rounds": args.rounds,
            "status": "pending", "output_dir": str(out), "log_file": str(log_file),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }

        if final_file.exists() and not args.no_resume:
            row["status"] = "skipped_complete"
            manifest_rows.append(row); write_manifest(manifest_path, manifest_rows)
            print(f"[{idx}/{len(scenarios)}] SKIP complete: {ds} C={c} M={p}%")
            continue

        print("\n" + "=" * 82)
        print(f"[{idx}/{len(scenarios)}] {DOMAINS[ds]} | {ds} | active={c} | malicious={p}% | attack={attack}")
        print("=" * 82)
        print(" ".join(cmd))

        if args.dry_run:
            row["status"] = "dry_run"
            manifest_rows.append(row); write_manifest(manifest_path, manifest_rows)
            continue

        row["status"] = "running"
        manifest_rows.append(row); write_manifest(manifest_path, manifest_rows)
        with open(log_file, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end=""); lf.write(line)
            rc = proc.wait()

        manifest_rows[-1]["updated_at"] = datetime.now().isoformat(timespec="seconds")
        if rc == 0:
            manifest_rows[-1]["status"] = "complete"
            print(f"COMPLETE: {out}")
        else:
            manifest_rows[-1]["status"] = f"failed_rc_{rc}"
            write_manifest(manifest_path, manifest_rows)
            print(f"FAILED: {out} (return code {rc})")
            if not args.continue_on_error:
                raise SystemExit(rc)
        write_manifest(manifest_path, manifest_rows)

    print(f"\nScenario manifest: {manifest_path}")
    print("Run: python analyze_matrix.py --root", args.output_root)


if __name__ == "__main__":
    main()
