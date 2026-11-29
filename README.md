# FedBHD2 v9 — Four-Domain 10-Round Research Matrix

This package evaluates the proposed **FedBHD2 (Federated Beneficial–Harmful Deviation Decomposition)** against eight comparison methods using four datasets grouped into three application categories.

## Dataset categories

| Category | Dataset | Task | Classes |
|---|---|---|---:|
| General Vision | MNIST | handwritten digit classification | 10 |
| General Vision | Fashion-MNIST | fashion-item classification | 10 |
| Healthcare | PathMNIST | colorectal histopathology tissue classification | 9 |
| Cybersecurity / V2X | CICIoV2024 decimal CAN traffic | benign + attack-type classification | 6 |

Fashion-MNIST classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

CICIoV2024 classes used by this code:
`BENIGN`, `DoS`, `GAS`, `RPM`, `SPEED`, `STEERING_WHEEL`.

PathMNIST uses the standard 28×28 RGB MedMNIST version and downloads automatically through the `medmnist` package.

## Comparison methods

1. FedAvg
2. Coordinate Median (`Median`)
3. Trimmed Mean (`TrimmedMean`)
4. Multi-Krum (`MultiKrum`)
5. MeritFed
6. FLAURA
7. FedVSA
8. FedSSV
9. **FedBHD2 (proposed)**

See `BASELINE_IMPLEMENTATION_NOTES.md` for baseline implementation fidelity.

## Finalized metrics

Every round records exactly these 12 predictive metrics:

1. Accuracy
2. Macro-F1
3. Macro Precision
4. Macro Recall
5. Sensitivity
6. Specificity
7. FNR
8. FPR
9. AUROC
10. AUPRC
11. MCC
12. Cross-Entropy Loss

System/diagnostic CSVs also retain communication, latency, runtime, participation, attack-audit, and FedBHD2 decomposition diagnostics.

## Experiment matrix

- underlying client pool: **100**
- participating clients per round: **10, 20, 30, 40, 50**
- malicious-client percentages: **0, 5, 10, 20, 30%**
- pilot rounds: **10**
- default malicious update attack: **sign flip**
- non-IID partition: Dirichlet label skew (dataset profiles use alpha=0.30)

Total full-matrix scenarios:

`4 datasets × 5 client counts × 5 malicious levels = 100 scenarios`

The 5% case uses balanced malicious participation across all 10 rounds rather than falsely rounding 5% to 10% when only 10 clients participate in a round.

## Important distinction for CICIoV2024

The CICIoV2024 **attack classes are labels in the cybersecurity dataset**. They are different from **malicious FL clients**, which manipulate model updates using sign flip, Gaussian noise, model replacement, etc. Thus the security experiment asks whether the global model can learn real CAN attack classes while also remaining robust to poisoned federated updates.

## CICIoV2024 data placement

Create/use:

```text
data/
└── ciciov2024/
    ├── decimal_benign(3).csv
    ├── decimal_DoS(3).csv
    ├── decimal_spoofing-GAS(3).csv
    ├── decimal_spoofing-RPM(3).csv
    ├── decimal_spoofing-SPEED(3).csv
    └── decimal_spoofing-STEERING_WHEEL(3).csv
```

Suffixes such as `(2)` or `(3)` are accepted automatically; the loader searches by semantic filename token.

The raw benign file is far larger than the attack files. The default loader caps each class at **10,000 records** (GAS has slightly fewer), producing an approximately class-balanced six-class benchmark. Change with `--ciciov-max-per-class`; set it to `0` only if you intentionally want the full imbalanced raw distribution.

Before training:

```bash
python check_ciciov_data.py --data-dir ./data
```

## Install into the existing v2 folder

```bash
cd ~/Downloads/FedBHD2_4DomainDatasets_10R_v9
chmod +x *.sh
./upgrade_existing_v2.sh ~/Downloads/FedBD_All6Datasets_50R_v2

cd ~/Downloads/FedBD_All6Datasets_50R_v2
source .venv/bin/activate
pip install -r requirements.txt
```

The upgrade preserves the existing `data/`, `outputs/`, and `.venv/` folders.

## Put CICIoV2024 files in place

From the project folder:

```bash
mkdir -p data/ciciov2024
```

Copy the six decimal CSV files you already have into that folder, then verify:

```bash
python check_ciciov_data.py --data-dir ./data
```

## First tests

Offline aggregation self-test:

```bash
./self_test.sh
```

MNIST structural smoke test:

```bash
./smoke_matrix.sh
```

CICIoV2024 data/model smoke test:

```bash
./smoke_ciciov.sh
```

PathMNIST downloads automatically the first time a PathMNIST scenario is run.

## Run clean experiments only

```bash
./run_clean_matrix_10r.sh
```

This runs 20 clean scenarios:

`4 datasets × 5 client-count settings`.

## Run attacks only

```bash
./run_attack_matrix_10r.sh sign_flip
```

This runs 80 attack scenarios:

`4 datasets × 5 client counts × 4 malicious percentages`.

Other supported malicious-update attacks:

```bash
./run_attack_matrix_10r.sh gaussian
./run_attack_matrix_10r.sh model_replacement
./run_attack_matrix_10r.sh scaled_sign_flip
```

## Run clean + attacks together

```bash
./run_full_matrix_10r.sh sign_flip
```

## Run just one dataset

```bash
./run_one_dataset_10r.sh mnist sign_flip
./run_one_dataset_10r.sh fashionmnist sign_flip
./run_one_dataset_10r.sh pathmnist sign_flip
./run_one_dataset_10r.sh ciciov2024 sign_flip
```

## Example: only 50 participating clients

```bash
python matrix_runner.py \
  --mode full \
  --datasets mnist,fashionmnist,pathmnist,ciciov2024 \
  --client-counts 50 \
  --malicious-pcts 5,10,20,30 \
  --attack sign_flip \
  --rounds 10 \
  --output-root outputs/FedBHD2_4DATA_10R
```

## Output layout

```text
outputs/FedBHD2_4DATA_10R/
├── mnist/
├── fashionmnist/
├── pathmnist/
├── ciciov2024/
├── scenario_manifest.csv
└── combined/
```

Each scenario contains:

- `round_metrics.csv`
- `final_summary.csv`
- `last3_round_summary.csv`
- `client_pool.csv`
- `participation_schedule.csv`
- `attack_audit.csv`
- `aggregation_diagnostics.csv`
- `fedbhd2_client_scores.csv`
- `fedbhd2_detection_metrics.csv`
- `config.json`
- PDF/PNG plots

Combine/rebuild all summaries and plots with:

```bash
python analyze_matrix.py --root outputs/FedBHD2_4DATA_10R --plot-scope all
```

The combined folder contains client-scaling plots, attack-fraction plots, cross-dataset plots, clean-to-attack degradation, and long-format metric tables.

## Research-use caution

The 10-round matrix is a screening/pilot experiment. Do not select or remove datasets merely because FedBHD2 wins or loses. Final paper runs should freeze the algorithm/dataset choices first, then use a stronger round budget and multiple random seeds for statistical reporting.
