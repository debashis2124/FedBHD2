FedBHD2: Federated Beneficial–Harmful Deviation Decomposition
Four-domain, 10-round research matrix for robust federated learning under non-IID data and malicious client updates
Overview
FedBHD2 (Federated Beneficial–Harmful Deviation Decomposition) is a research implementation for studying federated aggregation when client updates may reflect useful local learning, statistical heterogeneity, or malicious manipulation. This repository compares FedBHD2 with eight reference methods on four classification datasets spanning general vision, healthcare, and cybersecurity/V2X.
The provided 10-round experimental matrix is a pilot study, not a definitive statistical validation. Results should be reported from actual execution outputs.
Datasets
Application category	Dataset	Classification task	Classes
General Vision	MNIST	Handwritten digits	10
General Vision	Fashion-MNIST	Fashion items	10
Healthcare	PathMNIST	Colorectal histopathology tissue	9
Cybersecurity / V2X	CICIoV2024 (decimal CAN traffic)	Benign and attack-type classification	6
Fashion-MNIST includes T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot. PathMNIST uses the standard 28 × 28 RGB MedMNIST version and is downloaded by the `medmnist` package.
The six CICIoV2024 labels used here are `BENIGN`, `DoS`, `GAS`, `RPM`, `SPEED`, and `STEERING_WHEEL`. Supply the six decimal CSV files in `data/ciciov2024/`:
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
Suffixes such as `(2)` and `(3)` are accepted by the semantic filename loader. By default, the CICIoV2024 loader caps each class at 10,000 records (the GAS file may contain fewer); `--ciciov-max-per-class 0` removes this cap if the full imbalanced distribution is required.
Distinction: Dataset attack labels identify malicious CAN traffic. Malicious FL clients are a separate experimental factor: those clients manipulate federated model updates, for example through sign flipping.
Compared methods
FedAvg
Coordinate Median (`Median`)
Trimmed Mean (`TrimmedMean`)
Multi-Krum (`MultiKrum`)
MeritFed
FLAURA
FedVSA
FedSSV
FedBHD2 (proposed)
See `BASELINE_IMPLEMENTATION_NOTES.md` for implementation details and fidelity notes for the baselines.
Experimental design
Parameter	Setting
Underlying client pool	100
Participating clients per round	10, 20, 30, 40, 50
Malicious-client levels	0%, 5%, 10%, 20%, 30%
Pilot communication rounds	10
Non-IID partition	Dirichlet label skew, α = 0.30
Default malicious-update attack	Sign flip
Datasets	4
Compared methods	9
Full matrix	100 scenarios: 20 clean + 80 attacked
The 5% case distributes malicious participation across the 10 rounds instead of rounding every 10-client round to one malicious client. Other supported update attacks are `gaussian`, `model_replacement`, and `scaled_sign_flip`.
Evaluation
Every round records 12 predictive metrics: Accuracy, Macro-F1, Macro Precision, Macro Recall, Sensitivity, Specificity, False Negative Rate (FNR), False Positive Rate (FPR), AUROC, AUPRC, Matthews Correlation Coefficient (MCC), and Cross-Entropy Loss.
Additional CSV outputs record communication, latency, runtime, participation, attack audits, aggregation diagnostics, and FedBHD2 decomposition and detection scores.
Reproduce the complete experiment
The following is the single end-to-end workflow for macOS/Linux. Use the actual GitHub repository URL in the clone command. Before the data check, place the six CICIoV2024 decimal CSVs in `data/ciciov2024/`; the raw files are not included in this repository.
```bash
# Clone and enter the project
git clone https://github.com/YOUR_USERNAME/FedBHD2.git
cd FedBHD2

# Install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Check CICIoV2024 data
python check_ciciov_data.py --data-dir ./data

# Run all 100 clean and sign-flip attack scenarios
bash run_full_matrix_10r.sh sign_flip

# Rebuild combined summaries and all plots
python analyze_matrix.py \
  --root outputs/FedBHD2_4DATA_10R \
  --plot-scope all
```
This workflow uses the packaged 10-round scripts and default scenario settings. PathMNIST downloads on its first use. For a different attack, the full-matrix script accepts `gaussian`, `model_replacement`, or `scaled_sign_flip` in place of `sign_flip`.
Outputs
```text
outputs/FedBHD2_4DATA_10R/
├── mnist/
├── fashionmnist/
├── pathmnist/
├── ciciov2024/
├── scenario_manifest.csv
└── combined/
```
Each scenario produces `round_metrics.csv`, `final_summary.csv`, `last3_round_summary.csv`, `client_pool.csv`, `participation_schedule.csv`, `attack_audit.csv`, `aggregation_diagnostics.csv`, `fedbhd2_client_scores.csv`, `fedbhd2_detection_metrics.csv`, `config.json`, and PDF/PNG figures.
The combined analysis includes client-scaling and attack-fraction comparisons, cross-dataset plots, clean-to-attack degradation, and long-format metric tables.
Reproducibility and research-use note
The 10-round matrix is intended for screening and debugging. For a research paper, freeze datasets and algorithm choices before final experiments, use longer round budgets and multiple seeds, and report variance and appropriate statistical comparisons. Do not exclude datasets solely because FedBHD2 performs poorly on them. Cite measured results only; do not present illustrative or assumed values as experimental outcomes.
Citation
If you use this repository, please acknowledge the FedBHD2 research implementation and cite the associated paper when its bibliographic details are available.
Contact
Dr. Debashis Das  
Assistant Professor of Computer Science  
Department of Engineering and Computer Science  
Benedict College, Columbia, South Carolina, USA  
Email: debashis.das@ieee.org
