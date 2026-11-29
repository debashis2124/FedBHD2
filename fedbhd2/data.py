from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CENTRALIZED_DATASETS = {"mnist", "fashionmnist", "pathmnist", "ciciov2024"}

DATASET_DOMAIN = {
    "mnist": "General Vision",
    "fashionmnist": "General Vision",
    "pathmnist": "Healthcare",
    "ciciov2024": "Cybersecurity / V2X",
}

DATASET_TASK = {
    "mnist": "10-class handwritten digit classification",
    "fashionmnist": "10-class fashion-item classification",
    "pathmnist": "9-class colorectal histopathology tissue classification",
    "ciciov2024": "6-class CAN traffic and attack classification",
}

FASHION_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

CICIOV_CLASSES = ["BENIGN", "DoS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"]
CICIOV_FEATURES = ["ID"] + [f"DATA_{i}" for i in range(8)]


def canonical_name(name: str) -> str:
    n = name.lower().replace("-", "").replace("_", "")
    aliases = {
        "mnist": "mnist",
        "fmnist": "fashionmnist",
        "fashionmnist": "fashionmnist",
        "pathmnist": "pathmnist",
        "path": "pathmnist",
        "ciciov": "ciciov2024",
        "ciciov2024": "ciciov2024",
        "ciciov24": "ciciov2024",
    }
    if n not in aliases:
        raise ValueError(f"Unsupported dataset: {name}")
    return aliases[n]


def dataset_domain(name: str) -> str:
    return DATASET_DOMAIN[canonical_name(name)]


def dataset_task(name: str) -> str:
    return DATASET_TASK[canonical_name(name)]


class DatasetWithTargets(Dataset):
    """Wrap a dataset while exposing a flat integer targets vector."""
    def __init__(self, base, targets):
        self.base = base
        self.targets = np.asarray(targets, dtype=np.int64).reshape(-1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        x, _ = self.base[i]
        return x, torch.tensor(int(self.targets[i]), dtype=torch.long)


class TabularTensorDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        self.targets = np.asarray(y, dtype=np.int64).reshape(-1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.x[i], torch.tensor(int(self.targets[i]), dtype=torch.long)


def _targets_numpy(dataset):
    y = dataset.targets
    if torch.is_tensor(y):
        y = y.cpu().numpy()
    return np.asarray(y, dtype=np.int64).reshape(-1)


def load_image_dataset(name: str, data_dir: str):
    name = canonical_name(name)
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if name == "fashionmnist":
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        train = datasets.FashionMNIST(root, train=True, download=True, transform=tfm)
        test = datasets.FashionMNIST(root, train=False, download=True, transform=tfm)
        public_source = train
        return train, test, public_source, FASHION_CLASSES

    if name == "mnist":
        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train = datasets.MNIST(root, train=True, download=True, transform=tfm)
        test = datasets.MNIST(root, train=False, download=True, transform=tfm)
        public_source = train
        return train, test, public_source, [str(i) for i in range(10)]

    if name == "pathmnist":
        try:
            from medmnist import PathMNIST, INFO
        except ImportError as e:
            raise ImportError(
                "PathMNIST requires the 'medmnist' package. Run: pip install -r requirements.txt"
            ) from e

        med_root = root / "medmnist"
        med_root.mkdir(parents=True, exist_ok=True)

        # Standard MedMNIST 28x28 RGB version. Training has mild orientation
        # augmentation; public/test copies are deterministic.
        train_tfm = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        eval_tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_base = PathMNIST(split="train", root=str(med_root), download=True,
                               transform=train_tfm, size=28)
        public_base = PathMNIST(split="train", root=str(med_root), download=True,
                                transform=eval_tfm, size=28)
        test_base = PathMNIST(split="test", root=str(med_root), download=True,
                              transform=eval_tfm, size=28)

        train = DatasetWithTargets(train_base, train_base.labels)
        public_source = DatasetWithTargets(public_base, public_base.labels)
        test = DatasetWithTargets(test_base, test_base.labels)

        info = INFO["pathmnist"]
        labels = info.get("label", {})
        class_names = [labels.get(str(i), str(i)) for i in range(len(labels))]
        return train, test, public_source, class_names

    raise ValueError(name)


def split_public_validation(train_dataset, public_per_class=50, seed=42):
    rng = np.random.default_rng(seed)
    y = _targets_numpy(train_dataset)
    public_idx = []
    private_mask = np.ones(len(y), dtype=bool)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        take = idx[:min(public_per_class, len(idx))]
        public_idx.extend(take.tolist())
        private_mask[take] = False
    return np.where(private_mask)[0], np.asarray(public_idx, dtype=np.int64)


def dirichlet_partition(train_dataset, private_idx, num_clients=10, alpha=0.3,
                        min_size=20, seed=42):
    rng = np.random.default_rng(seed)
    y_all = _targets_numpy(train_dataset)
    y = y_all[private_idx]
    classes = np.unique(y)
    for _ in range(1000):
        buckets = [[] for _ in range(num_clients)]
        for c in classes:
            class_local = np.where(y == c)[0]
            rng.shuffle(class_local)
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            cuts = (np.cumsum(proportions) * len(class_local)).astype(int)[:-1]
            pieces = np.split(class_local, cuts)
            for i, piece in enumerate(pieces):
                buckets[i].extend(private_idx[piece].tolist())
        if min(map(len, buckets)) >= min_size:
            for b in buckets:
                rng.shuffle(b)
            return [np.asarray(b, dtype=np.int64) for b in buckets]
    raise RuntimeError(
        "Could not create the requested Dirichlet split. "
        "Increase --alpha or reduce --min-client-samples."
    )


def js_divergence(p, q, eps=1e-12):
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum(); q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def identify_beneficial_from_histograms(histograms, malicious_ids, k=2):
    h = np.asarray(histograms, dtype=np.float64)
    global_hist = h.mean(axis=0)
    scores = [(js_divergence(h[i], global_hist), i)
              for i in range(len(h)) if i not in malicious_ids]
    scores.sort(reverse=True)
    return [i for _, i in scores[:k]]


def _build_bundle_from_datasets(name, train, test, public_source, class_names,
                                num_clients, alpha, public_per_class,
                                min_client_samples, batch_size, test_batch_size,
                                num_workers, seed, partition_note):
    private_idx, public_idx = split_public_validation(train, public_per_class, seed)
    client_idx = dirichlet_partition(
        train, private_idx, num_clients, alpha, min_client_samples, seed
    )
    y = _targets_numpy(train)
    num_classes = len(class_names)
    hist = []
    for idx in client_idx:
        counts = np.bincount(y[idx], minlength=num_classes).astype(float)
        hist.append(counts / max(counts.sum(), 1.0))

    client_loaders = [
        DataLoader(Subset(train, x.tolist()), batch_size=batch_size, shuffle=True,
                   num_workers=num_workers)
        for x in client_idx
    ]
    public_loader = DataLoader(
        Subset(public_source, public_idx.tolist()), batch_size=test_batch_size,
        shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test, batch_size=test_batch_size, shuffle=False, num_workers=num_workers
    )

    model_meta = {
        "num_classes": num_classes,
        "class_names": class_names,
    }
    if name == "pathmnist":
        model_meta.update({"in_channels": 3, "input_hw": 28})
    elif name in {"mnist", "fashionmnist"}:
        model_meta.update({"in_channels": 1, "input_hw": 28})

    return {
        "client_loaders": client_loaders,
        "public_loader": public_loader,
        "test_loader": test_loader,
        "client_sizes": [len(x) for x in client_idx],
        "client_histograms": np.asarray(hist),
        "client_names": [f"client_{i}" for i in range(num_clients)],
        "model_meta": model_meta,
        "partition_type": partition_note,
        "domain": DATASET_DOMAIN[name],
        "task": DATASET_TASK[name],
        "class_names": class_names,
    }


def _image_bundle(name, data_dir, num_clients, alpha, public_per_class,
                  min_client_samples, batch_size, test_batch_size,
                  num_workers, seed):
    train, test, public_source, class_names = load_image_dataset(name, data_dir)
    return _build_bundle_from_datasets(
        name, train, test, public_source, class_names,
        num_clients, alpha, public_per_class, min_client_samples,
        batch_size, test_batch_size, num_workers, seed,
        f"Dirichlet label skew alpha={alpha}; domain={DATASET_DOMAIN[name]}",
    )


def _find_ciciov_files(folder: Path):
    if not folder.exists():
        raise FileNotFoundError(
            f"CICIoV2024 folder not found: {folder}\n"
            "Create it and place the six decimal CSV files there."
        )
    csvs = list(folder.glob("*.csv"))
    found = {}
    for fp in csvs:
        low = fp.name.lower()
        if "benign" in low:
            found["BENIGN"] = fp
        elif "dos" in low:
            found["DoS"] = fp
        elif "steering" in low:
            found["STEERING_WHEEL"] = fp
        elif "speed" in low:
            found["SPEED"] = fp
        elif "rpm" in low:
            found["RPM"] = fp
        elif "gas" in low:
            found["GAS"] = fp
    missing = [c for c in CICIOV_CLASSES if c not in found]
    if missing:
        raise FileNotFoundError(
            "Missing CICIoV2024 decimal CSV(s): " + ", ".join(missing) +
            f"\nExpected folder: {folder}\n"
            "Filename suffixes such as (2) or (3) are accepted."
        )
    return found


def _load_ciciov_balanced(data_dir, max_per_class=10000, test_fraction=0.20, seed=42):
    folder = Path(data_dir) / "ciciov2024"
    files = _find_ciciov_files(folder)
    rng = np.random.default_rng(seed)

    train_x, train_y, test_x, test_y = [], [], [], []
    raw_counts, used_counts = {}, {}

    for class_id, class_name in enumerate(CICIOV_CLASSES):
        fp = files[class_name]
        df = pd.read_csv(fp, usecols=CICIOV_FEATURES)
        x = df[CICIOV_FEATURES].to_numpy(dtype=np.float32, copy=True)
        raw_counts[class_name] = int(len(x))

        if max_per_class and max_per_class > 0 and len(x) > max_per_class:
            sel = rng.choice(len(x), size=int(max_per_class), replace=False)
            x = x[sel]
        used_counts[class_name] = int(len(x))

        order = rng.permutation(len(x))
        n_test = max(1, int(round(len(x) * float(test_fraction))))
        te = order[:n_test]
        tr = order[n_test:]
        train_x.append(x[tr])
        test_x.append(x[te])
        train_y.append(np.full(len(tr), class_id, dtype=np.int64))
        test_y.append(np.full(len(te), class_id, dtype=np.int64))

    x_train = np.concatenate(train_x, axis=0)
    y_train = np.concatenate(train_y, axis=0)
    x_test = np.concatenate(test_x, axis=0)
    y_test = np.concatenate(test_y, axis=0)

    # Fit standardization only on the training split.
    mean = x_train.mean(axis=0, dtype=np.float64)
    std = x_train.std(axis=0, dtype=np.float64)
    std[std < 1e-8] = 1.0
    x_train = ((x_train - mean) / std).astype(np.float32)
    x_test = ((x_test - mean) / std).astype(np.float32)

    # Shuffle after per-class splitting.
    tr_order = rng.permutation(len(y_train))
    te_order = rng.permutation(len(y_test))
    train = TabularTensorDataset(x_train[tr_order], y_train[tr_order])
    test = TabularTensorDataset(x_test[te_order], y_test[te_order])

    audit = {
        "source_files": {k: str(v) for k, v in files.items()},
        "raw_class_counts": raw_counts,
        "used_class_counts": used_counts,
        "feature_names": CICIOV_FEATURES,
        "feature_mean_train": mean.tolist(),
        "feature_std_train": std.tolist(),
        "test_fraction": float(test_fraction),
    }
    return train, test, audit


def _ciciov_bundle(data_dir, num_clients, alpha, public_per_class,
                   min_client_samples, batch_size, test_batch_size,
                   num_workers, seed, max_per_class=10000,
                   test_fraction=0.20):
    train, test, audit = _load_ciciov_balanced(
        data_dir, max_per_class=max_per_class,
        test_fraction=test_fraction, seed=seed,
    )
    bundle = _build_bundle_from_datasets(
        "ciciov2024", train, test, train, CICIOV_CLASSES,
        num_clients, alpha, public_per_class, min_client_samples,
        batch_size, test_batch_size, num_workers, seed,
        f"Balanced CICIoV2024 + Dirichlet label skew alpha={alpha}",
    )
    bundle["model_meta"].update({
        "input_dim": len(CICIOV_FEATURES),
        "feature_names": CICIOV_FEATURES,
    })
    bundle["source_audit"] = audit
    return bundle


def prepare_federated_data(dataset, data_dir, total_clients=100, alpha=0.3,
                           public_per_class=50, public_per_client=5,
                           min_client_samples=20, batch_size=64,
                           test_batch_size=256, num_workers=0, seed=42,
                           ciciov_max_per_class=10000,
                           ciciov_test_fraction=0.20,
                           **_ignored):
    ds = canonical_name(dataset)
    if ds in {"mnist", "fashionmnist", "pathmnist"}:
        return _image_bundle(
            ds, data_dir, total_clients, alpha, public_per_class,
            min_client_samples, batch_size, test_batch_size,
            num_workers, seed,
        )
    if ds == "ciciov2024":
        return _ciciov_bundle(
            data_dir, total_clients, alpha, public_per_class,
            min_client_samples, batch_size, test_batch_size,
            num_workers, seed, max_per_class=ciciov_max_per_class,
            test_fraction=ciciov_test_fraction,
        )
    raise ValueError(ds)
