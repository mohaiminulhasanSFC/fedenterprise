"""fedsim - federated learning simulator for tabular enterprise data.

Trains a logistic-regression decision model across several organisations
(clients) without pooling their records. Supports FedAvg, FedProx, partial
client participation, Byzantine-robust aggregation (median, trimmed mean) and
secure aggregation, and exports the model as portable JSON.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .secagg import SecAggSession

MODEL_FORMAT = "linear-model-json/1"


@dataclass
class Client:
    name: str
    X: np.ndarray
    y: np.ndarray


@dataclass
class FedResult:
    features: List[str]
    weights: np.ndarray  # standardized-feature weights
    bias: float
    mean: np.ndarray
    std: np.ndarray
    history: List[Dict] = field(default_factory=list)

    def predict_proba(self, X) -> np.ndarray:
        Z = (np.asarray(X, dtype=float) - self.mean) / self.std
        return _sigmoid(Z @ self.weights + self.bias)

    def to_json(self) -> Dict:
        return {
            "format": MODEL_FORMAT,
            "link": "logistic",
            "features": list(self.features),
            "weights": [float(v) for v in self.weights],
            "bias": float(self.bias),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def federated_standardize(clients: Sequence[Client]):
    """Global mean/std from per-client aggregates only (count, sum, sum of squares)."""
    n = sum(len(c.y) for c in clients)
    s = sum(c.X.sum(axis=0) for c in clients)
    ss = sum((c.X ** 2).sum(axis=0) for c in clients)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    std[std < 1e-12] = 1.0
    return mean, std


def local_train(w, X, y, lr=0.1, epochs=1, batch_size=32, mu=0.0, rng=None):
    """Mini-batch SGD on one client. ``mu`` > 0 adds the FedProx proximal term."""
    rng = rng or np.random.default_rng(0)
    w_global = w
    w = w.copy()
    n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            b = order[start:start + batch_size]
            grad = X[b].T @ (_sigmoid(X[b] @ w) - y[b]) / len(b)
            if mu:
                grad = grad + mu * (w - w_global)
            w -= lr * grad
    return w


def evaluate(w, X, y) -> Dict[str, float]:
    p = np.clip(_sigmoid(X @ w), 1e-12, 1 - 1e-12)
    loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    acc = float(np.mean((p >= 0.5) == (y == 1)))
    return {"loss": loss, "accuracy": acc}


def aggregate(models, sizes, method="fedavg", trim=0.1):
    """Combine client models into one global model."""
    U = np.stack(models)
    if method == "fedavg":
        wts = np.asarray(sizes, dtype=float)
        return (U * wts[:, None]).sum(axis=0) / wts.sum()
    if method == "median":
        return np.median(U, axis=0)
    if method == "trimmed_mean":
        k = int(trim * len(U))
        if 2 * k >= len(U):
            raise ValueError("trim fraction removes every client")
        return np.sort(U, axis=0)[k:len(U) - k].mean(axis=0)
    raise ValueError(f"unknown aggregator: {method}")


def _secure_fedavg(models, sizes, ids, seed: bytes, context: bytes):
    session = SecAggSession(ids, seed=seed)
    masked = {
        cid: session.mask(cid, n * m, context) for cid, m, n in zip(ids, models, sizes)
    }
    return session.unmask_sum(masked) / float(sum(sizes))


def run_federated(
    clients: Sequence[Client],
    features: Optional[Sequence[str]] = None,
    rounds: int = 20,
    local_epochs: int = 1,
    lr: float = 0.1,
    batch_size: int = 32,
    fraction: float = 1.0,
    mu: float = 0.0,
    aggregator: str = "fedavg",
    trim: float = 0.1,
    secure: bool = False,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> FedResult:
    if not clients:
        raise ValueError("no clients")
    if secure and aggregator != "fedavg":
        raise ValueError("secure aggregation only reveals sums, so it requires fedavg")
    rng = np.random.default_rng(seed)
    d = clients[0].X.shape[1]
    features = list(features) if features else [f"x{i}" for i in range(d)]

    train, test = [], []
    for c in clients:
        order = rng.permutation(len(c.y))
        n_test = int(round(test_fraction * len(c.y))) if len(c.y) > 4 else 0
        test.append(Client(c.name, c.X[order[:n_test]], c.y[order[:n_test]]))
        train.append(Client(c.name, c.X[order[n_test:]], c.y[order[n_test:]]))

    mean, std = federated_standardize(train)

    def prep(X):
        return np.hstack([(X - mean) / std, np.ones((len(X), 1))])

    data = [(prep(c.X), c.y) for c in train]
    held = [c for c in test if len(c.y)] or train
    Xe = np.vstack([prep(c.X) for c in held])
    ye = np.concatenate([c.y for c in held])

    w = np.zeros(d + 1)
    history = []
    k = max(1, int(round(fraction * len(train))))
    if secure and k < 2:
        raise ValueError("secure aggregation needs at least two clients per round")
    for r in range(1, rounds + 1):
        chosen = sorted(int(i) for i in rng.choice(len(train), size=k, replace=False))
        models = [
            local_train(w, *data[i], lr=lr, epochs=local_epochs,
                        batch_size=batch_size, mu=mu, rng=rng)
            for i in chosen
        ]
        sizes = [len(data[i][1]) for i in chosen]
        if secure:
            w = _secure_fedavg(models, sizes, [train[i].name for i in chosen],
                               seed=rng.bytes(32), context=f"round-{r}".encode())
        else:
            w = aggregate(models, sizes, aggregator, trim)
        history.append({"round": r, "clients": k, **evaluate(w, Xe, ye)})
    return FedResult(features, w[:-1], float(w[-1]), mean, std, history)


def train_centralized(clients, rounds=20, local_epochs=1, lr=0.1, batch_size=32,
                      test_fraction=0.2, seed=0) -> Dict[str, float]:
    """Reference run that pools all data (what federation avoids)."""
    pooled = Client("pooled", np.vstack([c.X for c in clients]),
                    np.concatenate([c.y for c in clients]))
    res = run_federated([pooled], rounds=rounds, local_epochs=local_epochs, lr=lr,
                        batch_size=batch_size, test_fraction=test_fraction, seed=seed)
    return {k: res.history[-1][k] for k in ("loss", "accuracy")}


# ----------------------------------------------------------------- data I/O

DEMO_FEATURES = [
    "invoice_amount", "days_overdue", "prior_incidents",
    "login_anomaly_score", "vendor_tenure_years", "approval_chain_length",
]


def make_demo_clients(n_clients=5, rows=2000, seed=0) -> List[Client]:
    """Synthetic, non-IID 'transaction risk' data split across organisations."""
    rng = np.random.default_rng(seed)
    true_w = np.array([0.8, 1.4, 1.1, 1.6, -0.9, 0.3])
    scale = np.array([5000.0, 30.0, 2.0, 1.0, 6.0, 2.0])
    centre = np.array([12000.0, 20.0, 1.0, 0.0, 8.0, 3.0])
    shares = rng.dirichlet(np.full(n_clients, 2.0))
    clients = []
    for i in range(n_clients):
        n = max(40, int(rows * shares[i]))
        shift = rng.normal(scale=0.6, size=len(true_w))  # each site has its own mix
        X = (rng.normal(size=(n, len(true_w))) + shift) * scale + centre
        X[:, [0, 1, 2, 4]] = np.maximum(X[:, [0, 1, 2, 4]], 0.0)  # amounts, days, counts, years
        X[:, 2] = np.round(X[:, 2])
        X[:, 5] = np.maximum(np.round(X[:, 5]), 1.0)
        Z = (X - centre) / scale
        y = (rng.random(n) < _sigmoid(Z @ true_w - 0.5)).astype(float)
        clients.append(Client(f"org-{i + 1}", X, y))
    return clients


def write_csv(clients, features, label, client_col, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow([client_col, *features, label])
        for c in clients:
            for row, y in zip(c.X, c.y):
                wr.writerow([c.name, *(f"{v:.4f}" for v in row), int(y)])


def load_csv(path, label, client_col, features=None):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        for needed in (label, client_col):
            if needed not in cols:
                raise ValueError(f"column '{needed}' not found in {path}")
        features = list(features) if features else [
            c for c in cols if c not in (label, client_col)
        ]
        groups: Dict[str, List] = {}
        for line, row in enumerate(reader, start=2):
            try:
                x = [float(row[f]) for f in features]
                y = float(row[label])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path} line {line}: non-numeric value ({exc})") from None
            if y not in (0.0, 1.0):
                raise ValueError(f"{path} line {line}: label must be 0 or 1")
            groups.setdefault(row[client_col], []).append((x, y))
    clients = [
        Client(name, np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
        for name, rows in groups.items()
    ]
    return clients, features


# ---------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fedsim", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="write a synthetic multi-organisation CSV")
    d.add_argument("--out", default="demo.csv")
    d.add_argument("--clients", type=int, default=5)
    d.add_argument("--rows", type=int, default=2000)
    d.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("train", help="run federated training on a CSV")
    t.add_argument("--data", required=True)
    t.add_argument("--label", required=True, help="0/1 outcome column")
    t.add_argument("--client", required=True, help="column naming the data owner")
    t.add_argument("--features", help="comma-separated feature columns (default: all others)")
    t.add_argument("--rounds", type=int, default=20)
    t.add_argument("--local-epochs", type=int, default=1)
    t.add_argument("--lr", type=float, default=0.1)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--fraction", type=float, default=1.0, help="clients sampled per round")
    t.add_argument("--mu", type=float, default=0.0, help="FedProx proximal strength")
    t.add_argument("--aggregator", choices=["fedavg", "median", "trimmed_mean"], default="fedavg")
    t.add_argument("--trim", type=float, default=0.1)
    t.add_argument("--secure-agg", action="store_true", help="mask updates with secagg")
    t.add_argument("--compare-centralized", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", help="write the trained model as JSON")
    args = p.parse_args(argv)

    if args.cmd == "demo":
        clients = make_demo_clients(args.clients, args.rows, args.seed)
        write_csv(clients, DEMO_FEATURES, "flagged", "client", args.out)
        print(f"wrote {sum(len(c.y) for c in clients)} rows from {len(clients)} clients to {args.out}")
        return 0

    try:
        feats = args.features.split(",") if args.features else None
        clients, feats = load_csv(args.data, args.label, args.client, feats)
        res = run_federated(
            clients, feats, rounds=args.rounds, local_epochs=args.local_epochs,
            lr=args.lr, batch_size=args.batch_size, fraction=args.fraction, mu=args.mu,
            aggregator=args.aggregator, trim=args.trim, secure=args.secure_agg,
            seed=args.seed,
        )
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"clients: {', '.join(f'{c.name} ({len(c.y)})' for c in clients)}")
    print(f"aggregation: {args.aggregator}{' + secure aggregation' if args.secure_agg else ''}\n")
    print("round  clients  test_loss  test_accuracy")
    step = max(1, args.rounds // 10)
    for h in res.history:
        if h["round"] % step == 0 or h["round"] in (1, args.rounds):
            print(f"{h['round']:>5}  {h['clients']:>7}  {h['loss']:>9.4f}  {h['accuracy']:>13.4f}")
    if args.compare_centralized:
        ref = train_centralized(clients, args.rounds, args.local_epochs, args.lr,
                                args.batch_size, seed=args.seed)
        print(f"\ncentralized reference (data pooled): loss {ref['loss']:.4f}, "
              f"accuracy {ref['accuracy']:.4f}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res.to_json(), fh, indent=2)
        print(f"\nmodel written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
