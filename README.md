# fedenterprise

Federated learning for enterprise decision systems: train a shared risk or
decision model across several organisations **without any of them handing over
their records**.

Two command-line tools and a small Python API, depending only on NumPy.

| Tool | What it does |
|---|---|
| `fedsim` | Federated training on tabular data (FedAvg, FedProx, partial participation, robust aggregation), with a centralized reference run and JSON model export |
| `secagg` | Secure aggregation by pairwise masking: the server learns the sum of the clients' updates and nothing about any single one |

## Install

```
pip install git+https://github.com/mohaiminulhasanSFC/fedenterprise
```

## fedsim

Your CSV needs a 0/1 outcome column and a column saying which organisation
owns each row. Every other numeric column is used as a feature.

```
fedsim demo --out demo.csv
fedsim train --data demo.csv --label flagged --client client \
       --rounds 20 --secure-agg --compare-centralized --out model.json
```

```
clients: org-1 (351), org-2 (505), org-3 (204), org-4 (763), org-5 (175)
aggregation: fedavg + secure aggregation

round  clients  test_loss  test_accuracy
    1        5     0.5810         0.8250
   10        5     0.3993         0.8300
   20        5     0.3765         0.8375

centralized reference (data pooled): loss 0.3872, accuracy 0.8400
```

The federated model reaches the accuracy of the pooled-data model while raw
records stay with their owners. Feature scaling is federated too: clients share
only counts, sums and sums of squares.

Useful options:

- `--mu 0.01` adds the FedProx proximal term for strongly non-IID clients
- `--fraction 0.5` samples half of the clients each round
- `--aggregator median` or `trimmed_mean` tolerates a faulty or malicious client
- `--secure-agg` masks every upload with `secagg` (FedAvg only, since secure
  aggregation reveals only sums)

The exported `model.json` (`linear-model-json/1`) can be explained with
[xai-lens](https://github.com/mohaiminulhasanSFC/xai-lens).

## secagg

```
secagg --clients 3 --dim 3
```

```
  org-1  private update : [ 0.1257 -0.1321  0.6404]
         server sees    : [4.6093e+11 3.7629e+11 3.0962e+11]
  ...
  true sum          : [1.5346 0.2793 0.2983]
  securely recovered: [1.5346 0.2793 0.2983]
```

```python
from fedenterprise import SecAggSession

session = SecAggSession(["bank-a", "bank-b", "bank-c"])
masked = {cid: session.mask(cid, update[cid], context=b"round-1") for cid in update}
total = session.unmask_sum(masked)      # equals the plain sum
```

Updates are encoded as 64-bit fixed-point integers; each pair of clients
derives a shared mask with SHAKE-256 that one adds and the other subtracts.

## Limitations

This is research software for experiments, teaching and prototyping.

- Everything runs in one process. It simulates the protocol; it is not a
  network deployment.
- Pair secrets come from one session seed, standing in for a key agreement
  between clients, and client dropout is not handled.
- The model family is logistic regression. The aggregation and masking code
  works on any flat parameter vector.

## Research context

Part of the author's research on federated learning architectures for
privacy-preserving enterprise decision systems, following
*"Federated learning models for privacy-preserving AI in enterprise decision
systems"* (International Journal of Business and Economics Insights, 2025).
Related tools: [dp-guard](https://github.com/mohaiminulhasanSFC/dp-guard) (differential privacy),
[xai-lens](https://github.com/mohaiminulhasanSFC/xai-lens), [compliance-kit](https://github.com/mohaiminulhasanSFC/compliance-kit),
[resilience-monitor](https://github.com/mohaiminulhasanSFC/resilience-monitor).

## Development

```
pip install -e . pytest
pytest
```

MIT License.
