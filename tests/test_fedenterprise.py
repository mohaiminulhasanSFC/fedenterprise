import numpy as np

from fedenterprise import SecAggSession, aggregate, make_demo_clients, run_federated, secure_sum
from fedenterprise.secagg import dequantize


def test_secure_sum_matches_plain_sum():
    rng = np.random.default_rng(1)
    vecs = {f"c{i}": rng.normal(scale=50, size=20) for i in range(6)}
    assert np.allclose(secure_sum(vecs), sum(vecs.values()), atol=1e-5)


def test_masked_upload_hides_the_update():
    session = SecAggSession(["a", "b", "c"])
    v = np.ones(64)
    seen = dequantize(session.mask("a", v))
    assert np.abs(seen - v).min() > 1.0  # nothing close to the true values


def test_dropout_is_rejected():
    session = SecAggSession(["a", "b", "c"])
    masked = {c: session.mask(c, np.zeros(3)) for c in ["a", "b"]}
    try:
        session.unmask_sum(masked)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_federated_training_learns():
    clients = make_demo_clients(n_clients=4, rows=1500, seed=3)
    res = run_federated(clients, rounds=15, seed=0)
    assert res.history[-1]["accuracy"] > 0.8
    assert res.history[-1]["loss"] < res.history[0]["loss"]


def test_secure_aggregation_gives_same_model():
    clients = make_demo_clients(n_clients=4, rows=800, seed=5)
    plain = run_federated(clients, rounds=5, seed=2)
    secure = run_federated(clients, rounds=5, seed=2, secure=True)
    # secure mode draws extra randomness for session seeds, so compare quality
    assert abs(plain.history[-1]["accuracy"] - secure.history[-1]["accuracy"]) < 0.05


def test_median_resists_poisoned_client():
    honest = [np.array([1.0, 1.0]) + 0.01 * i for i in range(4)]
    poisoned = honest + [np.array([1e6, -1e6])]
    sizes = [10] * 5
    assert np.abs(aggregate(poisoned, sizes, "median") - 1.0).max() < 0.1
    assert np.abs(aggregate(poisoned, sizes, "fedavg") - 1.0).max() > 1000
