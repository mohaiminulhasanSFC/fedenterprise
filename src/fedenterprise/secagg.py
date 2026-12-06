"""secagg - secure aggregation by pairwise additive masking.

Every pair of clients shares a secret. Each client expands that secret into a
pseudo-random mask and adds it to (or subtracts it from) its fixed-point
encoded update. The server only ever sees masked vectors, which look like
uniform noise, yet the masks cancel exactly when all vectors are summed, so
the server learns the sum and nothing else.

Scope: this is a research and teaching implementation. Pair secrets are
derived from one session seed (standing in for a Diffie-Hellman key agreement)
and client dropout is not handled: every client in the session must report.
"""
from __future__ import annotations

import argparse
import hashlib
import secrets
from typing import Dict, Hashable, Iterable, Optional

import numpy as np

DEFAULT_SCALE = 1 << 24  # fixed-point resolution: 2**-24 per unit


def quantize(vector, scale: int = DEFAULT_SCALE) -> np.ndarray:
    """Encode floats as fixed-point integers modulo 2**64."""
    q = np.round(np.asarray(vector, dtype=np.float64) * scale).astype(np.int64)
    return np.ascontiguousarray(q).view(np.uint64)


def dequantize(q: np.ndarray, scale: int = DEFAULT_SCALE) -> np.ndarray:
    """Decode fixed-point integers (two's complement, modulo 2**64) to floats."""
    return np.ascontiguousarray(q, dtype=np.uint64).view(np.int64) / scale


class SecAggSession:
    """One secure-aggregation session among a fixed set of clients."""

    def __init__(
        self,
        client_ids: Iterable[Hashable],
        seed: Optional[bytes] = None,
        scale: int = DEFAULT_SCALE,
    ):
        self.ids = list(client_ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("client ids must be unique")
        if len(self.ids) < 2:
            raise ValueError("secure aggregation needs at least two clients")
        self.scale = scale
        self._pos = {cid: i for i, cid in enumerate(self.ids)}
        root = seed if seed is not None else secrets.token_bytes(32)
        self._pair_secret = {}
        for a in range(len(self.ids)):
            for b in range(a + 1, len(self.ids)):
                tag = f"{a}|{b}".encode()
                self._pair_secret[(a, b)] = hashlib.sha256(root + tag).digest()

    def _stream(self, a: int, b: int, dim: int, context: bytes) -> np.ndarray:
        secret = self._pair_secret[(min(a, b), max(a, b))]
        buf = hashlib.shake_256(secret + context).digest(8 * dim)
        return np.frombuffer(buf, dtype="<u8")

    def mask(self, client_id: Hashable, vector, context: bytes = b"") -> np.ndarray:
        """Return the masked fixed-point vector a client would upload.

        ``context`` (for example the round number) must differ between uses so
        that a mask is never reused.
        """
        me = self._pos[client_id]
        q = quantize(vector, self.scale).copy()
        for other in range(len(self.ids)):
            if other == me:
                continue
            m = self._stream(me, other, q.size, context)
            q = q + m if me < other else q - m  # uint64 arithmetic wraps mod 2**64
        return q

    def unmask_sum(self, masked: Dict[Hashable, np.ndarray]) -> np.ndarray:
        """Server side: sum all masked uploads; the masks cancel."""
        if set(masked) != set(self.ids):
            missing = sorted(map(str, set(self.ids) - set(masked)))
            raise ValueError(
                "all clients must report (dropout recovery is not implemented); "
                f"missing: {missing}"
            )
        total = None
        for vec in masked.values():
            total = vec.copy() if total is None else total + vec
        return dequantize(total, self.scale)


def secure_sum(vectors: Dict[Hashable, np.ndarray], seed: Optional[bytes] = None,
               context: bytes = b"") -> np.ndarray:
    """Convenience: sum the vectors of all clients through a fresh session."""
    session = SecAggSession(vectors.keys(), seed=seed)
    masked = {cid: session.mask(cid, v, context) for cid, v in vectors.items()}
    return session.unmask_sum(masked)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="secagg",
        description="Demonstrate secure aggregation with pairwise masking.",
    )
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--dim", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    ids = [f"org-{i + 1}" for i in range(args.clients)]
    updates = {cid: rng.normal(size=args.dim) for cid in ids}
    session = SecAggSession(ids)
    masked = {cid: session.mask(cid, v, b"round-1") for cid, v in updates.items()}

    np.set_printoptions(precision=4, suppress=True)
    print("What each organisation holds (private) vs. what the server receives:\n")
    for cid in ids:
        print(f"  {cid}  private update : {updates[cid]}")
        print(f"  {' ' * len(cid)}  server sees    : {dequantize(masked[cid])}\n")
    recovered = session.unmask_sum(masked)
    plain = sum(updates.values())
    print(f"  true sum          : {plain}")
    print(f"  securely recovered: {recovered}")
    print(f"  max abs error     : {np.max(np.abs(plain - recovered)):.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
