"""Run: uv run --no-project --with numpy,blosc2,scikit-learn,pillow benchmark.py"""
import timeit

import blosc2
import numpy as np
from sklearn.datasets import load_digits, load_sample_image

from lowrank_array import LowRankArray

TOL = 0.01
rng = np.random.default_rng(0)


def sensors(m=10_000, n=500):  # 6 shared daily-ish drivers mixed into n channels + 0.5% noise
    t = np.arange(m)[:, None] / 1440
    drivers = np.sin(2 * np.pi * t * [1, 2, 3, 0.5, 0.14, 7] + rng.uniform(0, 6, 6))
    A = drivers @ rng.normal(size=(6, n))
    return A + 0.005 * A.std() * rng.normal(size=A.shape)


def spiky():
    A = sensors()
    A[rng.integers(0, len(A), 20), rng.integers(0, 500, 20)] += 10 * A.std()
    return A


def rel_err(A, B):
    return np.linalg.norm(A - np.asarray(B, float)) / np.linalg.norm(A)


def blosc_lossy(A):
    """Fewest mantissa bits (on float32) that still meet TOL, then zstd."""
    A = A.astype(np.float32)
    for bits in range(1, 24):
        b = blosc2.asarray(A, cparams=dict(
            codec=blosc2.Codec.ZSTD, clevel=5,
            filters=[blosc2.Filter.TRUNC_PREC, blosc2.Filter.BITSHUFFLE], filters_meta=[bits, 0]))
        if rel_err(A, b[:]) <= TOL:
            return b


data = {
    "synthetic sensors": sensors(),
    "sensors + 20 spikes": spiky(),
    "photo (real)": load_sample_image("china.jpg").mean(2),
    "digits 8x8 (real)": load_digits().data,
    "random noise": rng.normal(size=(2000, 500)),
}
print(f"size reduction vs float64, all lossy methods held to {TOL:.0%} total error")
print(f"{'dataset':<21}{'float32':>8}{'blosc2':>8}{'lowrank':>9}{'lowrank32':>11}{'rank':>6}"
      f"{'error':>8}{'worst element*':>16}")
for name, A in data.items():
    L, L32, b = LowRankArray(A, TOL), LowRankArray(A.astype(np.float32), TOL), blosc_lossy(A)
    worst = np.abs(A - np.asarray(L)).max() / A.std()
    print(f"{name:<21}{2:>7.1f}x{A.nbytes / b.schunk.cbytes:>7.1f}x{A.nbytes / L.nbytes:>8.1f}x"
          f"{A.nbytes / L32.nbytes:>10.1f}x{str(L.rank):>6}{rel_err(A, L):>8.2%}{worst:>16.2f}")
print("* largest single-element error, in standard deviations of the data")

A = data["synthetic sensors"]
L, b, x = LowRankArray(A, TOL), blosc_lossy(A), rng.normal(size=A.shape[1])
print("\nspeed on synthetic sensors, median of 7 (microseconds)")
print(f"{'operation':<21}{'numpy':>10}{'blosc2':>10}{'lowrank':>10}")
for op, fs in {
    "one element": (lambda: A[5000, 250], lambda: b[5000, 250], lambda: L[5000, 250]),
    "one row": (lambda: A[5000].copy(), lambda: b[5000], lambda: L[5000]),
    "matrix @ vector": (lambda: A @ x, lambda: b[:] @ x, lambda: L @ x),
    "rebuild everything": (lambda: A.copy(), lambda: b[:], lambda: np.asarray(L)),
    "append 100 rows": (lambda: np.vstack([A, A[:100]]), None, None),
}.items():
    def us(f, n=20):
        return f"{np.median(timeit.repeat(f, number=n, repeat=7)) / n * 1e6:>10.1f}"
    if fs[1] is None:
        P = LowRankArray(A, TOL)
        print(f"{op:<21}{us(fs[0])}{'-':>10}{us(lambda: P.append(A[:100]), 5)}")
    else:
        print(f"{op:<21}" + "".join(map(us, fs)))
print(f"{'initial compress':<21}{'-':>10}{'-':>10}"
      f"{np.median(timeit.repeat(lambda: LowRankArray(A, TOL), number=1, repeat=3)) * 1e6:>10.0f}")
