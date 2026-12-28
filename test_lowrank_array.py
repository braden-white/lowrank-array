"""Run: python3 test_lowrank_array.py"""
import pickle

import numpy as np

from lowrank_array import LowRankArray

rng = np.random.default_rng(0)


def correlated(m, n, k, noise=0.002, dtype=float):
    A = rng.normal(size=(m, k)) @ rng.normal(size=(k, n))
    return (A + noise * np.linalg.norm(A) / np.sqrt(m * n) * rng.normal(size=(m, n))).astype(dtype)


def rel_err(A, L):
    return np.linalg.norm(A.astype(float) - np.asarray(L)) / np.linalg.norm(A.astype(float))


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return
    raise AssertionError(f"expected {exc.__name__}")


def test_error_and_size():
    for dtype in (np.float32, np.float64):
        for tol in (0.3, 0.05, 0.01, 0.003):
            A = correlated(400, 150, 8, dtype=dtype)
            L = LowRankArray(A, tol)
            assert L.dtype == dtype and L.rank <= 8 and L.nbytes < A.nbytes / 10
            assert rel_err(A, L) <= tol + 1e-6
            assert abs(rel_err(A, L) - L.error_bound) < 1e-5


def test_fallback_is_lossless():
    A = rng.normal(size=(100, 80))
    L = LowRankArray(A, 0.01)
    assert L.rank is None and L.nbytes == A.nbytes and np.array_equal(L, A)
    L[0][:] = 99  # results are copies
    assert np.array_equal(L, A)


def test_indexing_and_matmul_match_numpy():
    mask = np.arange(60) % 3 == 0
    keys = [3, -1, slice(2, 9), (4, 5), (-1, -2), (slice(None), 3), (2, slice(1, 7)),
            (slice(0, 50, 7), slice(None, None, -2)), ([1, 5, 9], [2, 2, 0]), [4, 1], [],
            ([4, 1], slice(3)), (slice(5), [3, 0]), mask, (mask, 1), (np.int64(3), [1, 2])]
    for A in (correlated(60, 40, 3), rng.normal(size=(60, 40))):
        L = LowRankArray(A, 0.01)
        full = np.asarray(L)
        for key in keys:
            assert np.shape(L[key]) == np.shape(full[key]), key
            assert np.allclose(L[key], full[key]), key
        for x in (rng.normal(size=40), rng.normal(size=(40, 5))):
            assert np.allclose(L @ x, full @ x)
        for x in (rng.normal(size=60), rng.normal(size=(5, 60))):
            assert np.allclose(x @ L, x @ full)
        for bad in (60, (0, 40), (0, 0, 0), None, 1.5, np.ones((60, 40), bool)):
            raises(IndexError, L.__getitem__, bad)


def test_append_keeps_guarantee():
    for sizes in ([1] * 300, [7, 50, 1, 200], [300]):
        A = correlated(sum(sizes), 60, 5)
        L, at = LowRankArray(np.empty((0, 60)), 0.02), 0
        for b in sizes:
            L.append(A[at:at + b])
            at += b
            assert rel_err(A[:at], L) <= L.error_bound + 1e-9 <= 0.02 + 2e-9
        assert L.shape == A.shape and L.rank is not None and L.nbytes < A.nbytes / 3
    # data "changes character", new directions learned, storage gives up safely
    old, new = correlated(200, 60, 3), correlated(200, 60, 4)
    L = LowRankArray(old, 0.01)
    L.append(new)
    assert 3 < L.rank <= 7 and rel_err(np.vstack([old, new]), L) <= 0.01 + 1e-9
    noise = rng.normal(size=(200, 60))
    L.append(noise)
    assert L.rank is None and rel_err(np.vstack([old, new, noise]), L) <= 0.01 + 1e-9


def test_shrink():
    A = rng.normal(size=(500, 30)) * 0.6 ** np.arange(30) @ rng.normal(size=(30, 200))
    L, last = LowRankArray(A, 1e-4), np.inf
    for tol in (0.001, 0.01, 0.1, 0.5):
        L.shrink(tol)
        assert L.nbytes < last and rel_err(A, L) <= L.error_bound + 1e-9 <= tol + 2e-9
        last = L.nbytes
    raises(ValueError, L.shrink, 0.1)


def test_edge_cases():
    Z = LowRankArray(np.zeros((20, 10)))
    assert Z.rank == 0 and not np.asarray(Z).any() and Z[1, 1] == 0 and Z.error_bound == 0
    Z.append(np.ones((5, 10)))
    assert np.allclose(np.asarray(Z)[-5:], 1)
    assert LowRankArray(np.arange(12).reshape(3, 4), 0).dtype == float
    for bad in ([1, 2], [[np.nan, 1]], [[np.inf, 1]], np.empty((3, 0))):
        raises(ValueError, LowRankArray, bad)
    raises(TypeError, LowRankArray, [["a", "b"]])
    raises(ValueError, LowRankArray, [[1.0]], tol=1)
    L = LowRankArray(correlated(50, 50, 2))
    raises(ValueError, L.append, np.ones(3))
    before = np.asarray(L)
    raises(ValueError, L.append, np.full(50, np.nan))
    assert np.array_equal(before, L) and np.array_equal(before, pickle.loads(pickle.dumps(L)))
    src = correlated(50, 50, 2)
    LowRankArray(src).append(src)
    assert src.flags.writeable


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name)
