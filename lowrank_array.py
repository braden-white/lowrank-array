"""2-D array that stores itself as U @ V; never rebuilds the full matrix to be used."""
import numpy as np

def _rank_for(s, budget):
    """Smallest rank whose discarded singular values have total norm <= budget."""
    tail = np.append(np.sqrt(np.cumsum(s[::-1] ** 2))[::-1], 0.0)  # tail[k] = error at rank k
    k = int(np.sum(tail > budget))
    return k, float(tail[k])


def _check_tol(tol):
    if not 0 <= tol < 1:
        raise ValueError("tol must be in [0, 1)")
    return float(tol)

class LowRankArray:
    """Lossy compressed matrix with a cap on total error.

    Guarantees ||original - stored|| <= tol * ||original|| (Frobenius norm, i.e. over the
    whole array, not per element; float rounding is extra). Falls back to plain storage
    when factoring would not save memory. Read-only except for append() and shrink().
    """

    __array_ufunc__ = None  # makes `ndarray @ LowRankArray` call __rmatmul__

    def __init__(self, data, tol=0.01):
        self.tol = _check_tol(tol)
        data = self._validate(data)
        self.dtype = data.dtype
        self._U, self._V = data.copy(), None  # _V is None <=> stored uncompressed in _U
        self._norm = float(np.linalg.norm(data.astype(float)))
        self._err = 0.0  # upper bound on ||original - stored||
        self._compress()

    @staticmethod
    def _validate(data):
        data = np.asarray(data)
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError("need a 2-D array with at least one column")
        if data.dtype.kind in "iub":
            data = data.astype(float)
        if data.dtype.kind != "f":
            raise TypeError(f"need real numbers, got {data.dtype}")
        if not np.isfinite(data).all():
            raise ValueError("data contains NaN or infinity")
        return data

    def _compress(self):
        self._tried_at = len(self)
        if not len(self):
            return
        budget = max(self.tol * self._norm - self._err, 0.0)
        if self._V is None:
            left, basis = self._U.astype(float), None
        else:
            q, r = np.linalg.qr(self._V.T.astype(float))
            left, basis = self._U @ r.T, q.T
        P, s, W = np.linalg.svd(left, full_matrices=False)
        k, dropped = _rank_for(s, budget)
        m, n = self.shape
        if self._V is None and k * (m + n) >= m * n:
            return  # factoring doesn't save memory; keep the data as it is
        W = W[:k] if basis is None else W[:k] @ basis
        self._U = (P[:, :k] * s[:k]).astype(self.dtype)
        self._V = W.astype(self.dtype)
        self._err += dropped

    def append(self, rows):
        """Add rows; Each batch is held to `tol` on its own so errors don't compound."""
        rows = self._validate(np.atleast_2d(rows))
        if rows.shape[1] != self.shape[1]:
            raise ValueError(f"expected {self.shape[1]} columns, got {rows.shape[1]}")
        if not len(rows):
            return
        B = rows.astype(float)
        norm = float(np.linalg.norm(B))
        self._norm = float(np.hypot(self._norm, norm))
        # concatenate copies U each time; over-allocate if tiny appends get slow
        if self._V is None:
            self._U = np.concatenate([self._U, rows.astype(self.dtype)])
            if len(self) >= 2 * self._tried_at:  # retry on doubling, so the cost is amortised
                self._compress()
            return
        C = B @ self._V.T
        P, s, W = np.linalg.svd(B - C @ self._V, full_matrices=False)
        k, dropped = _rank_for(s, self.tol * norm)  # directions the current basis misses
        old = np.pad(self._U, ((0, 0), (0, k)))
        new = np.hstack([C, P[:, :k] * s[:k]]).astype(self.dtype)
        self._U = np.concatenate([old, new])
        self._V = np.concatenate([self._V, W[:k].astype(self.dtype)])
        self._err = float(np.hypot(self._err, dropped))
        m, n = self.shape
        if self.rank * (m + n) >= m * n:
            self._U, self._V, self._tried_at = self._U @ self._V, None, m

    def shrink(self, tol):
        """Re-compress in place to a looser tolerance. Already lost accuracy is not recoverable."""
        tol = _check_tol(tol)
        if tol < self.tol:
            raise ValueError(f"cannot tighten tol from {self.tol} to {tol}")
        self.tol = tol
        self._compress()

    @property
    def shape(self):
        return (self._U.shape[0], (self._U if self._V is None else self._V).shape[1])

    @property
    def rank(self):
        """Stored rank, or None when held uncompressed."""
        return None if self._V is None else self._V.shape[0]

    @property
    def nbytes(self):
        return self._U.nbytes + (0 if self._V is None else self._V.nbytes)

    @property
    def error_bound(self):
        """Upper bound on relative error, knowable without the original data."""
        return self._err / self._norm if self._norm else 0.0

    def __len__(self):
        return self._U.shape[0]

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key, slice(None))
        if len(key) != 2:
            raise IndexError("use a[rows] or a[rows, cols]")
        r, c = key
        r, c = (i if isinstance(i, slice) else self._index(i) for i in (r, c))
        if self._V is None:
            return np.array(self._U[r, c])[()]  # copy; callers must not edit storage
        if isinstance(r, slice) or isinstance(c, slice):
            return np.tensordot(self._U[r], self._V[:, c], 1)
        return (self._U[r] * self._V.T[c]).sum(-1)  # element (or NumPy-style paired indices)

    @staticmethod
    def _index(i):
        a = np.asarray(i)
        if a.size == 0 and a.ndim == 1:
            a = a.astype(int)
        if a.ndim > 1 or a.dtype.kind not in "iub" or (a.ndim == 0 and a.dtype.kind == "b"):
            raise IndexError("use integers, slices, or 1-D integer/boolean arrays")
        return a if a.ndim else int(a)

    def __matmul__(self, x):
        return self._U @ x if self._V is None else self._U @ (self._V @ x)

    def __rmatmul__(self, x):
        return x @ self._U if self._V is None else (x @ self._U) @ self._V

    def __array__(self, dtype=None, copy=None):
        """np.asarray(a) rebuilds the full matrix."""
        full = self._U.copy() if self._V is None else self._U @ self._V
        return full if dtype is None else full.astype(dtype)

    def __repr__(self):
        how = "uncompressed" if self._V is None else f"rank={self.rank}"
        return (f"LowRankArray(shape={self.shape}, dtype={self.dtype}, {how}, "
                f"nbytes={self.nbytes}, error<={self.error_bound:.2%})")
