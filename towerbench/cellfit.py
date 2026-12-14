"""Deck-conditioned rating: one strength per (model, deck) cell.

The model of the technical report (https://ofthevalley.cc/blog/towerbench-eval/), for model ``i``
holding deck ``d`` against model ``j`` holding deck ``e``::

    logit P[(i, d) beats (j, e)] = theta(i, d) - theta(j, e) + c(d, e) + v(i, e) - v(j, d)

    theta(i, d) = a(i) + b(i, d)   how well model i plays deck d
    v(i, e)                        how well model i does against deck e, whatever it holds
    c(d, e) = -c(e, d)             deck matchup, shared by all models

Gaussian priors: ``a ~ N(0, sa^2)``, ``b ~ N(0, tau^2)``, ``c ~ N(0, sc^2)``, ``v ~ N(0, sv^2)``.
Constraints make the tables identifiable: ``a`` sums to zero; each deck's matchups average to zero
over the meta (``sum_e w(e) c(d, e) = 0``); each model's ``v`` averages to zero over the meta and
each deck's ``v`` to zero over the models. The fit is the posterior mode (Newton's method); its
Hessian gives the Laplace covariance used for intervals and the stopping test.

Board scores are win rates against the field: the other models, each holding a deck drawn from
the meta weights ``w``.
"""
from __future__ import annotations

import numpy as np

ELO = 400.0 / np.log(10.0)


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(x):
    return np.log(x / (1.0 - x))


def null_space(A: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of the null space of ``A`` (columns)."""
    _, s, vh = np.linalg.svd(A, full_matrices=True)
    rank = int((s > rcond * s.max()).sum()) if s.size else 0
    return vh[rank:].T


class Layout:
    """Where each table sits in the parameter vector, and a basis ``Z`` of the constrained space
    (orthonormal within each block, so an iid prior on the reduced coordinates is the iid prior on
    the table)."""

    def __init__(self, N: int, D: int, w, use_c: bool = True, use_v: bool = True):
        self.N, self.D = N, D
        self.w = np.asarray(w, float) / np.sum(w)
        self.cp = [(p, q) for p in range(D) for q in range(p + 1, D)] if use_c else []
        self.ci = {pq: k for k, pq in enumerate(self.cp)}
        self.hv = use_v
        self.ob = N
        self.oc = N + N * D
        self.ov = self.oc + len(self.cp)
        self.P = self.ov + (N * D if use_v else 0)
        blocks = [null_space(np.ones((1, N))), np.eye(N * D)]
        if self.cp:
            A = np.zeros((D, len(self.cp)))
            for k, (p, q) in enumerate(self.cp):
                A[p, k] = self.w[q]
                A[q, k] = -self.w[p]
            blocks.append(null_space(A))
        if use_v:
            A = np.zeros((N + D, N * D))
            for p in range(N):
                A[p, p * D:(p + 1) * D] = self.w
            for q in range(D):
                A[N + q, q::D] = 1
            blocks.append(null_space(A))
        self.Z = np.zeros((self.P, sum(b.shape[1] for b in blocks)))
        self.zslices = []
        r = c = 0
        for b in blocks:
            self.Z[r:r + b.shape[0], c:c + b.shape[1]] = b
            self.zslices.append(slice(c, c + b.shape[1]))
            r += b.shape[0]
            c += b.shape[1]

    def design(self, i, d, j, e) -> np.ndarray:
        """One row per matchup: the derivative of its logit in the full parameter vector."""
        N, D = self.N, self.D
        i, d, j, e = (np.asarray(x, int) for x in (i, d, j, e))
        G = len(i)
        X = np.zeros((G, self.P))
        r = np.arange(G)
        np.add.at(X, (r, i), 1.0)
        np.add.at(X, (r, j), -1.0)
        np.add.at(X, (r, self.ob + i * D + d), 1.0)
        np.add.at(X, (r, self.ob + j * D + e), -1.0)
        if self.cp:
            for g in range(G):
                p, q = int(d[g]), int(e[g])
                if p < q:
                    X[g, self.oc + self.ci[(p, q)]] += 1.0
                elif q < p:
                    X[g, self.oc + self.ci[(q, p)]] -= 1.0
        if self.hv:
            np.add.at(X, (r, self.ov + i * D + e), 1.0)
            np.add.at(X, (r, self.ov + j * D + d), -1.0)
        return X

    def unpack(self, beta: np.ndarray) -> dict:
        N, D = self.N, self.D
        a = beta[:N]
        b = beta[self.ob:self.oc].reshape(N, D)
        c = np.zeros((D, D))
        for k, (p, q) in enumerate(self.cp):
            c[p, q] = beta[self.oc + k]
            c[q, p] = -c[p, q]
        v = beta[self.ov:].reshape(N, D) if self.hv else np.zeros((N, D))
        return {"a": a, "b": b, "theta": a[:, None] + b, "c": c, "v": v}


def aggregate(i, d, j, e, y):
    """Collapse games into distinct matchups ``(i, d, j, e)`` with ``(i, d) < (j, e)``.
    ``y`` is the score of the first cell (1, 0, or 0.5 for a draw). Returns ``i, d, j, e, wins, n``."""
    key: dict[tuple, list[float]] = {}
    for g in range(len(i)):
        a, b = (int(i[g]), int(d[g])), (int(j[g]), int(e[g]))
        yy = float(y[g])
        if a > b:
            a, b, yy = b, a, 1.0 - yy
        t = key.setdefault(a + b, [0.0, 0.0])
        t[0] += yy
        t[1] += 1.0
    K = np.array(list(key.keys()), int).reshape(-1, 4)
    V = np.array(list(key.values()), float).reshape(-1, 2)
    return K[:, 0], K[:, 1], K[:, 2], K[:, 3], V[:, 0], V[:, 1]


def fit(N: int, D: int, w, i, d, j, e, wins, n, sa: float = 3.0, tau: float = 1.2, sc: float = 1.0,
        sv: float = 0.3, use_c: bool = True, use_v: bool = True, iters: int = 60, cov: bool = False) -> dict:
    """Posterior mode over the matchups ``(i, d, j, e)`` with ``wins`` of ``n`` games each.
    Returns the tables (``theta``, ``c``, ``v``, ``a``, ``b``), the layout ``L``, the reduced mode
    ``z`` and, with ``cov``, its Laplace covariance ``Sigma_z``."""
    L = Layout(N, D, w, use_c, use_v)
    X = L.design(i, d, j, e) @ L.Z
    scales = [sa, tau] + ([sc] if L.cp else []) + ([sv] if L.hv else [])
    prec = np.zeros(L.Z.shape[1])
    for sl, s in zip(L.zslices, scales):
        prec[sl] = 1.0 / s ** 2
    z = np.zeros(L.Z.shape[1])
    wins = np.asarray(wins, float)
    n = np.asarray(n, float)
    for it in range(iters):
        p = sig(X @ z)
        g = X.T @ (wins - n * p) - prec * z
        H = (X * (n * p * (1 - p))[:, None]).T @ X + np.diag(prec)
        step = np.linalg.solve(H, g)
        z = z + step
        if np.max(np.abs(step)) < 1e-9:
            break
    out = L.unpack(L.Z @ z)
    out.update(L=L, z=z, iters=it + 1)
    if cov:
        out["Sigma_z"] = np.linalg.inv(H)
    return out


def predict(f: dict, i, d, j, e):
    """P[(i, d) beats (j, e)] at a fit."""
    return sig(f["theta"][i, d] - f["theta"][j, e] + f["c"][d, e] + f["v"][i, e] - f["v"][j, d])


def field(theta, c, v, w) -> dict:
    """Board scores: win rates against the field. The arrays may carry leading sample dimensions.

    ``W[i, d]``     model i with deck d, against another model holding a meta deck
    ``A[i, h]``     model i with a meta deck, against another model holding deck h
    ``pbar[i, j]``  model i against model j, both holding meta decks
    ``O[i]``        Overall: ``W`` averaged over the meta
    ``P[i, d, j, h]`` every matchup (zero where ``i == j``)
    """
    w = np.asarray(w, float) / np.sum(w)
    N = theta.shape[-2]
    lg = (theta[..., :, :, None, None] - theta[..., None, None, :, :] + c[..., None, :, None, :]
          + v[..., :, None, None, :] - np.swapaxes(v, -1, -2)[..., None, :, :, None])
    P = sig(lg) * (1 - np.eye(N))[:, None, :, None]
    W = np.einsum("...idjh,h->...id", P, w) / (N - 1)
    A = np.einsum("...idjh,d->...ih", P, w) / (N - 1)
    pbar = np.einsum("...idjh,d,h->...ij", P, w, w) + 0.5 * np.eye(N)
    return {"W": W, "A": A, "pbar": pbar, "O": W @ w, "P": P}


def elo(x, baseline: float, rating: float = 1200.0):
    """Elo-style display of a win rate against the field: the Baseline's Overall score ``baseline``
    sits at ``rating``; 400 points is a tenfold ratio of odds against the field."""
    return rating + ELO * (logit(np.asarray(x, float)) - logit(baseline))
