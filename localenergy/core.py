"""Core routines for the paper

    C. Dede and K. M. Popat,
    "Exact local energies of line graphs and their iterates".

Notation (as in the paper)
--------------------------
E(G)            adjacency energy, sum of |eigenvalues| of A(G)
ell_G(v)        local energy E(G) - E(G - v)            (Espinal--Rada)
Q(H)            signless Laplacian D(H) + A(H)
phi(q)          (2 - q)_+
Dtilde(H)       sum_i phi(q_i(H)) over all n eigenvalues of Q(H)

Identities used (Lemma 2.3, Lemma 2.4 and Theorem 3.2 of the paper)
    E(L(H))            = 4(m - n) + 2 Dtilde(H)
    ell_{L(H)}(v_f)    = 4 - 2 [Dtilde(H - f) - Dtilde(H)]
"""
from __future__ import annotations

import numpy as np
import networkx as nx
import sympy as sp
from scipy.optimize import brentq

TOL = 1e-9
mu = sp.Symbol("mu")


# ----------------------------------------------------------------------------
# basic spectral quantities
# ----------------------------------------------------------------------------
def energy(A) -> float:
    """Adjacency energy of a symmetric matrix."""
    A = np.asarray(A, dtype=float)
    if A.size == 0:
        return 0.0
    return float(np.abs(np.linalg.eigvalsh(A)).sum())


def vertex_local_energies(G: nx.Graph) -> dict:
    """ell_G(v) = E(G) - E(G - v) for every vertex v (direct definition)."""
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes)
    E = energy(A)
    out = {}
    for i, v in enumerate(nodes):
        keep = [j for j in range(len(nodes)) if j != i]
        out[v] = E - energy(A[np.ix_(keep, keep)])
    return out


def signless_laplacian(H: nx.Graph, nodelist=None) -> np.ndarray:
    nodes = list(H.nodes()) if nodelist is None else list(nodelist)
    A = nx.to_numpy_array(H, nodelist=nodes)
    return np.diag(A.sum(axis=1)) + A


def phi(q: float) -> float:
    return max(0.0, 2.0 - float(q))


def dtilde(H: nx.Graph) -> float:
    q = np.linalg.eigvalsh(signless_laplacian(H))
    return float(sum(phi(x) for x in q))


def line_graph_energy_via_Q(H: nx.Graph) -> float:
    """Lemma 2.3: E(L(H)) = 4(m - n) + 2 Dtilde(H)."""
    n, m = H.number_of_nodes(), H.number_of_edges()
    return 4.0 * (m - n) + 2.0 * dtilde(H)


def line_local_energy_via_Q(H: nx.Graph, f) -> float:
    """Lemma 2.4: ell_{L(H)}(v_f) = 4 - 2[Dtilde(H - f) - Dtilde(H)]."""
    Hf = H.copy()
    Hf.remove_edge(*f)
    return 4.0 - 2.0 * (dtilde(Hf) - dtilde(H))


def line_local_energies_via_Q(H: nx.Graph) -> dict:
    base = dtilde(H)
    out = {}
    for f in H.edges():
        Hf = H.copy()
        Hf.remove_edge(*f)
        out[f] = 4.0 - 2.0 * (dtilde(Hf) - base)
    return out


def iterated_line_graph(G: nx.Graph, k: int) -> nx.Graph:
    H = nx.convert_node_labels_to_integers(G)
    for _ in range(k):
        H = nx.convert_node_labels_to_integers(nx.line_graph(H))
    return H


def is_walk_regular(G: nx.Graph, tol: float = 1e-8) -> bool:
    A = nx.to_numpy_array(G)
    n = len(A)
    P = np.eye(n)
    for _ in range(n):
        P = P @ A
        d = np.diag(P)
        if d.max() - d.min() > tol * max(1.0, abs(d).max()):
            return False
    return True


def summary(values, digits: int = 10):
    a = np.array(list(values), dtype=float)
    return float(a.min()), float(a.max()), len(set(np.round(a, digits - 2)))


# ----------------------------------------------------------------------------
# Theorem 3.2: the rank-one secular equation for an arbitrary graph H, edge f
# ----------------------------------------------------------------------------
def secular_data(H: nx.Graph, f, cluster_tol: float = 1e-7):
    """Distinct eigenvalues theta_j of Q(H) and weights c_j = x_f^T P_j x_f."""
    nodes = list(H.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    Q = signless_laplacian(H, nodes)
    w, V = np.linalg.eigh(Q)
    x = np.zeros(len(nodes))
    x[idx[f[0]]] = x[idx[f[1]]] = 1.0
    proj = (V.T @ x) ** 2
    thetas, cs, mults = [], [], []
    for val, c in zip(w, proj):
        if thetas and abs(val - thetas[-1]) < cluster_tol:
            cs[-1] += c
            mults[-1] += 1
        else:
            thetas.append(val)
            cs.append(c)
            mults.append(1)
    return np.array(thetas), np.array(cs), np.array(mults)


def secular_roots(thetas, cs, active_tol: float = 1e-10):
    """Roots of F(mu) = 1 + sum_j c_j/(mu - theta_j) (one below, one per gap)."""
    act = [(t, c) for t, c in zip(thetas, cs) if c > active_tol]
    act.sort()
    F = lambda z: 1.0 + sum(c / (z - t) for t, c in act)
    roots = []
    lo = min(t for t, _ in act) - 10.0 - 10.0 * sum(c for _, c in act)
    bounds = [lo] + [t for t, _ in act]
    for a, b in zip(bounds[:-1], bounds[1:]):
        eps = 1e-12 * (1.0 + abs(b))
        a_ = a if a == lo else a + eps
        roots.append(brentq(F, a_, b - eps, xtol=1e-15, rtol=1e-15, maxiter=500))
    return np.array(roots), [t for t, _ in act]


def line_local_energy_secular(H: nx.Graph, f) -> float:
    """Theorem 3.2: ell = 4 - 2[sum_t phi(mu_t) - sum_{j active} phi(theta_j)]."""
    thetas, cs, _ = secular_data(H, f)
    roots, act = secular_roots(thetas, cs)
    return 4.0 - 2.0 * (sum(phi(z) for z in roots) - sum(phi(t) for t in act))


# ----------------------------------------------------------------------------
# Theorem 4.3: 1-walk-regular graphs, exact secular polynomial from spectrum
# ----------------------------------------------------------------------------
def secular_polynomial_from_weights(thetas, cs):
    """Monic numerator of 1 + sum c_j/(mu - theta_j) (exact sympy input)."""
    terms = [(sp.nsimplify(t), sp.nsimplify(c)) for t, c in zip(thetas, cs)
             if sp.nsimplify(c) != 0]
    F = 1 + sum(c / (mu - t) for t, c in terms)
    num = sp.numer(sp.together(F))
    P = sp.Poly(sp.expand(num), mu)
    return sp.Poly(P.monic().as_expr(), mu), [t for t, _ in terms]


def one_walk_regular_weights(r, n, spectrum):
    """c_j = 2 m_j theta_j / (n r) with theta_j = r + lambda_j (Lemma 4.1)."""
    thetas = [r + lam for lam, _ in spectrum]
    cs = [sp.Rational(2) * m * (r + lam) / (n * r) for lam, m in spectrum]
    return thetas, cs


def drg_quotient_matrix(b, c):
    """Matrix M of A on the distance partition of a vertex (columns = images)."""
    d = len(b)
    k = b[0]
    bb = list(b) + [0]
    cc = [0] + list(c)
    M = sp.zeros(d + 1, d + 1)
    for i in range(d + 1):
        M[i, i] = k - bb[i] - cc[i]
        if i >= 1:
            M[i - 1, i] = bb[i - 1]
        if i <= d - 1:
            M[i + 1, i] = cc[i + 1]
    return M


def drg_secular_polynomial(b, c):
    """Proposition 4.7: exact secular polynomial S(mu) of a distance-regular graph with
    intersection array {b_0,...,b_{d-1}; c_1,...,c_d}:
        F(mu) = 1 + 2[R_00(mu - k) + R_10(mu - k)],  R = (zI - M)^{-1}.
    Returns (S, active distinct Q-eigenvalues as exact algebraic numbers)."""
    k = b[0]
    M = drg_quotient_matrix(b, c)
    z = sp.Symbol("z")
    R = (z * sp.eye(M.shape[0]) - M).inv()
    F = 1 + 2 * (R[0, 0] + R[1, 0])
    F = sp.cancel(sp.together(F.subs(z, mu - k)))
    num, den = sp.fraction(F)
    S = sp.Poly(sp.expand(num), mu).monic()
    D = sp.Poly(sp.expand(den), mu).monic()
    return S, D


def drg_line_local_energy(b, c, digits: int = 30):
    """ell_{L(G)} for a distance-regular G, from its intersection array only."""
    S, D = drg_secular_polynomial(b, c)
    roots = [sp.re(z) for z in S.nroots(n=digits, maxsteps=200)]
    act = [sp.re(z) for z in D.nroots(n=digits, maxsteps=200)]
    val = 4 - 2 * (sum(max(0, 2 - z) for z in roots) - sum(max(0, 2 - t) for t in act))
    return sp.N(val, digits), S, D


def drg_order(b, c):
    ks = [1]
    for i in range(len(b)):
        ks.append(ks[-1] * b[i] / c[i])
    return int(sum(ks))
