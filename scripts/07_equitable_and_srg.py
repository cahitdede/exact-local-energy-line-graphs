"""Theorem 6.1 (quotient matrices T and That), Theorem 6.3 / Table 1 (strongly regular
graphs), the closed forms of Table 3 and Example 6.4 (Moebius-Kantor graph)."""
import os
import sys
from math import cos, isqrt, pi, sqrt

import networkx as nx
import sympy as sp
from networkx.algorithms.isomorphism import GraphMatcher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402

mu = le.mu


def hat(T):
    H = T.copy()
    H[0, 0] -= 2
    H[0, 1] -= 2
    return H


def roots(poly):
    return sorted(float(sp.re(z)) for z in sp.Poly(poly, mu).nroots(n=40, maxsteps=500))


def ell_from_T(T):
    """Theorem 6.1: 4 - 2 [sum phi(eig That) - sum phi(eig T)]."""
    s = [sum(le.phi(x) for x in roots(M.charpoly(mu).as_expr())) for M in (hat(T), T)]
    return 4 - 2 * (s[0] - s[1])


def T_from_array(b, c):
    M = le.drg_quotient_matrix(b, c)
    return M + b[0] * sp.eye(M.shape[0])


def direct(G):
    v = list(le.line_local_energies_via_Q(nx.convert_node_labels_to_integers(G)).values())
    return min(v), max(v)


def table_3():
    print("Table 3: closed forms in terms of the roots mu_1 < mu_2 < ... of S_G")
    rows = {
        "K4": ([3], [1], lambda m: 6 - 2 * sqrt(5)),
        "K33": ([3, 2], [1, 3], lambda m: 7 - sqrt(17)),
        "Petersen": ([3, 2], [1, 1], lambda m: 2 * m[0] + 2),
        "cube": ([3, 2, 1], [1, 2, 3], lambda m: 2 * m[0]),
        "Heawood": ([3, 2, 2], [1, 1, 3], lambda m: 2 * m[0] - 2 + 2 * sqrt(2)),
        "Pappus": ([3, 2, 2, 1], [1, 1, 2, 3], lambda m: 2 * m[0] - 2 + 2 * sqrt(3)),
        "Coxeter": ([3, 2, 2, 1], [1, 1, 1, 2], lambda m: 2 * sum(m[:2]) - 4 + 2 * sqrt(2)),
        "Tutte 8-cage": ([3, 2, 2, 2], [1, 1, 1, 3], lambda m: 2 * m[0] + 2),
        "dodecahedron": ([3, 2, 1, 1, 1], [1, 1, 1, 2, 3], lambda m: 2 * sum(m[:2]) - 4 + 2 * sqrt(5)),
        "Desargues": ([3, 2, 2, 1, 1], [1, 1, 2, 2, 3], lambda m: 2 * sum(m[:2]) - 2),
        "Tutte 12-cage": ([3, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 3],
                          lambda m: 2 * sum(m[:2]) - 8 + 2 * sqrt(2) + 2 * sqrt(6)),
        "Biggs-Smith": ([3, 2, 2, 2, 1, 1, 1], [1, 1, 1, 1, 1, 1, 3],
                        lambda m: 2 * sum(m[:3]) - 11 + sqrt(17) + 4 * cos(pi / 9)),
        "Foster": ([3, 2, 2, 2, 2, 1, 1, 1], [1, 1, 1, 1, 2, 2, 2, 3],
                   lambda m: 2 * sum(m[:3]) - 8 + 2 * sqrt(6)),
    }
    for name, (b, c, f) in rows.items():
        S, _ = le.drg_secular_polynomial(b, c)
        That = hat(T_from_array(b, c)).charpoly(mu).as_expr()
        ratio = sp.cancel(That / S.as_expr())
        m = roots(S.as_expr())
        err = abs(f(m) - ell_from_T(T_from_array(b, c)))
        assert ratio in (1, mu) and err < 1e-9 and m[0] < 2
        print(f"   {name:14s} char. poly of That / S_G = {ratio};  closed form error {err:.1e}")


def srg_cubic():
    r, a, c = sp.symbols("r a c")
    T = sp.Matrix([[r, r, 0], [1, r + a, r - 1 - a], [0, c, 2 * r - c]])
    closed = mu**3 - (4 * r + a - c - 2) * mu**2 + ((5 * r - 2 - 3 * c) * (r - 1) + a * (3 * r - 2)) * mu \
        - 2 * (r - 2) * (r * (r - 1 + a) - c * (r - 1))
    print("Equation (8), cubic of a strongly regular graph:",
          sp.expand(hat(T).charpoly(mu).as_expr() - closed) == 0)


def feasible_small(rmax=60):
    """Feasible parameters (n,r,a,c), c >= 1, with r + tau < 4, except those of K_{p,p}."""
    out = []
    for r in range(2, rmax + 1):
        for a in range(0, r - 1):
            for c in range(1, r + 1):
                if (r * (r - 1 - a)) % c or (a == 0 and c == r):
                    continue
                n = 1 + r + r * (r - 1 - a) // c
                D = (a - c)**2 + 4 * (r - c)
                num = 2 * r + (n - 1) * (a - c)
                if num:
                    q = isqrt(D)
                    if q * q != D or D == 0 or num % q or (n - 1 - num // q) % 2:
                        continue
                    if n - 1 - abs(num // q) < 0:
                        continue
                if r + ((a - c) - sqrt(D)) / 2 < 4 - 1e-12:
                    out.append((n, r, a, c))
    return sorted(out)


def theorem_6_3():
    print("Theorem 6.3: feasible parameters with r + tau < 4 (r <= 60, K_{p,p} omitted):")
    params = feasible_small()
    print("  ", params)
    assert params == [(5, 2, 0, 1), (6, 4, 2, 4), (9, 4, 1, 2), (9, 6, 3, 6), (10, 3, 0, 1),
                      (13, 6, 2, 3), (15, 6, 1, 3), (16, 5, 0, 2)]
    sq13 = {x * x % 13 for x in range(1, 13)}
    graphs = {
        "K22": (nx.cycle_graph(4), (2, 0, 2)), "C5": (nx.cycle_graph(5), (2, 0, 1)),
        "K33": (nx.complete_bipartite_graph(3, 3), (3, 0, 3)),
        "K44": (nx.complete_bipartite_graph(4, 4), (4, 0, 4)),
        "K222": (nx.complete_multipartite_graph(2, 2, 2), (4, 2, 4)),
        "K333": (nx.complete_multipartite_graph(3, 3, 3), (6, 3, 6)),
        "K3xK3": (nx.cartesian_product(nx.complete_graph(3), nx.complete_graph(3)), (4, 1, 2)),
        "Petersen": (nx.petersen_graph(), (3, 0, 1)),
        "folded 5-cube": (nx.Graph([(i, i ^ s) for i in range(16) for s in (1, 2, 4, 8, 15)]), (5, 0, 2)),
        "Paley 13": (nx.Graph([(i, j) for i in range(13) for j in range(i) if (i - j) % 13 in sq13]), (6, 2, 3)),
        "compl. of T(6)": (nx.complement(nx.line_graph(nx.complete_graph(6))), (6, 1, 3)),
    }
    for name, (G, (r, a, c)) in graphs.items():
        val = ell_from_T(T_from_array([r, r - 1 - a], [1, c]))
        lo, hi = direct(G)
        assert abs(lo - val) < 1e-9 and abs(hi - val) < 1e-9
        print(f"   {name:15s} ({G.number_of_nodes()},{r},{a},{c}): ell = {val:.10f}  (direct [{lo:.10f}, {hi:.10f}])")
    print("   9 - sqrt(41) =", 9 - sqrt(41))


def example_6_4():
    G = nx.LCF_graph(16, [5, -5], 8)
    stab = [g for g in GraphMatcher(G, G).isomorphisms_iter() if g[0] == 0]
    cells, seen = [], set()
    for v in G:
        if v not in seen:
            o = {g[v] for g in stab}
            seen |= o
            cells.append(o)
    cells.sort(key=lambda o: (nx.shortest_path_length(G, 0, min(o)), len(o)))
    M = sp.Matrix([[sum(1 for w in G[min(c)] if w in d) for d in cells] for c in cells])
    T = M + 3 * sp.eye(len(cells))
    m = [x for x in roots(hat(T).charpoly(mu).as_expr()) if x > 1e-9]
    val = ell_from_T(T)
    lo, hi = direct(G)
    print("Example 6.4: Moebius-Kantor graph, distance-regular:", nx.is_distance_regular(G))
    print("   orbit sizes:", [len(c) for c in cells], "  That =", hat(T).tolist())
    print("   char. poly of That:", sp.factor(hat(T).charpoly(mu).as_expr()))
    print("   char. poly of T   :", sp.factor(T.charpoly(mu).as_expr()))
    print(f"   ell = {val:.10f}, closed form {2*(m[0]+m[1])-6+2*sqrt(3):.10f}, direct [{lo:.10f}, {hi:.10f}]")
    assert abs(val - lo) < 1e-9 and abs(val - hi) < 1e-9


if __name__ == "__main__":
    table_3()
    srg_cubic()
    theorem_6_3()
    example_6_4()
