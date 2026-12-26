"""Section 7: Chang graphs, L(K6 - e), the octahedron, and Rada's adjusted local energy."""
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402


def seidel_switch(G, S):
    S = set(S)
    H = G.copy()
    for u in S:
        for v in G.nodes():
            if v in S:
                continue
            if H.has_edge(u, v):
                H.remove_edge(u, v)
            else:
                H.add_edge(u, v)
    return H


def chang_graphs():
    T8 = nx.line_graph(nx.complete_graph(8))
    sets = {
        "4K2": [(0, 1), (2, 3), (4, 5), (6, 7)],
        "C8": [(i, (i + 1) % 8) for i in range(8)],
        "C3+C5": [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (5, 6), (6, 7), (3, 7)],
    }
    out = {}
    for name, S in sets.items():
        S = [tuple(sorted(e)) for e in S]
        S = [e if e in T8 else (e[1], e[0]) for e in S]
        out[name] = nx.convert_node_labels_to_integers(seidel_switch(T8, S))
    return T8, out


def main():
    T8, chang = chang_graphs()
    for name, G in chang.items():
        A = nx.to_numpy_array(G)
        spec = Counter(np.round(np.linalg.eigvalsh(A), 6))
        tri = Counter(sum(nx.triangles(G.subgraph(list(G[u]))).values()) // 3 for u in G)
        lo, hi, d = le.summary(le.vertex_local_energies(G).values())
        print(f"Chang graph (switching set {name}): spectrum {dict(sorted(spec.items()))}, "
              f"walk-regular {le.is_walk_regular(G)}, isomorphic to T(8): {nx.is_isomorphic(G, T8)}")
        print(f"    triangles inside N(u): {dict(tri)}  -> not vertex-transitive; local energy in [{lo:.12f}, {hi:.12f}]")

    G = nx.complete_graph(6)
    G.remove_edge(0, 1)
    qmin = []
    x = sp.Symbol("x")
    for f in G.edges():
        H = G.copy()
        H.remove_edge(*f)
        Qm = sp.Matrix(le.signless_laplacian(H).astype(int))
        cp = sp.factor(Qm.charpoly(x).as_expr())
        qmin.append((f, float(min(np.linalg.eigvalsh(le.signless_laplacian(H)))), cp))
    print("K6 - e: min over f of lambda_min(Q(K6 - e - f)) =", round(min(t[1] for t in qmin), 12))
    for f, v, cp in qmin[:3]:
        print(f"    f={f}: lambda_min = {v:.12f}; char. poly of Q = {cp}")
    L = nx.line_graph(G)
    lo, hi, _ = le.summary(le.vertex_local_energies(L).values())
    E = le.energy(nx.to_numpy_array(L))
    print(f"L(K6 - e): order {L.number_of_nodes()}, degrees {sorted(set(dict(L.degree()).values()))}, "
          f"local energy in [{lo:.12f}, {hi:.12f}], E = {E:.12f}, walk-regular {le.is_walk_regular(L)}")
    n = L.number_of_nodes()
    print(f"    Rada's correction constant kappa = E/n - c/2 = {E/n - 2:.12f} (= 2/7), adjusted local energy E/n = {E/n:.12f}")

    O = nx.complete_multipartite_graph(2, 2, 2)
    lo, _, _ = le.summary(le.vertex_local_energies(O).values())
    lo2, _, _ = le.summary(le.vertex_local_energies(nx.line_graph(O)).values())
    print(f"Octahedron K_(2,2,2) = L(K4): local energy {lo:.12f} (6 - 2 sqrt 5 = {6-2*np.sqrt(5):.12f}); "
          f"L(K_(2,2,2)): {lo2:.12f}")


if __name__ == "__main__":
    main()
