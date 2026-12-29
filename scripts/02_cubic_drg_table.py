"""Table 2 and Table 3: the thirteen cubic distance-regular graphs.

The secular polynomial S_G and the local energy of L(G) are computed EXACTLY from
the intersection array alone (Theorem 4.2 and Corollary 6.2); for the twelve graphs that
are constructed explicitly the value is cross-checked against Lemma 2.3 on the graph.
"""
import itertools
import os
import sys

import networkx as nx
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402


def coxeter_graph():
    fano = [{0, 1, 3}, {1, 2, 4}, {2, 3, 5}, {3, 4, 6}, {4, 5, 0}, {5, 6, 1}, {6, 0, 2}]
    V = [frozenset(t) for t in itertools.combinations(range(7), 3) if set(t) not in fano]
    return nx.Graph([(a, b) for a, b in itertools.combinations(V, 2) if not (a & b)])


GRAPHS = {
    "K4": nx.complete_graph(4),
    "K33": nx.complete_bipartite_graph(3, 3),
    "Petersen": nx.petersen_graph(),
    "Cube Q3": nx.hypercube_graph(3),
    "Heawood": nx.heawood_graph(),
    "Pappus": nx.pappus_graph(),
    "Coxeter": coxeter_graph(),
    "Tutte 8-cage": nx.LCF_graph(30, [-13, -9, 7, -7, 9, 13], 5),
    "Dodecahedron": nx.dodecahedral_graph(),
    "Desargues": nx.desargues_graph(),
    "Tutte 12-cage": nx.LCF_graph(126, [17, 27, -13, -59, -35, 35, -11, 13, -53, 53,
                                       -27, 21, 57, 11, -21, -57, 59, -17], 7),
    "Foster": nx.LCF_graph(90, [17, -9, 37, -37, 9, -17], 15),
}
# Biggs-Smith graph: only its intersection array is used (Corollary 6.2 needs nothing else).
ARRAYS = {"Biggs-Smith": ([3, 2, 2, 2, 1, 1, 1], [1, 1, 1, 1, 1, 1, 3])}
ORDER = ["K4", "K33", "Petersen", "Cube Q3", "Heawood", "Pappus", "Coxeter", "Tutte 8-cage",
         "Dodecahedron", "Desargues", "Tutte 12-cage", "Biggs-Smith", "Foster"]


def main():
    for name, G in GRAPHS.items():
        b, c = nx.intersection_array(nx.convert_node_labels_to_integers(G))
        ARRAYS[name] = (list(b), list(c))
    for name in ORDER:
        b, c = ARRAYS[name]
        val, S, D = le.drg_line_local_energy(b, c, digits=30)
        n = le.drg_order(b, c)
        line = f"{name:14s} n={n:4d} {{{','.join(map(str, b))};{','.join(map(str, c))}}}"
        line += f"  ell(L(G)) = {sp.N(val, 16)}"
        if name in GRAPHS:
            G = nx.convert_node_labels_to_integers(GRAPHS[name])
            lo, hi, k = le.summary(le.line_local_energies_via_Q(G).values())
            line += f"   [check on graph: min={lo:.13f} max={hi:.13f} distinct={k}]"
        print(line)
        print(f"{'':14s} S_G(mu) = {sp.factor(S.as_expr())}")
        print(f"{'':14s} active Q-eigenvalues: roots of {sp.factor(D.as_expr())}")


if __name__ == "__main__":
    main()
