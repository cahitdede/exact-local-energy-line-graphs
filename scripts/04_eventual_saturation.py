"""Theorem 7.2, Proposition 7.3, Remark 7.4 and Corollary 7.6: saturation profiles k -> (min, max) of the
local energies of L^k(G), computed with Lemma 2.3 on L^{k-1}(G)."""
import itertools
import os
import sys

import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402


def profile(G, kmax):
    out = []
    for k in range(1, kmax + 1):
        H = le.iterated_line_graph(G, k - 1)
        lo, hi, _ = le.summary(le.line_local_energies_via_Q(H).values())
        out.append(f"k={k}: [{lo:.6f}, {hi:.6f}]")
    return "  ".join(out)


def coxeter_graph():
    fano = [{0, 1, 3}, {1, 2, 4}, {2, 3, 5}, {3, 4, 6}, {4, 5, 0}, {5, 6, 1}, {6, 0, 2}]
    V = [frozenset(t) for t in itertools.combinations(range(7), 3) if set(t) not in fano]
    return nx.Graph([(a, b) for a, b in itertools.combinations(V, 2) if not (a & b)])


def cubic_test():
    """Proposition 7.3: L^2(G) is not saturated for each cubic graph tested."""
    cubic = [nx.complete_graph(4), nx.complete_bipartite_graph(3, 3), nx.petersen_graph(),
             nx.hypercube_graph(3), nx.heawood_graph(), nx.pappus_graph(), coxeter_graph(),
             nx.LCF_graph(30, [-13, -9, 7, -7, 9, 13], 5), nx.dodecahedral_graph(),
             nx.desargues_graph(),
             nx.LCF_graph(126, [17, 27, -13, -59, -35, 35, -11, 13, -53, 53, -27, 21, 57, 11,
                                -21, -57, 59, -17], 7),
             nx.LCF_graph(90, [17, -9, 37, -37, 9, -17], 15)]
    cubic += [nx.random_regular_graph(3, n, seed=s) for n in (8, 10, 12, 14, 16, 20) for s in range(5)]
    tested = saturated = 0
    for G in cubic:
        G = nx.convert_node_labels_to_integers(G)
        if not nx.is_connected(G):
            continue
        tested += 1
        vals = le.line_local_energies_via_Q(le.iterated_line_graph(G, 1)).values()
        if min(vals) > 4 - 1e-9:
            saturated += 1
    print(f"connected cubic graphs tested: {tested}; graphs G with L^2(G) saturated: {saturated}")


def main():
    K6e = nx.complete_graph(6)
    K6e.remove_edge(0, 1)
    K5e = nx.complete_graph(5)
    K5e.remove_edge(0, 1)
    sub = nx.complete_graph(4)
    sub.remove_edge(0, 1)
    nx.add_path(sub, [0, "a", "b", 1])
    cases = [
        ("K5        (d(u)+d(v)=8; Thm 7.2(a) sharp)", nx.complete_graph(5), 3),
        ("K4        (d(u)+d(v)=6; Thm 7.2(b) sharp)", nx.complete_graph(4), 4),
        ("K_{2,4}   (d(u)+d(v)=6, delta=2; (b) sharp)", nx.complete_bipartite_graph(2, 4), 4),
        ("random cubic, 12 vertices, seed 7 ((b) sharp)", nx.random_regular_graph(3, 12, seed=7), 3),
        ("K6 - e    (non-regular, Example 8.2)", K6e, 3),
        ("K5 - e    (non-regular, Corollary 7.6)", K5e, 3),
        ("K4 with one edge subdivided twice (tau=2; Thm 7.2(c) gives k>=5)", sub, 4),
    ]
    for name, G, kmax in cases:
        print(f"{name}\n    {profile(G, kmax)}")
    H = le.iterated_line_graph(K6e, 1)
    degs = sorted(set(d for _, d in H.degree()))
    print(f"L(K6-e): order {H.number_of_nodes()}, degrees {degs}, connected {nx.is_connected(H)}")
    cubic_test()


if __name__ == "__main__":
    main()
