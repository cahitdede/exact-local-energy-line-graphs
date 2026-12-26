"""Lemma 2.3, Lemma 2.4 and Theorem 3.2 versus the definition, on random graphs.

For every edge f of H the local energy of L(H) at v_f is computed three ways:
  (1) directly, E(L(H)) - E(L(H) - v_f), from adjacency eigenvalues;
  (2) by Lemma 2.4, 4 - 2[Dtilde(H - f) - Dtilde(H)];
  (3) by Theorem 3.2, from the roots of the rank-one secular equation.
"""
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402


def main(seed=1, trials=60):
    rng = np.random.default_rng(seed)
    err_lemma = err_sec = 0.0
    count = 0
    for _ in range(trials):
        n = int(rng.integers(4, 10))
        H = nx.gnp_random_graph(n, float(rng.uniform(0.25, 0.8)), seed=int(rng.integers(1e9)))
        if H.number_of_edges() < 2:
            continue
        direct = le.vertex_local_energies(nx.line_graph(H))
        for f in H.edges():
            d = direct[f] if f in direct else direct[(f[1], f[0])]
            err_lemma = max(err_lemma, abs(d - le.line_local_energy_via_Q(H, f)))
            err_sec = max(err_sec, abs(d - le.line_local_energy_secular(H, f)))
            count += 1
    print(f"edges tested: {count}")
    print(f"max |direct - Lemma 2.4|   = {err_lemma:.3e}")
    print(f"max |direct - Theorem 3.2| = {err_sec:.3e}")

    err_E = 0.0
    for _ in range(200):
        n = int(rng.integers(2, 11))
        H = nx.gnp_random_graph(n, float(rng.uniform(0.1, 0.7)), seed=int(rng.integers(1e9)))
        if H.number_of_edges() == 0:
            continue
        E_direct = le.energy(nx.to_numpy_array(nx.line_graph(H)))
        err_E = max(err_E, abs(E_direct - le.line_graph_energy_via_Q(H)))
    print(f"Lemma 2.3 (E(L(H)) = 4(m-n) + 2 Dtilde(H)), 200 random graphs incl. m < n "
          f"and bipartite components: max error = {err_E:.3e}")


if __name__ == "__main__":
    main()
