"""Quick consistency tests: python -m pytest tests"""
import os
import sys

import networkx as nx
import numpy as np
import pytest
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402


@pytest.mark.parametrize("seed", range(10))
def test_local_energy_identities(seed):
    H = nx.gnp_random_graph(8, 0.5, seed=seed)
    if H.number_of_edges() < 2:
        pytest.skip("too few edges")
    direct = le.vertex_local_energies(nx.line_graph(H))
    for f in H.edges():
        d = direct[f] if f in direct else direct[(f[1], f[0])]
        assert abs(d - le.line_local_energy_via_Q(H, f)) < 1e-9
        assert abs(d - le.line_local_energy_secular(H, f)) < 1e-9
        assert -1e-9 <= d <= 4 + 1e-9


def test_energy_of_line_graph():
    for seed in range(10):
        H = nx.gnp_random_graph(9, 0.3, seed=seed)
        if H.number_of_edges() == 0:
            continue
        E = le.energy(nx.to_numpy_array(nx.line_graph(H)))
        assert abs(E - le.line_graph_energy_via_Q(H)) < 1e-9


@pytest.mark.parametrize("n", range(4, 9))
def test_complete_graph_closed_form(n):
    vals = list(le.line_local_energies_via_Q(nx.complete_graph(n)).values())
    closed = min(4.0, 3 * (n - 2) - np.sqrt((n - 2) * (n + 6)))
    assert max(abs(v - closed) for v in vals) < 1e-9


def test_petersen_from_intersection_array():
    val, S, _ = le.drg_line_local_energy([3, 2], [1, 1], digits=30)
    mu = le.mu
    assert sp.expand(S.as_expr() - (mu**3 - 9 * mu**2 + 20 * mu - 8)) == 0
    direct = list(le.line_local_energies_via_Q(nx.petersen_graph()).values())
    assert abs(float(val) - direct[0]) < 1e-9


def test_K6_minus_e_constant_and_nonregular():
    G = nx.complete_graph(6)
    G.remove_edge(0, 1)
    vals = list(le.line_local_energies_via_Q(G).values())
    assert max(abs(v - 4) for v in vals) < 1e-9
    L = nx.line_graph(G)
    assert len(set(d for _, d in L.degree())) == 2


def test_strongly_regular_folded_5_cube():
    G = nx.Graph([(i, i ^ s) for i in range(16) for s in (1, 2, 4, 8, 15)])
    vals = list(le.line_local_energies_via_Q(G).values())
    root = min(float(sp.re(z)) for z in sp.Poly(le.mu**3 - 16 * le.mu**2 + 68 * le.mu - 72, le.mu).nroots())
    assert max(abs(v - 2 * root) for v in vals) < 1e-9


@pytest.mark.parametrize("seed", range(5))
def test_second_line_graph_of_cubic_graph(seed):
    """Proposition 7.3."""
    G = nx.random_regular_graph(3, 10, seed=seed)
    vals = le.line_local_energies_via_Q(le.iterated_line_graph(G, 1)).values()
    assert min(vals) < 4 - 1e-6
