"""Proposition 7.5: exhaustive search for connected graphs with constant local energy
that are not walk-regular.

Orders 2..7 use the networkx graph atlas. Orders 8 and 9 read graph6 files produced by
nauty's geng (https://pallini.di.uniroma1.it/):

    geng -cq 8 > data/conn8.g6      # 11117 graphs
    geng -cq 9 > data/conn9.g6      # 261080 graphs

Floating-point local energies are compared with tolerance 1e-9; rounding errors are
about 1e-13, so no graph with constant local energy can be missed.
"""
import os
import sys

import networkx as nx
import numpy as np
from networkx.generators.atlas import graph_atlas_g

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")


def decode_g6(lines):
    out = []
    for s in lines:
        s = s.strip()
        if not s:
            continue
        n = s[0] - 63
        bits = []
        for ch in s[1:]:
            v = ch - 63
            bits.extend((v >> k) & 1 for k in range(5, -1, -1))
        A = np.zeros((n, n))
        t = 0
        for j in range(1, n):
            for i in range(j):
                if bits[t]:
                    A[i, j] = A[j, i] = 1
                t += 1
        out.append(A)
    return out


def scan_batch(As):
    As = np.array(As)
    N, n, _ = As.shape
    E = np.abs(np.linalg.eigvalsh(As)).sum(1)
    ell = np.empty((N, n))
    for v in range(n):
        keep = [j for j in range(n) if j != v]
        ell[:, v] = E - np.abs(np.linalg.eigvalsh(As[:, keep][:, :, keep])).sum(1)
    hits = []
    for i in np.where(ell.max(1) - ell.min(1) < 1e-9)[0]:
        if not le.is_walk_regular(nx.from_numpy_array(As[i])):
            hits.append((n, int(As[i].sum() // 2), float(ell[i, 0])))
    return hits


def main():
    total = 0
    hits = []
    by_order = {}
    for G in graph_atlas_g()[1:]:
        if G.number_of_nodes() < 2 or not nx.is_connected(G):
            continue
        by_order.setdefault(G.number_of_nodes(), []).append(nx.to_numpy_array(G))
    for n, As in sorted(by_order.items()):
        total += len(As)
        h = scan_batch(As)
        hits += h
        print(f"order {n}: {len(As)} connected graphs, exceptions {h}")
    for n in (8, 9):
        path = os.path.join(DATA, f"conn{n}.g6")
        if not os.path.exists(path):
            print(f"order {n}: {path} missing (generate it with geng, see the docstring)")
            continue
        with open(path, "rb") as fh:
            lines = [ln for ln in fh.read().split(b"\n") if ln]
        cnt = 0
        for s in range(0, len(lines), 20000):
            batch = decode_g6(lines[s:s + 20000])
            cnt += len(batch)
            h = scan_batch(batch)
            hits += h
        total += cnt
        print(f"order {n}: {cnt} connected graphs, exceptions so far {hits}")
    print(f"TOTAL connected graphs of order 2..9 scanned: {total}; "
          f"constant local energy but not walk-regular: {hits}")

    # line graphs of connected graphs with at most 8 vertices
    Hs = [G for G in graph_atlas_g()[1:] if G.number_of_nodes() >= 2 and nx.is_connected(G)]
    path8 = os.path.join(DATA, "conn8.g6")
    if os.path.exists(path8):
        with open(path8, "rb") as fh:
            Hs += [nx.from_numpy_array(A) for A in decode_g6([ln for ln in fh.read().split(b"\n") if ln])]
    found = []
    for H in Hs:
        if H.number_of_edges() < 2:
            continue
        vals = np.array(list(le.line_local_energies_via_Q(H).values()))
        if vals.max() - vals.min() < 1e-9 and not le.is_walk_regular(nx.line_graph(H)):
            found.append((H.number_of_edges(), H.number_of_nodes(), round(float(vals[0]), 10),
                          sorted(d for _, d in H.degree())))
    found.sort()
    print(f"line graphs L(H), H connected on <= 8 vertices: {len(found)} are connected, "
          f"not walk-regular and have constant local energy")
    print("  values taken:", sorted(set(f[2] for f in found)))
    print("  smallest orders (|V(L(H))|, |V(H)|, value, degrees of H):")
    for row in found[:8]:
        print("   ", row)


if __name__ == "__main__":
    main()
