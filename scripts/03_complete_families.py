"""Theorems 5.1 and 5.2, Corollary 7.5, Example 4.3, and two supplementary checks."""
import os
import sys
from collections import Counter

import networkx as nx
import numpy as np
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import localenergy as le  # noqa: E402

mu = le.mu


def theorem_5_1():
    print("Theorem 5.1: L(K_n); closed form min{4, 3(n-2) - sqrt((n-2)(n+6))} for n >= 4")
    n = sp.Symbol("n", positive=True)
    F = 1 + (2 / (n * (n - 1))) * ((2 * n - 2) / (mu - (2 * n - 2)) + (n - 1) * (n - 2) / (mu - (n - 2)))
    print("   secular numerator:", sp.factor(sp.numer(sp.together(F))))
    for k in range(3, 11):
        lo, hi, d = le.summary(le.line_local_energies_via_Q(nx.complete_graph(k)).values())
        cf = min(4.0, 3 * (k - 2) - np.sqrt((k - 2) * (k + 6))) if k >= 4 else float("nan")
        print(f"   n={k:2d}: direct {lo:.13f} (distinct {d})   closed form {cf:.13f}")


def theorem_5_2():
    print("Theorem 5.2: L(K_{p,q})")
    p, q = sp.symbols("p q", positive=True)
    th = [p + q, q, p]
    cs = [(p + q) / (p * q), 1 - 1 / p, 1 - 1 / q]
    F = 1 + sum(c / (mu - t) for t, c in zip(th, cs))
    num = sp.Poly(sp.expand(sp.numer(sp.together(F))), mu)
    S = sp.expand(num.as_expr() / num.LC())
    target = mu**3 - 2 * (p + q - 1) * mu**2 + ((p + q - 1) * (p + q - 2) + p * q) * mu \
        - (p + q) * (p - 1) * (q - 1)
    print("   S_{p,q} equals the closed form in the paper:", sp.simplify(S - target) == 0)
    a, b = sp.symbols("a b", nonnegative=True)
    N = p**2 * q + p * q**2 - 3 * p**2 - 3 * q**2 - 8 * p * q + 15 * p + 15 * q - 20
    ok = sp.simplify(F.subs(mu, 2) - N / ((p - 2) * (q - 2) * (p + q - 2))) == 0
    print("   F(2) = N(p,q)/((p-2)(q-2)(p+q-2)) with N as in the paper:", ok)
    print("   N(4+a, 4+b) =", sp.expand(N.subs({p: 4 + a, q: 4 + b})), " (all coefficients positive)")
    print("   F(2) at p=3:", sp.factor(sp.simplify(F.subs({mu: 2, p: 3}))))
    for P in range(1, 6):
        row = []
        for Q in range(max(P, 2), 10):
            lo, hi, d = le.summary(le.line_local_energies_via_Q(nx.complete_bipartite_graph(P, Q)).values())
            if P >= 2:
                r = sorted(float(sp.re(z)) for z in sp.Poly(target.subs({p: P, q: Q}), mu).nroots(n=30))
                pred = min(4.0, 2 * r[0])
            else:
                pred = 2.0
            row.append(f"q={Q}: {lo:.10f}/{pred:.10f}")
        print(f"   p={P}: " + "  ".join(row))
    for P in range(2, 8):
        lo, _, _ = le.summary(le.line_local_energies_via_Q(nx.complete_bipartite_graph(P, P)).values())
        print(f"   p=q={P}: direct {lo:.13f}  closed form {min(4, 3*P-2-np.sqrt(P*P+4*P-4)):.13f}")


def predicted_spectrum(n, k):
    ns, ms = [n], [n * (n - 1) // 2]
    for t in range(1, k + 1):
        ns.append(ms[-1])
        ms.append(ns[-1] * (2**t * (n - 3) + 2) // 2)
    spec = Counter()
    spec[2**k * (n - 3) + 2] += 1
    spec[-1 + (n - 3) * (2**k - 1)] += n - 1
    for t in range(1, k + 1):
        spec[-2 + (n - 3) * (2**k - 2**t)] += ms[t - 1] - ns[t - 1]
    return {float(x): m for x, m in spec.items() if m > 0}


def proposition_5_3():
    print("Supplementary (known result, Sachs; Ramane et al.): spectrum of L^k(K_n)")
    for n, k in [(4, 1), (4, 2), (4, 3), (5, 1), (5, 2), (5, 3), (6, 2), (6, 3), (7, 2)]:
        H = le.iterated_line_graph(nx.complete_graph(n), k)
        got = Counter(np.round(np.linalg.eigvalsh(nx.to_numpy_array(H)), 6))
        got = {float(x): m for x, m in got.items()}
        print(f"   n={n} k={k} |V|={H.number_of_nodes():4d}: matches = {got == predicted_spectrum(n, k)}")


def theorem_5_4():
    print("Corollary 7.5: L^k(K_n) local energies")
    for n in range(3, 8):
        vals = []
        for k in range(1, 5):
            if n >= 6 and k >= 3:
                break
            H = le.iterated_line_graph(nx.complete_graph(n), k - 1)
            lo, hi, d = le.summary(le.line_local_energies_via_Q(H).values())
            vals.append(f"k={k}: {lo:.10f}")
        print(f"   n={n}: " + "  ".join(vals))
    th, cs = le.one_walk_regular_weights(4, 6, [(4, 1), (0, 3), (-2, 2)])
    S, _ = le.secular_polynomial_from_weights(th, cs)
    r = sorted(float(sp.re(z)) for z in S.nroots(n=30))
    print("   L^2(K_4) = L(K_{2,2,2}): S =", S.as_expr(), " ell = 2*mu_1 =", 2 * r[0])


def examples():
    print("Supplementary: G = L(K_6) = T(6), srg(15,8,4,4)")
    th, cs = le.one_walk_regular_weights(8, 15, [(8, 1), (2, 5), (-2, 9)])
    S, _ = le.secular_polynomial_from_weights(th, cs)
    print("   S =", S.as_expr(), " roots:", [round(float(sp.re(z)), 6) for z in S.nroots()])
    print("Example 4.3: triangular prism K_3 x K_2")
    Pr = nx.circular_ladder_graph(3)
    vals = le.line_local_energies_via_Q(Pr)
    tri = [f for f in Pr.edges() if (f[0] < 3) == (f[1] < 3)]
    rung = [f for f in Pr.edges() if (f[0] < 3) != (f[1] < 3)]
    print("   walk-regular:", le.is_walk_regular(Pr))
    print("   triangle edges:", sorted({round(vals[f], 12) for f in tri}),
          " exact 8 - sqrt(14 + 2 sqrt 41) =", float(8 - sp.sqrt(14 + 2 * sp.sqrt(41))))
    print("   rung edges    :", sorted({round(vals[f], 12) for f in rung}),
          " exact 7 - sqrt 17 =", float(7 - sp.sqrt(17)))
    St, _ = le.secular_polynomial_from_weights([1, 3, 4, 6], [sp.Rational(1, 3), sp.Rational(1, 3),
                                                              sp.Rational(2, 3), sp.Rational(2, 3)])
    print("   triangle-edge secular polynomial:", St.as_expr(),
          "=", sp.expand((mu**2 - 6 * mu + (11 - sp.sqrt(41)) / 2) * (mu**2 - 6 * mu + (11 + sp.sqrt(41)) / 2)))


if __name__ == "__main__":
    theorem_5_1()
    theorem_5_2()
    proposition_5_3()
    theorem_5_4()
    examples()
