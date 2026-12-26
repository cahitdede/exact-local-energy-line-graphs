# exact-local-energy-line-graphs

Verification code for the paper

> **C. Dede and K. M. Popat**, *Exact local energies of line graphs and their iterates*
> (submitted to *Contributions to Discrete Mathematics*).

The local energy of a graph `G` at a vertex `v` is `E(G) - E(G - v)`, where `E` is the
adjacency energy. Every computation reported in the paper is reproduced by the scripts below.
Exact statements (polynomials, closed forms) are checked in exact arithmetic with SymPy;
numerical checks use NumPy with errors of order `1e-13`.

## Installation

```bash
git clone https://github.com/USERNAME/exact-local-energy-line-graphs.git
cd exact-local-energy-line-graphs
python -m pip install -r requirements.txt
```

Python 3.10 or newer. The exhaustive search over graphs of order 8 and 9
(`scripts/06_exhaustive_search.py`) reads `data/conn8.g6` and `data/conn9.g6`, which are
included; they were produced with nauty's `geng`
(`geng -cq 8 > data/conn8.g6`, `geng -cq 9 > data/conn9.g6`; 11,117 and 261,080 graphs).

## Running

```bash
bash run_all.sh          # runs every script and writes results/*.txt
python -m pytest tests   # quick consistency tests (about 10 s)
```

## Map from the paper to the code

| Paper | Script | Output |
|---|---|---|
| Lemma 2.3 (`E(L(H)) = 4(m-n) + 2 Phi(H)`), Lemma 2.4, Theorem 3.2 | `scripts/01_identities_random_graphs.py` | `results/01_identities_random_graphs.txt` |
| Theorem 4.3, Proposition 4.7, Tables 1 and 2 (13 cubic distance-regular graphs) | `scripts/02_cubic_drg_table.py` | `results/02_cubic_drg_table.txt` |
| Remark 4.5 (prism), Example 4.6 (`T(6)`), Theorems 5.1, 5.2, Proposition 5.3, Theorem 5.4 | `scripts/03_complete_families.py` | `results/03_complete_families.txt` |
| Theorem 6.2, Remark 6.3, Corollary 6.6 | `scripts/04_eventual_saturation.py` | `results/04_eventual_saturation.txt` |
| Examples 7.2, 7.3 (Chang graphs), 7.4 (`L(K6-e)`), Remark 7.6 | `scripts/05_symmetry_examples.py` | `results/05_symmetry_examples.txt` |
| Proposition 7.5 (exhaustive search, orders 2-9; line graphs of graphs on at most 8 vertices) | `scripts/06_exhaustive_search.py` | `results/06_exhaustive_search.txt` |

## Package layout

```
localenergy/core.py   energy, local energies, signless Laplacian, Phi(H),
                      rank-one secular equation (Theorem 3.2),
                      1-walk-regular weights (Lemma 4.2, Theorem 4.3),
                      distance-regular secular polynomial from the intersection array (Prop. 4.7)
scripts/              one script per group of results (table above)
tests/                pytest checks of the main identities and closed forms
data/                 graph6 files of all connected graphs of order 8 and 9
results/              outputs of run_all.sh
```

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
