# A simultaneous trace norm cutoff for Ising evolution on the complete graph

Paper: [ising-cutoff.pdf](ising-cutoff.pdf)

Yitzchak Shmalo

A commuting Ising Hamiltonian with independent Gaussian couplings of size n^(-1/2) acts on a
product basis of X eigenstates. The paper gives the limiting trace norm distance from the
maximally mixed state, uniformly over all sets of a fixed fraction of fewer than half the spins,
in a window around the time of order sqrt(log n) at which these sets become mixed.

- `ising-cutoff.pdf`, with source `ising-cutoff.tex` and figures `fig-*.tex`
- `cutoff_figures.py check`: compares the reduced-matrix formula with a direct partial trace
  (NumPy)
- `cutoff_figures.py sample`, then `cutoff_figures.py plot`: the distances in `distances.json`
  and the two figures

Build the paper with three runs of `pdflatex ising-cutoff.tex`.
