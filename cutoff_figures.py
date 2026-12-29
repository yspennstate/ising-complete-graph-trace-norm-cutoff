"""Finite-size data for the trace norm profile.

python cutoff_figures.py check    compare the reduced-state formula with a direct partial trace
python cutoff_figures.py sample   trace distances at n = 16, 24, 32, 40 with m = n/4
python cutoff_figures.py plot     write fig-window.tex and fig-time.tex from distances.json
"""
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = (16, 24, 32, 40)
F = 0.25


def couplings(n, rng):
    g = np.triu(rng.standard_normal((n, n)), 1)
    return g + g.T


def reduced_sigma(G, m, lam):
    """sigma_E for E = {0..m-1} in the Z basis: 2^-m prod_{j not in E} cos(lam (G v)_j)."""
    xs = np.array(list(itertools.product((-1.0, 1.0), repeat=m)))
    weights = G[m:, :m]
    rows = []
    for x in xs:
        v = (x[None, :] - xs) / 2
        rows.append(np.cos(lam * (v @ weights.T)).prod(axis=1))
    return np.array(rows) / 2 ** m


def check():
    worst = 0.0
    rng = np.random.default_rng(7)
    for n, m in ((5, 2), (7, 3), (8, 3)):
        G, t, g = couplings(n, rng), 0.9, 1.0
        z = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        energy = g / math.sqrt(n) * 0.5 * np.einsum("ai,ij,aj->a", z, G, z)
        psi = np.exp(-1j * t * energy) / 2 ** (n / 2)
        M = psi.reshape(2 ** m, 2 ** (n - m))
        rho = M @ M.conj().T
        zE = np.array(list(itertools.product((1.0, -1.0), repeat=m)))
        inner = g / math.sqrt(n) * 0.5 * np.einsum("ai,ij,aj->a", zE, G[:m, :m], zE)
        U = np.diag(np.exp(1j * t * inner))
        sigma = U @ rho @ U.conj().T
        lam = 2 * g * t / math.sqrt(n)
        order = np.array(list(itertools.product((-1.0, 1.0), repeat=m)))
        perm = [int(np.where((zE == row).all(axis=1))[0][0]) for row in order]
        gap = np.abs(sigma[np.ix_(perm, perm)] - reduced_sigma(G, m, lam)).max()
        worst = max(worst, float(gap))
        print("n=%d m=%d largest entry difference %.2e" % (n, m, gap))
    assert worst < 1e-12
    print("reduced matrix formula agrees with the partial trace")


def distance(G, m, lam):
    eig = np.linalg.eigvalsh(reduced_sigma(G, m, lam))
    return float(np.abs(eig - 2.0 ** -m).sum())


def sample():
    out = {"f": F, "window": {}, "time": {}}
    for n in SIZES:
        m = int(F * n)
        b = 1 - m / n
        rng = np.random.default_rng(1000 + n)
        draws = [couplings(n, rng) for _ in range(12 if n < 40 else 6)]
        ss = [s for s in np.arange(-3.0, 6.01, 0.75) if math.log(n) + s > 0]
        window = []
        for s in ss:
            lam = math.sqrt((math.log(n) + s) / (n - m))
            window.append([float(s), float(np.mean([distance(G, m, lam) for G in draws]))])
        times = []
        for ratio in np.arange(0.1, 2.01, 0.1):
            lam = ratio * math.sqrt(math.log(n) / (n - m))
            times.append([float(ratio), float(np.mean([distance(G, m, lam) for G in draws]))])
        out["window"][str(n)] = window
        out["time"][str(n)] = times
        print(n, m, b, "done", flush=True)
    with open(os.path.join(HERE, "distances.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def limit(s, f):
    return 4 * 0.5 * (1 + math.erf(math.sqrt(f) * math.exp(-s / 2) / 2 / math.sqrt(2))) - 2


def draw(name, curves, xlim, ylim, xticks, yticks, xlabel, ylabel, line=None, line_label=None):
    W, H = 10.4, 4.6
    fx = lambda v: (v - xlim[0]) * W / (xlim[1] - xlim[0])
    fy = lambda v: (v - ylim[0]) * H / (ylim[1] - ylim[0])
    out = [r"\begin{tikzpicture}[x=1cm,y=1cm]",
           r"\draw[line width=.4pt] (0,0) -- (%.3f,0) (0,0) -- (0,%.3f);" % (W, H)]
    for t in xticks:
        out.append(r"\draw (%.3f,0) -- ++(0,-.07) node[below] {\footnotesize $%g$};" % (fx(t), t))
    for t in yticks:
        out.append(r"\draw (0,%.3f) -- ++(-.07,0) node[left] {\footnotesize $%g$};" % (fy(t), t))
    out.append(r"\node[below] at (%.3f,-.45) {\footnotesize %s};" % (W / 2, xlabel))
    out.append(r"\node[rotate=90,above] at (-.85,%.3f) {\footnotesize %s};" % (H / 2, ylabel))
    if line:
        out.append(r"\draw[line width=1pt] %s;" % " -- ".join("(%.3f,%.3f)" % (fx(a), fy(b)) for a, b in line))
    styles = ("dotted", "dashed", "dash dot", "densely dashed")
    marks = (r"\draw (%.3f,%.3f) circle (.07);", r"\draw (%.3f,%.3f) ++(-.06,-.06) rectangle ++(.12,.12);",
             r"\draw (%.3f,%.3f) ++(-.08,-.05) -- ++(.16,0) -- ++(-.08,.13) -- cycle;",
             r"\fill (%.3f,%.3f) circle (.055);")
    y = H - 0.15
    if line_label:
        out.append(r"\draw[line width=1pt] (%.3f,%.3f) -- ++(.5,0) node[right] {\footnotesize %s};"
                   % (W - 3.3, y, line_label))
        y -= 0.42
    for k, (label, pts) in enumerate(curves):
        out.append(r"\draw[%s] %s;" % (styles[k], " -- ".join("(%.3f,%.3f)" % (fx(a), fy(b)) for a, b in pts)))
        for a, b in pts:
            out.append(marks[k] % (fx(a), fy(b)))
        out.append(r"\draw[%s] (%.3f,%.3f) -- ++(.5,0) node[right] {\footnotesize %s};" % (styles[k], W - 3.3, y, label))
        out.append(marks[k] % (W - 3.05, y))
        y -= 0.42
    out.append(r"\end{tikzpicture}")
    with open(os.path.join(HERE, name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


def plot():
    with open(os.path.join(HERE, "distances.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    f = data["f"]
    curve = [(s, limit(s, f)) for s in np.linspace(-3, 6, 181)]
    draw("fig-window.tex", [("$n=%d$" % n, data["window"][str(n)]) for n in SIZES], (-3, 6), (0, 2),
         range(-3, 7), (0, 0.5, 1, 1.5, 2), r"$s$, where $4g^2b_nt^2=\log n+s$", "trace distance",
         curve, "limit profile")
    draw("fig-time.tex", [("$n=%d$" % n, data["time"][str(n)]) for n in SIZES], (0, 2), (0, 2),
         (0, 0.5, 1, 1.5, 2), (0, 0.5, 1, 1.5, 2), r"$2gt\sqrt{b_n/\log n}$", "trace distance")


if __name__ == "__main__":
    {"check": check, "sample": sample, "plot": plot}[sys.argv[1]]()
