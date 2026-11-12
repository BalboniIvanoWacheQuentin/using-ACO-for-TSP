'''
Figure simplifiee pour la soutenance : precision vs temps sur ch150, trois methodes seulement.

    python presentation/make_ch150_simple.py

Lit ../results/anytime_ch150.csv, ecrit figures/ch150_simple.png.
'''
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results", "anytime_ch150.csv")
OUT = os.path.join(HERE, "figures", "ch150_simple.png")

GRID = np.logspace(-3, np.log10(60), 200)
CURVES = [   # (nom dans le CSV, legende, couleur)
    ("ACO MMAS + 2-opt", "ACO (MMAS) + 2-opt", "#eb6834"),
    ("2-opt multi-départs", "2-opt depuis des tournées aléatoires", "#2a78d6"),
    ("ACO AS", "ACO seul (sans 2-opt)", "#898781"),
]

plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e1e0d9", "legend.frameon": False})


def best_at(times, costs, t):
    '''meilleur cout trouve avant l'instant t (meme tolerance de 10 % que le reste de l'etude)'''
    ok = times <= t * 1.1
    return costs[ok].min() if ok.any() else np.nan


d = pd.read_csv(CSV)
opt = d.opt.iloc[0]
fig, ax = plt.subplots(figsize=(10, 5.6))
for name, label, col in CURVES:
    runs = [[best_at(s.time_s.values, s.cost.values, t) for t in GRID]
            for _, s in d[d.algo == name].groupby("seed")]
    gap = 100 * (np.array(runs) / opt - 1)
    gap[:, np.isnan(gap).any(axis=0)] = np.nan      # trace seulement quand toutes les executions ont une tournee
    ok = ~np.isnan(gap[0])
    ax.plot(GRID[ok], np.median(gap[:, ok], axis=0), color=col, lw=3, label=label)

p = d[d.algo == "PPV + 2-opt"].iloc[0]
ax.plot(p.time_s, 100 * (p.cost / opt - 1), "D", color="#0b0b0b", ms=9)
ax.annotate("plus proche voisin + 2-opt", (p.time_s, 100 * (p.cost / opt - 1)),
            xytext=(-5, 50), textcoords="offset points", fontsize=13,
            arrowprops=dict(arrowstyle="-", color="#0b0b0b", lw=1))

ax.set_xscale("log")
ax.set_yscale("symlog", linthresh=1)
ax.set_yticks([0, 0.5, 1, 2, 5, 10, 20, 50])
ax.set_yticklabels(["0 (optimum)", "0,5", "1", "2", "5", "10", "20", "50"])
ax.set_ylim(-0.05, 60)
ax.set_xlim(1e-3, 70)
ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 60])
ax.set_xticklabels(["1 ms", "10 ms", "0,1 s", "1 s", "10 s", "60 s"])
ax.set_xlabel("temps de calcul accordé (échelle log)")
ax.set_ylabel("écart à l'optimum (%)")
ax.legend(loc="lower left", fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=170)
print("ecrit", OUT)
