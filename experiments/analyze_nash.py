"""Tables and figures of the Nash timing experiment.     python experiments/analyze_nash.py"""
import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

rows = list(csv.DictReader(open(os.path.join(RESULTS, "nash_runs.csv"))))
G = defaultdict(list)
for r in rows:
    G[(r["game_class"], int(r["size"]), r["algorithm"])].append(r)
LIMIT = lambda n: 3.0 if n <= 20 else 6.0 if n <= 50 else 10.0 if n <= 100 else 15.0
ALGS = ["LH", "SE", "GA-Classic", "GA-ZS"]
COL = {"LH": "#2ca02c", "SE": "#9467bd", "GA-Classic": "#7f7f7f", "GA-ZS": "#d62728"}
keys = sorted({(c, s) for c, s, _ in G}, key=lambda k: (k[0], k[1]))


def stat(c, s, a, eps):
    rs = G.get((c, s, a), [])
    if not rs: return None
    n_act = int(rs[0]["actions"]); lim = LIMIT(n_act) if a.startswith("GA") else 20.0
    ok = np.array([int(float(r[f"ok_{eps}"])) for r in rs])
    t = np.array([float(r[f"t_{eps}"]) if ok[i] else lim for i, r in enumerate(rs)])     # censored at the limit
    return ok.mean(), float(np.median(t)), float(np.mean(t))


md = ["# Calcul d'équilibres de Nash en stratégies mixtes : temps de calcul\n",
      "Temps d'horloge (s) pour obtenir un profil d'exploitabilité normalisée ≤ ε. LH et SE sont exacts (exploitabilité ~1e-15) ; "
      "pour le GA, une exécution par jeu, temps limité (3 s jusqu'à 20 actions, 6 s à 50, 10 s à 100, 15 s à 200) ; "
      "une exécution ratée compte pour la limite (censure). SE = énumération des supports (limite 20 s, jeux jusqu'à 15 actions).\n"]
for eps in ("1e-2", "1e-3", "1e-6"):
    md.append(f"## Objectif ε = {eps} : taux de succès ; temps médian (s)\n")
    md.append("| Classe | Taille | Jeux | LH | SE | GA-Classic | GA-ZS |\n|---|---|---|---|---|---|---|")
    for c, s in keys:
        cells = []
        for a in ALGS:
            st = stat(c, s, a, eps)
            cells.append("–" if st is None else f"{st[0]:.0%} ; {st[1]:.3g}")
        md.append(f"| {c} | {s} | {len(G[(c, s, 'LH')])} | " + " | ".join(cells) + " |")
    md.append("")
md.append("## Pivots de Lemke-Howson et exploitabilité finale\n\n| Classe | Taille | pivots (médiane) | exploitabilité GA-ZS (médiane) | exploitabilité GA-Classic (médiane) |\n|---|---|---|---|---|")
for c, s in keys:
    piv = np.median([int(r["note"].split("=")[1]) for r in G[(c, s, "LH")]])
    ez = np.median([float(r["expl"]) for r in G[(c, s, "GA-ZS")]]); ec = np.median([float(r["expl"]) for r in G[(c, s, "GA-Classic")]])
    md.append(f"| {c} | {s} | {piv:.0f} | {ez:.2e} | {ec:.2e} |")
md.append("")
se_to = [r for r in rows if r["algorithm"] == "SE" and "timeout=1" in r["note"]]
md.append(f"Énumération des supports : {len(se_to)} dépassements du temps limite sur {sum(1 for r in rows if r['algorithm'] == 'SE')} jeux.\n")
open(os.path.join(RESULTS, "nash_summary.md"), "w").write("\n".join(md)); print("\n".join(md))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for ax, cls in zip(axes, ("random-general", "random-zero-sum")):
    for a in ALGS:
        pts = [(s, stat(c, s, a, "1e-3")[1]) for c, s in keys if c == cls and stat(c, s, a, "1e-3") is not None]
        if pts:
            ax.plot(*zip(*pts), "o-", color=COL[a], label=a + (" (ε = 1e-3)" if a.startswith("GA") else " (exact)"))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=.3, which="both"); ax.set_title(cls)
    ax.set_xlabel("nombre d'actions par joueur"); ax.set_ylabel("temps médian (s)")
axes[0].legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_nash_time.png"), dpi=130)
