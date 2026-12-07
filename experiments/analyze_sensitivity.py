"""Tables and figure of the sensitivity study of the island duel (ZS).     python experiments/analyze_sensitivity.py"""
import csv, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

S = defaultdict(list)
for r in csv.DictReader(open(os.path.join(RESULTS, "sensitivity_runs.csv"))):
    S[(r["instance"], r["parameter"], r["algorithm"], float(r["value"]))].append(float(r["final_error"]))
insts = sorted({k[0] for k in S}, key=["rastrigin", "st70", "kp-wc-250"].index)
params = ["epoch", "eta", "alpha", "a_min", "migration", "islands"]
fmt = lambda v: f"{v:.3g}" if v >= 1e-3 or v == 0 else f"{v:.2e}"
md = ["# Sensibilité du duel de populations (ZS)\n", "Médiane de l'erreur finale sur 30 exécutions, un paramètre à la fois autour des valeurs retenues "
      "(epoch 10, η = 1, α = 0,05, a_min = 0,15, migration, 2 îles) ; budgets réduits (150 000, 100 000 et 60 000 évaluations). "
      "Kruskal-Wallis : test entre les valeurs d'un paramètre.\n"]
fig, axes = plt.subplots(len(insts), len(params), figsize=(3.4 * len(params), 3.0 * len(insts)), squeeze=False)
for r, inst in enumerate(insts):
    ref = {a: float(np.median(S[(inst, "reference", a, 0.0)])) for a in ("Classic", "Uniform")}
    md.append(f"## {inst}  (références : Classic {fmt(ref['Classic'])}, Uniform {fmt(ref['Uniform'])})\n")
    md.append("| Paramètre | valeurs → médiane | Kruskal-Wallis p |\n|---|---|---|")
    for c, p in enumerate(params):
        vals = sorted({k[3] for k in S if k[0] == inst and k[1] == p})
        groups = [S[(inst, p, "ZS", v)] for v in vals]
        med = [float(np.median(g)) for g in groups]
        q1 = [float(np.quantile(g, .25)) for g in groups]; q3 = [float(np.quantile(g, .75)) for g in groups]
        pv = stats.mannwhitneyu(groups[0], groups[1]).pvalue if len(vals) == 2 else stats.kruskal(*groups).pvalue
        md.append(f"| {p} | " + ", ".join(f"{v:g} → {fmt(m)}" for v, m in zip(vals, med)) + f" | {pv:.3g} |")
        ax = axes[r, c]; x = np.arange(len(vals)) if p in ("migration", "islands") else np.array(vals)
        ax.plot(x, med, "o-", color="#d62728"); ax.fill_between(x, q1, q3, color="#d62728", alpha=.15)
        ax.axhline(ref["Classic"], color="#7f7f7f", ls=":", lw=1); ax.axhline(ref["Uniform"], color="#1f77b4", ls="--", lw=1)
        ax.set_yscale("log"); ax.grid(alpha=.3, which="both"); ax.set_title(f"{inst} : {p}", fontsize=9)
        if p in ("migration", "islands"): ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in vals])
        elif p != "alpha": ax.set_xscale("log")
    md.append("")
open(os.path.join(RESULTS, "sensitivity_summary.md"), "w").write("\n".join(md))
fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_sensitivity.png"), dpi=130)
print("\n".join(md))
