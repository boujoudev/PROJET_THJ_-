"""Analysis of the main comparison: tables, paired Wilcoxon tests (Holm), Friedman, figures.
scipy only for the statistical tests, matplotlib only for the figures.       python experiments/analyze.py"""
import csv, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ALGS, N_RUNS, test_instances

COL = {"Classic": "#7f7f7f", "Uniform": "#1f77b4", "PM": "#ff7f0e", "AP": "#2ca02c", "ZS": "#d62728", "ZSn": "#9467bd"}
FAMILY = {k: p.family for k, p in test_instances()}
TARGET = {k: p.target for k, p in test_instances()}
UNIT = {"continuous": "", "tsp": " %", "knapsack": " %"}
ORDER = [k for k, _ in test_instances()]
REF = ["Classic", "Uniform", "PM", "AP"]                       # references the new method is tested against


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def fmt(x):
    if x == 0: return "0"
    return f"{x:.3g}" if 1e-3 <= abs(x) < 1e5 else f"{x:.2e}"


runs = defaultdict(lambda: defaultdict(dict))
with open(os.path.join(RESULTS, "benchmark_runs.csv")) as fh:
    for r in csv.DictReader(fh):
        runs[r["instance"]][r["algorithm"]][int(float(r["seed"]))] = r
cv = np.load(os.path.join(RESULTS, "benchmark_curves.npz"), allow_pickle=True)
CP = cv["checkpoints"]
insts = [k for k in ORDER if k in runs]


def col(inst, alg, field):
    return np.array([float(runs[inst][alg][s][field]) for s in sorted(runs[inst][alg])])


md = ["# Résultats de la comparaison principale\n",
      f"{N_RUNS} exécutions indépendantes par algorithme et par instance (populations initiales appariées). "
      "Erreur = écart à l'optimum connu (valeur de fonction pour les fonctions continues, % pour TSP et sac à dos).\n"]

md.append("## Tableaux par instance\n")
for inst in insts:
    md.append(f"### {inst}  (succès : erreur ≤ {TARGET[inst]}{UNIT[FAMILY[inst]]})\n")
    md.append("| Algorithme | Meilleure | Moyenne | Écart-type | Médiane | Succès | Évals. jusqu'au seuil (médiane) | Temps (s) |\n|---|---|---|---|---|---|---|---|")
    for a in ALGS:
        e, ok, ev, t = col(inst, a, "final_error"), col(inst, a, "success"), col(inst, a, "evals_to_target"), col(inst, a, "runtime")
        evs = "–" if np.all(np.isnan(ev)) else f"{np.nanmedian(ev):,.0f}"
        md.append(f"| {a} | {fmt(e.min())} | {fmt(e.mean())} | {fmt(e.std(ddof=1))} | {fmt(np.median(e))} | {ok.mean():.0%} | {evs} | {t.mean():.2f} |")
    md.append("")

md.append("## Test de Wilcoxon apparié : ZS contre chaque référence (erreur finale, correction de Holm)\n")
md.append("`+` : ZS significativement meilleur (p < 0,05), `−` : significativement moins bon, `=` : pas de différence significative.\n")
md.append("| Instance | " + " | ".join(f"ZS vs {b}" for b in REF) + " | ZS vs ZSn (sans migration) |\n|---|" + "---|" * (len(REF) + 1))
wtl = {b: [0, 0, 0] for b in REF + ["ZSn"]}
pw_rows = []
for inst in insts:
    z = col(inst, "ZS", "final_error"); ps, ms = [], []
    for b in REF + ["ZSn"]:
        x = col(inst, b, "final_error"); d = z - x
        ps.append(1.0 if np.allclose(d, 0) else stats.wilcoxon(z, x, zero_method="wilcox").pvalue); ms.append(np.median(d))
    pa = holm(ps[:len(REF)]).tolist() + [ps[-1]]                      # Holm over the 4 reference comparisons; ablation reported raw
    cells = []
    for b, ph, m in zip(REF + ["ZSn"], pa, ms):
        s, i = ("+", 0) if (ph < 0.05 and m < 0) else (("−", 2) if (ph < 0.05 and m > 0) else ("=", 1))
        wtl[b][i] += 1; cells.append(f"{s} ({ph:.3f})"); pw_rows.append(dict(instance=inst, baseline=b, p=ph, median_diff=m, verdict=s))
    md.append(f"| {inst} | " + " | ".join(cells) + " |")
md.append(f"\n**Bilan sur {len(insts)} instances (ZS meilleur / égal / moins bon)**\n\n| Référence | ZS meilleur | égal | ZS moins bon |\n|---|---|---|---|")
for b in REF + ["ZSn"]:
    md.append(f"| {b} | {wtl[b][0]} | {wtl[b][1]} | {wtl[b][2]} |")
md.append("")
with open(os.path.join(RESULTS, "wilcoxon.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(pw_rows[0])); w.writeheader(); w.writerows(pw_rows)

mean_err = np.array([[col(i, a, "final_error").mean() for a in ALGS] for i in insts])
ranks = np.apply_along_axis(stats.rankdata, 1, mean_err)
fs, fp = stats.friedmanchisquare(*[mean_err[:, j] for j in range(len(ALGS))])
main = [j for j, a in enumerate(ALGS) if a != "ZSn"]
fs2, fp2 = stats.friedmanchisquare(*[mean_err[:, j] for j in main])
md.append("## Rangs moyens (1 = meilleur, rang de l'erreur moyenne sur chaque instance)\n")
md.append("| Algorithme | Rang moyen |\n|---|---|")
for j in np.argsort(ranks.mean(0)):
    md.append(f"| {ALGS[j]} | {ranks.mean(0)[j]:.2f} |")
md.append(f"\nFriedman (6 algorithmes) : χ² = {fs:.2f}, p = {fp:.4f} ; sans l'ablation : χ² = {fs2:.2f}, p = {fp2:.4f} ({len(insts)} instances).\n")
md.append("| Instance | " + " | ".join(ALGS) + " |\n|---|" + "---|" * len(ALGS))
for i, inst in enumerate(insts):
    md.append(f"| {inst} | " + " | ".join(f"{r:.0f}" for r in ranks[i]) + " |")
md.append("")
# robustness: worst-case rank and spread
worst = {a: int(max(ranks[:, j])) for j, a in enumerate(ALGS)}
cv_ = {a: float(np.mean([col(i, a, "final_error").std(ddof=1) / max(col(i, a, "final_error").mean(), 1e-12) for i in insts])) for a in ALGS}
md.append("## Robustesse\n\n| Algorithme | Pire rang sur les instances | Coefficient de variation moyen de l'erreur finale |\n|---|---|---|")
for a in ALGS:
    md.append(f"| {a} | {worst[a]} | {cv_[a]:.2f} |")
md.append("")
# game quantities: budget share of island 1 (Classic) vs island 2 (Uniform)
md.append("## Quantités du jeu : part du budget donnée à chaque île (moyenne sur 30 exécutions)\n")
md.append("Île 1 = mélange Classic, île 2 = mélange Uniform.\n\n| Instance | Île 1 au début | Île 1 à 10 % | à 50 % | à la fin | Île 2 à la fin |\n|---|---|---|---|---|---|")
for inst in insts:
    P = cv[f"{inst}|ZS|p"]; G = P.shape[1]
    a1 = P[:, :, 0].mean(0)
    md.append(f"| {inst} | {a1[0]:.2f} | {a1[int(.1 * G)]:.2f} | {a1[int(.5 * G)]:.2f} | {a1[-30:].mean():.2f} | {1 - a1[-30:].mean():.2f} |")
md.append("")


def grid(n, nc=5):
    nr = int(np.ceil(n / nc)); fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.0 * nr), squeeze=False)
    for ax in axes.ravel()[n:]: ax.axis("off")
    return fig, axes.ravel()


fig, axes = grid(len(insts))
for ax, inst in zip(axes, insts):
    for a in ALGS:
        c = np.maximum(cv[f"{inst}|{a}|err"], 1e-12)
        ax.plot(CP, np.nanmean(c, 0), color=COL[a], label=a, lw=1.4 if a != "ZSn" else 1.0, ls="-" if a != "ZSn" else "--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(inst, fontsize=10); ax.grid(alpha=.3, which="both")
    ax.set_xlabel("évaluations"); ax.set_ylabel("erreur moyenne" + UNIT[FAMILY[inst]])
axes[0].legend(fontsize=7)
fig.suptitle("Courbes de convergence moyennes (30 exécutions)"); fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_convergence.png"), dpi=130); plt.close(fig)

fig, axes = grid(len(insts))
for ax, inst in zip(axes, insts):
    data = [np.maximum(col(inst, a, "final_error"), 1e-12) for a in ALGS]
    bp = ax.boxplot(data, patch_artist=True, flierprops=dict(markersize=2))
    for b, a in zip(bp["boxes"], ALGS): b.set_facecolor(COL[a]); b.set_alpha(.6)
    ax.set_xticks(range(1, len(ALGS) + 1)); ax.set_xticklabels(ALGS, fontsize=7); ax.set_yscale("log")
    ax.set_title(inst, fontsize=10); ax.grid(alpha=.3, axis="y")
fig.suptitle("Erreur finale (30 exécutions)"); fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_boxplots.png"), dpi=130); plt.close(fig)

fig, axes = grid(len(insts))
for ax, inst in zip(axes, insts):
    P = cv[f"{inst}|ZS|p"]; a1 = P[:, :, 0]; x = 100 * (1 + np.arange(a1.shape[1])) + 200
    ax.plot(x, a1.mean(0), color="#7f7f7f", label="île Classic"); ax.plot(x, 1 - a1.mean(0), color="#1f77b4", label="île Uniform")
    ax.fill_between(x, np.quantile(a1, .1, 0), np.quantile(a1, .9, 0), color="#7f7f7f", alpha=.15)
    ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_title(inst, fontsize=10); ax.set_xlabel("évaluations"); ax.grid(alpha=.3)
axes[0].legend(fontsize=7); axes[0].set_ylabel("part du budget")
fig.suptitle("Le jeu à somme nulle : part du budget de chaque île (moyenne, bande 10-90 %)"); fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_game_shares.png"), dpi=130); plt.close(fig)

with open(os.path.join(RESULTS, "summary.md"), "w") as fh:
    fh.write("\n".join(md))
print("written summary.md")
