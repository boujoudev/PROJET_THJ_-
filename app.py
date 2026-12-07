"""
Démo interactive : un GA dont l'effort est réparti par un jeu à somme nulle (duel de populations),
puis utilisé pour calculer des équilibres de Nash.             Lancer :  streamlit run app.py
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from zsmeta import run_ga, make_selector
from zsmeta.islands import run_duel
from zsmeta.selectors import profile_mixes
from zsmeta.problems import ContinuousProblem, TSPProblem, KnapsackProblem, BimatrixNashProblem
from zsmeta.nash import (lemke_howson, support_enumeration, random_general, random_zero_sum, shapley, colonel_blotto,
                         exploitability, rock_paper_scissors, chicken)

ROOT = Path(__file__).parent
ALGS = ["Classic", "Uniform", "PM", "AP", "ZS"]
COL = {"Classic": "#7f7f7f", "Uniform": "#1f77b4", "PM": "#ff7f0e", "AP": "#2ca02c", "ZS": "#d62728"}
DEFAULTS = {"PM": {"alpha": 0.1, "p_min": 0.06}, "AP": {"alpha": 0.3, "beta": 0.1, "p_min": 0.06},
            "ZS4": {"epoch": 10, "eta": 1.0, "alpha": 0.05, "a_min": 0.15}}
st.set_page_config(page_title="Duel de populations", page_icon="⚔️", layout="wide")


def tuned():
    p = ROOT / "results" / "tuned_params.json"
    return {**DEFAULTS, **(json.loads(p.read_text()) if p.exists() else {})}


PROBLEMS = {
    "Rastrigin (continu, 30 variables)": lambda: ContinuousProblem("rastrigin", 30, budget=150_000),
    "Ackley (continu, 30 variables)": lambda: ContinuousProblem("ackley", 30, budget=100_000),
    "TSP eil51 (TSPLIB)": lambda: TSPProblem("eil51", budget=100_000),
    "TSP st70 (TSPLIB)": lambda: TSPProblem("st70", budget=100_000),
    "Sac à dos faiblement corrélé (250 objets)": lambda: KnapsackProblem("wc", 250, budget=60_000),
}


@st.cache_data(show_spinner=False)
def solve(name, alg, seed, scale):
    prob = PROBLEMS[name]()
    budget = max(prob.pop_size * 10, int(prob.budget * scale))
    p = tuned()
    if alg == "ZS":
        r = run_duel(prob, profile_mixes(prob)[:2], seed=seed, init_seed=seed, budget=budget, **p["ZS4"])
    else:
        r = run_ga(prob, make_selector(alg, prob, **p.get(alg, {})), seed=seed, init_seed=seed, budget=budget)
    return dict(err=np.asarray(prob.error(r.best_hist)), evals=np.asarray(r.evals_hist), shares=r.p_hist if alg == "ZS" else None,
                runtime=r.runtime, target=prob.target, unit=getattr(prob, "error_unit", ""))


def conv_fig(curves, target):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for a, r in curves.items():
        ax.plot(r["evals"], np.maximum(r["err"], 1e-16), color=COL[a], label=a)
    ax.axhline(target, color="k", ls=":", lw=1, label="seuil de succès")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("évaluations"); ax.set_ylabel("erreur")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8); fig.tight_layout(); return fig


# ----------------------------------------------------------------------------------------- page: laboratoire
def page_lab():
    st.header("⚔️ Laboratoire : le duel de populations")
    st.write("Deux îles jouent des mélanges d'opérateurs différents (**Classic** et **Uniform**) et se disputent le budget "
             "dans un **jeu à somme nulle** : le gain d'une île est son progrès relatif, ce que l'une gagne l'autre le perd. "
             "La meilleure solution migre entre les îles. **ZS** est ce duel ; les autres sont les références.")
    c1, c2, c3, c4 = st.columns([3, 2, 2, 1])
    name = c1.selectbox("Problème", list(PROBLEMS), index=2, key="lab_problem")
    alg = c2.selectbox("Algorithme", ALGS, index=4, key="lab_alg")
    scale = c3.select_slider("Part du budget", [0.1, 0.25, 0.5, 1.0], value=0.5, key="lab_scale")
    seed = c4.number_input("Graine", 0, 999, 0, key="lab_seed")
    if st.button("▶ Lancer", key="lab_run", type="primary"):
        r = solve(name, alg, int(seed), scale)
        m1, m2 = st.columns(2)
        m1.metric("Erreur finale", f"{r['err'][-1]:.3g}{r['unit']}"); m2.metric("Temps", f"{r['runtime']:.2f} s")
        st.pyplot(conv_fig({alg: r}, r["target"]))
        if r["shares"] is not None:
            fig, ax = plt.subplots(figsize=(6.5, 2.8)); a1 = r["shares"][:, 0]
            x = r["evals"][1:]
            ax.stackplot(x, a1, 1 - a1, labels=["île Classic", "île Uniform"], colors=["#7f7f7f", "#1f77b4"], alpha=.85)
            ax.set_xscale("log"); ax.set_ylim(0, 1); ax.legend(fontsize=8, loc="upper right")
            ax.set_title("Le jeu : part du budget de chaque île", fontsize=10); ax.set_xlabel("évaluations"); fig.tight_layout()
            st.pyplot(fig)
    if st.button("🏁 Comparer les cinq algorithmes", key="lab_race"):
        res = {a: solve(name, a, int(seed), scale) for a in ALGS}
        st.pyplot(conv_fig(res, res["ZS"]["target"]))
        st.table(pd.DataFrame([dict(algorithme=a, erreur_finale=f"{r['err'][-1]:.3g}", temps_s=f"{r['runtime']:.2f}") for a, r in res.items()]).set_index("algorithme"))


# ----------------------------------------------------------------------------------------- page: course au Nash
def make_game(kind, n, seed):
    if kind == "Aléatoire, somme générale":
        return random_general(n, seed=seed)
    if kind == "Aléatoire, somme nulle":
        return random_zero_sum(n, seed=seed)
    if kind == "Shapley 3×3":
        return shapley()
    soldiers = {10: 10, 20: 15}.get(n, 8)
    return colonel_blotto(soldiers)


def page_nash():
    st.header("🏁 Course au Nash : Lemke-Howson contre énumération des supports contre GA")
    st.write("Même jeu, quatre algorithmes. **Lemke-Howson** et l'**énumération des supports** sont exacts ; le **GA** (classique ou "
             "duel ZS) cherche un équilibre approché en minimisant l'exploitabilité, et s'arrête quand elle passe sous le seuil ε.")
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("Jeu", ["Aléatoire, somme générale", "Aléatoire, somme nulle", "Shapley 3×3", "Colonel Blotto"], key="ns_kind")
    n = c2.select_slider("Actions par joueur", [5, 10, 20, 50, 100, 200], value=20, key="ns_n")
    eps = c3.select_slider("Seuil ε du GA", [1e-2, 1e-3, 1e-6], value=1e-3, key="ns_eps")
    seed = c4.number_input("Graine du jeu", 0, 99, 0, key="ns_seed")
    if st.button("▶ Lancer la course", key="ns_run", type="primary"):
        A, B = make_game(kind, n, int(seed)); m, nn = A.shape
        scale = max(np.ptp(A), np.ptp(B)); rows = []; p = tuned()
        t = time.perf_counter(); x, y, piv = lemke_howson(A, B); dt = time.perf_counter() - t
        rows.append(dict(algorithme="Lemke-Howson", temps_s=dt, exploitabilité=exploitability(A, B, x, y) / scale, détail=f"{piv} pivots"))
        if m <= 12:
            t = time.perf_counter(); sol, tried, to = support_enumeration(A, B, time_limit=10.0); dt2 = time.perf_counter() - t
            ex = exploitability(A, B, *sol[0]) / scale if sol else float("nan")
            rows.append(dict(algorithme="Énumération des supports", temps_s=dt2, exploitabilité=ex, détail=f"{tried} supports essayés" + (" (temps limite)" if to else "")))
        prob = BimatrixNashProblem(A, B, "g"); limit = 5.0 if m <= 50 else 12.0
        for alg in ("Classic", "ZS"):
            if alg == "ZS":
                r = run_duel(prob, profile_mixes(prob)[:2], seed=0, init_seed=0, stop_error=eps, max_time=limit, record=False, **p["ZS4"])
            else:
                r = run_ga(prob, make_selector("Classic", prob), seed=0, stop_error=eps, max_time=limit, record=False)
            ok = prob.error(r.best_fitness) <= eps
            rows.append(dict(algorithme=f"GA {alg}", temps_s=r.runtime, exploitabilité=prob.error(r.best_fitness),
                             détail=f"{r.evals:,} évaluations" + ("" if ok else f" (seuil non atteint en {limit:.0f} s)")))
        df = pd.DataFrame(rows).set_index("algorithme")
        st.table(df.assign(temps_s=df.temps_s.map("{:.4f}".format), exploitabilité=df.exploitabilité.map("{:.2e}".format)))
        fig, ax = plt.subplots(figsize=(6.5, 2.6))
        ax.barh(df.index, df.temps_s, color=["#2ca02c", "#9467bd", "#7f7f7f", "#d62728"][-len(df):]); ax.set_xscale("log")
        ax.set_xlabel("temps (s, échelle log)"); fig.tight_layout(); st.pyplot(fig)
        if m <= 5:
            st.write("Équilibre de Lemke-Howson : joueur 1", np.round(x, 3), ", joueur 2", np.round(y, 3))
        st.caption("Le GA est un algorithme « anytime » : il donne vite un équilibre approché, mais exact seulement avec Lemke-Howson.")


# ----------------------------------------------------------------------------------------- page: jouer
GAMES = {"pierre-papier-ciseaux": (rock_paper_scissors, ["Pierre", "Papier", "Ciseaux"]),
         "Chicken": (chicken, ["Céder", "Foncer"]),
         "Shapley 3×3": (shapley, ["Action 1", "Action 2", "Action 3"])}


def page_play():
    st.header("🎮 Jouer contre l'équilibre exact")
    st.write("Vous êtes le joueur 1. L'IA joue l'équilibre de Nash calculé par **Lemke-Howson**, ou bien une meilleure réponse à vos habitudes.")
    c1, c2, c3 = st.columns(3)
    game = c1.selectbox("Jeu", list(GAMES), key="pl_game")
    mode = c2.radio("Adversaire", ["Équilibre de Nash (Lemke-Howson)", "IA adaptative (exploite vos habitudes)"], key="pl_mode")
    rounds = c3.slider("Manches", 5, 40, 15, key="pl_rounds")
    A, B = GAMES[game][0](); names = GAMES[game][1]
    x_eq, y_eq, _ = lemke_howson(A, B)
    st.caption(f"Équilibre du joueur 2 : {[round(float(v), 3) for v in y_eq]}")
    sk = f"pl_{game}_{mode}"
    if sk not in st.session_state:
        st.session_state[sk] = dict(h=[], rng=np.random.default_rng())
    s = st.session_state[sk]; n = len(s["h"])
    if n < rounds:
        st.write(f"**Manche {n + 1} sur {rounds}**")
        cols = st.columns(len(names))
        for a, col in enumerate(cols):
            if col.button(names[a], key=f"pl_btn_{game}_{a}_{n}", width="stretch"):
                if mode.startswith("Équilibre"):
                    ai = int(s["rng"].choice(len(names), p=y_eq / y_eq.sum()))
                else:
                    cnt = np.ones(len(names)) + np.bincount([h[0] for h in s["h"]], minlength=len(names))
                    ai = int(np.argmax(B.T @ (cnt / cnt.sum())))
                s["h"].append((a, ai, A[a, ai], B[a, ai])); st.rerun()
    else:
        st.success("Partie terminée !")
    if s["h"]:
        h = pd.DataFrame(s["h"], columns=["vous", "IA", "votre gain", "gain IA"])
        m1, m2 = st.columns(2)
        m1.metric("Votre total", f"{h['votre gain'].sum():g}"); m2.metric("Total de l'IA", f"{h['gain IA'].sum():g}")
        st.line_chart(pd.DataFrame({"vous": h["votre gain"].cumsum(), "IA": h["gain IA"].cumsum()}), height=200)
    if st.button("↺ Nouvelle partie", key="pl_reset"):
        st.session_state[sk] = dict(h=[], rng=np.random.default_rng()); st.rerun()


# ----------------------------------------------------------------------------------------- page: résultats
def page_results():
    st.header("📊 Résultats des expériences")
    for f in ("summary.md", "nash_summary.md", "sensitivity_summary.md"):
        p = ROOT / "results" / f
        if p.exists():
            with st.expander(f, expanded=False):
                st.markdown(p.read_text())
    for img in sorted((ROOT / "results").glob("fig_*.png")):
        st.image(str(img), caption=img.name, width="stretch")


def page_home():
    st.title("⚔️ Un jeu à somme nulle dans une métaheuristique")
    st.write("Un algorithme génétique à **deux îles** dont le budget est réparti par un **jeu à somme nulle** (duel de populations), "
             "puis utilisé pour calculer des **équilibres de Nash** et comparé à Lemke-Howson et à l'énumération des supports.")
    st.markdown("- ⚔️ *Laboratoire* : regardez le duel se jouer sur un TSP, un sac à dos ou une fonction continue\n"
                "- 🏁 *Course au Nash* : chronométrez Lemke-Howson, l'énumération des supports et le GA\n"
                "- 🎮 *Jouer* : affrontez l'équilibre exact d'un jeu\n- 📊 *Résultats* : tableaux et figures")


PAGES = {"🏠 Accueil": page_home, "⚔️ Laboratoire": page_lab, "🏁 Course au Nash": page_nash,
         "🎮 Jouer contre l'équilibre": page_play, "📊 Résultats": page_results}
choice = st.sidebar.radio("Navigation", list(PAGES), key="nav")
PAGES[choice]()
