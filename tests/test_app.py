"""Headless UI tests: drive the real Streamlit app with AppTest (no browser needed)."""
import os
import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")


def fresh(page=None):
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    if page:
        at.sidebar.radio(key="nav").set_value(page).run()
    assert not at.exception, at.exception
    return at


def button(at, label):
    for b in at.button:
        if b.label == label:
            return b
    raise AssertionError(f"button {label!r} not found; have {[b.label for b in at.button]}")


@pytest.mark.parametrize("page", ["🏠 Accueil", "⚔️ Laboratoire", "🏁 Course au Nash", "🎮 Jouer contre l'équilibre", "📊 Résultats"])
def test_every_page_renders(page):
    fresh(page)


def test_lab_run_and_race():
    at = fresh("⚔️ Laboratoire")
    at.select_slider(key="lab_scale").set_value(0.1).run()
    at.button(key="lab_run").click().run()
    assert not at.exception and any(m.label == "Erreur finale" for m in at.metric)
    at.button(key="lab_race").click().run()
    assert not at.exception


def test_nash_race_small_and_zero_sum():
    at = fresh("🏁 Course au Nash")
    at.select_slider(key="ns_n").set_value(10).run()
    at.button(key="ns_run").click().run()
    assert not at.exception
    at.selectbox(key="ns_kind").select("Aléatoire, somme nulle").run()
    at.button(key="ns_run").click().run()
    assert not at.exception


def test_play_against_the_exact_equilibrium():
    at = fresh("🎮 Jouer contre l'équilibre")
    button(at, "Pierre").click().run()
    assert not at.exception and any(m.label == "Votre total" for m in at.metric)
    button(at, "Papier").click().run()
    assert not at.exception
