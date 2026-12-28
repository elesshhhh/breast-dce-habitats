"""
Test di src/06_causal.py su dati sintetici con effetto noto (nessun dato delle pazienti).

Uso (dalla cartella principale della repo, con l'ambiente attivo):
    python tests/test_06_causal.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("causal", ROOT / "src" / "06_causal.py")
cs = importlib.util.module_from_spec(_spec)
sys.modules["causal"] = cs
_spec.loader.exec_module(cs)


def ex(x):
    return 1 / (1 + np.exp(-x))


# Mondo inventato: eta' e coorte -> sottotipo (3 gruppi) -> volume -> 2 feature di habitat -> pCR
S_V = np.array([0.0, 0.5, -0.3])                                 # sottotipo -> volume
S_H = np.array([[0.0, 0.0], [0.8, -0.4], [0.5, 0.0]])            # sottotipo -> habitat
S_Y = np.array([-1.4, 0.0, -0.5])                                # sottotipo -> pCR (diretto)
B_H = np.array([0.6, -0.4])                                      # habitat -> pCR
NAMES = ["totale", "via volume", "via habitat", "diretto", "volume + habitat"]


def vol(k, C, e):
    return S_V[k] + 0.2 * C[:, 0] + 0.3 * C[:, 1] + e


def hab(k, v, C, u, s_h):
    return s_h[k] + np.c_[0.4 * v, 0.2 * v] + 0.5 * C[:, [1]] + u


def prob(k, v, h, C, b_h, inter=0.0):
    return ex(S_Y[k] - 0.4 * v + h @ b_h + inter * (k == 1) * h[:, 0] - 0.2 * C[:, 0] + 0.3 * C[:, 1])


def noise(n, rng):
    C = np.c_[rng.normal(size=n), rng.random(n) < 0.3].astype(float)
    return C, rng.normal(size=n), rng.normal(size=(n, 2))


def world(n, seed, s_h=S_H, b_h=B_H, inter=0.0):
    rng = np.random.default_rng(seed)
    C, e, u = noise(n, rng)
    W = np.exp(np.c_[np.zeros(n), 0.5 * C[:, 0] - 0.4, -0.5 * C[:, 0] + 0.8 * C[:, 1]])
    g = (rng.random((n, 1)) > np.cumsum(W / W.sum(1, keepdims=True), 1)).sum(1)
    v = vol(g, C, e)
    h = hab(g, v, C, u, s_h)
    y = (rng.random(n) < prob(g, v, h, C, b_h, inter)).astype(float)
    return g, C, v, h, y


def truth(k, s_h=S_H, b_h=B_H, inter=0.0, n=1_000_000):
    """Effetti veri: stesse persone, cambiando un pezzo alla volta."""
    C, e, u = noise(n, np.random.default_rng(99))

    def p(ky, kv, kh):
        v = vol(kv, C, e)
        return prob(ky, v, hab(kh, v, C, u, s_h), C, b_h, inter).mean()
    a, b, q, d = p(k, k, k), p(k, 0, k), p(k, 0, 0), p(0, 0, 0)
    return np.array([a - d, a - b, b - q, q - d, a - q])


def test_mediazione_ritrova_gli_effetti_veri():
    r = cs.mediation(*world(60_000, 0))["eff"]
    for i, k in enumerate((1, 2)):
        assert np.allclose(r[i], truth(k), atol=0.015), (r[i], truth(k))
    assert truth(1)[2] > 0.05                                     # l'effetto cercato non e' banale


def test_le_parti_sommano_al_totale():
    r = cs.mediation(*world(2000, 1))["eff"]
    assert np.allclose(r[:, 1:4].sum(1), r[:, 0]) and np.allclose(r[:, 1] + r[:, 2], r[:, 4])


def test_effetto_via_habitat_nullo_se_manca_una_delle_due_frecce():
    senza_a = cs.mediation(*world(60_000, 2, s_h=np.zeros((3, 2))))["eff"]
    senza_b = cs.mediation(*world(60_000, 3, b_h=np.zeros(2)))["eff"]
    assert np.abs(senza_a[:, 2]).max() < 0.006 and np.abs(senza_b[:, 2]).max() < 0.003


def test_interazioni():
    """Se gli habitat pesano di piu' nel gruppo 1, la versione con interazioni lo vede."""
    r = cs.mediation(*world(60_000, 4, inter=0.6), inter=True)["eff"]
    assert np.allclose(r[0], truth(1, inter=0.6), atol=0.015)
    assert np.allclose(r[1], truth(2, inter=0.6), atol=0.015)


def test_pesi_rendono_confrontabili_eta_e_coorte():
    g, C, *_ = world(20_000, 5)
    w = cs.group_weights(g, C)
    for k in range(3):
        m = np.average(C[g == k], axis=0, weights=w[g == k])
        assert np.allclose(m, C.mean(0), atol=0.03)
    assert np.abs(C[g == 1].mean(0) - C.mean(0)).max() > 0.1      # prima dei pesi non lo erano


def test_mediazione_con_quattro_gruppi():
    g, C, v, h, y = world(3000, 6)
    g4 = np.where((g == 1) & (np.arange(3000) % 2 == 0), 3, g)
    assert cs.mediation(g4, C, v, h, y)["eff"].shape == (3, 5)


def test_interventional_ritrova_gli_effetti():
    """In questo mondo (senza interazioni) via habitat interventional comprende volume -> habitat."""
    d = world(60_000, 7)
    r = cs.interventional(*d, rng=np.random.default_rng(0), n_mc=20)
    C, e, u = noise(1_000_000, np.random.default_rng(99))
    e2 = np.random.default_rng(5).permutation(e)                  # estrazione indipendente del volume
    for i, k in enumerate((1, 2)):
        def p(ky, kv, kh):
            return prob(ky, vol(kv, C, e2), hab(kh, vol(kh, C, e), C, u, S_H), C, B_H).mean()
        vero = [p(k, k, 0) - p(k, 0, 0), p(k, k, k) - p(k, k, 0)]
        assert np.allclose(r[i, 1:3], vero, atol=0.015), (r[i], vero)
        assert np.isclose(r[i, 0], r[i, 1:].sum())                # totale = volume + habitat + diretto + resto
        assert np.isclose(r[i, 0], truth(k)[0], atol=0.015)


def test_effetto_aggiustato_corregge_il_confondimento():
    rng = np.random.default_rng(8)
    n = 60_000
    c = rng.normal(size=n)
    t = 0.8 * c + rng.normal(size=n)                              # il confondente alza t e y
    y = (rng.random(n) < ex(-0.8 + 1.0 * c)).astype(float)        # t non ha nessun effetto
    lo, hi = np.quantile(t, [0.25, 0.75])
    assert abs(cs.adjusted(t, c[:, None], y, lo, hi)["rd"]) < 0.01
    y2 = (rng.random(n) < ex(-0.8 + 1.0 * c + 0.3 * t)).astype(float)
    vero = (ex(-0.8 + c + 0.3 * hi) - ex(-0.8 + c + 0.3 * lo)).mean()
    r = cs.adjusted(t, c[:, None], y2, lo, hi)
    assert np.isclose(r["rd"], vero, atol=0.01) and np.isclose(r["rr"], r["p_hi"] / r["p_lo"])


def test_effetto_aggiustato_con_curva():
    rng = np.random.default_rng(9)
    n = 60_000
    t = rng.normal(size=n)
    y = (rng.random(n) < ex(-1 + 0.5 * t ** 2)).astype(float)     # effetto a U: tra -1 e 1 e' zero
    r = cs.adjusted(t, np.zeros((n, 0)), y, 0.0, 1.0, curve=True)
    assert np.isclose(r["rd"], ex(-0.5) - ex(-1), atol=0.015)


def test_e_value_su_un_esempio_pubblicato():
    """Esempio di VanderWeele e Ding 2017, RR 3,9 [1,8; 8,7]: con la formula, E-value 7,26 e 3,0."""
    e, ci = cs.e_value(3.9, 1.8, 8.7)
    assert round(e, 2) == 7.26 and round(ci, 1) == 3.0
    assert np.isclose(cs.e_value(1 / 3.9, 1 / 8.7, 1 / 1.8)[0], e)
    assert cs.e_value(1.2, 0.9, 1.6)[1] == 1                      # intervallo che comprende 1


def test_bootstrap():
    d = world(600, 10)
    est = lambda *a: cs.mediation(*a)["eff"]
    a, b = cs.bootstrap(est, d, n=30, seed=1), cs.bootstrap(est, d, n=30, seed=1)
    assert a.shape == (30, 2, 5) and np.array_equal(a, b)
    lo, hi = cs.ci(cs.bootstrap(lambda y: y.mean(), (d[4],), n=2000, seed=0))
    se = d[4].std() / np.sqrt(600)
    assert np.isclose(hi - lo, 2 * 1.96 * se, rtol=0.1)


def test_dowhy_aggiusta_come_il_dag_e_da_lo_stesso_effetto():
    g, C, v, h, y = world(3000, 11)
    d = pd.DataFrame({"subtype": np.array(["A", "B", "C"])[g], "age": C[:, 0], "cohort": C[:, 1],
                      "tum_vol": v, "habitat": h[:, 0], "pCR": y})
    r = cs.dowhy_check(d, 0.0, 1.0, n_sim=20)
    assert set(r["aggiustamento"]) == {"subtype", "age", "cohort", "tum_vol"}
    W = np.c_[g == 1, g == 2, C, v].astype(float)
    assert np.isclose(r["stima"], cs.adjusted(h[:, 0], W, y, 0.0, 1.0)["rd"])
    assert abs(r["placebo"]) < 0.02 and abs(r["causa casuale"] - r["stima"]) < 0.005


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}", flush=True)
    print(f"\n{len(tests)} test superati")
