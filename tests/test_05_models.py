"""
Test di src/05_models.py su dati sintetici (nessun dato delle pazienti).

Uso (dalla cartella principale della repo, con l'ambiente attivo):
    python tests/test_05_models.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("models", ROOT / "src" / "05_models.py")
md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md)


def fake(n=400, seed=0, effect=0.0):
    """Tabella sintetica con le stesse colonne di quella vera; effect = log-OR di frac_h3 (per DS)."""
    rng = np.random.default_rng(seed)
    fr = rng.dirichlet([2, 2, 2], n)
    d = pd.DataFrame({"pid": [f"P{i}" for i in range(n)], "split": "train",
                      "cohort": np.where(rng.random(n) < 0.2, "I-SPY1", "I-SPY2"),
                      "HR": rng.integers(0, 2, n), "HER2": rng.integers(0, 2, n),
                      "age": rng.normal(49, 10, n), "tum_vol": np.exp(rng.normal(2.7, 1, n)),
                      "frac_h1": fr[:, 0], "frac_h2": fr[:, 1], "frac_h3": fr[:, 2],
                      "entropy": rng.random(n), "adj": rng.random(n)})
    for h in (1, 2, 3):
        d[f"frag_h{h}"] = np.clip(1 - d[f"frac_h{h}"] + rng.normal(0, 0.1, n), 0, 1)
    z = (d["frac_h3"] - d["frac_h3"].mean()) / d["frac_h3"].std()
    lp = -0.8 - 0.8 * d["HR"] + 0.7 * d["HER2"] + effect * z
    d["pCR"] = (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(float)
    d["subtype3"] = np.where(d["HER2"] == 1, "HER2+", np.where(d["HR"] == 1, "HR+/HER2-", "HR-/HER2- (TN)"))
    return d


def test_auc_uguale_a_sklearn_anche_con_pari_merito():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200) + y, 1)
    assert np.isclose(md.delong(y, s)["auc"], roc_auc_score(y, s))


def test_delong_uguale_alla_definizione():
    """Varianza della differenza ricalcolata con il doppio ciclo della definizione (DeLong 1988)."""
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(25, int), np.zeros(40, int)]
    s1, s2 = rng.normal(size=65) + y, rng.normal(size=65) + 0.5 * y

    def comp(s):
        P, N = s[y == 1], s[y == 0]
        k = np.array([[1.0 if p > n else 0.5 if p == n else 0.0 for n in N] for p in P])
        return k.mean(), k.mean(1), k.mean(0)
    a, va, wa = comp(s1)
    b, vb, wb = comp(s2)
    var = np.var(vb - va, ddof=1) / 25 + np.var(wb - wa, ddof=1) / 40
    r = md.delong_diff(y, s1, s2)
    assert np.isclose(r["diff"], b - a) and np.isclose(r["se"], np.sqrt(var))
    assert np.isclose(r["lo"], b - a - 1.959964 * np.sqrt(var))


def test_delong_modelli_identici():
    y = np.array([0, 1, 0, 1, 1])
    r = md.delong_diff(y, np.arange(5.0), np.arange(5.0))
    assert r["diff"] == 0 and r["p"] == 1


def test_verosimiglianza_contro_calcolo_a_mano():
    d = fake()
    p = md.Prep(md.HAB3).fit(d)
    r = md.lrt(d, p, md.CLIN, md.CLIN + md.HAB3)
    stat = 2 * (md.fit_logit(p.transform(d)[md.CLIN + md.HAB3], d["pCR"]).llf
                - md.fit_logit(p.transform(d)[md.CLIN], d["pCR"]).llf)
    assert r["df"] == 7 and np.isclose(r["stat"], stat) and np.isclose(r["p"], chi2.sf(stat, 7))


def test_verosimiglianza_vede_un_effetto_vero_e_non_uno_inventato():
    def p(eff, s):
        d = fake(600, s, eff)
        return md.lrt(d, md.Prep(md.HAB3).fit(d), md.CLIN, md.CLIN + md.HAB3)["p"]
    assert max(p(0.8, s) for s in range(5)) < 0.01
    falsi = np.mean([p(0.0, s) < 0.05 for s in range(200)])      # atteso circa 0,05
    assert 0.01 <= falsi <= 0.11, falsi


def test_imputazione_media_dei_venti_piu_simili():
    d = fake(300)
    d.loc[0, ["frac_h3", "frag_h3"]] = [0.001, np.nan]
    p = md.Prep(md.HAB3).fit(d)
    o = d.iloc[1:]
    near = o.loc[(o["frac_h3"] - 0.001).abs().sort_values().index[:20], "frag_h3"].mean()
    assert np.isclose(p.impute(d).loc[0, "frag_h3"], near)


def test_preparazione_stimata_solo_sul_training():
    tr, te = fake(300, 0), fake(50, 1)
    te.loc[:, "age"] = 90.0
    te.loc[0, "age"] = np.nan
    te.loc[1, "frag_h1"] = np.nan
    p = md.Prep(md.HAB3).fit(tr)
    one = p.transform(te.iloc[[0]])                              # una paziente alla volta...
    assert np.allclose(one, p.transform(te).iloc[[0]])            # ...o tutte insieme: stesso valore
    assert np.isclose(one["age10"].iloc[0], (tr["age"].median() - md.AGE_REF) / 10)
    Z = p.transform(tr)[md.HAB3]
    assert np.allclose(Z.mean(), 0) and np.allclose(Z.std(), 1)


def test_scala_delle_variabili_cliniche():
    d = fake(100)
    d.loc[0, ["tum_vol", "age", "cohort"]] = [8.0, 60.0, "I-SPY1"]
    X = md.Prep(md.HAB3).fit(d).transform(d).iloc[0]
    assert np.isclose(X["logvol"], 3) and np.isclose(X["age10"], 1) and X["coorte"] == 1


def test_soglia_di_youden():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    m = md.class_metrics(y, s, md.youden(y, s))
    assert m["sens"] == m["spec"] == m["acc"] == 1


def test_metriche_di_classificazione():
    m = md.class_metrics(np.array([1, 1, 1, 0, 0]), np.array([.9, .8, .1, .7, .2]), 0.5)
    assert np.isclose(m["sens"], 2 / 3) and np.isclose(m["spec"], 1 / 2) and np.isclose(m["acc"], 3 / 5)


def test_holm():
    assert np.allclose(md.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_calibrazione_perfetta():
    rng = np.random.default_rng(3)
    lp = rng.normal(-0.5, 1, 60000)
    y = (rng.random(lp.size) < 1 / (1 + np.exp(-lp))).astype(int)
    c = md.calibration(y, 1 / (1 + np.exp(-lp)))
    assert abs(c["citl"]) < 0.05 and abs(c["slope"] - 1) < 0.05


def test_previsioni_fuori_campione():
    """Ogni paziente e' prevista da un modello che non l'ha vista: su rumore puro l'AUC resta ~0,5."""
    d = fake(300, 5)
    d["pCR"] = np.random.default_rng(9).integers(0, 2, len(d)).astype(float)
    s = md.oof(d, md.HAB3, md.CLIN + md.HAB3, md.make_logit)
    assert not np.isnan(s).any() and abs(roc_auc_score(d["pCR"], s) - 0.5) < 0.1


def test_pcr_del_test_nascosta():
    d = fake(30)
    d["split"] = ["train"] * 10 + ["val"] * 10 + ["test"] * 10
    h = md.hide_test(d)
    assert h.loc[h["split"] == "test", "pCR"].isna().all()
    assert h.loc[h["split"] != "test", "pCR"].notna().all() and d["pCR"].notna().all()


def test_interazione_quattordici_termini():
    d = fake(800)
    r = md.interaction(d, md.Prep(md.HAB3).fit(d))
    assert r["df"] == 14 and 0 <= r["p"] <= 1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} test superati")
