"""
Test di src/05_models_extra.py su dati sintetici (nessun dato delle pazienti).

Uso (dalla cartella principale della repo, con l'ambiente attivo):
    python tests/test_05_models_extra.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("extra", ROOT / "src" / "05_models_extra.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def test_medie_solo_sui_voxel_validi():
    pe = np.array([1.0, np.e, 50.0])
    late = np.array([0.2, 0.4, 9.0])
    m = ex.simple_means(pe, late, np.array([True, True, False]))
    assert np.isclose(m["mean_logpe"], 0.5) and np.isclose(m["mean_late"], 0.3)


def test_quota_spiegata():
    g = pd.DataFrame({"a": [0, 0, 1, 1.0]})
    assert np.isclose(ex.r2(np.array([1, 1, 3, 3.0]), g), 1)
    assert np.isclose(ex.r2(np.array([1, 3, 1, 3.0]), g), 0)


def test_quota_spiegata_uguale_a_eta_quadro():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 3, 300)
    y = rng.normal(size=300) + g
    tra = sum((g == k).sum() * (y[g == k].mean() - y.mean()) ** 2 for k in range(3))
    D = pd.get_dummies(pd.Series(g), drop_first=True).astype(float)
    assert np.isclose(ex.r2(y, D), tra / ((y - y.mean()) ** 2).sum())


def test_giri_ogni_paziente_prevista_una_volta_per_ripetizione():
    y = np.r_[np.ones(30), np.zeros(70)]
    folds = ex.make_folds(y, n_rep=3)
    assert len(folds) == 3 * ex.N_FOLDS
    for r in range(3):
        te = np.concatenate([b for rep, a, b in folds if rep == r])
        assert sorted(te) == list(range(100))
    assert all(not set(a) & set(b) for _, a, b in folds)


def test_nessuna_paziente_del_test():
    d = pd.DataFrame({"pid": list("abc"), "split": ["train", "val", "test"], "pCR": [0, 1, np.nan]})
    assert ex.drop_test(d)["pid"].tolist() == ["a", "b"]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} test superati")
