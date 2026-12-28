"""
Fase 5 - Analisi aggiunte DOPO aver visto il test (post hoc), per capire il risultato principale.

Uso (dalla cartella principale della repo, con l'ambiente attivo):
    python src/05_models_extra.py

Usa solo training e validation (995 pazienti): le pazienti del test sono tolte alla lettura.
  1. M0 contro M1 in validazione incrociata ripetuta; in ogni giro habitat (k = 3), imputazione,
     standardizzazione e modelli sono stimati sulle sole pazienti di addestramento;
  2. quanto le feature degli habitat dipendono da sottotipo, volume, eta' e coorte (senza pCR);
  3. habitat contro misure semplici: MS = M0 + media di log(PE) e della variazione tardiva sui
     voxel validi.
La conclusione della Fase 5 resta quella del test (docs/roadmap.md, Fase 5).

Salva outputs/models_extra_report.txt, models_extra_cv.csv e models_extra_subtype.csv; le feature
di ogni giro sono in outputs/extra_cv/ e si riusano se esistono.
"""

import importlib.util
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]


def _module(name, fname):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "src" / fname)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


md = _module("models", "05_models.py")
OUT = ROOT / "outputs"
CV_DIR = OUT / "extra_cv"
N_FOLDS = 5
N_REP = 4
SIMPLE = ["mean_logpe", "mean_late"]
MODELS = {"M0": md.CLIN, "MS": md.CLIN + SIMPLE, "M1": md.CLIN + md.HAB3,
          "M2": md.HAB3 + ["coorte"]}
PAIRS = [("M0", "M1"), ("M0", "MS"), ("MS", "M1")]


def simple_means(pe, late, valid):
    return {"mean_logpe": float(np.log(pe[valid]).mean()), "mean_late": float(late[valid].mean())}


def r2(y, X):
    """Quota della variabilita' di y spiegata da X (regressione lineare con costante)."""
    A = md.with_const(X)
    res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum())


def make_folds(y, n_rep=N_REP):
    return [(r, tr, te) for r in range(n_rep) for tr, te in
            StratifiedKFold(N_FOLDS, shuffle=True, random_state=r).split(y, y)]


def drop_test(d):
    return d[d["split"] != "test"].reset_index(drop=True)


def _means_row(pid):
    m = _module("habitats", "03_habitats.py").load_map(pid)
    return {"pid": pid, **simple_means(m["pe"].astype(float), m["late"].astype(float), m["valid"])}


def _habitat_row(args):
    pid, scaler, centers = args
    hb, ft = _module("habitats", "03_habitats.py"), _module("feat", "04_features.py")
    m, hab, _ = hb.assign_patient(pid, scaler, centers)
    f = ft.patient_features(hab, m["spacing_zyx"], 3)
    return {"pid": pid, **{c: f[c] for c in ["frac_h1"] + md.HAB3}}


def fold_features(i, d, tr, ex):
    """Feature di tutte le pazienti con habitat stimati solo su quelle di addestramento."""
    path = CV_DIR / f"giro_{i:02d}.csv"
    if path.exists():
        f = pd.read_csv(path)
    else:
        hb = _module("habitats", "03_habitats.py")
        X, *_ = hb.training_sample(d["pid"].iloc[tr].tolist())
        scaler = hb.fit_scaler(X)
        centers = hb.fit_final(hb.apply_scaler(X, scaler), 3)
        f = pd.DataFrame(ex.map(_habitat_row, [(p, scaler, centers) for p in d["pid"]], chunksize=8))
        f.to_csv(path, index=False)
    base = d.drop(columns=["frac_h1"] + md.HAB3)
    return base.merge(f, on="pid", how="left", validate="one_to_one")


def design(prep, d, ref):
    """Variabili dei modelli piu' le due medie, in DS del campione di addestramento (ref)."""
    return prep.transform(d).join((d[SIMPLE] - ref[SIMPLE].mean()) / ref[SIMPLE].std())


def cross_validation(d):
    y, folds = d["pCR"].to_numpy(), make_folds(d["pCR"].to_numpy())
    S = {m: np.full((N_REP, len(d)), np.nan) for m in MODELS}
    CV_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(md.N_JOBS) as ex:
        for i, (r, tr, te) in enumerate(folds):
            print(f"giro {i + 1}/{len(folds)}", file=sys.stderr, flush=True)
            f = fold_features(i, d, tr, ex)
            a, b = f.iloc[tr], f.iloc[te]
            p = md.Prep(md.HAB3).fit(a)
            Xa, Xb = design(p, a, a), design(p, b, a)
            for m, cols in MODELS.items():
                S[m][r, te] = md.make_logit(Xa[cols], y[tr])(Xb[cols])
    return y, S


def report_cv(y, S):
    rows = [{"ripetizione": r, **{m: md.delong(y, S[m][r])["auc"] for m in MODELS},
             **{f"{a}->{b}{k}": v for a, b in PAIRS for k, v in
                md.delong_diff(y, S[a][r], S[b][r]).items()}} for r in range(N_REP)]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "models_extra_cv.csv", index=False)
    print(f"{len(y)} pazienti, {int(y.sum())} pCR; {N_FOLDS} parti x {N_REP} ripetizioni. "
          "Media delle ripetizioni [minimo-massimo].")
    for m in MODELS:
        print(f"  AUC {m}: {t[m].mean():.3f} [{t[m].min():.3f}-{t[m].max():.3f}]")
    print("  Guadagno di AUC; intervallo di DeLong approssimato (media degli estremi)")
    for a, b in PAIRS:
        c = f"{a}->{b}"
        print(f"  {a} -> {b}: {t[c + 'diff'].mean():+.3f} [{t[c + 'lo'].mean():+.3f}; "
              f"{t[c + 'hi'].mean():+.3f}]   per ripetizione: "
              + ", ".join(f"{v:+.3f}" for v in t[c + "diff"]))


def report_subtype(d):
    p = md.Prep(md.HAB3).fit(d)
    X, raw = p.transform(d), p.impute(d)
    sub = pd.get_dummies(d["subtype4"], drop_first=True).astype(float)
    blocks = {"sottotipo": sub, "volume": X[["logvol"]], "eta'": X[["age10"]], "coorte": X[["coorte"]],
              "tutte": pd.concat([sub, X[["logvol", "age10", "coorte"]]], axis=1)}
    rows = []
    for c in md.HAB3 + SIMPLE:
        y = (raw[c] if c in raw else d[c]).to_numpy(dtype=float)
        rows.append({"feature": c, **{f"mediana {s}": np.median(y[(d["subtype3"] == s).to_numpy()])
                                      for s in sorted(d["subtype3"].unique())},
                     **{f"% {k}": 100 * r2(y, B) for k, B in blocks.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "models_extra_subtype.csv", index=False)
    print("Mediane per sottotipo e quota (%) della variabilita' spiegata da ogni informazione clinica")
    print("(sottotipo a 4 categorie; 'tutte' = sottotipo + volume + eta' + coorte)\n")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nAUC con cui le 7 feature riconoscono (validazione incrociata, oltre alla coorte):")
    for c in ("HR", "HER2"):
        g = d.assign(pCR=d[c].astype(float))          # stessa funzione, ma si prevede il recettore
        a1 = md.delong(g["pCR"], md.oof(g, md.HAB3, md.HAB3 + ["coorte"], md.make_logit))["auc"]
        a0 = md.delong(g["pCR"], md.oof(g, md.HAB3, ["coorte"], md.make_logit))["auc"]
        print(f"  {c}: sola coorte {a0:.3f}, coorte + habitat {a1:.3f}")


def main():
    d = drop_test(md.load("features.csv"))
    c = pd.read_csv(OUT / "cohort.csv", usecols=["pid", "subtype4"])
    with ProcessPoolExecutor(md.N_JOBS) as ex:
        means = pd.DataFrame(ex.map(_means_row, d["pid"], chunksize=16))
    d = d.merge(c, on="pid", validate="one_to_one").merge(means, on="pid", validate="one_to_one")
    y, S = cross_validation(d)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("FASE 5, ANALISI AGGIUNTE DOPO IL TEST (solo training + validation; test non usato)")
        md.title("1 e 3. VALIDAZIONE INCROCIATA: M0, MS (M0 + due medie), M1 (M0 + habitat), M2")
        report_cv(y, S)
        md.title("3. VEROSIMIGLIANZA SUL TRAINING (habitat dell'analisi principale)")
        tr = d[d["split"] == "train"].reset_index(drop=True)
        X = design(md.Prep(md.HAB3).fit(tr), tr, tr)
        fit = {m: md.fit_logit(X[c], tr["pCR"]) for m, c in
               {**MODELS, "MS + habitat": md.CLIN + SIMPLE + md.HAB3}.items()}
        for a, b in (("M0", "MS"), ("MS", "MS + habitat"), ("M1", "MS + habitat")):
            md.lrt_line(f"{a} -> {b}", md.lrt_fits(fit[a], fit[b]))
        md.title("2. QUANTO GLI HABITAT DIPENDONO DAL SOTTOTIPO (senza pCR)")
        report_subtype(d)
    (OUT / "models_extra_report.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
