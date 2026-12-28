"""
Fase 5 - Modelli predittivi della pCR: gli habitat aggiungono informazione al modello clinico?

Uso (dalla cartella principale della repo, con l'ambiente attivo):
    python src/05_models.py            # passo 1: training e validation (il test resta nascosto)
    python src/05_models.py --test     # passo 2: valutazione finale, UNA sola volta

Modelli (regressione logistica classica):
  M0 = HR, HER2, eta', volume (log2), coorte
  M1 = M0 + 7 feature degli habitat
  M2 = 7 feature degli habitat + coorte

Cosa fa:
  passo 1, sul training: test del rapporto di verosimiglianza M0-M1 (analisi principale), odds
     ratio, ottimismo con il bootstrap, soglie e iperparametri con validazione incrociata a 5
     parti, interazione habitat x sottotipo, modelli per sottotipo, analisi di sensibilita'.
     Sulla validation: AUC come prova generale. La pCR del test viene cancellata alla lettura;
  passo 2, sul test: AUC, accuratezza, sensibilita' e specificita' con intervalli bootstrap,
     guadagno di AUC con DeLong, sottotipi, sensibilita' e validazione tra coorti (training
     I-SPY2, prova su I-SPY1, con habitat ristimati sul solo training I-SPY2). Si rifiuta di
     ripartire se il report del test esiste gia'.

Decisioni (concordate prima di guardare la pCR, vedi docs/roadmap.md, Fase 5):
  - tutto cio' che si stima (imputazione, medie e DS, modelli, soglie) usa solo il training;
  - frammentazione mancante = media delle 20 pazienti del training con la frazione piu' simile;
    eta' mancante = mediana del training;
  - soglia di classificazione = indice di Youden sulle previsioni fuori campione del training.

Salva outputs/models_train_report.txt, models_lrt.csv, models_coef.csv e
features_ispy2habitats.csv (passo 1); models_test_report.txt, models_test_auc.csv e
models_test_predictions.csv (passo 2).
"""

import argparse
import importlib.util
import io
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, norm, rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 0
N_NEIGHBORS = 20            # pazienti simili per l'imputazione della frammentazione
N_FOLDS = 5
N_BOOT = 2000               # bootstrap per gli intervalli
N_BOOT_OPT = 300            # bootstrap per l'ottimismo
AGE_REF = 50
N_JOBS = 4
Z95 = norm.ppf(0.975)

HAB3 = ["frac_h2", "frac_h3", "entropy", "adj", "frag_h1", "frag_h2", "frag_h3"]
HAB2 = ["frac_h2", "entropy", "adj", "frag_h1", "frag_h2"]       # k = 2
CLIN = ["HR", "HER2", "age10", "logvol", "coorte"]
CLIN_NOVOL = ["HR", "HER2", "age10", "coorte"]                   # M0 della proposta
SUBTYPE_REF = "HR+/HER2-"
RIDGE_C = np.logspace(-3, 2, 16)
RF_GRID = [{"min_samples_leaf": m, "max_features": f} for m in (5, 10, 20, 40)
           for f in ("sqrt", 0.5)]


# --------------------------------------------------------------------------
# Preparazione delle variabili (stimata solo sul training)
# --------------------------------------------------------------------------
class Prep:
    """Imputazione, trasformazioni e standardizzazione: fit sul training, poi transform."""

    def __init__(self, hab):
        self.hab = list(hab)
        self.frag = [c for c in self.hab if c.startswith("frag_h")]

    def fit(self, d):
        self.age_med = d["age"].median()
        self.knn = {}
        for c in self.frag:
            o = d[d[c].notna()]
            self.knn[c] = KNeighborsRegressor(min(N_NEIGHBORS, len(o))).fit(
                o[[c.replace("frag", "frac")]].to_numpy(), o[c].to_numpy())
        H = self.impute(d)[self.hab]
        self.mean, self.sd = H.mean(), H.std()
        return self

    def impute(self, d):
        d = d.copy()
        d["age"] = d["age"].fillna(self.age_med)
        for c in self.frag:
            m = d[c].isna()
            if m.any():
                d.loc[m, c] = self.knn[c].predict(d.loc[m, [c.replace("frag", "frac")]].to_numpy())
        return d

    def transform(self, d):
        """HR e HER2 0/1; eta' in decenni da 50 anni; volume in log2; coorte 1 = I-SPY1;
        habitat in DS del training."""
        d = self.impute(d)
        X = pd.DataFrame({"HR": d["HR"].astype(float), "HER2": d["HER2"].astype(float),
                          "age10": (d["age"] - AGE_REF) / 10, "logvol": np.log2(d["tum_vol"]),
                          "coorte": (d["cohort"] == "I-SPY1").astype(float)}, index=d.index)
        return X.join((d[self.hab] - self.mean) / self.sd)


# --------------------------------------------------------------------------
# Modelli: ogni make_* riceve (X, y) e restituisce la funzione che prevede la probabilita'
# --------------------------------------------------------------------------
def with_const(X):
    return sm.add_constant(np.asarray(X, dtype=float), has_constant="add")


def fit_logit(X, y):
    """Logistica a massima verosimiglianza; errore se non converge (per esempio separazione)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.Logit(np.asarray(y, dtype=float), with_const(X)).fit(disp=0, maxiter=100)
    if not r.mle_retvals["converged"]:
        raise RuntimeError("la logistica non converge")
    return r


def make_logit(X, y):
    r = fit_logit(X, y)
    return lambda X2: r.predict(with_const(X2))


def make_ridge(C):
    def mk(X, y):
        mu, sd = X.mean(), X.std().replace(0, 1)
        m = LogisticRegression(C=C, max_iter=5000).fit(((X - mu) / sd).to_numpy(), y)
        return lambda X2: m.predict_proba(((X2 - mu) / sd).to_numpy())[:, 1]
    return mk


def make_rf(par):
    def mk(X, y):
        m = RandomForestClassifier(500, random_state=SEED, n_jobs=N_JOBS, **par).fit(X.to_numpy(), y)
        return lambda X2: m.predict_proba(X2.to_numpy())[:, 1]
    return mk


def oof(d, hab, cols, make):
    """Previsioni fuori campione: ogni paziente e' prevista da un modello stimato sulle altre 4 parti
    (preparazione compresa)."""
    s = np.full(len(d), np.nan)
    y = d["pCR"].to_numpy()
    for tr, te in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(d, y):
        p = Prep(hab).fit(d.iloc[tr])
        s[te] = make(p.transform(d.iloc[tr])[cols], y[tr])(p.transform(d.iloc[te])[cols])
    return s


def tune(d, hab, cols, options, make):
    """Iperparametro con la log-loss piu' bassa nella validazione incrociata sul training."""
    loss = [log_loss(d["pCR"], oof(d, hab, cols, make(o))) for o in options]
    return options[int(np.argmin(loss))]


# --------------------------------------------------------------------------
# Statistiche
# --------------------------------------------------------------------------
def lrt(d, prep, cols0, cols1):
    """Rapporto di verosimiglianza tra modelli annidati: cols0 contenuto in cols1."""
    X, y = prep.transform(d), d["pCR"]
    return lrt_fits(fit_logit(X[cols0], y), fit_logit(X[cols1], y))


def lrt_fits(r0, r1):
    stat, df = 2 * (r1.llf - r0.llf), int(r1.df_model - r0.df_model)
    return {"n": int(r1.nobs), "eventi": int(r1.model.endog.sum()), "stat": stat, "df": df,
            "p": float(chi2.sf(stat, df))}


def interaction(d, prep):
    """M1 contro M1 + habitat x sottotipo (HR+/HER2- come riferimento)."""
    X = prep.transform(d)
    cols = CLIN + prep.hab
    XI = X[cols].copy()
    for s in sorted(set(d["subtype3"]) - {SUBTYPE_REF}):
        for c in prep.hab:
            XI[f"{c}*{s}"] = X[c] * (d["subtype3"] == s)
    return lrt_fits(fit_logit(X[cols], d["pCR"]), fit_logit(XI, d["pCR"]))


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    out = np.empty_like(p)
    out[o] = adj
    return out


def _placements(y, s):
    """Quote di confronti vinti (pari merito = 0,5) per ogni pCR e per ogni non-pCR."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    P, N = s[y == 1], s[y == 0]
    r = rankdata(np.r_[P, N])
    v10 = (r[:P.size] - rankdata(P)) / N.size
    v01 = 1 - (r[P.size:] - rankdata(N)) / P.size
    return v10, v01


def delong(y, s):
    v10, v01 = _placements(y, s)
    return {"auc": v10.mean(), "se": np.sqrt(v10.var(ddof=1) / v10.size + v01.var(ddof=1) / v01.size)}


def delong_diff(y, s0, s1):
    """AUC(s1) - AUC(s0) con intervallo e p-value di DeLong (stesse pazienti)."""
    a10, a01 = _placements(y, s0)
    b10, b01 = _placements(y, s1)
    diff = b10.mean() - a10.mean()
    se = np.sqrt((b10 - a10).var(ddof=1) / a10.size + (b01 - a01).var(ddof=1) / a01.size)
    p = 1.0 if se == 0 else float(2 * norm.sf(abs(diff) / se))
    return {"diff": diff, "se": se, "lo": diff - Z95 * se, "hi": diff + Z95 * se, "p": p}


def youden(y, s):
    """Soglia con sensibilita' + specificita' massima (pCR prevista se s >= soglia)."""
    t = np.unique(s)
    y = np.asarray(y)
    j = [(s[y == 1] >= c).mean() + (s[y == 0] < c).mean() for c in t]
    return float(t[int(np.argmax(j))])


def class_metrics(y, s, thr):
    y, h = np.asarray(y) == 1, np.asarray(s) >= thr
    return {"acc": (h == y).mean(), "sens": h[y].mean(), "spec": (~h[~y]).mean()}


def boot_metrics(y, s, thr, n=N_BOOT, seed=SEED):
    """{misura: (valore, lo, hi)} con intervalli bootstrap (percentili) sulle pazienti."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)

    def one(i):
        return {"auc": _placements(y[i], s[i])[0].mean(), **class_metrics(y[i], s[i], thr)}
    rng = np.random.default_rng(seed)
    reps = []
    while len(reps) < n:
        i = rng.integers(0, y.size, y.size)
        if 0 < y[i].sum() < y.size:
            reps.append(one(i))
    q = pd.DataFrame(reps).quantile([0.025, 0.975])
    return {k: (v, q.loc[0.025, k], q.loc[0.975, k]) for k, v in one(np.arange(y.size)).items()}


def calibration(y, p):
    """citl: 0 = livello medio giusto (> 0: pCR sottostimata); slope: 1 = giusta, < 1 = previsioni
    troppo estreme."""
    y, lp = np.asarray(y, dtype=float), np.log(p / (1 - p))
    citl = sm.GLM(y, np.ones((y.size, 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return {"citl": float(citl), "slope": float(fit_logit(lp[:, None], y).params[1])}


def optimism(d, hab, cols_list, n=N_BOOT_OPT, seed=SEED):
    """AUC sul training e corretta per l'ottimismo (Steyerberg 2001) per ogni elenco di colonne."""
    def auc(p, r, dd, cols):
        return delong(dd["pCR"], r(p.transform(dd)[cols]))["auc"]
    p = Prep(hab).fit(d)
    app = [auc(p, make_logit(p.transform(d)[c], d["pCR"]), d, c) for c in cols_list]
    rng, opt = np.random.default_rng(seed), []
    for _ in range(n):
        b = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        pb = Prep(hab).fit(b)
        fits = [make_logit(pb.transform(b)[c], b["pCR"]) for c in cols_list]
        opt.append([auc(pb, f, b, c) - auc(pb, f, d, c) for f, c in zip(fits, cols_list)])
    return [(a, a - o) for a, o in zip(app, np.mean(opt, axis=0))]


# --------------------------------------------------------------------------
# Dati
# --------------------------------------------------------------------------
def hide_test(d):
    d = d.copy()
    d.loc[d["split"] == "test", "pCR"] = np.nan
    return d


def load(fname, reveal=False):
    """Feature + variabili cliniche + pCR; senza reveal la pCR del test e' cancellata."""
    c = pd.read_csv(OUT / "cohort.csv", usecols=["pid", "HR", "HER2", "age", "subtype3", "pCR"])
    d = pd.read_csv(OUT / fname).merge(c, on="pid", how="left", validate="one_to_one")
    if d[["HR", "HER2", "pCR", "tum_vol"]].isna().any().any():
        raise ValueError("HR, HER2, pCR o volume mancanti")
    return d if reveal else hide_test(d)


def _module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / fname)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _xcohort_row(args):
    r, scaler, centers = args
    hb, ft = _module("habitats", "03_habitats.py"), _module("feat", "04_features.py")
    m, hab, _ = hb.assign_patient(r["pid"], scaler, centers)
    return {**r, **ft.patient_features(hab, m["spacing_zyx"], 3)}


def build_xcohort():
    """Feature con habitat (k = 3) stimati sul solo training I-SPY2, per quel training e per tutta
    I-SPY1. La pCR non viene letta."""
    hb, ft = _module("habitats", "03_habitats.py"), _module("feat", "04_features.py")
    df = ft.load_patients()
    tr = (df["cohort"] == "I-SPY2") & (df["split"] == "train")
    X, *_ = hb.training_sample(df.loc[tr, "pid"].tolist())
    scaler = hb.fit_scaler(X)
    centers = hb.fit_final(hb.apply_scaler(X, scaler), 3)
    recs = df[tr | (df["cohort"] == "I-SPY1")].to_dict("records")
    with ProcessPoolExecutor(N_JOBS) as ex:
        tab = pd.DataFrame(ex.map(_xcohort_row, [(r, scaler, centers) for r in recs], chunksize=16))
    tab.to_csv(OUT / "features_ispy2habitats.csv", index=False)


def sensitivities(reveal=False):
    """(nome, tabella, feature degli habitat, colonne cliniche) di ogni analisi di sensibilita'."""
    main = load("features.csv", reveal)
    exc = load("features_qc_excluded.csv", reveal)
    no_coh = [c for c in CLIN if c != "coorte"]
    frag = [c for c in HAB3 if c.startswith("frag")]
    return [("sola I-SPY2", main[main["cohort"] == "I-SPY2"], HAB3, no_coh),
            ("k = 2", load("features_k2.csv", reveal), HAB2, CLIN),
            ("maschera erosa", load("features_eroded2d.csv", reveal), HAB3, CLIN),
            ("senza le 4 tagliate", main[~main["crop_flag"]], HAB3, CLIN),
            ("con le 23 escluse", pd.concat([main, exc], ignore_index=True), HAB3, CLIN),
            ("senza le 61 con framm. mancante", main[main[frag].notna().all(axis=1)], HAB3, CLIN),
            ("senza le 3 con eta' mancante", main[main["age"].notna()], HAB3, CLIN)]


def split(d, s):
    return d[d["split"] == s].reset_index(drop=True)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def title(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def fmt_ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}; {t[2]:.3f}]"


def lrt_line(name, r):
    print(f"  {name:<34} n = {r['n']:>4}, pCR = {r['eventi']:>3}   chi2 = {r['stat']:6.2f}  "
          f"gl = {r['df']:>2}  p = {fmt_p(r['p'])}")


def subtype_cols(s):
    """Colonne cliniche dentro un sottotipo: HR e HER2 sono costanti, tranne HR nelle HER2+."""
    return (["HR"] if s == "HER2+" else []) + ["age10", "logvol", "coorte"]


def specs(tr):
    """{nome: (colonne, make)} dei modelli dell'analisi con k = 3, con gli iperparametri scelti sul
    training."""
    m1, out = CLIN + HAB3, {}
    out["M0"], out["M1"], out["M2"] = (CLIN, make_logit), (m1, make_logit), (HAB3 + ["coorte"], make_logit)
    out["M0 proposta (senza volume)"] = (CLIN_NOVOL, make_logit)
    out["solo volume"], out["sola coorte"] = (["logvol"], make_logit), (["coorte"], make_logit)
    for name, cols in (("M0", CLIN), ("M1", m1)):
        C = tune(tr, HAB3, cols, list(RIDGE_C), make_ridge)
        par = tune(tr, HAB3, cols, RF_GRID, make_rf)
        out[f"{name} ridge"], out[f"{name} random forest"] = (cols, make_ridge(C)), (cols, make_rf(par))
        print(f"  {name}: ridge C = {C:.3g}; random forest {par}")
    return out


PAIRS = [("principale: M0 -> M1", "M0", "M1"),
         ("secondaria: M0 proposta -> M1", "M0 proposta (senza volume)", "M1"),
         ("ridge: M0 -> M1", "M0 ridge", "M1 ridge"),
         ("random forest: M0 -> M1", "M0 random forest", "M1 random forest")]


def evaluate(sp, tr, ev, where):
    """Stima ogni modello sul training e lo valuta su ev; soglie dalle previsioni fuori campione."""
    p = Prep(HAB3).fit(tr)
    Xt, Xe, y = p.transform(tr), p.transform(ev), ev["pCR"].to_numpy()
    S, rows = {}, []
    for name, (cols, make) in sp.items():
        S[name] = make(Xt[cols], tr["pCR"])(Xe[cols])
        thr = youden(tr["pCR"], oof(tr, HAB3, cols, make))
        rows.append({"dove": where, "modello": name, "soglia": thr,
                     **boot_metrics(y, S[name], thr)})
    print(f"\n{where}: {len(ev)} pazienti, {int(y.sum())} pCR. Valore [intervallo bootstrap al 95%]")
    print(f"  {'modello':<28}{'AUC':<24}{'accuratezza':<24}{'sensibilita':<24}{'specificita':<24}soglia")
    for r in rows:
        print(f"  {r['modello']:<28}" + "".join(f"{fmt_ci(r[k]):<24}" for k in ("auc", "acc", "sens", "spec"))
              + f"{r['soglia']:.3f}")
    print("\n  Guadagno di AUC (DeLong)")
    for name, a, b in PAIRS:
        if a in S and b in S:
            diff_line(name, delong_diff(y, S[a], S[b]))
    return S, rows


def diff_line(name, r):
    print(f"  {name:<36}{r['diff']:+.3f} [{r['lo']:+.3f}; {r['hi']:+.3f}]  p = {fmt_p(r['p'])}")


def step_train():
    d = load("features.csv")
    tr, va = split(d, "train"), split(d, "val")
    p = Prep(HAB3).fit(tr)
    rows = []

    def add(name, r):
        rows.append({"analisi": name, **r})
        lrt_line(name, r)

    print("FASE 5, PASSO 1 - TRAINING E VALIDATION (la pCR del test non e' stata letta)")
    print(f"Training: {len(tr)} pazienti, {int(tr['pCR'].sum())} pCR. Validation: {len(va)}, "
          f"{int(va['pCR'].sum())} pCR. Mediana dell'eta' per l'imputazione: {p.age_med:g} anni.")

    title("1. ANALISI PRINCIPALE: gli habitat aggiungono informazione? (verosimiglianza, training)")
    add("M0 -> M1 (7 feature habitat)", lrt(tr, p, CLIN, CLIN + HAB3))
    (a0, c0), (a1, c1) = optimism(tr, HAB3, [CLIN, CLIN + HAB3])
    print(f"\n  AUC sul training -> corretta per l'ottimismo ({N_BOOT_OPT} bootstrap):"
          f"  M0 {a0:.3f} -> {c0:.3f}   M1 {a1:.3f} -> {c1:.3f}   guadagno {a1 - a0:+.3f} -> {c1 - c0:+.3f}")

    title("2. PESI DEI MODELLI (odds ratio con intervallo al 95%, training)")
    print("  age10 = per 10 anni; logvol = per raddoppio del volume; coorte = I-SPY1 contro I-SPY2;"
          "\n  habitat = per 1 DS. I p-value delle singole feature sono descrittivi.")
    X, coef = p.transform(tr), []
    for name, cols in (("M0", CLIN), ("M1", CLIN + HAB3), ("M2", HAB3 + ["coorte"])):
        r = fit_logit(X[cols], tr["pCR"])
        ci = r.conf_int()
        for i, c in enumerate(cols, start=1):
            coef.append({"modello": name, "variabile": c, "OR": np.exp(r.params[i]),
                         "lo": np.exp(ci[i][0]), "hi": np.exp(ci[i][1]), "p": r.pvalues[i]})
    coef = pd.DataFrame(coef)
    coef.to_csv(OUT / "models_coef.csv", index=False)
    print(coef.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    title("3. SECONDARIE (verosimiglianza, training)")
    add("M0 proposta -> M1 (volume + habitat)", lrt(tr, p, CLIN_NOVOL, CLIN + HAB3))
    add("coorte -> M2 (soli habitat)", lrt(tr, p, ["coorte"], ["coorte"] + HAB3))
    add("interazione habitat x sottotipo", interaction(tr, p))
    print("\n  Modelli separati per sottotipo (esplorativi)")
    sub = []
    for s in sorted(tr["subtype3"].unique()):
        g = tr[tr["subtype3"] == s]
        sub.append((s, lrt(g, Prep(HAB3).fit(g), subtype_cols(s), subtype_cols(s) + HAB3)))
        add(f"solo {s}", sub[-1][1])
    print("  p corretti con Holm: " + "; ".join(
        f"{s} {fmt_p(q)}" for (s, _), q in zip(sub, holm([r["p"] for _, r in sub]))))

    title("4. SENSIBILITA' (M0 -> M1, verosimiglianza, training)")
    for name, t, hab, clin in sensitivities():
        g = split(t, "train")
        add(name, lrt(g, Prep(hab).fit(g), clin, clin + hab))
    pd.DataFrame(rows).to_csv(OUT / "models_lrt.csv", index=False)

    title("5. PROVA GENERALE SULLA VALIDATION")
    print("Iperparametri scelti con la validazione incrociata sul training:")
    evaluate(specs(tr), tr, va, "Validation")


def step_test():
    d = load("features.csv", reveal=True)
    tr, te = split(d, "train"), split(d, "test")
    print("FASE 5, PASSO 2 - TEST (valutato una sola volta)")
    title("1. TEST: PRINCIPALE E SECONDARIE")
    print("Iperparametri scelti con la validazione incrociata sul training:")
    sp = specs(tr)
    S, rows = evaluate(sp, tr, te, "Test")
    for m in ("M0", "M1"):
        c = calibration(te["pCR"], S[m])
        print(f"  calibrazione {m}: livello {c['citl']:+.2f} (0 = giusto), pendenza {c['slope']:.2f} (1 = giusta)")
    pred = te[["pid", "cohort", "subtype3", "pCR"]].assign(insieme="test", **S)

    title("2. TEST: AUC DENTRO OGNI SOTTOTIPO (descrittive, modelli generali)")
    for s in sorted(te["subtype3"].unique()):
        g = (te["subtype3"] == s).to_numpy()
        y = te.loc[g, "pCR"].to_numpy()
        b = {m: boot_metrics(y, S[m][g], 0.5)["auc"] for m in ("M0", "M1")}
        print(f"  {s:<16} n = {g.sum():>3}, pCR = {int(y.sum()):>2}   M0 {fmt_ci(b['M0'])}   M1 {fmt_ci(b['M1'])}")
        rows += [{"dove": f"Test, {s}", "modello": m, "auc": b[m]} for m in b]

    title("3. TEST: SENSIBILITA' (guadagno di AUC M0 -> M1, DeLong)")
    for name, t, hab, clin in sensitivities(reveal=True):
        gt, ge = split(t, "train"), split(t, "test")
        p = Prep(hab).fit(gt)
        Xt, Xe, y = p.transform(gt), p.transform(ge), ge["pCR"].to_numpy()
        s0, s1 = (make_logit(Xt[c], gt["pCR"])(Xe[c]) for c in (clin, clin + hab))
        print(f"  n = {len(ge)}, pCR = {int(y.sum())}, AUC {delong(y, s0)['auc']:.3f} -> {delong(y, s1)['auc']:.3f}")
        diff_line(name, delong_diff(y, s0, s1))

    title("4. VALIDAZIONE TRA COORTI: training I-SPY2, prova su tutta I-SPY1")
    x = load("features_ispy2habitats.csv", reveal=True)
    xt = x[(x["cohort"] == "I-SPY2") & (x["split"] == "train")].reset_index(drop=True)
    xe = x[x["cohort"] == "I-SPY1"].reset_index(drop=True)
    no_coh = [c for c in CLIN if c != "coorte"]
    xs = {"M0": (no_coh, make_logit), "M1": (no_coh + HAB3, make_logit), "M2": (HAB3, make_logit)}
    Sx, rx = evaluate(xs, xt, xe, "I-SPY1")
    for m in ("M0", "M1"):
        c = calibration(xe["pCR"], Sx[m])
        print(f"  calibrazione {m}: livello {c['citl']:+.2f} (0 = giusto), pendenza {c['slope']:.2f} (1 = giusta)")
    pred = pd.concat([pred, xe[["pid", "cohort", "subtype3", "pCR"]].assign(insieme="tra coorti", **Sx)])
    pred.to_csv(OUT / "models_test_predictions.csv", index=False)
    pd.DataFrame([{**{k: r.get(k) for k in ("dove", "modello", "soglia")},
                   **{f"{k}{e}": r[k][i] for k in ("auc", "acc", "sens", "spec") if k in r
                      for i, e in enumerate(("", "_lo", "_hi"))}} for r in rows + rx]
                 ).to_csv(OUT / "models_test_auc.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--test", action="store_true", help="valutazione finale sul test (una sola volta)")
    args = ap.parse_args()
    path = OUT / ("models_test_report.txt" if args.test else "models_train_report.txt")
    if args.test and path.exists():
        sys.exit(f"{path.name} esiste gia': il test si valuta una sola volta.")
    if not (OUT / "features_ispy2habitats.csv").exists():
        build_xcohort()
    buf = io.StringIO()
    with redirect_stdout(buf):
        (step_test if args.test else step_train)()
    path.write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
