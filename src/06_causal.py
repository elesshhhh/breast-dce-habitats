"""
Fase 6 - Analisi causale: quanto dell'effetto del sottotipo sulla pCR passa dagli habitat?

Uso (dalla cartella principale della repo, con l'ambiente attivo):
    python src/06_causal.py

Cosa fa, su tutte le 1.125 pazienti:
  1. mediazione sottotipo -> volume -> habitat -> pCR: HER2+ e triplo negativo contro HR+/HER2-,
     in punti percentuali di pCR (via volume, via habitat oltre il volume, diretto);
  2. effetto aggiustato dell'entropia sulla pCR (75. contro 25. percentile), con il DAG di
     src/dag.py; le altre 6 feature degli habitat come secondarie, con correzione di Holm;
  3. controlli: sola I-SPY2, k = 2, quattro sottotipi, interazioni, con le 23 escluse, effetti
     interventional, relazione curva, test di confutazione di DoWhy, E-value.

Decisioni (concordate dopo la Fase 5 e prima di calcolare gli effetti, vedi docs/roadmap.md, Fase 6):
  - i mediatori sono in fila: analizzarne uno alla volta non sarebbe valido (VanderWeele e
    Vansteelandt 2014). Gli habitat sono un blocco unico;
  - "diretto" comprende la terapia, che non e' osservata;
  - valori mancanti riempiti con le regole stimate sul training, come in Fase 5;
  - intervalli al 95%: bootstrap (percentili) sulle pazienti, rifacendo pesi e modelli ogni volta.

Salva outputs/causal_report.txt e outputs/causal_effects.csv.
"""

import importlib.util
import io
import logging
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dag  # noqa: E402

_spec = importlib.util.spec_from_file_location("models", ROOT / "src" / "05_models.py")
md = importlib.util.module_from_spec(_spec)
sys.modules["models"] = md
_spec.loader.exec_module(md)

OUT = ROOT / "outputs"
SEED = 0
N_BOOT = 2000
N_MC = 200                  # estrazioni per paziente negli effetti interventional (20 nel bootstrap)
N_SIM = 200                 # simulazioni per ogni test di DoWhy
N_JOBS = 4
SUB3 = ["HR+/HER2-", "HER2+", "HR-/HER2- (TN)"]                      # il primo e' il riferimento
SUB4 = ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "HR-/HER2- (TN)"]
PARTS = ["totale", "via volume", "via habitat", "diretto", "volume + habitat"]
PARTS_INT = ["totale", "via volume", "via habitat", "diretto", "resto"]


# --------------------------------------------------------------------------
# Mediazione
# --------------------------------------------------------------------------
def dummies(g, n_groups):
    return (np.asarray(g)[:, None] == np.arange(1, n_groups)).astype(float)


def group_weights(g, C):
    """1 / probabilita' del proprio gruppo dati eta' e coorte (logistica multinomiale)."""
    X = md.with_const(C)
    r = sm.MNLogit(g, X).fit(disp=0, maxiter=100)
    if not r.mle_retvals["converged"]:
        raise RuntimeError("la logistica multinomiale non converge")
    return 1 / np.asarray(r.predict(X))[np.arange(len(g)), g]


def mediation(g, C, V, H, y, inter=False):
    """Effetti di ogni gruppo contro il gruppo 0 (righe) divisi nelle parti di PARTS (colonne).

    Per il gruppo k, cambiando un pezzo alla volta (Y = pCR attesa):
      p1 = Y(k, volume k, habitat k)    media pesata nel gruppo k
      p2 = Y(k, volume 0, habitat di k dato quel volume)    modello senza habitat, sul gruppo 0
      p3 = Y(k, volume 0, habitat 0)    modello con gli habitat, sul gruppo 0
      p4 = Y(0, volume 0, habitat 0)    media pesata nel gruppo 0
    inter = True: modelli stimati nel solo gruppo k, quindi ogni variabile puo' pesare in modo diverso.
    'rr' = p2 / p3 e' l'effetto via habitat come rapporto, per l'E-value."""
    n_groups = int(g.max()) + 1
    w, r0 = group_weights(g, C), g == 0
    VC = np.column_stack([V, C])
    VCH = np.column_stack([VC, H])
    D = dummies(g, n_groups)
    p4 = np.average(y[r0], weights=w[r0])
    if not inter:
        m1 = md.make_logit(np.column_stack([D, VC]), y)
        m2 = md.make_logit(np.column_stack([D, VCH]), y)
    eff, rr = [], []
    for k in range(1, n_groups):
        e = g == k
        if inter:
            q1, q2 = md.make_logit(VC[e], y[e])(VC[r0]), md.make_logit(VCH[e], y[e])(VCH[r0])
        else:
            Dk = dummies(np.full(r0.sum(), k), n_groups)
            q1, q2 = m1(np.column_stack([Dk, VC[r0]])), m2(np.column_stack([Dk, VCH[r0]]))
        p1 = np.average(y[e], weights=w[e])
        p2, p3 = np.average(q1, weights=w[r0]), np.average(q2, weights=w[r0])
        eff.append([p1 - p4, p1 - p2, p2 - p3, p3 - p4, p1 - p3])
        rr.append(p2 / p3)
    return {"eff": np.array(eff), "rr": np.array(rr)}


def interventional(g, C, V, H, y, rng, n_mc):
    """Effetti interventional (Vansteelandt e Daniel 2017, formule 5-8), colonne PARTS_INT.

    Volume e habitat sono estratti a caso dalla loro distribuzione nel gruppo, dati eta' e coorte
    (modello lineare + residui del gruppo). 'via habitat' comprende qui volume -> habitat; 'resto'
    e' la parte dovuta al legame tra i due mediatori."""
    n_groups, n = int(g.max()) + 1, len(g)
    D = dummies(g, n_groups)
    M = np.column_stack([V, H])
    A = md.with_const(np.column_stack([D, C]))
    B = np.linalg.lstsq(A, M, rcond=None)[0]
    res = M - A @ B
    out = md.make_logit(np.column_stack([D, M, C]), y)
    Cr = np.tile(C, (n_mc, 1))

    def draw(k):
        """Mediatori estratti insieme (stessa paziente) e volume estratto a parte."""
        mu = np.tile(md.with_const(np.column_stack([dummies(np.full(n, k), n_groups), C])) @ B, (n_mc, 1))
        pool = res[g == k]
        joint = mu + pool[rng.integers(0, len(pool), len(mu))]
        return joint, mu[:, 0] + pool[rng.integers(0, len(pool), len(mu)), 0]

    def p(k, v, h):
        return out(np.column_stack([dummies(np.full(len(v), k), n_groups), v, h, Cr])).mean()
    J0, v0 = draw(0)
    rows = []
    for k in range(1, n_groups):
        Jk, vk = draw(k)
        total = p(k, Jk[:, 0], Jk[:, 1:]) - p(0, J0[:, 0], J0[:, 1:])
        via_v = p(k, vk, J0[:, 1:]) - p(k, v0, J0[:, 1:])
        via_h = p(k, vk, Jk[:, 1:]) - p(k, vk, J0[:, 1:])
        direct = p(k, J0[:, 0], J0[:, 1:]) - p(0, J0[:, 0], J0[:, 1:])
        rows.append([total, via_v, via_h, direct, total - via_v - via_h - direct])
    return np.array(rows)


# --------------------------------------------------------------------------
# Effetto aggiustato, E-value, bootstrap
# --------------------------------------------------------------------------
def adjusted(t, W, y, lo, hi, curve=False):
    """pCR media attesa se tutte avessero t = hi e se tutte avessero t = lo, a parita' di W."""
    def X(a):
        a = np.broadcast_to(np.asarray(a, dtype=float), len(y))
        return np.column_stack([a, a ** 2, W] if curve else [a, W])
    f = md.make_logit(X(t), y)
    p_lo, p_hi = f(X(lo)).mean(), f(X(hi)).mean()
    return {"p_lo": p_lo, "p_hi": p_hi, "rd": p_hi - p_lo, "rr": p_hi / p_lo}


def e_value(rr, lo, hi):
    """E-value del rapporto di rischio e dell'estremo dell'intervallo piu' vicino a 1."""
    def e(r):
        r = max(r, 1 / r)
        return r + np.sqrt(r * (r - 1))
    return float(e(rr)), 1.0 if lo <= 1 <= hi else float(e(lo if rr > 1 else hi))


def bootstrap(est, arrays, n=N_BOOT, seed=SEED):
    """est ricalcolata su n campioni di pazienti estratti con ripetizione. I campioni in cui un
    modello non converge si riestraggono (se sono piu' del 5%, errore)."""
    rng, reps, failed = np.random.default_rng(seed), [], 0
    N = len(arrays[0])
    while len(reps) < n:
        i = rng.integers(0, N, N)
        try:
            reps.append(est(*[a[i] for a in arrays]))
        except (RuntimeError, np.linalg.LinAlgError):
            failed += 1
            if failed > 0.05 * n:
                raise RuntimeError("troppi campioni bootstrap senza convergenza")
    return np.array(reps)


def ci(reps):
    return np.quantile(reps, [0.025, 0.975], axis=0)


# --------------------------------------------------------------------------
# DoWhy
# --------------------------------------------------------------------------
def _dowhy():
    """DoWhy 0.8 con networkx 3.7: una funzione ha cambiato nome."""
    if not hasattr(nx.algorithms, "d_separated"):
        nx.algorithms.d_separated = nx.is_d_separator
    from dowhy import CausalModel
    from dowhy.causal_estimator import CausalEstimate, CausalEstimator

    class RiskDifference(CausalEstimator):
        """Differenza di probabilita' medie con la funzione adjusted (gli stimatori di DoWhy 0.8 non
        funzionano con pandas 3)."""

        def _estimate_effect(self):
            W = pd.get_dummies(self._data[sorted(self._target_estimand.get_backdoor_variables())],
                               drop_first=True).to_numpy(dtype=float)
            t = self._data[self._treatment_name].to_numpy(dtype=float).ravel()
            r = adjusted(t, W, np.asarray(self._outcome, dtype=float), self._control_value,
                         self._treatment_value)
            return CausalEstimate(estimate=r["rd"], target_estimand=self._target_estimand,
                                  realized_estimand_expr="logistica, differenza di probabilita'",
                                  control_value=self._control_value,
                                  treatment_value=self._treatment_value)
    sys.modules["dowhy_rd"] = type(sys)("dowhy_rd")
    sys.modules["dowhy_rd"].RiskDifference = RiskDifference
    return CausalModel


def dowhy_check(d, lo, hi, n_sim=N_SIM):
    """I quattro passi di DoWhy (modello, identificazione, stima, confutazione) per habitat -> pCR."""
    logging.disable(logging.WARNING)
    np.random.seed(SEED)
    with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m = _dowhy()(data=d, treatment="habitat", outcome="pCR", graph=dag.gml_string(dag.build_dag()))
        q = m.identify_effect(proceed_when_unidentifiable=True)      # la terapia non e' osservata
        e = m.estimate_effect(q, method_name="backdoor.dowhy_rd.RiskDifference",
                              control_value=lo, treatment_value=hi)

        def refute(name, **k):
            return m.refute_estimate(q, e, method_name=name, **k).new_effect
        r = {"aggiustamento": sorted(q.get_backdoor_variables()), "stima": e.value,
             "placebo": refute("placebo_treatment_refuter", placebo_type="permute", num_simulations=n_sim),
             "causa casuale": refute("random_common_cause"),
             "sottoinsieme 80%": refute("data_subset_refuter", subset_fraction=0.8, num_simulations=n_sim)}
    logging.disable(logging.NOTSET)
    return r


# --------------------------------------------------------------------------
# Dati
# --------------------------------------------------------------------------
class Data:
    """Matrici dell'analisi: gruppo g (0 = riferimento), C = eta' e coorte, V = log2 volume, H = habitat."""

    def __init__(self, t, hab, levels=SUB3, col="subtype3"):
        self.t, self.hab, self.levels = t.reset_index(drop=True), list(hab), levels
        X = md.Prep(hab).fit(md.split(self.t, "train")).transform(self.t)
        self.g = self.t[col].map({s: i for i, s in enumerate(levels)}).to_numpy()
        if np.isnan(self.g.astype(float)).any():
            raise ValueError("sottotipo non previsto")
        self.C = X[["age10"] + (["coorte"] if X["coorte"].nunique() > 1 else [])].to_numpy()
        self.V, self.H, self.y = X["logvol"].to_numpy(), X[hab].to_numpy(), self.t["pCR"].to_numpy(dtype=float)
        self.W = np.column_stack([dummies(self.g, len(levels)), self.C, self.V])

    def med(self):
        return self.g, self.C, self.V, self.H, self.y

    def feature(self, c):
        """Feature in DS del training e suoi quartili."""
        t = self.H[:, self.hab.index(c)]
        return t, *np.quantile(t, [0.25, 0.75])


def with_subtype4(t):
    s = pd.read_csv(OUT / "cohort.csv", usecols=["pid", "subtype4"])
    return t.merge(s, on="pid", how="left", validate="one_to_one")


def datasets():
    main = md.load("features.csv", reveal=True)
    exc = md.load("features_qc_excluded.csv", reveal=True)
    return {"principale": Data(main, md.HAB3),
            "sola I-SPY2": Data(main[main["cohort"] == "I-SPY2"], md.HAB3),
            "k = 2": Data(md.load("features_k2.csv", reveal=True), md.HAB2),
            "quattro sottotipi": Data(with_subtype4(main), md.HAB3, SUB4, "subtype4"),
            "con le 23 escluse": Data(pd.concat([main, exc], ignore_index=True), md.HAB3)}


# --------------------------------------------------------------------------
# Analisi (una per processo)
# --------------------------------------------------------------------------
def _med_flat(inter):
    def f(*a):
        r = mediation(*a, inter=inter)
        return np.column_stack([r["eff"], r["rr"]])
    return f


def run_mediation(name, x, inter=False):
    f = _med_flat(inter)
    return name, x.levels[1:], PARTS + ["rr"], f(*x.med()), ci(bootstrap(f, x.med()))


def run_interventional(name, x):
    e = interventional(*x.med(), rng=np.random.default_rng(SEED), n_mc=N_MC)
    rng = np.random.default_rng(SEED + 1)
    return name, x.levels[1:], PARTS_INT, e, ci(bootstrap(
        lambda *a: interventional(*a, rng=rng, n_mc=20), x.med()))


def run_adjusted(name, x, c="entropy", curve=False):
    t, lo, hi = x.feature(c)

    def f(t, W, y):
        r = adjusted(t, W, y, lo, hi, curve)
        return np.array([r["p_lo"], r["p_hi"], r["rd"], r["rr"]])
    a = (t, x.W, x.y)
    p = md.fit_logit(np.column_stack([t, x.W]), x.y).pvalues[1]
    return name, [c], ["p_lo", "p_hi", "effetto", "rr"], f(*a)[None], ci(bootstrap(f, a))[:, None], p


def _call(job):
    return job[0](*job[1:])


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def pp(v, lo, hi):
    return f"{100 * v:+6.1f} [{100 * lo:+6.1f}; {100 * hi:+6.1f}]"


def rows(kind, r):
    name, groups, parts, e, q = r[:5]
    return [{"analisi": kind, "versione": name, "confronto": s, "parte": c, "stima": e[i, j],
             "lo": q[0][i, j], "hi": q[1][i, j]} for i, s in enumerate(groups) for j, c in enumerate(parts)]


def print_med(r):
    name, groups, parts, e, q = r
    for i, s in enumerate(groups):
        print(f"  {name:<20}{s:<16}" + "  ".join(pp(e[i, j], q[0][i, j], q[1][i, j]) for j in range(5)))


def report(res_med, res_int, res_adj, res_sec, x, dw):
    main = res_med[0]
    print("FASE 6 - ANALISI CAUSALE (punti percentuali di pCR, intervalli bootstrap al 95%)")
    print(f"{len(x.y)} pazienti, {int(x.y.sum())} pCR; riferimento {SUB3[0]}; {N_BOOT} bootstrap.")
    print("Scelte fissate dopo la Fase 5 e prima di calcolare gli effetti (docs/roadmap.md, Fase 6).")

    md.title("1. PRINCIPALE: quanto dell'effetto del sottotipo passa da volume e habitat")
    for i, s in enumerate(main[1]):
        print(f"\n  {s} contro {SUB3[0]}")
        for j, c in enumerate(PARTS):
            print(f"    {c:<20}{pp(main[3][i, j], main[4][0][i, j], main[4][1][i, j])}")
        rr = [main[3][i, 5], main[4][0][i, 5], main[4][1][i, 5]]
        ev = e_value(*rr)
        print(f"    via habitat = {100 * main[3][i, 2] / main[3][i, 0]:.1f}% del totale; come rapporto "
              f"{rr[0]:.3f} [{rr[1]:.3f}; {rr[2]:.3f}]; E-value {ev[0]:.2f}, dell'intervallo {ev[1]:.2f}")
    print("\n  'diretto' comprende la terapia, che non e' osservata.")
    w = group_weights(x.g, x.C)
    print("\n  Controllo dei pesi (eta' in anni, quota I-SPY1; prima -> dopo i pesi)")
    for k, s in enumerate(x.levels):
        m = x.g == k
        a, b = x.C[m].mean(0), np.average(x.C[m], axis=0, weights=w[m])
        print(f"    {s:<16} eta' {50 + 10 * a[0]:.1f} -> {50 + 10 * b[0]:.1f}   I-SPY1 {a[1]:.3f} -> {b[1]:.3f}"
              f"   peso massimo {w[m].max():.1f}   n efficace {w[m].sum() ** 2 / (w[m] ** 2).sum():.0f} su {m.sum()}")

    md.title("2. MEDIAZIONE: CONTROLLI")
    print(f"  {'versione':<20}{'confronto':<16}" + "  ".join(f"{c:<24}" for c in PARTS))
    for r in res_med:
        print_med((*r[:3], r[3][:, :5], r[4][:, :, :5]))
    print(f"\n  Effetti interventional ('via habitat' comprende volume -> habitat)\n  {'':<36}"
          + "  ".join(f"{c:<24}" for c in PARTS_INT))
    print_med(res_int)

    md.title("3. EFFETTO AGGIUSTATO DELL'ENTROPIA (75. contro 25. percentile)")
    print("  Aggiustato per sottotipo, eta', volume e coorte. Non e' un intervento possibile: e'\n"
          "  un'associazione aggiustata, causale solo se il DAG e' giusto.\n")
    for r in res_adj:
        e, q = r[3][0], r[4][:, 0]
        print(f"  {r[0]:<20} pCR attesa {100 * e[0]:.1f}% -> {100 * e[1]:.1f}%   effetto {pp(e[2], q[0][2], q[1][2])}")
    e, q = res_adj[0][3][0], res_adj[0][4][:, 0]
    ev = e_value(e[3], q[0][3], q[1][3])
    print(f"\n  Principale come rapporto: {e[3]:.3f} [{q[0][3]:.3f}; {q[1][3]:.3f}]; E-value {ev[0]:.2f}, "
          f"dell'intervallo {ev[1]:.2f}")
    print("\n  Test di DoWhy")
    print(f"    aggiustamento ricavato dal DAG: {', '.join(dw['aggiustamento'])}")
    for k in ("stima", "placebo", "causa casuale", "sottoinsieme 80%"):
        print(f"    {k:<20}{100 * dw[k]:+6.2f}")

    md.title("4. SECONDARIE: LE ALTRE FEATURE DEGLI HABITAT, UNA ALLA VOLTA")
    for r, h in zip(res_sec, md.holm([r[5] for r in res_sec])):
        e, q = r[3][0], r[4][:, 0]
        print(f"  {r[1][0]:<10} effetto {pp(e[2], q[0][2], q[1][2])}   p = {md.fmt_p(r[5])}   p di Holm = {md.fmt_p(h)}")


def main():
    ds = datasets()
    x = ds["principale"]
    others = [c for c in md.HAB3 if c != "entropy"]
    jobs = ([(run_interventional, "interventional", x)]
            + [(run_mediation, n, d) for n, d in ds.items()]
            + [(run_mediation, "interazioni", x, True)]
            + [(run_adjusted, n, ds[n]) for n in ("principale", "sola I-SPY2", "k = 2")]
            + [(run_adjusted, "curva", x, "entropy", True)]
            + [(run_adjusted, c, x, c) for c in others])
    with ProcessPoolExecutor(N_JOBS) as ex:
        res = list(ex.map(_call, jobs))
    res_int, res_med, res_adj, res_sec = res[0], res[1:7], res[7:11], res[11:]
    t, lo, hi = x.feature("entropy")
    dw = dowhy_check(pd.DataFrame({"subtype": x.t["subtype3"], "age": x.C[:, 0], "cohort": x.C[:, 1],
                                   "tum_vol": x.V, "habitat": t, "pCR": x.y}), lo, hi)
    tab = [w for r in res_med for w in rows("mediazione", r)] + rows("interventional", res_int)
    tab += [w for r in res_adj for w in rows("entropia", r)] + [w for r in res_sec for w in rows("secondarie", r)]
    pd.DataFrame(tab).to_csv(OUT / "causal_effects.csv", index=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(res_med, res_int, res_adj, res_sec, x, dw)
    (OUT / "causal_report.txt").write_text(buf.getvalue(), encoding="utf-8")
    print(buf.getvalue())


if __name__ == "__main__":
    main()
