"""
e2_priority_mondrian.py — E2/E2b for the IoTJ revision (R1-1, R1-2).

E2  : priority-conditional conformal calibration.
      Three calibration schemes on the SAME trained core and SAME test preds:
        marginal : one global threshold
        class    : Mondrian by class (the submitted paper's scheme)
        classprio: hierarchical Mondrian by (class, priority) with fallback
                   (class,prio) -> class -> marginal when the calibration
                   cell has fewer than n_min = ceil((1-a)/a) samples.
      Reported per scheme: overall and per-priority coverage / commit rate /
      selective error, min per-class coverage, false-NO_CHANNEL among commits,
      and deferred short-list sizes (operator workload, R1-2).

E2b : end-to-end bounds with an explicit operator model (R1-2):
        timeout  : operator unavailable -> deferred decisions fall back to
                   top-1 after the deadline (lower bound = base classifier)
        perfect  : operator resolves a deferral correctly iff the true label
                   is inside the short-list Gamma(x) (upper bound)

Protocol identical to romacs_v2_experiment PART B (same splits, same seed
offsets), so the 'class' rows reproduce the paper's Table VI numbers.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, add_missingness_indicators, CHANNEL_NAMES,
)
from romacs_v2_experiment import (
    xgb, feat_stale, feat_mcar_cols, inject_staleness, inject_staleness_mixed,
    SEEDS, N_TRAJ, ALL, NC, ALPHA, MCAR_RATES, PROBE_RATES, OUT,
)

PRIOS = [0, 1, 2]          # routine, safety, emergency
N_MIN = int(np.ceil((1 - ALPHA) / ALPHA))   # 19 for alpha=.05


# --------------------------------------------------------------------------- #
def _cquant(s: np.ndarray, alpha: float) -> float:
    n = len(s)
    return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n),
                             method="higher"))


def thresholds_3(P_cal, y_cal, g_cal, alpha):
    """Return thresholds for the three schemes.
    marginal: (6,) all equal; class: (6,); classprio: (6,3) with fallback."""
    s = 1.0 - P_cal[np.arange(len(y_cal)), y_cal]
    q_marg = _cquant(s, alpha)
    thr_m = np.full(6, q_marg)

    thr_c = np.full(6, q_marg)
    for k in ALL:
        sk = s[y_cal == k]
        if len(sk) >= N_MIN:
            thr_c[k] = _cquant(sk, alpha)

    thr_cp = np.tile(thr_c[:, None], (1, 3))
    cell_own = np.zeros((6, 3), bool)
    for k in ALL:
        for g in PRIOS:
            skg = s[(y_cal == k) & (g_cal == g)]
            if len(skg) >= N_MIN:
                thr_cp[k, g] = _cquant(skg, alpha)
                cell_own[k, g] = True
    return thr_m, thr_c, thr_cp, cell_own


def pred_sets(P, thr, g=None):
    """thr: (6,) or (6,3) [uses per-sample priority g]."""
    if thr.ndim == 1:
        t = thr[None, :]
    else:
        t = thr[:, g].T                      # (n,6)
    sets = P >= (1.0 - t)
    sets[np.arange(len(P)), P.argmax(1)] = True
    return sets


def scheme_metrics(P, y, g, sets):
    am = P.argmax(1)
    size = sets.sum(1)
    commit = size == 1
    hit = sets[np.arange(len(y)), y]
    rec = dict(
        cov=float(hit.mean()),
        abst=float(1 - commit.mean()),
        errSel=float((am[commit] != y[commit]).mean()) if commit.any() else np.nan,
        errBase=float((am != y).mean()),
        selF1=(f1_score(y[commit], am[commit], average="macro", labels=ALL,
                        zero_division=0) if commit.any() else np.nan),
        minClassCov=float(min(hit[y == k].mean() for k in ALL if (y == k).any())),
    )
    # per-priority conditionals
    tag = {0: "RT", 1: "SF", 2: "EM"}
    for gg in PRIOS:
        m = g == gg
        mc = m & commit
        rec[f"cov{tag[gg]}"] = float(hit[m].mean()) if m.any() else np.nan
        rec[f"abst{tag[gg]}"] = float(1 - commit[m].mean()) if m.any() else np.nan
        rec[f"errSel{tag[gg]}"] = float((am[mc] != y[mc]).mean()) if mc.any() else np.nan
    # false NO_CHANNEL among commits
    nzc = (y != NC) & commit
    rec["fNC_sel"] = float(((am == NC) & nzc).sum() / max(1, nzc.sum()))
    # operator workload: short-list size on deferrals
    d = ~commit
    rec["setDefer"] = float(size[d].mean()) if d.any() else np.nan
    dem = d & (g == 2)
    rec["setDeferEM"] = float(size[dem].mean()) if dem.any() else np.nan
    # raw event counts (for rare-rate reporting)
    em2 = g == 2
    emc = em2 & commit
    rec["n_test"] = int(len(y)); rec["n_em"] = int(em2.sum())
    rec["n_em_commit"] = int(emc.sum())
    rec["n_em_commit_err"] = int((am[emc] != y[emc]).sum())
    rec["n_em_miss"] = int((~hit[em2]).sum())
    nzc2 = (y != NC) & commit
    rec["n_commit_nonNC"] = int(nzc2.sum())
    rec["n_fNC"] = int(((am == NC) & nzc2).sum())
    rec["n_minclass"] = int(min((y == k).sum() for k in ALL if (y == k).any()))
    # ---------------- E2b end-to-end bounds ----------------
    # timeout: deferred -> top-1  (== base classifier everywhere)
    rec["e2e_timeout"] = rec["errBase"]
    # perfect operator: deferred correct iff y in Gamma
    wrong = np.where(commit, am != y, ~hit)
    rec["e2e_perfect"] = float(wrong.mean())
    em = g == 2
    rec["e2eEM_timeout"] = float((am[em] != y[em]).mean()) if em.any() else np.nan
    rec["e2eEM_perfect"] = float(wrong[em].mean()) if em.any() else np.nan
    return rec


# --------------------------------------------------------------------------- #
def run_seed(seed):
    print(f"[seed {seed}] generating...", flush=True)
    df = generate_dataset(GenConfig(n_trajectories=N_TRAJ, seed=seed))
    tr_all, te = train_test_split_by_trajectory(df, 0.3, seed)
    tr, cal = train_test_split_by_trajectory(tr_all, 0.25, seed + 5)
    rows, cells = [], []

    # ---------------- MCAR core (identical to PART B(i)) -------------------
    tr_m = inject_mcar_missingness(tr, 0.25, seed + 21)
    tr_f, fills = add_missingness_indicators(tr_m)
    m = xgb(seed)
    m.fit(tr_f[feat_mcar_cols()].to_numpy(float), tr_f["label"].to_numpy(int))

    for p in MCAR_RATES:
        cal_f, _ = add_missingness_indicators(
            inject_mcar_missingness(cal, p, seed + int(100 * p) + 3),
            impute_values=fills)
        te_f, _ = add_missingness_indicators(
            inject_mcar_missingness(te, p, seed + int(1e4 * p) + 7),
            impute_values=fills)
        P_cal = m.predict_proba(cal_f[feat_mcar_cols()].to_numpy(float))
        y_cal = cal_f["label"].to_numpy(int)
        g_cal = cal_f["msg_priority"].to_numpy(int)
        P_te = m.predict_proba(te_f[feat_mcar_cols()].to_numpy(float))
        y_te = te_f["label"].to_numpy(int)
        g_te = te_f["msg_priority"].to_numpy(int)

        thr_m_, thr_c, thr_cp, own = thresholds_3(P_cal, y_cal, g_cal, ALPHA)
        for scheme, thr in [("marginal", thr_m_), ("class", thr_c),
                            ("classprio", thr_cp)]:
            s = pred_sets(P_te, thr, g_te)
            rec = scheme_metrics(P_te, y_te, g_te, s)
            rec.update(seed=seed, regime="MCAR", level=p, scheme=scheme)
            rows.append(rec)
        cells.append(dict(seed=seed, regime="MCAR", level=p,
                          own_cells=int(own.sum()),
                          own_em=int(own[:, 2].sum())))

    # ------------- AgeAware core under staleness (PART B(ii)) --------------
    tr_mix2 = inject_staleness_mixed(tr, seed + 31)
    m2 = xgb(seed)
    m2.fit(feat_stale(tr_mix2, True), tr_mix2["label"].to_numpy(int))
    for r in PROBE_RATES:
        cal_st = inject_staleness(cal, r, seed + int(100 * r) + 13)
        te_st = inject_staleness(te, r, seed + int(1000 * r) + 7)
        P_cal = m2.predict_proba(feat_stale(cal_st, True))
        y_cal = cal_st["label"].to_numpy(int)
        g_cal = cal_st["msg_priority"].to_numpy(int)
        P_te = m2.predict_proba(feat_stale(te_st, True))
        y_te = te_st["label"].to_numpy(int)
        g_te = te_st["msg_priority"].to_numpy(int)

        thr_m_, thr_c, thr_cp, own = thresholds_3(P_cal, y_cal, g_cal, ALPHA)
        for scheme, thr in [("marginal", thr_m_), ("class", thr_c),
                            ("classprio", thr_cp)]:
            s = pred_sets(P_te, thr, g_te)
            rec = scheme_metrics(P_te, y_te, g_te, s)
            rec.update(seed=seed, regime="staleness", level=r, scheme=scheme)
            rows.append(rec)
        cells.append(dict(seed=seed, regime="staleness", level=r,
                          own_cells=int(own.sum()),
                          own_em=int(own[:, 2].sum())))
    print(f"[seed {seed}] done", flush=True)
    return rows, cells


def main():
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else SEEDS
    raw, cel = f"{OUT}/e2_counts_raw.csv", f"{OUT}/e2_cells2.csv"
    for s in seeds:
        rows, cells = run_seed(s)
        for path, rr in [(raw, rows), (cel, cells)]:
            d = pd.DataFrame(rr)
            d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    df = pd.read_csv(raw)
    agg = df.groupby(["regime", "level", "scheme"]).mean(numeric_only=True) \
            .drop(columns="seed").reset_index()
    agg.to_csv(f"{OUT}/e2_summary.csv", index=False)
    cols = ["cov", "abst", "errSel", "covEM", "abstEM", "errSelEM",
            "minClassCov", "setDeferEM", "e2eEM_timeout", "e2eEM_perfect"]
    for regime in ["MCAR", "staleness"]:
        sub = agg[agg.regime == regime]
        print(f"\n===== {regime} =====")
        print(sub[["level", "scheme"] + cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
