"""
e7_stats_upgrade.py — E7 for the IoTJ revision (R2-8).

(1) Bootstrap 95% CIs (percentile, over the 8 paired seeds) and rank-biserial
    effect sizes for the headline comparisons, with Holm correction within
    each comparison family:
      F1: XGBoost vs PolicyLOCF at p in {.10,.25,.50,.75}         (MCAR)
      F2: XGBoost vs {LogReg, MLP} at p=.75                        (why trees)
      F3: AgeAware vs PolicyStale at all probe rates               (staleness)
      F4: AgeAware vs NoAgeFeat  at all probe rates                (AoI feat.)
(2) Per-class precision/recall for the rare classes LTE_5G and NO_CHANNEL
    (XGBoost + PolicyLOCF), mean +/- std over seeds.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import precision_score, recall_score

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, add_missingness_indicators, locf_impute,
)
from romacs_experiment import policy_predict, indicator_feature_cols, ExpConfig
from romacs_v2_experiment import xgb

RES = "../results/results_v2"
CFG = ExpConfig()
LTE, NC = 3, 5
RNG = np.random.default_rng(0)
B = 10000


def paired_stats(a, b):
    d = a - b
    try:
        _, pv = wilcoxon(a, b)
    except ValueError:
        pv = np.nan
    rk = pd.Series(np.abs(d)).rank().to_numpy()
    rb = (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum() if rk.sum() else np.nan
    boots = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p=pv, rank_biserial=rb)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    mx = 0.0
    for rank, idx in enumerate(order):
        mx = max(mx, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, mx)
    return adj


def part1():
    mc = pd.read_csv(f"{RES}/mcar_results_long_600traj.csv")
    mc = mc[mc.variant.isin(["aware", "baseline"]) | mc.system.eq("PolicyLOCF")]
    st = pd.read_csv(f"{RES}/staleness_raw.csv")

    def series(df, sys_, key, val, metric):
        return df[(df.system == sys_) & (df[key] == val)] \
            .sort_values("seed")[metric].to_numpy()

    fams = {
        "F1_XGBvsPolicy": [("MCAR", p, series(mc, "XGBoost", "p", p, "macro_f1"),
                            series(mc, "PolicyLOCF", "p", p, "macro_f1"))
                           for p in [0.10, 0.25, 0.50, 0.75]],
        "F2_XGBvsNonTree": [(nt, 0.75, series(mc, "XGBoost", "p", 0.75, "macro_f1"),
                             series(mc, nt, "p", 0.75, "macro_f1"))
                            for nt in ["LogReg", "MLP"]],
        "F3_AgeVsPolicy": [("stale", r, series(st, "AgeAware", "r", r, "macroF1"),
                            series(st, "PolicyStale", "r", r, "macroF1"))
                           for r in [1.0, 0.5, 0.25, 0.1, 0.05]],
        "F4_AgeVsNoAge": [("stale", r, series(st, "AgeAware", "r", r, "macroF1"),
                           series(st, "NoAgeFeat", "r", r, "macroF1"))
                          for r in [1.0, 0.5, 0.25, 0.1, 0.05]],
    }
    rows = []
    for fam, tests in fams.items():
        recs = []
        for tag, lvl, a, b in tests:
            r = paired_stats(a, b)
            r.update(family=fam, level=lvl)
            recs.append(r)
        adj = holm([r["p"] for r in recs])
        for r, pa in zip(recs, adj):
            r["p_holm"] = pa
        rows += recs
    out = pd.DataFrame(rows)[["family", "level", "mean_diff", "ci_lo", "ci_hi",
                              "p", "p_holm", "rank_biserial"]].round(4)
    out.to_csv(f"{RES}/e7_stats.csv", index=False)
    print(out.to_string(index=False))


def part2(seeds):
    path = f"{RES}/e7_rare_class_raw.csv"
    for seed in seeds:
        print(f"[seed {seed}]", flush=True)
        df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
        tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
        tr_m = inject_mcar_missingness(tr, p=CFG.train_missing_rate, seed=seed + 1000)
        tr_f, fills = add_missingness_indicators(tr_m)
        m = xgb(seed)
        m.fit(tr_f[indicator_feature_cols()].to_numpy(float),
              tr_f["label"].to_numpy(int))
        rows = []
        for p in CFG.missing_rates:
            te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
            te_f, _ = add_missingness_indicators(te_m, impute_values=fills)
            y = te_f["label"].to_numpy(int)
            for name, yp in [("XGBoost", m.predict(
                    te_f[indicator_feature_cols()].to_numpy(float))),
                    ("PolicyLOCF", policy_predict(locf_impute(te_m)))]:
                for cls, kid in [("LTE_5G", LTE), ("NO_CHANNEL", NC)]:
                    rows.append(dict(
                        seed=seed, system=name, p=p, cls=cls,
                        precision=precision_score(y == kid, yp == kid,
                                                  zero_division=0),
                        recall=recall_score(y == kid, yp == kid,
                                            zero_division=0)))
        d = pd.DataFrame(rows)
        d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    d = pd.read_csv(path)
    agg = d.groupby(["system", "cls", "p"])[["precision", "recall"]] \
           .agg(["mean", "std"]).round(3)
    agg.to_csv(f"{RES}/e7_rare_class_summary.csv")
    print(agg.to_string())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "stats"
    if mode == "stats":
        part1()
    else:
        part2([int(x) for x in sys.argv[2:]] or CFG.seeds)
