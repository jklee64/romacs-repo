"""
e6_missaware_baselines.py — E6 for the IoTJ revision (R2-6).

Two additional MISSINGNESS-AWARE comparators, evaluated under the exact
protocol of the paper's Table III:

  PolicyCondMean : the oracle utility policy, but missing QoS entries are
                   imputed with scenario-conditioned climatological means
                   (per channel-metric, per distance-to-shore tertile,
                   fitted on the training split).  A rule-based system that
                   explicitly handles missing data instead of LOCF cold-start
                   exclusion.
  MICE+XGBoost   : impute-then-learn.  Iterative multivariate imputation
                   (MICE-style, BayesianRidge) fitted on the degraded train
                   split; XGBoost trained on the imputed train, tested on
                   imputed test.  No missingness indicators.

Reference lines (from the paper's stored results): XGBoost (impute+indicate)
and PolicyLOCF.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, qos_columns, CHANNEL_NAMES, QOS_METRICS,
)
from romacs_experiment import policy_predict, ExpConfig, SCENARIO_COLS, AVAIL_COLS
from romacs_v2_experiment import xgb, ALL

CFG = ExpConfig()
QOS = qos_columns()
OUT = "../results/results_v2"
os.makedirs(OUT, exist_ok=True)


# ---------------- scenario-conditioned mean imputation --------------------- #
def fit_cond_means(tr: pd.DataFrame):
    """Per channel-metric mean within distance-to-shore tertiles (train)."""
    edges = np.quantile(tr["distance_to_shore_km"], [1 / 3, 2 / 3])
    tab = {}
    bins = np.digitize(tr["distance_to_shore_km"], edges)
    for c in QOS:
        v = tr[c].to_numpy(float)
        tab[c] = [np.nanmean(v[bins == b]) if np.isfinite(
            np.nanmean(v[bins == b])) else np.nanmean(v) for b in range(3)]
    return edges, tab


def cond_mean_impute(df: pd.DataFrame, edges, tab) -> pd.DataFrame:
    out = df.copy()
    bins = np.digitize(out["distance_to_shore_km"], edges)
    for c in QOS:
        v = out[c].to_numpy(float).copy()
        nanm = np.isnan(v)
        if nanm.any():
            fillv = np.array(tab[c])[bins]
            v[nanm] = fillv[nanm]
            out[c] = v
    return out


def run_seed(seed):
    print(f"[seed {seed}]", flush=True)
    df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
    tr_m = inject_mcar_missingness(tr, p=CFG.train_missing_rate, seed=seed + 1000)

    # conditional-mean tables fitted on the DEGRADED train (what's observable)
    edges, tab = fit_cond_means(tr_m)

    # MICE on degraded train; features = scenario + QoS + availability (32-D)
    cols = SCENARIO_COLS + QOS + AVAIL_COLS
    imp = IterativeImputer(max_iter=5, random_state=seed, sample_posterior=False)
    Xtr = imp.fit_transform(tr_m[cols].to_numpy(float))
    m_mice = xgb(seed)
    m_mice.fit(Xtr, tr_m["label"].to_numpy(int))

    rows = []
    for p in CFG.missing_rates:
        te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
        y = te["label"].to_numpy(int)
        em = te["msg_priority"].to_numpy(int) == 2
        preds = {
            "PolicyCondMean": policy_predict(cond_mean_impute(te_m, edges, tab)),
            "MICE+XGBoost": m_mice.predict(imp.transform(te_m[cols].to_numpy(float))),
        }
        for name, yp in preds.items():
            rows.append(dict(
                seed=seed, p=p, system=name,
                macroF1=f1_score(y, yp, average="macro", labels=ALL, zero_division=0),
                macroF1_EM=f1_score(y[em], np.asarray(yp)[em], average="macro",
                                    labels=ALL, zero_division=0)))
    return rows


def main():
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else CFG.seeds
    path = f"{OUT}/e6_raw.csv"
    for s in seeds:
        d = pd.DataFrame(run_seed(s))
        d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    df = pd.read_csv(path)
    piv = df.groupby(["system", "p"])["macroF1"].mean().unstack("p").round(3)
    piv.to_csv(f"{OUT}/e6_summary.csv")
    # merge reference lines from the paper's stored results
    ref = pd.read_csv(f"{OUT}/mcar_results_long_600traj.csv")
    for sysname in ["XGBoost", "PolicyLOCF"]:
        r = ref[(ref.system == sysname) &
                (ref.variant.isin(["aware", "baseline"]) | ref.system.eq("PolicyLOCF"))]
        print(f"{sysname:15s}",
              r.groupby("p")["macro_f1"].mean().round(3).to_dict())
    print(piv.to_string())


if __name__ == "__main__":
    main()
