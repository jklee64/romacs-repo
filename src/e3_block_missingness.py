"""
e3_block_missingness.py — E3 for the IoTJ revision (R2-4).

Channel-level (block) missingness: when a channel is unprobed or its link is
interrupted, ALL FOUR of its QoS metrics disappear together, instead of each
metric vanishing independently (MCAR).  Masking a whole channel with
probability q yields the same EXPECTED fraction q of missing QoS entries as
entry-wise MCAR at rate p = q, so rows are directly comparable at equal
effective missing rates.

Systems (all XGBoost, impute+indicate, p_tr/q_tr = 0.25):
  XGB-mcarTr  : trained under entry-wise MCAR (the paper's model), tested on
                block missingness -> train/test MECHANISM MISMATCH
  XGB-blockTr : trained under block missingness (mechanism-matched)
  XGB-mixTr   : trained on 50/50 concat of both mechanisms
  PolicyLOCF  : rule-based comparator
Reference row: XGB-mcarTr under entry-wise MCAR (the paper's Table III line).
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, add_missingness_indicators, locf_impute,
    qos_columns, CHANNEL_NAMES, QOS_METRICS,
)
from romacs_experiment import policy_predict, indicator_feature_cols, ExpConfig
from romacs_v2_experiment import xgb, ALL

CFG = ExpConfig()
OUT = "../results/results_v2"
os.makedirs(OUT, exist_ok=True)


def inject_block_missingness(df: pd.DataFrame, q: float, seed: int) -> pd.DataFrame:
    """Mask all four QoS metrics of a channel jointly with probability q."""
    out = df.copy()
    if q <= 0:
        return out
    rng = np.random.default_rng(seed)
    n = len(out)
    for name in CHANNEL_NAMES:
        mask = rng.random(n) < q
        for m in QOS_METRICS:
            col = f"{name}__{m}"
            vals = out[col].to_numpy(float).copy()
            vals[mask] = np.nan
            out[col] = vals
    return out


def fit_xgb(tr_deg, seed):
    tr_f, fills = add_missingness_indicators(tr_deg)
    m = xgb(seed)
    m.fit(tr_f[indicator_feature_cols()].to_numpy(float),
          tr_f["label"].to_numpy(int))
    return m, fills


def run_seed(seed):
    print(f"[seed {seed}]", flush=True)
    df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)

    m_mcar, f_mcar = fit_xgb(
        inject_mcar_missingness(tr, p=0.25, seed=seed + 1000), seed)
    m_blk, f_blk = fit_xgb(
        inject_block_missingness(tr, q=0.25, seed=seed + 2000), seed)
    half = tr.sample(frac=0.5, random_state=seed)
    other = tr.drop(half.index)
    tr_mix = pd.concat([
        inject_mcar_missingness(half, p=0.25, seed=seed + 3000),
        inject_block_missingness(other, q=0.25, seed=seed + 3001)])
    m_mix, f_mix = fit_xgb(tr_mix, seed)

    rows = []
    for q in CFG.missing_rates:
        te_b = inject_block_missingness(te, q=q, seed=seed + int(1e6 * q) + 77)
        te_m = inject_mcar_missingness(te, p=q, seed=seed + int(1e6 * q) + 7)
        y = te["label"].to_numpy(int)
        evals = {}
        for name, mdl, fills in [("XGB-mcarTr", m_mcar, f_mcar),
                                 ("XGB-blockTr", m_blk, f_blk),
                                 ("XGB-mixTr", m_mix, f_mix)]:
            te_f, _ = add_missingness_indicators(te_b, impute_values=fills)
            evals[name] = mdl.predict(te_f[indicator_feature_cols()].to_numpy(float))
        evals["PolicyLOCF"] = policy_predict(locf_impute(te_b))
        # reference: paper mechanism (entry-wise MCAR test) for the paper model
        te_fr, _ = add_missingness_indicators(te_m, impute_values=f_mcar)
        evals["ref_mcarTe"] = m_mcar.predict(
            te_fr[indicator_feature_cols()].to_numpy(float))
        for name, yp in evals.items():
            rows.append(dict(seed=seed, q=q, system=name,
                             macroF1=f1_score(y, yp, average="macro",
                                              labels=ALL, zero_division=0)))
    return rows


def main():
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else CFG.seeds
    path = f"{OUT}/e3_raw.csv"
    for s in seeds:
        d = pd.DataFrame(run_seed(s))
        d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    df = pd.read_csv(path)
    piv = df.groupby(["system", "q"])["macroF1"].mean().unstack("q").round(3)
    piv.to_csv(f"{OUT}/e3_summary.csv")
    print(piv.to_string())


if __name__ == "__main__":
    main()
