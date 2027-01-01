"""
e1_feature_ablation.py — E1 for the IoTJ revision (R1-3, R2-3).

Question: how much of RoMaCS performance comes from the never-degraded
features (scenario + availability) alone, and how much additional value is
extracted from degraded QoS by the missingness-aware mechanism?

Feature sets (XGBoost core, identical protocol to the paper's Table III):
  scen       : 7 scenario features only
  avail      : 5 availability flags only
  scen+avail : 12 never-degraded features (no QoS at all)
  full       : 52-D impute+indicate representation (the paper's model)

Train: MCAR p_tr=0.25 injected (full only; others see no QoS so injection is
irrelevant but applied identically for protocol symmetry).
Test : p in {0, .10, .25, .50, .75}; scen/avail rows are constant across p by
construction, which is exactly the point of the comparison.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, add_missingness_indicators,
)
from romacs_experiment import (
    SCENARIO_COLS, AVAIL_COLS, indicator_feature_cols, ExpConfig,
)
from romacs_v2_experiment import xgb, ALL

CFG = ExpConfig()
SETS = {
    "scen": SCENARIO_COLS,
    "avail": AVAIL_COLS,
    "scen+avail": SCENARIO_COLS + AVAIL_COLS,
    "full": indicator_feature_cols(),
}
OUT = "../results/results_v2"
os.makedirs(OUT, exist_ok=True)


def inject_mcar_mixed(df, seed, p_max=0.75):
    """Per-trajectory MCAR rate drawn uniformly from [0, p_max]."""
    rng = np.random.default_rng(seed)
    parts = []
    for tid, g in df.groupby("traj_id", sort=False):
        p = float(rng.uniform(0.0, p_max))
        parts.append(inject_mcar_missingness(g, p=p, seed=seed + int(tid) * 13 + 1))
    return pd.concat(parts, axis=0)


def run_seed(seed):
    print(f"[seed {seed}]", flush=True)
    df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
    tr_m = inject_mcar_missingness(tr, p=CFG.train_missing_rate, seed=seed + 1000)
    tr_f, fills = add_missingness_indicators(tr_m)
    y_tr = tr_f["label"].to_numpy(int)

    models = {}
    for name, cols in SETS.items():
        m = xgb(seed)
        m.fit(tr_f[cols].to_numpy(float), y_tr)
        models[name] = m

    # mixed-rate degradation-aware training (same idea as the staleness protocol)
    tr_mx = inject_mcar_mixed(tr, seed + 4000)
    tr_mxf, fills_mx = add_missingness_indicators(tr_mx)
    m_mx = xgb(seed)
    m_mx.fit(tr_mxf[SETS["full"]].to_numpy(float), tr_mxf["label"].to_numpy(int))

    rows = []
    for p in CFG.missing_rates:
        te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
        te_f, _ = add_missingness_indicators(te_m, impute_values=fills)
        y_te = te_f["label"].to_numpy(int)
        em = te_f["msg_priority"].to_numpy(int) == 2
        te_fmx, _ = add_missingness_indicators(te_m, impute_values=fills_mx)
        preds = {name: models[name].predict(te_f[cols].to_numpy(float))
                 for name, cols in SETS.items()}
        preds["full-mixed"] = m_mx.predict(te_fmx[SETS["full"]].to_numpy(float))
        for name, yp in preds.items():
            rows.append(dict(
                seed=seed, p=p, featset=name,
                macroF1=f1_score(y_te, yp, average="macro", labels=ALL,
                                 zero_division=0),
                macroF1_EM=f1_score(y_te[em], yp[em], average="macro",
                                    labels=ALL, zero_division=0),
            ))
    return rows


def main():
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else CFG.seeds
    path = f"{OUT}/e1_raw.csv"
    for s in seeds:
        d = pd.DataFrame(run_seed(s))
        d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    df = pd.read_csv(path)
    agg = df.groupby(["featset", "p"])[["macroF1", "macroF1_EM"]] \
            .agg(["mean", "std"]).round(4)
    agg.to_csv(f"{OUT}/e1_summary.csv")
    piv = df.groupby(["featset", "p"])["macroF1"].mean().unstack("p").round(3)
    print(piv.to_string())
    pivE = df.groupby(["featset", "p"])["macroF1_EM"].mean().unstack("p").round(3)
    print("\nEMERGENCY subset:\n" + pivE.to_string())


if __name__ == "__main__":
    main()
