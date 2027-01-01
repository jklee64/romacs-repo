"""
e5_operational_metrics.py — E5 for the IoTJ revision (R1-3, R2-3).

Beyond classification accuracy: do selected channels actually satisfy the
message's QoS constraints?  Computed against the TRUE (clean) QoS of the test
set, while predictions are made from the DEGRADED observations.

Metrics per (system, p, seed):
  viol      : fraction of all decisions that commit to a channel violating at
              least one true constraint (unavailable / PER / throughput /
              latency).  Predicting NO_CHANNEL never violates.
  feasSel   : among scenarios with a non-empty true feasible set, fraction
              where the selected channel is truly feasible.
  overCons  : among scenarios with a non-empty feasible set, fraction where
              the system predicts NO_CHANNEL (over-conservatism / missed
              communication opportunity).
  ncRecall  : among scenarios with empty feasible set (label = NO_CHANNEL),
              fraction predicted NO_CHANNEL.
  viol_EM / feasSel_EM : same, emergency subset.

Systems: XGBoost (paper protocol) and PolicyLOCF, p in {0,.1,.25,.5,.75}.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, add_missingness_indicators, locf_impute,
    CHANNEL_NAMES, CHANNELS, MSG_REQUIREMENTS, THROUGHPUT_PER_KB,
)
from romacs_experiment import policy_predict, indicator_feature_cols, ExpConfig
from romacs_v2_experiment import xgb

CFG = ExpConfig()
NC = 5
OUT = "../results/results_v2"
os.makedirs(OUT, exist_ok=True)


def feasibility_matrix(df: pd.DataFrame) -> np.ndarray:
    """(n, 5) boolean — channel truly feasible for each scenario (clean QoS)."""
    n = len(df)
    F = np.zeros((n, 5), bool)
    prio = df["msg_priority"].to_numpy(int)
    size = df["msg_size_kb"].to_numpy(float)
    req_per = np.array([MSG_REQUIREMENTS[g]["max_per"] for g in prio])
    req_lat = np.array([MSG_REQUIREMENTS[g]["max_latency_ms"] for g in prio])
    req_tp = np.array([MSG_REQUIREMENTS[g]["base_throughput_kbps"] for g in prio]) \
        + THROUGHPUT_PER_KB * size
    for k, name in enumerate(CHANNEL_NAMES):
        avail = df[f"{name}__available"].to_numpy(int) == 1
        per = df[f"{name}__per"].to_numpy(float)
        tp = df[f"{name}__throughput_kbps"].to_numpy(float)
        lat_ok = CHANNELS[name].latency_ms <= req_lat
        F[:, k] = avail & (per <= req_per) & (tp >= req_tp) & lat_ok
    return F


def op_metrics(yp: np.ndarray, F: np.ndarray, prio: np.ndarray) -> dict:
    n = len(yp)
    has_feas = F.any(1)
    committed = yp != NC
    # violation: committed to channel that is truly infeasible
    viol_mask = committed & ~F[np.arange(n), np.clip(yp, 0, 4)]
    rec = dict(
        viol=float(viol_mask.mean()),
        feasSel=float((committed & F[np.arange(n), np.clip(yp, 0, 4)])[has_feas].sum()
                      / max(1, has_feas.sum())),
        overCons=float((~committed)[has_feas].mean()),
        ncRecall=float((~committed)[~has_feas].mean()) if (~has_feas).any() else np.nan,
    )
    em = prio == 2
    if em.any():
        hf, ne = has_feas & em, em.sum()
        rec["viol_EM"] = float(viol_mask[em].mean())
        rec["feasSel_EM"] = float((committed & F[np.arange(n), np.clip(yp, 0, 4)])[hf].sum()
                                  / max(1, hf.sum()))
        rec["ncRecall_EM"] = (float((~committed)[em & ~has_feas].mean())
                              if (em & ~has_feas).any() else np.nan)
    return rec


def run_seed(seed):
    print(f"[seed {seed}]", flush=True)
    df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
    tr_m = inject_mcar_missingness(tr, p=CFG.train_missing_rate, seed=seed + 1000)
    tr_f, fills = add_missingness_indicators(tr_m)
    m = xgb(seed)
    m.fit(tr_f[indicator_feature_cols()].to_numpy(float), tr_f["label"].to_numpy(int))

    F = feasibility_matrix(te)              # truth from clean QoS
    prio = te["msg_priority"].to_numpy(int)

    rows = []
    for p in CFG.missing_rates:
        te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
        te_f, _ = add_missingness_indicators(te_m, impute_values=fills)
        yp_x = m.predict(te_f[indicator_feature_cols()].to_numpy(float))
        yp_p = policy_predict(locf_impute(te_m))
        for name, yp in [("XGBoost", yp_x), ("PolicyLOCF", yp_p)]:
            rec = op_metrics(np.asarray(yp, int), F, prio)
            rec.update(seed=seed, system=name, p=p)
            rows.append(rec)
    return rows


def main():
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else CFG.seeds
    path = f"{OUT}/e5_raw.csv"
    for s in seeds:
        d = pd.DataFrame(run_seed(s))
        d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    df = pd.read_csv(path)
    agg = df.groupby(["system", "p"]).mean(numeric_only=True) \
            .drop(columns="seed").round(4).reset_index()
    agg.to_csv(f"{OUT}/e5_summary.csv", index=False)
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
