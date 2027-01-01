"""
e8_sensitivity.py — E8 for the IoTJ revision (R2-2, R1-3 generalization).

Parameter sensitivity: regenerate the benchmark in six perturbed worlds and
check (a) whether the paper's conclusions (learner robust, policy collapses)
hold IN each world, and (b) how a nominal-world-trained model TRANSFERS to a
perturbed world.

Worlds (3 parameter groups x 2 directions):
  ple-   : every channel's path-loss exponent x0.90   (milder propagation)
  ple+   : x1.10                                       (harsher propagation)
  shad-  : shadowing sigma x0.5                        (calmer fading)
  shad+  : shadowing sigma x1.5                        (rougher fading)
  rel-   : oracle weights w_reliability x0.8, w_cost x1.2  (labels change)
  rel+   : w_reliability x1.2, w_cost x0.8                 (labels change)

Per (world, seed in 0..3): XGBoost aware trained in-world, PolicyLOCF, and
the NOMINAL-trained XGBoost evaluated on the world's test set (transfer).
Test missingness p in {0, .5, .75}.
"""
from __future__ import annotations
import copy, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
import romacs_datagen as dg
from romacs_datagen import (
    GenConfig, train_test_split_by_trajectory, inject_mcar_missingness,
    add_missingness_indicators, locf_impute,
)
from romacs_experiment import policy_predict, indicator_feature_cols, ExpConfig
from romacs_v2_experiment import xgb, ALL

CFG = ExpConfig()
SEEDS = [0, 1, 2, 3]
RATES = [0.0, 0.5, 0.75]
OUT = "../results/results_v2"
os.makedirs(OUT, exist_ok=True)

_ORIG_CHANNELS = copy.deepcopy(dg.CHANNELS)
_ORIG_REQ = copy.deepcopy(dg.MSG_REQUIREMENTS)
_ORIG_PL_FN = dg.log_distance_path_loss_db
SHADOW_SCALE = 1.0


def _pl_scaled(distance_km, spec, sea_state, rng):
    d0 = 1.0
    pl_d0 = dg.free_space_path_loss_db(d0, spec.freq_mhz)
    d = max(distance_km, d0)
    mean_pl = pl_d0 + 10.0 * spec.path_loss_exp * np.log10(d / d0)
    sigma = (4.0 + 0.45 * sea_state) * SHADOW_SCALE
    return mean_pl + rng.normal(0.0, sigma)


def set_world(name):
    """Patch datagen module constants for the given world; 'nominal' restores."""
    global SHADOW_SCALE
    dg.CHANNELS = copy.deepcopy(_ORIG_CHANNELS)
    dg.MSG_REQUIREMENTS = copy.deepcopy(_ORIG_REQ)
    dg.log_distance_path_loss_db = _ORIG_PL_FN
    SHADOW_SCALE = 1.0
    if name == "nominal":
        return
    if name in ("ple-", "ple+"):
        f = 0.90 if name == "ple-" else 1.10
        for spec in dg.CHANNELS.values():
            spec.path_loss_exp *= f
    elif name in ("shad-", "shad+"):
        SHADOW_SCALE = 0.5 if name == "shad-" else 1.5
        dg.log_distance_path_loss_db = _pl_scaled
    elif name in ("rel-", "rel+"):
        fr, fc = (0.8, 1.2) if name == "rel-" else (1.2, 0.8)
        for g in dg.MSG_REQUIREMENTS:
            dg.MSG_REQUIREMENTS[g]["w_reliability"] *= fr
            dg.MSG_REQUIREMENTS[g]["w_cost"] *= fc
    else:
        raise ValueError(name)


def fit_aware(tr, seed):
    tr_m = inject_mcar_missingness(tr, p=0.25, seed=seed + 1000)
    tr_f, fills = add_missingness_indicators(tr_m)
    m = xgb(seed)
    m.fit(tr_f[indicator_feature_cols()].to_numpy(float),
          tr_f["label"].to_numpy(int))
    return m, fills


WORLDS = ["nominal", "ple-", "ple+", "shad-", "shad+", "rel-", "rel+"]


def run_seed(seed):
    rows = []
    # nominal model for transfer tests
    set_world("nominal")
    df0 = dg.generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr0, _ = train_test_split_by_trajectory(df0, CFG.test_size, seed)
    m0, f0 = fit_aware(tr0, seed)

    for w in WORLDS:
        print(f"[seed {seed}] world={w}", flush=True)
        set_world(w)
        df = dg.generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
        tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
        m, fills = fit_aware(tr, seed)
        y = te["label"].to_numpy(int)
        for p in RATES:
            te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
            te_f, _ = add_missingness_indicators(te_m, impute_values=fills)
            te_f0, _ = add_missingness_indicators(te_m, impute_values=f0)
            preds = {
                "XGB-inworld": m.predict(te_f[indicator_feature_cols()].to_numpy(float)),
                "XGB-transfer": m0.predict(te_f0[indicator_feature_cols()].to_numpy(float)),
                "PolicyLOCF": policy_predict(locf_impute(te_m)),
            }
            for name, yp in preds.items():
                rows.append(dict(seed=seed, world=w, p=p, system=name,
                                 macroF1=f1_score(y, yp, average="macro",
                                                  labels=ALL, zero_division=0)))
    set_world("nominal")
    return rows


def main():
    seeds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else SEEDS
    path = f"{OUT}/e8_raw.csv"
    for s in seeds:
        d = pd.DataFrame(run_seed(s))
        d.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    df = pd.read_csv(path)
    for p in RATES:
        piv = df[df.p == p].groupby(["system", "world"])["macroF1"] \
            .mean().unstack("world").round(3)
        print(f"\n== p={p} ==\n{piv[WORLDS].to_string()}")
    df.groupby(["system", "world", "p"])["macroF1"].agg(["mean", "std"]) \
        .round(4).to_csv(f"{OUT}/e8_summary.csv")


if __name__ == "__main__":
    main()
