"""
e9_e10_followup.py — follow-up experiments for the resubmission.

E10 (PolicyAdaptive): an UNCERTAINTY-AWARE rule-based baseline, giving the
non-learning approach its competent form instead of its weakest:
  - LOCF first; channels still missing (cold start) are filled with
    scenario-conditioned climatological means (not excluded);
  - feasibility margins are inflated in proportion to each channel's
    per-step uncertainty u_c (fraction of its 4 QoS entries not freshly
    observed): PER ceiling *(1 + gamma*u_c), throughput floor *(1 - 0.5*gamma*u_c);
  - gamma is tuned on the degraded TRAINING split at p_tr = 0.25
    (same protocol as the learners), gamma in {0, 0.25, 0.5, 1.0, 2.0}.
  Staleness variant: u_c = min(age_c, 20)/20, gamma tuned on mixed-rate train.

E9-lite (availability degradation): test-time corruption of the availability
flags (flip each with prob eps), QoS missingness fixed at p in {0.25, 0.75}:
  - XGB (paper model, trained with clean flags),
  - XGB-flagaware (trained with per-trajectory flag-flip rates ~ U[0, 0.2]),
  - PolicyLOCF consuming the same corrupted flags.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, ".")
from romacs_datagen import (
    generate_dataset, GenConfig, train_test_split_by_trajectory,
    inject_mcar_missingness, add_missingness_indicators, locf_impute,
    qos_columns, CHANNEL_NAMES, QOS_METRICS, CHANNELS, MSG_REQUIREMENTS,
    THROUGHPUT_PER_KB, NO_CHANNEL_LABEL,
)
from romacs_experiment import policy_predict, indicator_feature_cols, ExpConfig
from romacs_v2_experiment import (xgb, ALL, inject_staleness,
                                  inject_staleness_mixed, feat_stale, PROBE_RATES)

CFG = ExpConfig()
QOS = qos_columns()
OUT = "../results/results_v2"
os.makedirs(OUT, exist_ok=True)
GAMMAS = [0.0, 0.25, 0.5, 1.0, 2.0]


# ------------------------- E10: adaptive policy ---------------------------- #
def fit_cond_means(tr):
    edges = np.quantile(tr["distance_to_shore_km"], [1/3, 2/3])
    bins = np.digitize(tr["distance_to_shore_km"], edges)
    tab = {}
    for c in QOS:
        v = tr[c].to_numpy(float)
        tab[c] = [np.nanmean(v[bins == b]) if np.isfinite(np.nanmean(v[bins == b]))
                  else np.nanmean(v) for b in range(3)]
    return edges, tab


def adaptive_policy_predict(df_deg, edges, tab, gamma, unc):
    """Rule-based selection with uncertainty-inflated feasibility margins.
    df_deg: degraded frame (NaN = missing). unc: (n,5) uncertainty in [0,1]."""
    df_l = locf_impute(df_deg)
    bins = np.digitize(df_l["distance_to_shore_km"], edges)
    vals = {}
    for k, name in enumerate(CHANNEL_NAMES):
        for m in QOS_METRICS:
            c = f"{name}__{m}"
            v = df_l[c].to_numpy(float).copy()
            nanm = np.isnan(v)
            if nanm.any():
                v[nanm] = np.array(tab[c])[bins][nanm]   # cold start -> cond. mean
            vals[c] = v
    prio = df_l["msg_priority"].to_numpy(int)
    size = df_l["msg_size_kb"].to_numpy(float)
    avail = {name: df_l[f"{name}__available"].to_numpy(int) for name in CHANNEL_NAMES}

    n = len(df_l)
    preds = np.full(n, NO_CHANNEL_LABEL, int)
    for i in range(n):
        req = MSG_REQUIREMENTS[prio[i]]
        req_tp = req["base_throughput_kbps"] + THROUGHPUT_PER_KB * size[i]
        best, best_score = NO_CHANNEL_LABEL, -np.inf
        for k, name in enumerate(CHANNEL_NAMES):
            if not avail[name][i]:
                continue
            u = unc[i, k]
            per = vals[f"{name}__per"][i]
            tp = vals[f"{name}__throughput_kbps"][i]
            spec = CHANNELS[name]
            if per > req["max_per"] * (1.0 + gamma * u):
                continue
            if tp < req_tp * (1.0 - 0.5 * gamma * u):
                continue
            if spec.latency_ms > req["max_latency_ms"]:
                continue
            rel = req["w_reliability"] * (1.0 - per)
            tpt = req["w_throughput"] * (min(tp / req_tp, 3.0) / 3.0)
            lat = req["w_latency"] * (spec.latency_ms / req["max_latency_ms"])
            cst = req["w_cost"] * spec.cost_norm
            score = rel + tpt - lat - cst
            if score > best_score:
                best_score, best = score, k
        preds[i] = best
    return preds


def unc_from_missing(df_deg):
    n = len(df_deg)
    u = np.zeros((n, 5))
    for k, name in enumerate(CHANNEL_NAMES):
        miss = np.zeros(n)
        for m in QOS_METRICS:
            miss += df_deg[f"{name}__{m}"].isna().to_numpy()
        u[:, k] = miss / 4.0
    return u


def unc_from_age(df_stale, tau_max=20.0):
    n = len(df_stale)
    u = np.zeros((n, 5))
    for k, name in enumerate(CHANNEL_NAMES):
        u[:, k] = np.minimum(df_stale[f"{name}__age"].to_numpy(float), tau_max) / tau_max
    return u


def run_e10(seed):
    df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
    tr_m = inject_mcar_missingness(tr, p=0.25, seed=seed + 1000)
    edges, tab = fit_cond_means(tr_m)
    y_tr = tr["label"].to_numpy(int)

    # tune gamma on degraded TRAIN (p_tr = 0.25), same exposure as learners
    u_tr = unc_from_missing(tr_m)
    best_g, best_f1 = 0.0, -1
    for g in GAMMAS:
        yp = adaptive_policy_predict(tr_m, edges, tab, g, u_tr)
        f1 = f1_score(y_tr, yp, average="macro", labels=ALL, zero_division=0)
        if f1 > best_f1:
            best_f1, best_g = f1, g
    rows = []
    for p in CFG.missing_rates:
        te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
        yp = adaptive_policy_predict(te_m, edges, tab, best_g, unc_from_missing(te_m))
        rows.append(dict(seed=seed, regime="MCAR", level=p, gamma=best_g,
                         system="PolicyAdaptive",
                         macroF1=f1_score(te["label"].to_numpy(int), yp,
                                          average="macro", labels=ALL, zero_division=0)))
    # staleness variant: tune on mixed-rate train ages
    tr_mix = inject_staleness_mixed(tr, seed + 31)
    u_trs = unc_from_age(tr_mix)
    best_gs, best_f1s = 0.0, -1
    for g in GAMMAS:
        yp = adaptive_policy_predict(tr_mix, edges, tab, g, u_trs)
        f1 = f1_score(tr_mix["label"].to_numpy(int), yp, average="macro",
                      labels=ALL, zero_division=0)
        if f1 > best_f1s:
            best_f1s, best_gs = f1, g
    for r in PROBE_RATES:
        te_st = inject_staleness(te, r, seed + int(1000 * r) + 7)
        yp = adaptive_policy_predict(te_st, edges, tab, best_gs, unc_from_age(te_st))
        rows.append(dict(seed=seed, regime="staleness", level=r, gamma=best_gs,
                         system="PolicyAdaptive",
                         macroF1=f1_score(te_st["label"].to_numpy(int), yp,
                                          average="macro", labels=ALL, zero_division=0)))
    return rows


# ------------------------- E9-lite: flag degradation ----------------------- #
AVAIL = [f"{n}__available" for n in CHANNEL_NAMES]


def flip_flags(df, eps, seed):
    if eps <= 0:
        return df
    out = df.copy()
    rng = np.random.default_rng(seed)
    for c in AVAIL:
        v = out[c].to_numpy(int).copy()
        m = rng.random(len(v)) < eps
        v[m] = 1 - v[m]
        out[c] = v
    return out


def flip_flags_mixed(df, seed, eps_max=0.2):
    rng = np.random.default_rng(seed)
    parts = []
    for tid, g in df.groupby("traj_id", sort=False):
        parts.append(flip_flags(g, float(rng.uniform(0, eps_max)),
                                seed + int(tid) * 7 + 1))
    return pd.concat(parts, axis=0)


def run_e9(seed):
    df = generate_dataset(GenConfig(n_trajectories=CFG.n_trajectories, seed=seed))
    tr, te = train_test_split_by_trajectory(df, CFG.test_size, seed)
    tr_m = inject_mcar_missingness(tr, p=0.25, seed=seed + 1000)
    tr_f, fills = add_missingness_indicators(tr_m)
    m0 = xgb(seed)
    m0.fit(tr_f[indicator_feature_cols()].to_numpy(float), tr_f["label"].to_numpy(int))
    # flag-aware training: same QoS degradation + mixed flag-flip rates
    tr_fa = flip_flags_mixed(tr_m, seed + 5000)
    tr_faf, fills2 = add_missingness_indicators(tr_fa)
    m1 = xgb(seed)
    m1.fit(tr_faf[indicator_feature_cols()].to_numpy(float), tr_faf["label"].to_numpy(int))

    rows = []
    y = te["label"].to_numpy(int)
    for p in [0.25, 0.75]:
        te_m = inject_mcar_missingness(te, p=p, seed=seed + int(1e6 * p) + 7)
        for eps in [0.0, 0.05, 0.10, 0.20]:
            te_e = flip_flags(te_m, eps, seed + int(100 * eps) + 11)
            te_f, _ = add_missingness_indicators(te_e, impute_values=fills)
            te_f2, _ = add_missingness_indicators(te_e, impute_values=fills2)
            preds = {
                "XGB": m0.predict(te_f[indicator_feature_cols()].to_numpy(float)),
                "XGB-flagaware": m1.predict(te_f2[indicator_feature_cols()].to_numpy(float)),
                "PolicyLOCF": policy_predict(locf_impute(te_e)),
            }
            for name, yp in preds.items():
                rows.append(dict(seed=seed, p=p, eps=eps, system=name,
                                 macroF1=f1_score(y, yp, average="macro",
                                                  labels=ALL, zero_division=0)))
    return rows


def main():
    which = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2:]] or CFG.seeds
    fn = {"e10": run_e10, "e9": run_e9}[which]
    path = f"{OUT}/{which}_raw.csv"
    for s in seeds:
        print(f"[{which} seed {s}]", flush=True)
        pd.DataFrame(fn(s)).to_csv(path, mode="a",
                                   header=not os.path.exists(path), index=False)
    df = pd.read_csv(path)
    if which == "e10":
        piv = df.groupby(["regime", "level"])[["macroF1", "gamma"]].mean().round(3)
    else:
        piv = df.groupby(["system", "p", "eps"])["macroF1"].mean().unstack("eps").round(3)
    print(piv.to_string())


if __name__ == "__main__":
    main()
