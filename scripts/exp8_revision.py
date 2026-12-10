"""Experiment 8 - analyses added in the revision (Intel Lab unless stated).

  sla        SLA feasibility and provisioning: price (proposed) or threshold (heuristics)
             selected on the validation split at gateway capacities 12, 16, 20; validation and
             test violation rates; best rate any grid value reaches on test (feasibility bound).
  perstream  per-stream violation rates (does the fleet SLA hide poorly served streams?) and
             a moving-block bootstrap over time of the fleet violation rate.
  tight      in-band accuracy: the proposed policy run with a tighter internal tolerance
             f * eps, scored against the original tolerance.
  kappa      sensitivity to the congestion price kappa (trains kappa in {0, 0.1, 1.0}).
  stats      Welch / Mann-Whitney tests, 95 % confidence intervals and effect sizes over the
             10 seeds of exp3.
  scale      fleet-size scaling on the synthetic workload (120 / 480 / 1920 streams).

Usage: python scripts/exp8_revision.py [section ...]   (default: all, in the order above)
Outputs: results/exp8_*.csv
"""
import dataclasses
from concurrent.futures import ProcessPoolExecutor

from common import *  # noqa: F401,F403

from dtsync.env import EnvCfg

LAM_GRID = [0.3, 0.5, 0.8, 1.2, 1.8, 2.7, 4.0, 6.0, 9.0, 14.0, 20.0, 30.0]
DELTAS = [0.5, 0.65, 0.8, 1.0, 1.25, 1.6, 2.0]
CAPS = [12, 16, 20]
KAPPAS = [0.0, 0.1, 0.3, 1.0, 3.0]
BLOCK = 300            # slots per bootstrap block (about 2.6 h)
N_BOOT = 2000


def intel():
    return load_dataset("intel", root=os.path.join(ROOT, "data"))


def kappa_tag(k):
    return "abl_ABC" if k == CONGESTION_PRICE else f"kappa{k:g}_ABC"


def kappa_cfg(k, channel=SHARED):
    return EnvCfg(predictor="holt", phi=PHI, channel=channel,
                  reward=RewardCfg("lagrangian", congestion_price=k))


def viol_matrix(env):
    """(T, S) boolean matrix of SLA violations of an evaluated environment."""
    return np.abs(env.err_log) > 1.0


# ============================================================================ SLA / provisioning
def sweep(ds, cfg, make_pol, knobs, split, seed):
    out = []
    for k in knobs:
        m = run_policy(ds, cfg, make_pol(k), split, seed)
        out.append((k, m["sla_violation_pct"], m["send_rate_pct"], m["event_detection_pct"]))
    return out


def sla_task(arg):
    method, cap, seed = arg
    torch.set_num_threads(1)
    ds = intel()
    ch = shared(cap)
    if method == "Proposed (A+B+C)":
        cfg, _ = variant(True, True, True, ch)
        pol, _ = load_agent("abl_ABC", seed)

        def make(k):
            pol.controller, pol.lam = None, k
            return pol
        knobs = LAM_GRID
    else:
        holt = EnvCfg(predictor="holt", phi=PHI, channel=ch)
        zoh = EnvCfg(predictor="zoh", channel=ch)
        cfg = zoh if method == "Send-on-delta" else holt
        if method == "Congestion-adaptive DPS":
            def make(k):
                return CongestionAdaptiveThreshold(delta=0.8 * k)
        else:
            def make(k):
                return DeltaThreshold(k)
        knobs = DELTAS
    val = sweep(ds, cfg, make, knobs, "val", seed)
    # same rule for every method: cheapest setting that meets the SLA on validation
    k_star = select_lambda([(k, v, s) for k, v, s, _ in val])
    test = sweep(ds, cfg, make, knobs, "test", seed)
    vk = {k: v for k, v, _, _ in val}
    tk = {k: (v, s, e) for k, v, s, e in test}
    return dict(method=method, capacity=cap, seed=seed, knob_star=k_star, val_viol=vk[k_star],
                test_viol=tk[k_star][0], test_send=tk[k_star][1], test_events=tk[k_star][2],
                best_test_viol=min(v for v, _, _ in tk.values()),
                meets_val=vk[k_star] <= 100 * SLA_TARGET, meets_test=tk[k_star][0] <= 100 * SLA_TARGET)


def run_sla(log):
    tasks = [("Proposed (A+B+C)", c, s) for c in CAPS for s in SEEDS]
    tasks += [(m, c, 0) for m in ("Send-on-delta", "Dual-prediction DPS", "Congestion-adaptive DPS") for c in CAPS]
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(sla_task, tasks))
    df = pd.DataFrame(rows)
    save(df, "exp8_sla_raw.csv")
    g = df.groupby(["method", "capacity"], sort=False)
    summ = g[["knob_star", "val_viol", "test_viol", "test_send", "test_events", "best_test_viol"]].mean()
    summ["test_viol_std"] = g["test_viol"].std().fillna(0.0)
    summ["meets_test_frac"] = g["meets_test"].mean()
    summ["n"] = g.size()
    save(summ.reset_index(), "exp8_sla.csv")
    log("sla done")


# ============================================================================ per-stream + bootstrap
STREAM_METHODS = ["Send-on-delta (1.0 eps)", "Dual-prediction DPS (1.0 eps)", "Congestion-adaptive DPS",
                  "DQN-ref (published setting)", "DQN-ref (retrained shared)", "Proposed (A+B+C)"]


def stream_task(arg):
    method, seed = arg
    torch.set_num_threads(1)
    ds = intel()
    zoh = EnvCfg(predictor="zoh", channel=SHARED)
    holt = EnvCfg(predictor="holt", phi=PHI, channel=SHARED)
    if method == "Send-on-delta (1.0 eps)":
        cfg, pol = zoh, DeltaThreshold(1.0)
    elif method == "Dual-prediction DPS (1.0 eps)":
        cfg, pol = holt, DeltaThreshold(1.0)
    elif method == "Congestion-adaptive DPS":
        cfg, pol = holt, CongestionAdaptiveThreshold()
    elif method == "DQN-ref (published setting)":
        cfg, pol = EnvCfg(predictor="zoh", channel=SHARED, reward=RewardCfg("huang")), load_agent("ref_dqn_ideal", seed)[0]
    elif method == "DQN-ref (retrained shared)":
        cfg, _ = variant(False, False, False)
        pol = load_agent("abl_---", seed)[0]
    else:
        cfg, _ = variant(True, True, True)
        pol = proposed(seed)[0]
    _, env = run_policy(ds, cfg, pol, "test", seed, return_env=True)
    v = viol_matrix(env)
    return method, seed, v.mean(0), v.mean(1), ds.stream_group, list(ds.group_names)


def block_bootstrap(series, rng):
    n = len(series) // BLOCK
    blocks = series[: n * BLOCK].reshape(n, BLOCK).mean(1)
    idx = rng.integers(0, n, (N_BOOT, n))
    boots = blocks[idx].mean(1)
    return np.percentile(boots, [2.5, 97.5])


def run_perstream(log):
    tasks = [(m, s) for m in STREAM_METHODS for s in (SEEDS if ("DQN" in m or "Proposed" in m) else [0])]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(stream_task, tasks))
    per_stream, series = {}, {}
    groups, gnames = res[0][4], res[0][5]
    for method, seed, ps, ts, _, _ in res:
        per_stream.setdefault(method, []).append(ps)
        series.setdefault(method, []).append(ts)
    rng = np.random.default_rng(0)
    rows, summ, boot = [], [], []
    for m in STREAM_METHODS:
        ps = 100 * np.mean(per_stream[m], axis=0)            # per-stream violation %, seed-averaged
        for i, v in enumerate(ps):
            rows.append(dict(method=m, stream=i, group=gnames[groups[i]], viol_pct=v))
        d = dict(method=m, n_seeds=len(per_stream[m]), fleet_viol=ps.mean(), median=np.median(ps),
                 p90=np.percentile(ps, 90), max=ps.max(), share_le2=100 * (ps <= 2).mean(),
                 share_le5=100 * (ps <= 5).mean())
        for gi, gn in enumerate(gnames):
            d[f"viol_{gn}"] = ps[groups == gi].mean()
        # worst-served stream in every seed separately (is the tail stable across seeds?)
        d["worst_stream_mean"] = 100 * np.mean([p.max() for p in per_stream[m]])
        summ.append(d)
        ts = 100 * np.mean(series[m], axis=0)
        lo, hi = block_bootstrap(ts, rng)
        boot.append(dict(method=m, fleet_viol=ts.mean(), ci_lo=lo, ci_hi=hi))
    save(pd.DataFrame(rows), "exp8_perstream_raw.csv")
    save(pd.DataFrame(summ), "exp8_perstream.csv")
    save(pd.DataFrame(boot), "exp8_bootstrap.csv")
    log("per-stream done")


# ============================================================================ tighter tolerance
def tight_task(arg):
    f, seed = arg
    torch.set_num_threads(1)
    ds = intel()
    ds_f = dataclasses.replace(ds, eps=ds.eps * f)
    cfg, _ = variant(True, True, True)
    pol = proposed(seed)[0]
    m, env = run_policy(ds_f, cfg, pol, "test", seed, return_env=True)
    ae = np.abs(env.err_log) * f                                   # error in original tolerance units
    return dict(eps_factor=f, seed=seed, data_quality=float((1 - np.minimum(ae, 1)).mean()),
                mae_eps=float(ae.mean()), sla_violation_pct=100 * float((ae > 1).mean()),
                send_rate_pct=m["send_rate_pct"], latency_p95_s=m["latency_p95_s"])


def run_tight(log):
    tasks = [(f, s) for f in (1.0, 0.75, 0.5) for s in SEEDS]
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(tight_task, tasks))
    df = pd.DataFrame(rows)
    save(agg(rows, ["eps_factor"]).drop(columns=["seed", "seed_std"], errors="ignore"), "exp8_tight.csv")
    save(df, "exp8_tight_raw.csv")
    log("tight tolerance done")


# ============================================================================ congestion price
def kappa_task(arg):
    k, seed = arg
    torch.set_num_threads(1)
    ds = intel()
    cfg = kappa_cfg(k)
    pol, _ = load_agent(kappa_tag(k), seed)
    curve = []
    for lam in LAM_GRID:
        pol.controller, pol.lam = None, lam
        m = run_policy(ds, cfg, pol, "val", seed)
        curve.append((lam, m["sla_violation_pct"], m["send_rate_pct"]))
    lam = select_lambda(curve)
    pol.lam = lam
    m = run_policy(ds, cfg, pol, "test", seed)
    at = [c for c in curve if c[0] == lam][0]
    return dict(kappa=k, seed=seed, lam_star=lam, val_viol=at[1], val_send=at[2],
                min_val_viol=min(c[1] for c in curve), **flat(m))


def run_kappa(log):
    jobs = [("dqn", kappa_tag(k), "intel", {}, kappa_cfg(k), "full", dqn_cfg(True), s)
            for k in KAPPAS for s in SEEDS3]
    run_jobs(jobs, workers=8, log=log)
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(kappa_task, [(k, s) for k in KAPPAS for s in SEEDS3]))
    save(agg(rows, ["kappa"]), "exp8_kappa.csv")
    save(pd.DataFrame(rows), "exp8_kappa_raw.csv")
    log("kappa done")


# ============================================================================ statistics
def run_stats(log):
    from scipy import stats
    raw = pd.read_csv(os.path.join(RESULTS, "exp3_ablation_raw.csv"))
    prop = "DQN-ref + A+B+C"
    metrics = ["sla_violation_pct", "event_detection_pct", "send_rate_pct", "latency_p95_s"]
    rows = []
    for metric in metrics:
        p = raw.loc[raw.method == prop, metric].to_numpy()
        n = len(p)
        ci = stats.t.interval(0.95, n - 1, loc=p.mean(), scale=stats.sem(p)) if p.std() > 0 else (p.mean(), p.mean())
        for other in raw.method.unique():
            if other == prop:
                continue
            o = raw.loc[raw.method == other, metric].to_numpy()
            welch = stats.ttest_ind(p, o, equal_var=False)
            mw = stats.mannwhitneyu(p, o, alternative="two-sided")
            sp = np.sqrt((p.var(ddof=1) + o.var(ddof=1)) / 2)
            dof = welch.df if np.isfinite(welch.df) else n - 1
            se = np.sqrt(p.var(ddof=1) / n + o.var(ddof=1) / len(o))
            half = stats.t.ppf(0.975, dof) * se
            rows.append(dict(metric=metric, proposed_mean=p.mean(), proposed_ci_lo=ci[0], proposed_ci_hi=ci[1],
                             other=other, other_mean=o.mean(), n_proposed=n, n_other=len(o),
                             diff=p.mean() - o.mean(), diff_ci_lo=p.mean() - o.mean() - half,
                             diff_ci_hi=p.mean() - o.mean() + half, welch_p=welch.pvalue,
                             mannwhitney_p=mw.pvalue, cohen_d=(p.mean() - o.mean()) / sp if sp > 0 else np.nan))
    df = pd.DataFrame(rows)
    # Holm correction within each metric
    df["welch_p_holm"] = np.nan
    for metric, g in df.groupby("metric"):
        order = g.welch_p.sort_values().index
        m = len(order)
        adj, running = {}, 0.0
        for i, idx in enumerate(order):
            running = max(running, min(1.0, (m - i) * df.at[idx, "welch_p"]))
            adj[idx] = running
        for idx, v in adj.items():
            df.at[idx, "welch_p_holm"] = v
    save(df, "exp8_stats.csv")
    log("stats done")


# ============================================================================ scalability
def scale_task(arg):
    S, method, seed = arg
    torch.set_num_threads(1)
    ds = load_dataset("synthetic", S=S, burst_corr=0.5)
    cap = capacity_rule(ds)
    ch = shared(cap)
    if method == "Proposed (retrained, S=120)":
        cfg, _ = variant(True, True, True, ch)
        pol, _ = load_agent("syn_full", seed)
        curve = []
        for lam in LAM_GRID:
            pol.controller, pol.lam = None, lam
            m = run_policy(ds, cfg, pol, "val", seed)
            curve.append((lam, m["sla_violation_pct"], m["send_rate_pct"]))
        pol.lam = select_lambda(curve)
    elif method == "Dual-prediction DPS (1.0 eps)":
        cfg, pol = EnvCfg(predictor="holt", phi=PHI, channel=ch), DeltaThreshold(1.0)
    else:
        cfg, pol = EnvCfg(predictor="holt", phi=PHI, channel=ch), CongestionAdaptiveThreshold()
    t0 = time.perf_counter()
    m = run_policy(ds, cfg, pol, "test", seed)
    wall = time.perf_counter() - t0
    L = ds.splits["test"][1] - ds.splits["test"][0]
    return dict(streams=S, capacity=cap, method=method, seed=seed, wall_ms_per_slot=1e3 * wall / L, **flat(m))


def run_scale(log):
    tasks = [(S, "Proposed (retrained, S=120)", s) for S in (120, 480, 1920) for s in SEEDS3]
    tasks += [(S, m, 0) for S in (120, 480, 1920) for m in ("Dual-prediction DPS (1.0 eps)", "Congestion-adaptive DPS")]
    with ProcessPoolExecutor(4) as ex:            # large fleets need ~1 GB per process
        rows = list(ex.map(scale_task, tasks))
    save(agg(rows, ["method", "streams"]), "exp8_scale.csv")
    log("scale done")


SECTIONS = {"sla": run_sla, "perstream": run_perstream, "tight": run_tight, "kappa": run_kappa,
            "stats": run_stats, "scale": run_scale}

if __name__ == "__main__":
    log = logger("exp8")
    for name in sys.argv[1:] or list(SECTIONS):
        SECTIONS[name](log)
