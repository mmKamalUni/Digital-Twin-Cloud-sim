"""Experiment 6 - event-level SimPy validation of the main comparison (Intel Lab test split).

Stochastic (exponential) service at a multi-worker ingestion tier, jittered edge clocks.
Output: results/exp6_simpy.csv, results/exp6_simpy_raw.csv
"""
from concurrent.futures import ProcessPoolExecutor

from common import *  # noqa: F401,F403

from dtsync.env import EnvCfg
from dtsync.simpy_engine import run_policy_simpy


def eval_seed(arg):
    workers, s = arg
    torch.set_num_threads(1)
    ds = load_dataset("intel", root=os.path.join(ROOT, "data"))
    zoh, holt = EnvCfg(predictor="zoh", channel=SHARED), EnvCfg(predictor="holt", phi=PHI, channel=SHARED)
    ref = EnvCfg(predictor="zoh", channel=SHARED, reward=RewardCfg("huang"))
    full, _ = variant(True, True, True)
    rows = []
    for name, cfg, pol in [("Send-on-delta (1.0 eps)", zoh, DeltaThreshold(1.0)),
                           ("Dual-prediction DPS (1.0 eps)", holt, DeltaThreshold(1.0)),
                           ("Congestion-adaptive DPS", holt, CongestionAdaptiveThreshold())]:
        rows.append(dict(method=name, workers=workers, seed=s,
                         **flat(run_policy_simpy(ds, cfg, pol, "test", s, workers))))
    pol, _ = load_agent("ref_dqn_ideal", s)
    rows.append(dict(method="DQN-ref (published setting)", workers=workers, seed=s,
                     **flat(run_policy_simpy(ds, ref, pol, "test", s, workers))))
    pol, _ = proposed(s)
    rows.append(dict(method="Proposed (A+B+C)", workers=workers, seed=s,
                     **flat(run_policy_simpy(ds, full, pol, "test", s, workers))))
    return rows


def main():
    log = logger("exp6")
    tasks = [(w, s) for w in (1, 4) for s in SEEDS]
    rows = []
    with ProcessPoolExecutor(10) as ex:
        for r in ex.map(eval_seed, tasks):
            rows += r
    log("SimPy validation done")
    order = {m: i for i, m in enumerate(["Send-on-delta (1.0 eps)", "Dual-prediction DPS (1.0 eps)",
                                         "Congestion-adaptive DPS", "DQN-ref (published setting)",
                                         "Proposed (A+B+C)"])}
    rows.sort(key=lambda r: (r["workers"], order[r["method"]], r["seed"]))
    save(agg(rows, ["method", "workers"]), "exp6_simpy.csv")
    save(pd.DataFrame(rows), "exp6_simpy_raw.csv")


if __name__ == "__main__":
    main()
