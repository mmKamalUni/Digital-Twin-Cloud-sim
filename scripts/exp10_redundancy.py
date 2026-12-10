"""Experiment 10 - sensitivity of the reproduced redundancy metric to its definition.

The reference paper does not define redundancy.  We count a transmission as redundant when the
twin is already within f * eps of the reading; this script varies f for the reproduced policies
(Intel Lab, test split, ideal delivery as in the paper).
Output: results/exp10_redundancy.csv
"""
from common import *  # noqa: F401,F403

from dtsync.env import EnvCfg

FRACS = [0.1, 0.25, 0.5]


def main():
    ds = load_dataset("intel", root=os.path.join(ROOT, "data"))
    pols = {"Fixed-frequency (T=4)": [FixedRate(4)], "Random (p=1/6)": [RandomRate(1 / 6)],
            "Threshold-trigger (1.0 eps)": [DeltaThreshold(1.0)],
            "PPO adaptive": [load_agent("ref_ppo_ideal", s)[0] for s in SEEDS3],
            "DQN adaptive (reference)": [load_agent("ref_dqn_ideal", s)[0] for s in SEEDS3]}
    rows = []
    for f in FRACS:
        cfg = EnvCfg(predictor="zoh", channel=IDEAL, reward=RewardCfg("huang"), redundant_frac=f)
        for name, ps in pols.items():
            for s, pol in enumerate(ps):
                if hasattr(pol, "rng"):
                    pol.rng = np.random.default_rng(s)
                m = run_policy(ds, cfg, pol, "test", s)
                rows.append(dict(method=name, redundant_frac=f, seed=s, redundancy_pct=m["redundancy_pct"]))
    df = pd.DataFrame(rows).groupby(["method", "redundant_frac"], sort=False).redundancy_pct.mean().unstack()
    save(df.reset_index(), "exp10_redundancy.csv")
    print(df.round(1))


if __name__ == "__main__":
    main()
