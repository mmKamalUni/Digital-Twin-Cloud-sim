"""Experiment 9 - conservative price selection with a validation safety margin (Intel Lab, mu = 12).

The validation split is easier than the test split for every method (Table "SLA feasibility").
Selecting the cheapest price whose *validation* violation rate is at most (target - margin)
trades messages for a safety margin on unseen data.  Margins are fixed before looking at test.
Output: results/exp9_margin.csv, results/exp9_margin_raw.csv
"""
from concurrent.futures import ProcessPoolExecutor

from common import *  # noqa: F401,F403

MARGINS = [0.0, 0.25, 0.5]          # percentage points below the 2 % target


def task(seed):
    torch.set_num_threads(1)
    ds = load_dataset("intel", root=os.path.join(ROOT, "data"))
    cfg, _ = variant(True, True, True)
    cal = json.load(open(os.path.join(RESULTS, "exp3_lambda_cal.json")))[f"abl_ABC_s{seed}"]
    curve = [tuple(c) for c in cal["val_curve"]]
    pol, _ = load_agent("abl_ABC", seed)
    rows = []
    for m in MARGINS:
        lam = select_lambda(curve, target=SLA_TARGET - m / 100.0)
        pol.controller, pol.lam = None, lam
        r = run_policy(ds, cfg, pol, "test", seed)
        val = [c for c in curve if c[0] == lam][0]
        rows.append(dict(margin_pp=m, seed=seed, lam=lam, val_viol=val[1], val_send=val[2], **flat(r)))
    return rows


def main():
    rows = []
    with ProcessPoolExecutor(10) as ex:
        for r in ex.map(task, SEEDS):
            rows += r
    df = pd.DataFrame(rows)
    df["meets_test"] = df.sla_violation_pct <= 100 * SLA_TARGET
    save(df, "exp9_margin_raw.csv")
    g = df.groupby("margin_pp")
    out = g[["lam", "val_viol", "sla_violation_pct", "send_rate_pct", "event_detection_pct",
             "latency_p95_s", "data_quality"]].mean()
    out["sla_violation_pct_std"] = g.sla_violation_pct.std()
    out["meets_test_frac"] = g.meets_test.mean()
    save(out.reset_index(), "exp9_margin.csv")


if __name__ == "__main__":
    main()
