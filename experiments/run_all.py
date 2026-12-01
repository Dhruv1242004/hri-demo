"""Run every experiment in the proposal and write CSVs to results/.

Usage:  python experiments/run_all.py            (full: 500 test episodes per condition)
        python experiments/run_all.py --quick    (fast smoke run)
"""
import argparse, os, sys, time, json
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from waa.env import make_layouts
from waa.mdp import SummaryModel, q_learning, learn_policy
from waa.policies import (MDPPolicy, MotionOnly, AskWhich, RandomQuestion, ThresholdIG,
                          MyopicVOI, Oracle)
from waa.episode import run_episode

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
BETAS = (0.5, 2.0, 10.0)
EPSS = (0.0, 0.1, 0.2)
CS = (0.25, 0.5, 1.0, 2.0, 4.0)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
TRAIN_SEED, TEST_SEED = 1000, 5000


def episode_spec(i, layouts, seed_base):
    """Shared episode i: same layout, goal, start and human random streams for every policy."""
    rng = np.random.default_rng([seed_base, i])
    lay = layouts[i % len(layouts)]
    goal = int(rng.integers(10))
    start = lay.start_cells[rng.integers(len(lay.start_cells))]
    return lay, goal, start, seed_base * 100000 + i


def evaluate(policy, layouts, n, seed_base, **kw):
    rows = []
    for i in range(n):
        lay, goal, start, seed = episode_spec(i, layouts, seed_base)
        r = run_episode(policy, lay, goal, start, seed=seed, **kw)
        r.pop("trace")
        r["episode"] = i
        rows.append(r)
    return rows


def tune_tau(train, beta, eps, c, n):
    best = None
    for tau in TAUS:
        rows = evaluate(ThresholdIG(tau), train, n, 77, beta=beta, eps=eps, c=c)
        m = np.mean([r["reward"] for r in rows])
        if best is None or m > best[1]:
            best = (tau, m)
    return best[0]


def main_condition(args):
    beta, eps, n_test, n_model, n_tune = args
    train, test = make_layouts(20, TRAIN_SEED), make_layouts(20, TEST_SEED)
    seed = int(beta * 100 + eps * 10)
    model = SummaryModel().collect(train, n_model, beta, eps, 0.0, seed=seed)
    rows, tables = [], {}
    for c in CS:
        table, _, _, _ = learn_policy(train, beta, eps, c, 0, n_model // 2, seed, base=model)
        tables[c] = list(table)
        tau = tune_tau(train, beta, eps, c, n_tune)
        pols = [MDPPolicy(table), MDPPolicy(table, "Ours, random question", random_question=True),
                MotionOnly(), AskWhich(), RandomQuestion(), ThresholdIG(tau), MyopicVOI(), Oracle()]
        for p in pols:
            for r in evaluate(p, test, n_test, TEST_SEED, beta=beta, eps=eps, c=c):
                r.update(beta=beta, eps=eps, c=c, tau=tau)
                rows.append(r)
    return rows, {"beta": beta, "eps": eps, "tables": {str(k): v for k, v in tables.items()},
                  "visited_states": int((model.act_n > 0).sum())}


def robustness(n_test, n_model):
    """RQ4 + stress tests at a representative condition (beta=2, eps=0.1, c=1)."""
    train, test = make_layouts(20, TRAIN_SEED), make_layouts(20, TEST_SEED)
    beta, eps, c = 2.0, 0.1, 1.0
    rows = []

    def ours(b_hat, e_hat, p_sw_hat=0.0):
        table = learn_policy(train, b_hat, e_hat, c, n_model, n_model // 2, 11, p_switch=p_sw_hat)[0]
        return MDPPolicy(table)

    base = ours(beta, eps)
    # (a) seen (training) vs unseen (test) layouts
    for name, lays, sb in (("training layouts", train, 9100), ("unseen layouts", test, TEST_SEED)):
        for r in evaluate(base, lays, n_test, sb, beta=beta, eps=eps, c=c):
            r.update(test="layouts", condition=name); rows.append(r)
    # (b) mismatched assumed beta (half / double); (c) assumed eps=0 when true eps=0.2
    for name, bh, eh, true_eps in (("correct model", beta, eps, eps),
                                   ("assumed beta = 1 (half)", 1.0, eps, eps),
                                   ("assumed beta = 4 (double)", 4.0, eps, eps)):
        pol = base if bh == beta else ours(bh, eh)
        for r in evaluate(pol, test, n_test, TEST_SEED, beta=beta, eps=true_eps, c=c,
                          beta_hat=bh, eps_hat=eh):
            r.update(test="beta mismatch", condition=name); rows.append(r)
    m_true = ours(beta, 0.2)
    m_wrong = ours(beta, 0.0)
    for name, pol, eh in (("assumed eps = 0.2 (correct)", m_true, 0.2), ("assumed eps = 0 (wrong)", m_wrong, 0.0)):
        for r in evaluate(pol, test, n_test, TEST_SEED, beta=beta, eps=0.2, c=c, eps_hat=eh):
            r.update(test="eps mismatch", condition=name); rows.append(r)
    # (d) conflicting evidence: the first answer is forced to be wrong
    tau = tune_tau(train, beta, eps, c, 150)
    for p in (base, ThresholdIG(tau), MyopicVOI(), RandomQuestion()):
        for forced in (False, True):
            for r in evaluate(p, test, n_test, TEST_SEED, beta=beta, eps=eps, c=c,
                              force_wrong_first=forced):
                r.update(test="conflicting evidence",
                         condition="first answer wrong" if forced else "normal answers")
                rows.append(r)
    # (e) goal switching (secondary): person switches with p=0.02 per step
    sw_model = ours(beta, eps, 0.02)
    for name, pol, psh in (("switching, robot models it", sw_model, 0.02),
                           ("switching, robot ignores it", base, 0.0)):
        for r in evaluate(pol, test, n_test, TEST_SEED, beta=beta, eps=eps, c=c,
                          p_switch=0.02, p_switch_hat=psh):
            r.update(test="goal switching", condition=name); rows.append(r)
    return rows


def ql_check(n_test, n_ql, n_model):
    """Model-free check: tabular Q-learning vs value iteration on the same summary states."""
    train, test = make_layouts(20, TRAIN_SEED), make_layouts(20, TEST_SEED)
    beta, eps = 2.0, 0.1
    base = SummaryModel().collect(train, n_model, beta, eps, 0.0, seed=21)
    rows, agree = [], []
    for c in (0.25, 1.0, 4.0):
        vi_table, _, model, _ = learn_policy(train, beta, eps, c, 0, n_model // 2, 21, base=base)
        ql_table, _ = q_learning(train, n_ql, beta, eps, c, seed=31)
        visited = model.act_n > 0
        agree.append(dict(c=c, agreement=float((vi_table[visited] == ql_table[visited]).mean())))
        for name, tab in (("Value iteration", vi_table), ("Q-learning", ql_table)):
            for r in evaluate(MDPPolicy(tab, name), test, n_test, TEST_SEED, beta=beta, eps=eps, c=c):
                r.update(c=c); rows.append(r)
    return rows, agree


def stats(df):
    """Paired Wilcoxon signed-rank tests (ours vs each baseline) on the shared episodes.

    effect_r = matched-pairs rank-biserial correlation (sum of positive ranks minus sum of
    negative ranks, over their total; zero differences dropped). Its sign gives the direction
    the test detected: > 0 means the learned policy tends to do better. Use it, not mean_diff,
    to call a win or a loss, because the test compares ranks, not means."""
    from scipy.stats import rankdata
    out = []
    ours = "Watch/Ask/Act (ours)"
    for (beta, eps, c), g in df.groupby(["beta", "eps", "c"]):
        a = g[g.policy == ours].set_index("episode")
        for pol in g.policy.unique():
            if pol == ours:
                continue
            b = g[g.policy == pol].set_index("episode").loc[a.index]
            for metric in ("reward", "steps"):
                d = a[metric].values - b[metric].values
                nz = d[d != 0]
                if len(nz) == 0:
                    p, rb = 1.0, 0.0
                else:
                    p = float(wilcoxon(a[metric].values, b[metric].values, zero_method="wilcox").pvalue)
                    r = rankdata(np.abs(nz))
                    rb = float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum())
                out.append(dict(beta=beta, eps=eps, c=c, baseline=pol, metric=metric,
                                mean_diff=float(d.mean()), median_diff=float(np.median(d)),
                                p_value=p, effect_r=rb))
    return pd.DataFrame(out)


def summarize(df, keys):
    def ci(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    g = df.groupby(keys)
    s = g.agg(n=("reward", "size"),
              correct=("outcome", lambda o: (o == "correct").mean()),
              wrong=("outcome", lambda o: (o == "wrong").mean()),
              late=("outcome", lambda o: (o == "late").mean()),
              steps=("steps", "mean"), steps_ci=("steps", ci),
              reward=("reward", "mean"), reward_ci=("reward", ci),
              questions=("questions", "mean"),
              ig_per_q=("ig_per_q", "mean"),
              b_true=("b_true", "mean"))
    return s.reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_test, n_model, n_tune, n_ql = (60, 2000, 40, 4000) if a.quick else (500, 15000, 200, 60000)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    jobs = [(b, e, n_test, n_model, n_tune) for b in BETAS for e in EPSS]
    with Pool(min(os.cpu_count() or 1, 4)) as pool:
        res = pool.map(main_condition, jobs)
    rows = [r for rr, _ in res for r in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "main_episodes.csv"), index=False)
    summarize(df, ["beta", "eps", "c", "policy"]).to_csv(os.path.join(OUT, "main_summary.csv"), index=False)
    stats(df).to_csv(os.path.join(OUT, "stats_wilcoxon.csv"), index=False)
    json.dump([m for _, m in res], open(os.path.join(OUT, "policy_tables.json"), "w"), indent=1)
    print(f"main sweep done in {time.time() - t0:.0f}s"); t1 = time.time()
    rob = pd.DataFrame(robustness(n_test, n_model))
    rob.to_csv(os.path.join(OUT, "robustness_episodes.csv"), index=False)
    summarize(rob, ["test", "condition", "policy"]).to_csv(os.path.join(OUT, "robustness_summary.csv"), index=False)
    print(f"robustness done in {time.time() - t1:.0f}s"); t1 = time.time()
    ql_rows, agree = ql_check(n_test, n_ql, n_model)
    ql = pd.DataFrame(ql_rows)
    summarize(ql, ["c", "policy"]).to_csv(os.path.join(OUT, "ql_vs_vi_summary.csv"), index=False)
    pd.DataFrame(agree).to_csv(os.path.join(OUT, "ql_vi_agreement.csv"), index=False)
    print(f"Q-learning check done in {time.time() - t1:.0f}s; total {time.time() - t0:.0f}s")
