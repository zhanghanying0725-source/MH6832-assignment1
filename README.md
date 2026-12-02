# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market
Editor: Zhang Hanying  

Date: 2026/12

This repository implements all three tasks in one common finite, time-homogeneous MDP. The exact market law is used for value iteration, policy iteration, and frozen-policy evaluation; simulated returns are used for Monte Carlo training and fresh exit tests.

## Files

- `market.py`: shared market, wealth projection, portfolio menu, exact transition model, and policy evaluation.
- `task1_value_iteration.py`: Task 1, generates Figure 1 and numerical results.
- `task2_policy_iteration.py`: Task 2, generates Figure 2, Table 1 data, and the optimal benchmark.
- `task3_mc_control.py`: Task 3, trains exploring-starts, 0.05-epsilon-greedy, and 0.20-epsilon-greedy policies; generates Figure 3 and Table 2 data.
- `report.tex`: two-page report based on the supplied template.
- `requirements.txt`: Python dependencies.

Generated figures and JSON result files are written to `outputs/`.

## Dependencies and setup

From the repository root, run:

```bash
python -m pip install -r requirements.txt
```


## Exact commands to reproduce the reported results

Run these commands from the repository root, in this order:

```bash
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_mc_control.py
```

Task 3 runs 30,000 training episodes for each of its three policies and 20,000 fresh test episodes for each policy reported in Table 2. Its fixed seeds make the output reproducible. Task 3 can also run independently: it recomputes the policy-iteration benchmark instead of relying on a previously saved file.

For a quicker code check with smaller numbers (not the report results), run:

```bash
python task3_mc_control.py --episodes 1000 --test-episodes 1000
```

## Common experimental design

- Ten stocks; up probabilities are `(0.62, 0.60, 0.58, 0.56, 0.54, 0.52, 0.50, 0.48, 0.46, 0.44)`.
- Up returns are `(0.080, 0.070, 0.065, 0.060, 0.055, 0.050, 0.045, 0.040, 0.035, 0.030)`.
- Down returns are `(-0.060, -0.055, -0.050, -0.045, -0.040, -0.035, -0.030, -0.025, -0.020, -0.015)`.
- Wealth grid: whole dollars from 50 through 99; `L=50`, `x0=70`, `H=100`.
- Utility: `U(y)=1-exp(-0.02*y)`; weekly discount factor: `gamma=0.97`.
- Portfolio menu: Conservative40, Diversified40, Aggressive40, Conservative60, Diversified60, Aggressive60. The number is total dollars invested. Conservative portfolios hold stock 10, aggressive portfolios hold stock 1, and diversified portfolios split the investment equally across all ten stocks.

The minimum portfolio cost is 40, so at least one action is feasible at every grid state. Diversified40 and Aggressive40 are both feasible at `x0`; the latter has both higher expected return and higher variance. Aggressive60 can reach High from `x0` after eight consecutive up weeks (including projection after each week), so High has positive reaching probability.

Because every portfolio is nonzero and every down return is negative, an all-down week strictly decreases pre-projection wealth. Projection onto the whole-dollar grid reduces the budget by at least one dollar. Thus 50 consecutive all-down weeks necessarily reach Low from any grid state; no artificial episode cap is used.

## Numerical settings

- Task 1: synchronous value iteration from zero, stopping tolerance `eta=1e-8`.
- Task 2: initial policy Conservative40 everywhere; iterative exact policy evaluation with tolerance `1e-10`; current action retained on a tie within `1e-12`.
- Task 3: all action-value estimates start at zero; first-visit sample means; ties choose the smallest portfolio-menu index. Training seeds are 20261201, 20261202, and 20261203; fresh testing uses 20261204 and 20261205.
- Exploring starts choose a wealth uniformly, then a feasible action uniformly, giving every feasible pair positive probability.
- Frozen exploring-starts policies are evaluated as deterministic greedy policies. Frozen epsilon-greedy policies retain their exploration probabilities during exact evaluation and fresh testing.
