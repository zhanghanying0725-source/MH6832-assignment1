"""Shared finite MDP for MH6832 Assignment 1.

All three tasks use exactly the same market, portfolios, grid and parameters.
The 2**10 joint return outcomes are enumerated once for exact Tasks 1--2 and
for frozen-policy evaluation in Task 3.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Portfolio:
    name: str
    amounts: np.ndarray

    @property
    def cost(self) -> float:
        return float(self.amounts.sum())


class BinomialMarket:
    def __init__(self) -> None:
        # Ten stocks, strictly pairwise-distinct up probabilities.
        self.r_plus = np.array(
            [0.080, 0.070, 0.065, 0.060, 0.055,
             0.050, 0.045, 0.040, 0.035, 0.030]
        )
        self.r_minus = np.array(
            [-0.060, -0.055, -0.050, -0.045, -0.040,
             -0.035, -0.030, -0.025, -0.020, -0.015]
        )
        self.p_up = np.array(
            [0.62, 0.60, 0.58, 0.56, 0.54,
             0.52, 0.50, 0.48, 0.46, 0.44]
        )
        self.d = len(self.p_up)

        self.L = 50
        self.H = 100
        self.x0 = 70
        self.grid = np.arange(self.L, self.H, dtype=int)  # 50, ..., 99
        self.m = len(self.grid)
        self.x0_index = int(np.flatnonzero(self.grid == self.x0)[0])
        self.LOW = self.m
        self.HIGH = self.m + 1

        self.alpha = 0.02
        self.gamma = 0.97

        self.portfolios = self._make_portfolios()
        self.n_actions = len(self.portfolios)
        self.costs = np.array([a.cost for a in self.portfolios])
        self.feasible = self.costs[None, :] <= self.grid[:, None]

        # Enumerate all 1,024 joint weekly return vectors and their laws.
        bits = np.array(list(product([0, 1], repeat=self.d)), dtype=int)
        self.return_outcomes = np.where(bits == 1, self.r_plus, self.r_minus)
        log_probabilities = (
            bits @ np.log(self.p_up)
            + (1 - bits) @ np.log1p(-self.p_up)
        )
        self.outcome_probabilities = np.exp(log_probabilities)
        self.outcome_cdf = np.cumsum(self.outcome_probabilities)
        self.outcome_cdf[-1] = 1.0

        # Exact one-step expected rewards and transitions to nonterminal states.
        # Terminal values are zero, so transitions to Low/High need no columns.
        self.expected_reward = np.full((self.m, self.n_actions), np.nan)
        self.transition = np.zeros((self.m, self.n_actions, self.m))
        # Cached joint-outcome data make Monte Carlo sampling fast while
        # preserving exactly the same joint return distribution.
        n_outcomes = len(self.outcome_probabilities)
        self.sample_rewards = np.zeros((self.m, self.n_actions, n_outcomes))
        self.sample_next = np.full(
            (self.m, self.n_actions, n_outcomes), self.LOW, dtype=np.int16
        )
        self._build_transition_model()

    def _make_portfolios(self) -> list[Portfolio]:
        portfolios: list[Portfolio] = []

        conservative40 = np.zeros(self.d)
        conservative40[-1] = 40.0
        portfolios.append(Portfolio("Conservative40", conservative40))

        portfolios.append(Portfolio("Diversified40", np.full(self.d, 4.0)))

        aggressive40 = np.zeros(self.d)
        aggressive40[0] = 40.0
        portfolios.append(Portfolio("Aggressive40", aggressive40))

        conservative60 = np.zeros(self.d)
        conservative60[-1] = 60.0
        portfolios.append(Portfolio("Conservative60", conservative60))

        portfolios.append(Portfolio("Diversified60", np.full(self.d, 6.0)))

        aggressive60 = np.zeros(self.d)
        aggressive60[0] = 60.0
        portfolios.append(Portfolio("Aggressive60", aggressive60))
        return portfolios

    def utility(self, wealth: np.ndarray | float) -> np.ndarray | float:
        return 1.0 - np.exp(-self.alpha * np.asarray(wealth))

    def project(self, wealth: float) -> int:
        """Project pre-exit wealth to a state index, Low, or High."""
        if wealth < self.L:
            return self.LOW
        if wealth >= self.H:
            return self.HIGH
        return int(np.searchsorted(self.grid, wealth, side="right") - 1)

    def _build_transition_model(self) -> None:
        for state in range(self.m):
            wealth = self.grid[state]
            for action, portfolio in enumerate(self.portfolios):
                if not self.feasible[state, action]:
                    continue
                y = wealth + self.return_outcomes @ portfolio.amounts
                rewards = self.utility(y)
                self.expected_reward[state, action] = float(
                    self.outcome_probabilities @ rewards
                )
                interior = (y >= self.L) & (y < self.H)
                next_states = np.searchsorted(
                    self.grid, y[interior], side="right"
                ) - 1
                probabilities = self.outcome_probabilities[interior]
                self.transition[state, action] = np.bincount(
                    next_states, weights=probabilities, minlength=self.m
                )
                self.sample_rewards[state, action] = rewards
                self.sample_next[state, action, y >= self.H] = self.HIGH
                self.sample_next[state, action, interior] = next_states

    def feasible_actions(self, state: int) -> np.ndarray:
        return np.flatnonzero(self.feasible[state])

    def q_values(self, state: int, values: np.ndarray) -> np.ndarray:
        """One-step lookahead for every action; infeasible entries are -inf."""
        q = self.expected_reward[state] + self.gamma * (
            self.transition[state] @ values
        )
        q = np.asarray(q, dtype=float)
        q[~self.feasible[state]] = -np.inf
        return q

    def bellman_update(self, values: np.ndarray) -> np.ndarray:
        updated = np.zeros_like(values)
        for state in range(self.m):
            updated[state] = np.max(self.q_values(state, values))
        return updated

    def greedy_policy(
        self,
        values: np.ndarray,
        previous: np.ndarray | None = None,
        tie_tolerance: float = 1e-12,
    ) -> np.ndarray:
        """Greedy deterministic policy, optionally retaining current ties."""
        policy = np.zeros(self.m, dtype=int)
        for state in range(self.m):
            q = self.q_values(state, values)
            best = float(np.max(q))
            tied = np.flatnonzero(
                np.isclose(q, best, rtol=0.0, atol=tie_tolerance)
            )
            if previous is not None and previous[state] in tied:
                policy[state] = previous[state]
            else:
                # Fixed tie rule: smallest portfolio-menu index.
                policy[state] = int(tied[0])
        return policy

    def evaluate_policy(
        self,
        policy_probabilities: np.ndarray,
        tolerance: float = 1e-10,
        max_iterations: int = 100_000,
    ) -> tuple[np.ndarray, int]:
        """Iterative policy evaluation under the exact known market law."""
        policy_probabilities = np.asarray(policy_probabilities, dtype=float)
        rewards = np.nansum(
            policy_probabilities * np.nan_to_num(self.expected_reward),
            axis=1,
        )
        transitions = np.einsum(
            "sa,sat->st", policy_probabilities, self.transition
        )
        values = np.zeros(self.m)
        for iteration in range(1, max_iterations + 1):
            updated = rewards + self.gamma * (transitions @ values)
            delta = float(np.max(np.abs(updated - values)))
            values = updated
            if delta <= tolerance:
                return values, iteration
        raise RuntimeError("Policy evaluation did not converge")

    def sample_transition(
        self, state: int, action: int, rng: np.random.Generator
    ) -> tuple[float, int]:
        """Sample one joint weekly return vector by inverse-CDF lookup."""
        outcome = int(np.searchsorted(self.outcome_cdf, rng.random()))
        return (
            float(self.sample_rewards[state, action, outcome]),
            int(self.sample_next[state, action, outcome]),
        )

    def deterministic_probabilities(self, policy: np.ndarray) -> np.ndarray:
        probabilities = np.zeros((self.m, self.n_actions))
        probabilities[np.arange(self.m), policy] = 1.0
        return probabilities

    def epsilon_probabilities(
        self, greedy_policy: np.ndarray, epsilon: float
    ) -> np.ndarray:
        probabilities = np.zeros((self.m, self.n_actions))
        for state in range(self.m):
            actions = self.feasible_actions(state)
            probabilities[state, actions] = epsilon / len(actions)
            probabilities[state, greedy_policy[state]] += 1.0 - epsilon
        return probabilities

    def risk_return_check(self) -> dict[str, float]:
        """Risk-return comparison for two portfolios feasible at x0."""
        diversified = self.portfolios[1].amounts
        aggressive = self.portfolios[2].amounts
        mean_returns = (
            self.p_up * self.r_plus + (1.0 - self.p_up) * self.r_minus
        )
        variances = (
            (self.r_plus - self.r_minus) ** 2
            * self.p_up
            * (1.0 - self.p_up)
        )
        return {
            "diversified40_mean": float(diversified @ mean_returns),
            "aggressive40_mean": float(aggressive @ mean_returns),
            "diversified40_variance": float(
                (diversified ** 2) @ variances
            ),
            "aggressive40_variance": float((aggressive ** 2) @ variances),
        }
