
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market import BinomialMarket
from task2_policy_iteration import policy_iteration


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_EPISODES = 30_000
DEFAULT_TEST_EPISODES = 20_000
BASE_CHECKPOINTS = [100, 500, 1_000, 5_000, 10_000, 30_000]
EXPLORATION_RATES = [0.05, 0.20]
SEEDS = {
    "exploring_starts": 20261201,
    "epsilon_0.05": 20261202,
    "epsilon_0.20": 20261203,
}
TEST_SEED = 20261204


class FirstVisitMCControl:
    def __init__(
        self,
        market: BinomialMarket,
        method: str,
        seed: int,
        epsilon: float | None = None,
    ) -> None:
        self.market = market
        self.method = method
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((market.m, market.n_actions))
        self.visit_count = np.zeros((market.m, market.n_actions), dtype=int)
        # Previous policy at unvisited states: Conservative40 everywhere.
        self.greedy = np.zeros(market.m, dtype=int)

    def choose_action(self, state: int) -> int:
        if self.method == "exploring_starts":
            return int(self.greedy[state])
        if self.rng.random() < self.epsilon:
            return int(self.rng.choice(self.market.feasible_actions(state)))
        return int(self.greedy[state])

    def run_episode(self) -> None:
        market = self.market
        if self.method == "exploring_starts":
            # Uniform state and then uniform feasible action: every pair has
            # positive probability under this fixed exploring-start law.
            state = int(self.rng.integers(market.m))
            action = int(self.rng.choice(market.feasible_actions(state)))
        else:
            state = market.x0_index
            action = self.choose_action(state)

        states: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []
        while True:
            states.append(state)
            actions.append(action)
            reward, next_state = market.sample_transition(
                state, action, self.rng
            )
            rewards.append(reward)
            if next_state in (market.LOW, market.HIGH):
                break
            state = next_state
            action = self.choose_action(state)

        # Locate first visits before scanning returns backwards.
        first_visit: dict[tuple[int, int], int] = {}
        for t, pair in enumerate(zip(states, actions)):
            first_visit.setdefault(pair, t)

        discounted_return = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            discounted_return = rewards[t] + market.gamma * discounted_return
            pair = (states[t], actions[t])
            if first_visit[pair] != t:
                continue
            state, action = pair
            self.visit_count[state, action] += 1
            count = self.visit_count[state, action]
            self.q[state, action] += (
                discounted_return - self.q[state, action]
            ) / count

        # Improve every state visited in this episode. np.argmax implements
        # the fixed tie rule: smallest portfolio-menu index.
        for state in set(states):
            feasible = market.feasible_actions(state)
            feasible_q = self.q[state, feasible]
            self.greedy[state] = int(feasible[np.argmax(feasible_q)])

    def policy_probabilities(self) -> np.ndarray:
        if self.method == "exploring_starts":
            return self.market.deterministic_probabilities(self.greedy)
        return self.market.epsilon_probabilities(self.greedy, self.epsilon)


def evaluate_checkpoint(
    market: BinomialMarket,
    controller: FirstVisitMCControl,
    optimal_value: float,
) -> tuple[float, float, str]:
    values, _ = market.evaluate_policy(
        controller.policy_probabilities(), tolerance=1e-10
    )
    learned_value = float(values[market.x0_index])
    gap = max(0.0, optimal_value - learned_value)
    greedy_name = market.portfolios[
        controller.greedy[market.x0_index]
    ].name
    return learned_value, gap, greedy_name


def fresh_exit_test(
    market: BinomialMarket,
    greedy_policy: np.ndarray,
    epsilon: float | None,
    episodes: int,
    seed: int,
) -> dict[str, float | int]:
    rng = np.random.default_rng(seed)
    lower = 0
    upper = 0
    total_time = 0
    for _ in range(episodes):
        state = market.x0_index
        weeks = 0
        while True:
            if epsilon is not None and rng.random() < epsilon:
                action = int(rng.choice(market.feasible_actions(state)))
            else:
                action = int(greedy_policy[state])
            _, next_state = market.sample_transition(state, action, rng)
            weeks += 1
            if next_state == market.LOW:
                lower += 1
                total_time += weeks
                break
            if next_state == market.HIGH:
                upper += 1
                total_time += weeks
                break
            state = next_state
    return {
        "episodes": episodes,
        "lower_fraction": lower / episodes,
        "upper_fraction": upper / episodes,
        "mean_exit_weeks": total_time / episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=DEFAULT_TEST_EPISODES)
    args = parser.parse_args()
    if args.episodes < 1 or args.test_episodes < 1:
        parser.error("Episode counts must be positive")

    OUTPUT_DIR.mkdir(exist_ok=True)
    market = BinomialMarket()
    benchmark = policy_iteration(market)
    optimal_value = float(benchmark["values"][market.x0_index])
    checkpoints = [n for n in BASE_CHECKPOINTS if n <= args.episodes]
    if args.episodes not in checkpoints:
        checkpoints.append(args.episodes)
    checkpoints = sorted(set(checkpoints))

    configurations = [
        ("exploring_starts", "Exploring starts", None),
        ("epsilon_0.05", "$\\varepsilon=0.05$", 0.05),
        ("epsilon_0.20", "$\\varepsilon=0.20$", 0.20),
    ]
    results = {
        "task": "first-visit Monte Carlo control",
        "training_episodes": args.episodes,
        "checkpoints": checkpoints,
        "tie_rule": "smallest portfolio-menu index",
        "initial_policy": "Conservative40 at every wealth",
        "exploring_start_distribution": (
            "uniform wealth state, then uniform feasible portfolio"
        ),
        "seeds": SEEDS,
        "fresh_test_seed": TEST_SEED,
        "optimal_value_at_x0": optimal_value,
        "runs": {},
    }

    for key, _, epsilon in configurations:
        controller = FirstVisitMCControl(
            market,
            "exploring_starts" if key == "exploring_starts" else "epsilon",
            SEEDS[key],
            epsilon,
        )
        checkpoint_values = []
        checkpoint_gaps = []
        greedy_names = []
        for episode in range(1, args.episodes + 1):
            controller.run_episode()
            if episode in checkpoints:
                value, gap, greedy_name = evaluate_checkpoint(
                    market, controller, optimal_value
                )
                checkpoint_values.append(value)
                checkpoint_gaps.append(gap)
                greedy_names.append(greedy_name)
                print(
                    f"{key}, episode {episode}: gap={gap:.6f}, "
                    f"greedy(x0)={greedy_name}"
                )
        results["runs"][key] = {
            "epsilon": epsilon,
            "policy_values_at_x0": checkpoint_values,
            "optimality_gaps": checkpoint_gaps,
            "greedy_at_x0_by_checkpoint": greedy_names,
            "first_checkpoint_greedy": greedy_names[0],
            "last_checkpoint_greedy": greedy_names[-1],
            "final_greedy_policy": controller.greedy.tolist(),
        }

    # Test exploring starts and the lower-rate epsilon policy on equally many
    # fresh episodes, with a seed separate from every training run.
    results["table2"] = {
        "exploring_starts": fresh_exit_test(
            market,
            np.array(results["runs"]["exploring_starts"]["final_greedy_policy"]),
            None,
            args.test_episodes,
            TEST_SEED,
        ),
        "epsilon_0.05": fresh_exit_test(
            market,
            np.array(results["runs"]["epsilon_0.05"]["final_greedy_policy"]),
            0.05,
            args.test_episodes,
            TEST_SEED + 1,
        ),
    }

    figure, axis = plt.subplots(figsize=(6.4, 3.4))
    colors = ["#174778", "#D97706", "#15803D"]
    for (key, label, _), color in zip(configurations, colors):
        axis.plot(
            checkpoints,
            results["runs"][key]["optimality_gaps"],
            marker="o",
            linewidth=1.6,
            label=label,
            color=color,
        )
    axis.set_xscale("log")
    axis.set_xlabel("Training episodes $n$ (log scale)")
    axis.set_ylabel("Optimality gap at $x_0$")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "exploration_sensitivity.pdf")
    figure.savefig(OUTPUT_DIR / "exploration_sensitivity.png", dpi=180)
    plt.close(figure)

    (OUTPUT_DIR / "task3_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("Fresh exit tests:", json.dumps(results["table2"], indent=2))
    print(f"Figure saved to {OUTPUT_DIR / 'exploration_sensitivity.pdf'}")


if __name__ == "__main__":
    main()
