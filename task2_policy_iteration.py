
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market import BinomialMarket


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
EVALUATION_TOLERANCE = 1e-10
TIE_TOLERANCE = 1e-12


def policy_iteration(
    market: BinomialMarket,
    evaluation_tolerance: float = EVALUATION_TOLERANCE,
) -> dict:
    # Every state initially uses Conservative40, which is feasible everywhere.
    policy = np.zeros(market.m, dtype=int)
    policy_history = [policy.copy()]
    values, evaluations = market.evaluate_policy(
        market.deterministic_probabilities(policy), evaluation_tolerance
    )
    value_history = [values.copy()]
    evaluation_iterations = [evaluations]

    for _ in range(100):
        improved = market.greedy_policy(
            values, previous=policy, tie_tolerance=TIE_TOLERANCE
        )
        if np.array_equal(improved, policy):
            break
        policy = improved
        policy_history.append(policy.copy())
        values, evaluations = market.evaluate_policy(
            market.deterministic_probabilities(policy), evaluation_tolerance
        )
        value_history.append(values.copy())
        evaluation_iterations.append(evaluations)
    else:
        raise RuntimeError("Policy iteration did not converge")

    return {
        "policy": policy,
        "values": values,
        "policy_history": policy_history,
        "value_history": value_history,
        "evaluation_iterations": evaluation_iterations,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    market = BinomialMarket()
    result = policy_iteration(market)
    policy = result["policy"]
    values = result["values"]
    value_at_x0 = [
        float(v[market.x0_index]) for v in result["value_history"]
    ]

    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    axis.plot(
        range(len(value_at_x0)), value_at_x0,
        marker="o", color="#174778", linewidth=1.8,
    )
    axis.set_xlabel("Policy round $j$")
    axis.set_ylabel("$v_{\\pi_j}(x_0)$")
    axis.set_xticks(range(len(value_at_x0)))
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "policy_iteration.pdf")
    figure.savefig(OUTPUT_DIR / "policy_iteration.png", dpi=180)
    plt.close(figure)

    selected_wealth = [50, 70, 90]
    table = []
    first_improvement = (
        result["policy_history"][1]
        if len(result["policy_history"]) > 1
        else result["policy_history"][0]
    )
    for wealth in selected_wealth:
        state = int(wealth - market.L)
        table.append({
            "wealth": wealth,
            "initial": market.portfolios[result["policy_history"][0][state]].name,
            "after_first_improvement": market.portfolios[first_improvement[state]].name,
            "final": market.portfolios[policy[state]].name,
        })

    final_value = float(values[market.x0_index])
    task1_difference = None
    task1_file = OUTPUT_DIR / "task1_results.json"
    if task1_file.exists():
        task1 = json.loads(task1_file.read_text(encoding="utf-8"))
        task1_difference = abs(final_value - task1["final_value_at_x0"])

    results = {
        "task": "policy iteration",
        "evaluation_tolerance": EVALUATION_TOLERANCE,
        "tie_tolerance": TIE_TOLERANCE,
        "initial_policy": "Conservative40 at every wealth",
        "rounds": len(value_at_x0) - 1,
        "value_at_x0_by_round": value_at_x0,
        "evaluation_iterations_by_round": result["evaluation_iterations"],
        "final_value_at_x0": final_value,
        "final_portfolio_at_x0": market.portfolios[policy[market.x0_index]].name,
        "table1": table,
        "absolute_difference_from_task1": task1_difference,
        "final_values": values.tolist(),
        "final_policy": policy.tolist(),
    }
    (OUTPUT_DIR / "task2_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    np.savez(
        OUTPUT_DIR / "optimal_benchmark.npz",
        values=values,
        policy=policy,
    )

    print(f"Converged after {len(value_at_x0) - 1} improvements")
    print(f"v*(x0) = {final_value:.10f}")
    print(f"Final portfolio at x0: {results['final_portfolio_at_x0']}")
    if task1_difference is not None:
        print(f"Absolute Task 1 value difference: {task1_difference:.3e}")
    print(f"Figure saved to {OUTPUT_DIR / 'policy_iteration.pdf'}")


if __name__ == "__main__":
    main()
