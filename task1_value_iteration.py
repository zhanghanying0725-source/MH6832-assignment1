

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from market import BinomialMarket


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TOLERANCE = 1e-8


def value_iteration(
    market: BinomialMarket, tolerance: float = TOLERANCE
) -> tuple[np.ndarray, list[float], int]:
    values = np.zeros(market.m)
    history = [float(values[market.x0_index])]  # k = 0
    for sweep in range(1, 100_000):
        updated = market.bellman_update(values)
        delta = float(np.max(np.abs(updated - values)))
        values = updated
        history.append(float(values[market.x0_index]))
        if delta <= tolerance:
            return values, history, sweep
    raise RuntimeError("Value iteration did not converge")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    market = BinomialMarket()
    values, history, sweeps = value_iteration(market)
    policy = market.greedy_policy(values)
    selected = market.portfolios[policy[market.x0_index]].name
    final_value = float(values[market.x0_index])

    figure, axis = plt.subplots(figsize=(6.4, 3.2))
    axis.plot(range(len(history)), history, color="#174778", linewidth=1.8)
    axis.set_xlabel("Sweep $k$")
    axis.set_ylabel("$v_k(x_0)$")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "value_iteration.pdf")
    figure.savefig(OUTPUT_DIR / "value_iteration.png", dpi=180)
    plt.close(figure)

    results = {
        "task": "value iteration",
        "tolerance": TOLERANCE,
        "sweeps": sweeps,
        "final_value_at_x0": final_value,
        "selected_portfolio_at_x0": selected,
        "history_at_x0": history,
        "final_values": values.tolist(),
        "greedy_policy": policy.tolist(),
    }
    (OUTPUT_DIR / "task1_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"Converged in {sweeps} sweeps (eta = {TOLERANCE:g})")
    print(f"v(x0) = {final_value:.10f}")
    print(f"Greedy portfolio at x0: {selected}")
    print(f"Figure saved to {OUTPUT_DIR / 'value_iteration.pdf'}")


if __name__ == "__main__":
    main()
