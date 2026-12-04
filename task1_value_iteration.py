"""Task 1: synchronous value iteration on the shared exact market model."""

import csv
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import config as c
import market_env as market


@dataclass
class ValueIterationResult:
    values: np.ndarray
    action_values: np.ndarray
    policy: np.ndarray
    history: list[tuple[int, float, float | None]]
    sweeps: int
    stopping_difference: float
    residual: float
    runtime_seconds: float


def bellman_action_values(values, model=None):
    """Compute action values with zero terminal continuation."""
    model = market.build_exact_model() if model is None else model
    values = np.asarray(values, dtype=float)
    if values.shape != (c.NUM_NONTERMINAL_STATES,) or not np.isfinite(values).all():
        raise ValueError("Expected one finite value per non-terminal state.")
    feasible = market.FEASIBLE[:c.NUM_NONTERMINAL_STATES]
    return np.where(feasible, model.R + c.GAMMA * (model.P_continuing @ values), -np.inf)


def run_value_iteration():
    """Solve from zero, retaining the latest synchronous update on convergence."""
    model = market.build_exact_model()
    start = perf_counter()
    values = np.zeros(c.NUM_NONTERMINAL_STATES)
    history = [(0, 0.0, None)]
    for sweep in range(1, 100_001):
        updated = bellman_action_values(values, model).max(axis=1)
        change = updated - values
        if np.any(change < -1e-12):
            raise RuntimeError(f"Value sequence decreased at sweep {sweep}.")
        delta = float(np.max(np.abs(change)))
        values = updated
        history.append((sweep, float(values[c.X0_INDEX]), delta))
        if delta <= c.VI_TOLERANCE:
            break
    else:
        raise RuntimeError("Value iteration exceeded 100,000 sweeps without converging.")

    q = bellman_action_values(values, model)
    # NumPy returns the lowest index on exact ties; no near-tie threshold is used.
    policy = q.argmax(axis=1)
    residual = float(np.max(np.abs(q.max(axis=1) - values)))
    return ValueIterationResult(values, q, policy, history, sweep, delta, residual,
                                perf_counter() - start)


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def validate_result(result, model):
    """Check solver invariants and independently enumerate six Bellman entries."""
    n = c.NUM_NONTERMINAL_STATES
    shape = n, c.NUM_ACTIONS
    mask = market.FEASIBLE[:n]
    zero = np.zeros(n)
    initial_q = bellman_action_values(zero, model)
    immediate = np.array([max(model.R[s, a] for a in market.feasible_actions(s)) for s in range(n)])
    check(result.history[0] == (0, 0.0, None), "Invalid initialization history.")
    check(initial_q.shape == result.action_values.shape == shape, "Wrong Q dimensions.")
    check(np.isneginf(initial_q[~mask]).all() and np.isneginf(result.action_values[~mask]).all(),
          "Infeasible actions were not masked.")
    np.testing.assert_array_equal(initial_q.max(axis=1), immediate)
    check(result.history[1][1:] == (immediate[c.X0_INDEX], immediate.max()),
          "First sweep does not match the immediate reward.")
    check(result.history[-1][0] == result.sweeps and len(result.history) == result.sweeps + 1
          and result.history[-1][2] == result.stopping_difference <= c.VI_TOLERANCE
          and all(row[2] > c.VI_TOLERANCE for row in result.history[1:-1]),
          "Incorrect stopping condition.")
    check(np.all(np.diff([row[1] for row in result.history]) >= -1e-12),
          "The initial-state history decreased.")
    check(np.all((result.values >= -1e-12) & (result.values <= 1 / (1 - c.GAMMA) + 1e-12)),
          "Value outside theoretical range.")
    check(result.policy.shape == (n,) and mask[np.arange(n), result.policy].all()
          and not market.FEASIBLE[n:].any(), "Invalid greedy policy.")
    np.testing.assert_array_equal(result.action_values[np.arange(n), result.policy],
                                  result.action_values.max(axis=1))

    # Positive, varying values reveal lost or incorrectly renormalized continuation mass.
    probe = np.linspace(0.5, 9.5, n)
    predicted = bellman_action_values(probe, model)
    outcomes = market.enumerate_market()
    up, down = ([Fraction(str(x)) for x in returns] for returns in (c.UP_RETURNS, c.DOWN_RETURNS))
    pairs = [(c.X0_INDEX, a) for a in market.feasible_actions(c.X0_INDEX)]
    pairs += [(0, market.feasible_actions(0)[1]), (n - 1, market.feasible_actions(n - 1)[-1])]
    differences = []
    low_exits = high_exits = 0
    for state, action in pairs:
        total = 0.
        for indicator, probability in zip(outcomes.up, outcomes.probabilities):
            raw = int(c.WEALTH_GRID[state]) + sum(
                int(dollars) * (u if is_up else d)
                for dollars, is_up, u, d in zip(c.PORTFOLIOS[action], indicator, up, down))
            continuation = 0.
            if raw < int(c.L):
                low_exits += 1
            elif raw >= int(c.H):
                high_exits += 1
            else:
                index = max(i for i, wealth in enumerate(c.WEALTH_GRID) if int(wealth) <= raw)
                continuation = probe[index]
            total += probability * (1 - np.exp(-c.ALPHA * float(raw)) + c.GAMMA * continuation)
        differences.append(abs(total - predicted[state, action]))
    check(low_exits > 0 and high_exits > 0 and max(differences) <= 1e-12,
          "Direct outcome calculation disagrees with the Bellman update.")

    # Independent scalar reference, using an immutable previous vector per sweep.
    previous = zero
    for sweep, recorded, delta in result.history[1:]:
        current = np.array([
            max(model.R[s, a] + c.GAMMA * np.dot(model.P[s, a, :n], previous)
                for a in market.feasible_actions(s))
            for s in range(n)
        ])
        np.testing.assert_allclose([current[c.X0_INDEX], np.max(np.abs(current - previous))],
                                   [recorded, delta], rtol=0, atol=1e-12,
                                   err_msg=f"Synchronous reference disagrees at sweep {sweep}.")
        previous = current
    np.testing.assert_allclose(previous, result.values, rtol=0, atol=1e-12)
    repeat = run_value_iteration()
    np.testing.assert_array_equal(repeat.values, result.values)
    np.testing.assert_array_equal(repeat.policy, result.policy)
    check(repeat.history == result.history, "Sweep history is not reproducible.")
    return {
        "status": "passed",
        "direct_pairs": len(pairs), "direct_outcomes": len(pairs) * len(outcomes.up),
        "direct_low_exits": low_exits, "direct_high_exits": high_exits,
        "direct_max_discrepancy": float(max(differences)),
        "direct_absolute_tolerance": 1e-12,
        "monotonicity_slack": 1e-12,
        "scalar_reference_sweeps": result.sweeps,
        "deterministic_repeat": True,
    }


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_results(directory, result, model, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history_path = directory / "task1_vi_history.csv"
    write_csv(history_path, ("sweep", "value_x0", "max_update_difference"), result.history)
    policy_rows = []
    action_rows = []
    for state, wealth in enumerate(c.WEALTH_GRID):
        selected = result.policy[state]
        feasible = market.feasible_actions(state)
        ranked = sorted((result.action_values[state, a] for a in feasible), reverse=True)
        second = ranked[1] if len(ranked) > 1 else None
        cost = c.PORTFOLIO_COSTS[selected]
        policy_rows.append((state, wealth, result.values[state], selected, c.PORTFOLIO_NAMES[selected],
                            cost, wealth - cost, len(feasible), ranked[0], second,
                            ranked[0] - second if second is not None else None))
        for a, name in enumerate(c.PORTFOLIO_NAMES):
            fields = (model.R[state, a],
                      c.GAMMA * (model.P_continuing[state, a] @ result.values),
                      result.action_values[state, a]) if a in feasible else (None, None, None)
            action_rows.append((state, wealth, a, name, a in feasible, *fields))

    policy_path = directory / "task1_vi_policy.csv"
    actions_path = directory / "task1_vi_action_values.csv"
    write_csv(policy_path, ("state_index", "wealth", "value", "action_index", "portfolio",
                           "cost", "cash", "feasible_actions", "best_q", "second_q", "gap"), policy_rows)
    write_csv(actions_path, ("state_index", "wealth", "action_index", "portfolio", "feasible",
                            "immediate_utility", "discounted_continuation", "q"), action_rows)

    with history_path.open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    x = [int(row["sweep"]) for row in saved]
    y = [float(row["value_x0"]) for row in saved]
    check(x == [row[0] for row in result.history] and y == [row[1] for row in result.history]
          and saved[0]["max_update_difference"] == ""
          and [float(row["max_update_difference"]) for row in saved[1:]]
          == [row[2] for row in result.history[1:]], "Saved history differs from the solver.")
    fig, ax = plt.subplots(figsize=(5.4, 2.6), layout="constrained")
    line, = ax.plot(x, y, color="#174778", linewidth=1.7)
    ax.set(xlabel=r"Sweep number, $k$", ylabel=r"$v_k(x_0)$", xlim=(0, result.sweeps), ylim=(0, None))
    ax.grid(axis="y", alpha=.23)
    ax.spines[["top", "right"]].set_visible(False)
    np.testing.assert_array_equal(line.get_xdata(), x)
    np.testing.assert_array_equal(line.get_ydata(), y)
    check(y[-1] == metrics["value_x0"], "Final plotted value disagrees with metrics.")
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"value_iteration.{extension}", dpi=200)
    plt.close(fig)

    with policy_path.open(newline="", encoding="utf-8") as stream:
        saved_policy = list(csv.DictReader(stream))
    with actions_path.open(newline="", encoding="utf-8") as stream:
        saved_actions = list(csv.DictReader(stream))
    np.testing.assert_array_equal([float(row["value"]) for row in saved_policy], result.values)
    np.testing.assert_array_equal([int(row["action_index"]) for row in saved_policy], result.policy)
    check(len(saved_actions) == result.action_values.size, "Wrong action CSV size.")
    for row in saved_actions:
        state, action = int(row["state_index"]), int(row["action_index"])
        q = result.action_values[state, action]
        check((row["feasible"] == "True") == np.isfinite(q)
              and (float(row["q"]) == q if np.isfinite(q) else not row["q"]),
              "Saved action values disagree with the solver.")
    metrics["validation"]["saved_history_policy_actions_and_figure"] = True
    return policy_rows, action_rows


def main():
    import sys

    started = perf_counter()
    model = market.build_exact_model()
    result = run_value_iteration()
    validation = validate_result(result, model)
    state = c.X0_INDEX
    action = result.policy[state]
    metrics = {
        "sweeps": result.sweeps, "vi_tolerance": c.VI_TOLERANCE,
        "stopping_difference": result.stopping_difference, "bellman_residual": result.residual,
        "stopping_error_bound": c.GAMMA * result.stopping_difference / (1 - c.GAMMA),
        "residual_error_bound": result.residual / (1 - c.GAMMA),
        "value_x0": float(result.values[state]), "greedy_portfolio_x0": c.PORTFOLIO_NAMES[action],
        "value_min": float(result.values.min()), "value_max": float(result.values.max()),
        "computation_seconds": result.runtime_seconds, "validation": validation,
    }
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(parents=True, exist_ok=True)
    policy_rows, action_rows = save_results(directory, result, model, metrics)
    metrics["script_seconds_before_metrics_and_console"] = perf_counter() - started
    (directory / "task1_vi_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    print(json.dumps(metrics, indent=2, allow_nan=False))
    print("wealth, greedy portfolio, value, best-to-second gap")
    for row in policy_rows:
        print(f"{row[1]}, {row[4]}, {row[2]:.10f}, {row[-1]:.10f}")
    print("wealth, portfolio, immediate utility, continuation, Q")
    for row in action_rows:
        if row[4] and row[1] in (40, 45, 50, 55, 60, 65, 69, 70, 75, 79):
            print(f"{row[1]}, {row[3]}, {row[5]:.10f}, {row[6]:.10f}, {row[7]:.10f}")


if __name__ == "__main__":
    main()
