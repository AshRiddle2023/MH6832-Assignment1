"""Task 2: policy iteration and exact evaluation on the shared MDP."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import config as c
import market_env as market
from task1_value_iteration import bellman_action_values, check, run_value_iteration, write_csv

N = c.NUM_NONTERMINAL_STATES
STATES = np.arange(N)
FEASIBLE = market.FEASIBLE[:N]
EVALUATION_THRESHOLD = 1e-12


def evaluate_policy(policy, model=None):
    """Return (value, residual) for N action indices or an N-by-A policy."""
    model = market.build_exact_model() if model is None else model
    policy = np.asarray(policy)
    if policy.shape == (N,):
        if (not np.issubdtype(policy.dtype, np.integer)
                or np.any((policy < 0) | (policy >= c.NUM_ACTIONS))
                or not FEASIBLE[STATES, policy].all()):
            raise ValueError("Deterministic policy must select a feasible integer action per state.")
        rewards = model.R[STATES, policy]
        transitions = model.P_continuing[STATES, policy]
    elif policy.shape == FEASIBLE.shape:
        if (not np.isfinite(policy).all() or np.any(policy < 0) or np.any(policy[~FEASIBLE] != 0)
                or not np.allclose(policy.sum(axis=1), 1, atol=EVALUATION_THRESHOLD, rtol=0)):
            raise ValueError("Policy must assign nonnegative unit mass to feasible actions.")
        rewards = np.einsum("sa,sa->s", policy, model.R)
        transitions = np.einsum("sa,sat->st", policy, model.P_continuing)
    else:
        raise ValueError("Policy must describe the non-terminal states only.")
    values = np.linalg.solve(np.eye(N) - c.GAMMA * transitions, rewards)
    residual = float(np.max(np.abs(values - (rewards + c.GAMMA * (transitions @ values)))))
    if (not np.isfinite(values).all() or not residual <= EVALUATION_THRESHOLD
            or np.any((values < -EVALUATION_THRESHOLD)
                      | (values > 1 / (1-c.GAMMA) + EVALUATION_THRESHOLD))):
        raise RuntimeError("Policy evaluation failed its residual or value-bound check.")
    return values, residual


def improve_policy(action_values, policy):
    """Retain current actions within absolute tie tolerance of the best value."""
    states = np.arange(len(policy))
    best = action_values.argmax(axis=1)
    loss = action_values[states, best] - action_values[states, policy]
    return np.where(loss <= c.PI_TIE_TOLERANCE, policy, best)


@dataclass
class PolicyRound:
    policy: np.ndarray
    values: np.ndarray
    evaluation_residual: float
    changed: int


@dataclass
class PolicyIterationResult:
    rounds: list[PolicyRound]
    action_values: np.ndarray
    optimality_residual: float
    runtime_seconds: float

    @property
    def values(self):
        return self.rounds[-1].values

    @property
    def policy(self):
        return self.rounds[-1].policy


def run_policy_iteration():
    """Independently solve from the all-P1 policy; no outputs on import or call."""
    model = market.build_exact_model()
    start = perf_counter()
    policy = np.full(N, c.PORTFOLIO_NAMES.index("P1"), dtype=int)
    rounds = []
    for _ in range(1_000):
        values, residual = evaluate_policy(policy, model)
        q = bellman_action_values(values, model)
        improved = improve_policy(q, policy)
        changed = int(np.count_nonzero(improved != policy))
        rounds.append(PolicyRound(policy, values, residual, changed))
        if changed == 0:
            optimality_residual = float(np.max(np.abs(q.max(axis=1) - values)))
            return PolicyIterationResult(rounds, q, optimality_residual, perf_counter() - start)
        policy = improved
    raise RuntimeError("Policy iteration exceeded the round limit.")


def validate(result, model):
    initial = result.rounds[0].policy
    check(np.all(initial == c.PORTFOLIO_NAMES.index("P1")), "Wrong initial policy.")
    check(not market.FEASIBLE[N:].any(), "Terminal states must have no trading actions.")
    for j, row in enumerate(result.rounds):
        check(FEASIBLE[STATES, row.policy].all(), "Infeasible policy.")
        q = bellman_action_values(row.values, model)
        check(np.isneginf(q[~FEASIBLE]).all(), "Infeasible Q entries were not masked.")
        expected = row.policy.copy()
        for state in STATES:
            feasible = market.feasible_actions(state)
            best = max(feasible, key=lambda a: q[state, a])
            if q[state, best] - q[state, row.policy[state]] > c.PI_TIE_TOLERANCE:
                expected[state] = best
        next_policy = result.rounds[j+1].policy if j+1 < len(result.rounds) else result.policy
        np.testing.assert_array_equal(next_policy, expected)
        check(row.changed == np.count_nonzero(row.policy != next_policy), "Wrong change count.")
        np.testing.assert_allclose(q[STATES, row.policy], row.values,
                                   atol=EVALUATION_THRESHOLD, rtol=0)
    check(result.rounds[-1].changed == 0 and result.optimality_residual
          <= EVALUATION_THRESHOLD + c.PI_TIE_TOLERANCE, "Final policy is not stable.")
    changes = np.diff(np.stack([row.values for row in result.rounds]), axis=0)
    minimum_change = float(changes.min()) if changes.size else 0.
    check(minimum_change >= -EVALUATION_THRESHOLD, "Policy values decreased.")
    tie = c.PI_TIE_TOLERANCE
    synthetic = np.array([[0., 0., -np.inf], [0., -tie/2, -np.inf],
                          [0., -2*tie, -np.inf], [0., 0., -1.]])
    np.testing.assert_array_equal(improve_policy(synthetic, np.array([1, 1, 1, 2])), [1, 1, 0, 0])

    one_hot = np.eye(c.NUM_ACTIONS)[result.policy]
    stochastic, stochastic_residual = evaluate_policy(one_hot, model)
    np.testing.assert_allclose(stochastic, result.values, atol=EVALUATION_THRESHOLD, rtol=0)
    invalid = [np.full(N, c.NUM_ACTIONS), np.full(N, 4), initial.astype(float),
               np.zeros_like(one_hot), np.pad(one_hot, ((0, 2), (0, 0)))]
    infeasible = one_hot.copy()
    infeasible[0] = np.eye(c.NUM_ACTIONS)[-1]
    negative = one_hot.copy()
    negative[0, 0] = -1
    for policy in [*invalid, infeasible, negative]:
        try:
            evaluate_policy(policy, model)
        except ValueError:
            continue
        raise AssertionError("Invalid policy was accepted.")

    # Independent fixed-point evaluation using full transition rows and zero terminal values.
    threshold = 1e-13
    values = np.zeros(c.NUM_STATES)
    rewards = model.R[STATES, result.policy]
    full_rows = model.P[STATES, result.policy]
    for sweep in range(1, 10_001):
        updated = rewards + c.GAMMA * (full_rows @ values)
        delta = np.max(np.abs(updated - values[:N]))
        values[:N] = updated
        if delta <= threshold:
            break
    else:
        raise AssertionError("Reference policy evaluation failed to converge.")
    difference = float(np.max(np.abs(values[:N] - result.values)))
    check(difference <= c.GAMMA * threshold / (1-c.GAMMA) + EVALUATION_THRESHOLD,
          "Iterative cross-check disagrees with the direct solve.")

    repeated = run_policy_iteration()
    check(len(repeated.rounds) == len(result.rounds), "Round count changed on repeat.")
    for first, second in zip(result.rounds, repeated.rounds):
        np.testing.assert_array_equal(first.policy, second.policy)
        np.testing.assert_array_equal(first.values, second.values)
        check((first.changed, first.evaluation_residual) == (second.changed, second.evaluation_residual),
              "Round diagnostics changed on repeat.")
    return {"status": "passed", "minimum_componentwise_change": minimum_change,
            "largest_negative_change": min(0., minimum_change),
            "maximum_evaluation_residual": max(row.evaluation_residual for row in result.rounds),
            "stochastic_one_hot_difference": float(np.max(np.abs(stochastic - result.values))),
            "stochastic_one_hot_residual": stochastic_residual, "invalid_policies_rejected": 7,
            "tie_rule_cases": 4, "iterative_crosscheck_sweeps": sweep,
            "iterative_crosscheck_tolerance": threshold, "iterative_crosscheck_difference": difference,
            "deterministic_repeat": True}


def compare_vi(result):
    vi = run_value_iteration()
    differences = np.abs(result.values - vi.values)
    bound = vi.residual / (1-c.GAMMA)
    pi_bound = result.optimality_residual / (1-c.GAMMA)
    largest = int(differences.argmax())
    check(differences[largest] <= c.COMPARISON_TOLERANCE
          and differences[largest] <= bound + pi_bound + EVALUATION_THRESHOLD,
          "VI–PI value difference exceeds tolerance or combined residual bounds.")
    disagreements = []
    for state in np.flatnonzero(vi.policy != result.policy):
        a, b = vi.policy[state], result.policy[state]
        q_a, q_b = result.action_values[state, [a, b]]
        disagreements.append({"wealth": int(c.WEALTH_GRID[state]), "vi": c.PORTFOLIO_NAMES[a],
                              "pi": c.PORTFOLIO_NAMES[b], "q_vi": float(q_a), "q_pi": float(q_b),
                              "q_pi_minus_q_vi": float(q_b-q_a),
                              "within_tie_tolerance": bool(abs(q_a-q_b) <= c.PI_TIE_TOLERANCE)})
    return vi, differences, {
        "vi_sweeps": vi.sweeps, "vi_computation_seconds": vi.runtime_seconds,
        "vi_residual_error_bound": bound, "max_abs_difference": float(differences[largest]),
        "max_difference_wealth": int(c.WEALTH_GRID[largest]),
        "mean_abs_difference": float(differences.mean()),
        "x0_abs_difference": float(differences[c.X0_INDEX]), "comparison_tolerance": c.COMPARISON_TOLERANCE,
        "identical_actions": N-len(disagreements), "different_actions": len(disagreements),
        "action_disagreements": disagreements}


def save_outputs(directory, result, vi, differences, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    names = np.array(c.PORTFOLIO_NAMES)
    rounds = result.rounds
    history = [(j, r.values[c.X0_INDEX], r.evaluation_residual, r.changed,
                r.values.min(), r.values.max()) for j, r in enumerate(rounds)]
    history_path = directory / "task2_pi_history.csv"
    write_csv(history_path, ("round", "value_x0", "evaluation_residual", "changed_next", "min_value", "max_value"),
              history)
    write_csv(directory / "task2_pi_policy.csv",
              ("wealth", "state_index", "pi_value", "pi_portfolio", "investment", "cash", "vi_value",
               "vi_portfolio", "abs_difference", "actions_agree"),
              [(w, s, result.values[s], names[a], c.PORTFOLIO_COSTS[a], w-c.PORTFOLIO_COSTS[a],
                vi.values[s], names[vi.policy[s]], differences[s], a == vi.policy[s])
               for s, (w, a) in enumerate(zip(c.WEALTH_GRID, result.policy))])
    write_csv(directory / "task2_pi_policy_history.csv",
              ("wealth", "state_index", *(f"round_{j}" for j in range(len(rounds)))),
              [(w, s, *(names[r.policy[s]] for r in rounds)) for s, w in enumerate(c.WEALTH_GRID)])

    table = []
    for wealth in (40, 42, 60, 75, 79):
        state = int(np.searchsorted(c.WEALTH_GRID, wealth))
        check(state < N and c.WEALTH_GRID[state] == wealth, "Table wealth is outside the grid.")
        first = rounds[min(1, len(rounds)-1)]
        table.append((wealth, names[rounds[0].policy[state]], names[first.policy[state]],
                      names[result.policy[state]]))
    write_csv(directory / "table1_policy_choices.csv",
              ("Wealth", "Initial portfolio", "After first improvement", "Final portfolio"), table)
    latex = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Wealth & Initial portfolio & After first improvement & Final portfolio\\", r"\midrule",
             *(" & ".join(map(str, row)) + r"\\" for row in table), r"\bottomrule", r"\end{tabular}"]
    (directory / "table1_policy_choices.tex").write_text("\n".join(latex)+"\n", encoding="utf-8")

    model = market.build_exact_model()
    continuation = c.GAMMA * (model.P_continuing @ result.values)
    write_csv(directory / "task2_pi_action_values.csv",
              ("wealth", "state_index", "action_index", "portfolio", "feasible", "immediate_utility",
               "discounted_continuation", "q"),
              [(w, s, a, names[a], FEASIBLE[s, a], *((
                  model.R[s, a], continuation[s, a], result.action_values[s, a])
                  if FEASIBLE[s, a] else (None, None, None)))
               for s, w in enumerate(c.WEALTH_GRID) for a in range(c.NUM_ACTIONS)])
    benchmark = directory / "task2_pi_benchmark.npz"
    np.savez(benchmark, value=result.values, policy=result.policy, wealth_grid=c.WEALTH_GRID, action_names=names)
    with np.load(benchmark, allow_pickle=False) as saved:
        for name, expected in [("value", result.values), ("policy", result.policy),
                               ("wealth_grid", c.WEALTH_GRID), ("action_names", names)]:
            np.testing.assert_array_equal(saved[name], expected)

    with history_path.open(newline="", encoding="utf-8") as stream:
        recorded = list(csv.DictReader(stream))
    x = [int(row["round"]) for row in recorded]
    y = [float(row["value_x0"]) for row in recorded]
    check(x == list(range(len(rounds))) and y == [r.values[c.X0_INDEX] for r in rounds]
          and y[-1] == metrics["v_star_x0"], "History does not match the benchmark.")
    fig, ax = plt.subplots(figsize=(5.4, 2.6), layout="constrained")
    ax.plot(x, y, color="#174778", linewidth=1.7, marker="o", markersize=4)
    ax.set(xlabel=r"Policy round, $j$", ylabel=r"$v_{\pi_j}(x_0)$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=.23)
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"policy_iteration.{ext}", dpi=200)
    plt.close(fig)


def main():
    import sys

    start = perf_counter()
    model = market.build_exact_model()
    result = run_policy_iteration()
    validation = validate(result, model)
    vi, differences, comparison = compare_vi(result)
    ranked = np.sort(result.action_values, axis=1)
    gaps = ranked[:, -1] - ranked[:, -2]
    smallest = int(gaps.argmin())
    metrics = {
        "initial_policy": "P1 at all non-terminal states", "evaluation_method": "direct linear solve",
        "policy_evaluations": len(result.rounds), "actual_improvements": len(result.rounds)-1,
        "improvement_checks": len(result.rounds), "final_round": len(result.rounds)-1,
        "tie_tolerance": c.PI_TIE_TOLERANCE, "evaluation_residual_threshold": EVALUATION_THRESHOLD,
        "final_evaluation_residual": result.rounds[-1].evaluation_residual,
        "optimality_residual": result.optimality_residual,
        "optimal_value_error_bound": result.optimality_residual / (1-c.GAMMA),
        "v_star_x0": float(result.values[c.X0_INDEX]),
        "greedy_portfolio_x0": c.PORTFOLIO_NAMES[result.policy[c.X0_INDEX]],
        "benchmark_file": "task2_pi_benchmark.npz", "min_best_second_q_gap": float(gaps[smallest]),
        "min_gap_wealth": int(c.WEALTH_GRID[smallest]), "solver_seconds": result.runtime_seconds,
        "validation": validation, "comparison": comparison,
    }
    directory = Path(__file__).resolve().parent / "results"
    directory.mkdir(parents=True, exist_ok=True)
    save_outputs(directory, result, vi, differences, metrics)
    metrics["script_seconds_before_metrics_and_console"] = perf_counter()-start
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    (directory / "task2_pi_metrics.json").write_text(payload+"\n", encoding="utf-8")
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    print(payload)
    for j, row in enumerate(result.rounds):
        print(f"Round {j}: v(x0)={row.values[c.X0_INDEX]:.12f}, changed next={row.changed}, "
              f"residual={row.evaluation_residual:.3g}")


if __name__ == "__main__":
    main()
