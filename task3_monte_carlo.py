"""Task 3: first-visit Monte Carlo control and frozen-policy evaluation."""

from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import config as c
import market_env as market
from task1_value_iteration import check, write_csv
from task2_policy_iteration import evaluate_policy, run_policy_iteration

N = c.NUM_NONTERMINAL_STATES
STATES = np.arange(N)
MASK = market.FEASIBLE[:N]
ACTIONS = tuple(market.feasible_actions(s) for s in STATES)
PAIRS = tuple((s, a) for s, actions in enumerate(ACTIONS) for a in actions)
NAMES = c.PORTFOLIO_NAMES
RESULTS = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Method:
    name: str
    epsilon: float
    seed: int


METHODS = (Method("Exploring Starts", 0., c.ES_SEED),
           *(Method(f"epsilon={epsilon:.2f}", epsilon, seed)
             for epsilon, seed in zip(c.EPSILON_VALUES, (c.EPSILON_1_SEED, c.EPSILON_2_SEED))))
# The two Table 2 policies are selected before training.
FRESH_METHOD_INDICES = (0, 1)


def initialize():
    q = np.zeros(MASK.shape)
    counts = np.zeros(MASK.shape, dtype=np.int64)
    greedy = np.where(MASK, q, -np.inf).argmax(axis=1)
    return q, counts, greedy


def discounted_returns(records):
    """Return G_t for each record (S_t, A_t, R_{t+1}), including the exit reward."""
    returns = [0.] * len(records)
    running = 0.
    for t in range(len(records)-1, -1, -1):
        running = records[t][2] + c.GAMMA * running
        returns[t] = running
    return returns


def learn_episode(records, q, counts, greedy):
    seen = set()
    visited = set()
    for (state, action, _), gain in zip(records, discounted_returns(records)):
        pair = state, action
        if pair not in seen:
            seen.add(pair)
            visited.add(state)
            counts[pair] += 1
            q[pair] += (gain - q[pair]) / counts[pair]
    for state in visited:
        # Feasible indices are ascending, so max keeps the lowest index on a tie.
        greedy[state] = max(ACTIONS[state], key=q[state].__getitem__)


def sample_start(rng):
    return PAIRS[rng.integers(len(PAIRS))]


def action_selector(greedy, epsilon):
    """Return the behavior policy; the greedy array changes only between episodes."""
    if epsilon == 0.:
        return lambda state, rng: int(greedy[state])

    def select(state, rng):
        if rng.random() < epsilon:
            actions = ACTIONS[state]
            return actions[rng.integers(len(actions))]
        return int(greedy[state])

    return select


def policy_matrix(greedy, epsilon):
    """Freeze the actual behavior probabilities, including exploration."""
    check(greedy.shape == (N,) and MASK[STATES, greedy].all(), "Infeasible greedy vector.")
    matrix = MASK * (epsilon / MASK.sum(axis=1))[:, None]
    matrix[STATES, greedy] += 1. - epsilon
    return matrix


@dataclass
class Snapshot:
    episode: int
    q: np.ndarray
    counts: np.ndarray
    greedy: np.ndarray
    weeks: int
    max_weeks: int
    seconds: float


@dataclass
class Training:
    snapshots: list
    final: Snapshot
    start_counts: np.ndarray
    low_exits: int
    high_exits: int
    length_sd: float



@cache
def prepared_trades():
    """Cache shared simulator outputs as Python tuples for batched stock draws."""
    states, rewards, _ = market._outcome_tables()
    return states.tolist(), rewards.tolist()


def sampled_greedy_episode(state, first, greedy, rng, batch_size=2048):
    """Execute the shared realized outcomes with batched independent stock draws.

    On exit, restore and consume only the used prefix, preserving the same
    Generator state and trajectory as repeated calls to market.step.
    """
    states, rewards = prepared_trades()
    greedy = greedy.tolist()
    records = []
    action = first
    while True:
        start_state = rng.bit_generator.state
        up = rng.random((batch_size, c.NUM_STOCKS)) < c.UP_PROBABILITIES
        outcomes = (up @ market._OUTCOME_BITS).tolist()
        for offset, outcome in enumerate(outcomes, 1):
            next_state = states[state][action][outcome]
            records.append((state, action, rewards[state][action][outcome]))
            if next_state >= N:
                if offset < batch_size:
                    rng.bit_generator.state = start_state
                    rng.random((offset, c.NUM_STOCKS))
                return market.Episode(records, next_state)
            state = next_state
            action = greedy[state]



def train(method, budget, checkpoints, on_checkpoint=None):
    """Sample and update with no access to exact model values or probabilities."""
    q, counts, greedy = initialize()
    starts = np.zeros_like(counts)
    rng = np.random.default_rng(method.seed)
    behavior = action_selector(greedy, method.epsilon)
    weeks = max_weeks = squared_weeks = low = high = 0
    snapshots = []
    start = perf_counter()

    def snapshot(number):
        return Snapshot(number, q.copy(), counts.copy(), greedy.copy(), weeks, max_weeks,
                        perf_counter()-start)

    for number in range(1, budget+1):
        if method.epsilon == 0.:
            state, first = sample_start(rng)
            starts[state, first] += 1
        else:
            state, first = c.X0_INDEX, None
        episode = (sampled_greedy_episode(state, first, greedy, rng) if first is not None
                   else market.run_episode(state, behavior, rng))
        low += episode.exit_state == c.LOW_STATE
        high += episode.exit_state == c.HIGH_STATE
        weeks += episode.weeks
        max_weeks = max(max_weeks, episode.weeks)
        squared_weeks += episode.weeks**2
        learn_episode(episode.records, q, counts, greedy)
        if number in checkpoints:
            current = snapshot(number)
            snapshots.append(current)
            if on_checkpoint is not None:
                on_checkpoint(method, current)
    check(low + high == budget, "Unexpected terminal outcome.")
    check(starts.sum() == (budget if method.epsilon == 0. else 0), "Incorrect start accounting.")
    final = snapshots[-1] if snapshots and snapshots[-1].episode == budget else snapshot(budget)
    sd = np.sqrt(max(0., (squared_weeks-weeks**2/budget)/max(1, budget-1)))
    return Training(snapshots, final, starts, low, high, float(sd))


def score(method, snapshot, benchmark):
    probabilities = policy_matrix(snapshot.greedy, method.epsilon)
    value, residual = evaluate_policy(probabilities if method.epsilon else snapshot.greedy)
    x0 = c.X0_INDEX
    gap = float(benchmark.values[x0]-value[x0])
    check(gap >= -1e-12, "Frozen policy appears materially better than PI benchmark.")
    return {
        "method": method.name, "epsilon": method.epsilon, "seed": method.seed,
        "episode": snapshot.episode, "value_x0": float(value[x0]), "gap": gap,
        "greedy_x0": NAMES[snapshot.greedy[x0]],
        "pairs_visited": int(np.count_nonzero(snapshot.counts)),
        "states_visited": int(np.count_nonzero(snapshot.counts.any(axis=1))),
        "first_visit_updates": int(snapshot.counts.sum()), "weeks": snapshot.weeks,
        "mean_weeks": snapshot.weeks/snapshot.episode, "max_weeks": snapshot.max_weeks,
        "training_seconds": snapshot.seconds, "weeks_per_second": snapshot.weeks/snapshot.seconds,
        "evaluation_residual": residual,
        "matches_pi": int(np.count_nonzero(snapshot.greedy == benchmark.policy)),
    }, probabilities


def exact_exits(probabilities):
    """Solve the undiscounted absorbing-chain diagnostic for a frozen policy."""
    transitions = np.einsum("sa,sat->st", probabilities, market.build_exact_model().P)
    system = np.eye(N)-transitions[:, :N]
    rhs = np.column_stack((np.ones(N), transitions[:, c.LOW_STATE], transitions[:, c.HIGH_STATE]))
    solution = np.linalg.solve(system, rhs)
    residual = float(np.max(np.abs(system @ solution-rhs)))
    condition = float(np.linalg.cond(system))
    check(residual < 1e-9 and condition < 1e8 and np.allclose(solution[:, 1:].sum(axis=1), 1.),
          "Unreliable absorbing-chain diagnostics.")
    weeks, low, high = map(float, solution[c.X0_INDEX])
    return {"mean_weeks": weeks, "low_fraction": low, "high_fraction": high,
            "residual": residual, "condition_number": condition}


def fresh_test(method, greedy, seed):
    behavior = action_selector(greedy.copy(), method.epsilon)
    rng = np.random.default_rng(seed)
    rows = []
    start = perf_counter()
    exits = {c.LOW_STATE: "Low", c.HIGH_STATE: "High"}
    for number in range(1, c.TEST_EPISODES+1):
        episode = (sampled_greedy_episode(c.X0_INDEX, int(greedy[c.X0_INDEX]), greedy, rng)
                   if method.epsilon == 0. else market.run_episode(c.X0_INDEX, behavior, rng))
        rows.append((method.name, number, exits[episode.exit_state], episode.weeks))
    seconds = perf_counter()-start
    lengths = np.array([row[3] for row in rows])
    low = sum(row[2] == "Low" for row in rows)
    high = sum(row[2] == "High" for row in rows)
    n = len(rows)
    check(low+high == n == c.TEST_EPISODES and np.isclose(low/n+high/n, 1.), "Fresh exit counts disagree.")
    p95, p99 = np.percentile(lengths, [95, 99])
    sd = float(lengths.std(ddof=1))
    return rows, {
        "method": method.name, "episodes": n, "seed_spawn_key": seed.spawn_key,
        "low": low, "high": high, "low_fraction": low/n, "high_fraction": high/n,
        "mean_weeks": float(lengths.mean()), "median_weeks": float(np.median(lengths)),
        "sd_weeks": sd, "p95": float(p95), "p99": float(p99), "max_weeks": int(lengths.max()),
        "weeks": int(lengths.sum()), "seconds": seconds,
        "high_fraction_se": float(np.sqrt((high/n)*(low/n)/n)), "mean_weeks_se": sd/np.sqrt(n),
        "exact_exits": exact_exits(policy_matrix(greedy, method.epsilon)),
    }


def save_results(runs, history, matrices, benchmark, test_rows, tests):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history_path = RESULTS / "task3_mc_history.csv"
    write_csv(history_path, tuple(history[0]), [row.values() for row in history])
    with history_path.open(newline="", encoding="utf-8") as stream:
        plotted = list(csv.DictReader(stream))
    check(len(plotted) == len(METHODS)*len(c.MC_CHECKPOINTS), "Missing checkpoint rows.")

    snapshots = [[*run.snapshots] for run in runs]
    arrays = {
        "method_names": np.array([method.name for method in METHODS]),
        "episodes": np.array(c.MC_CHECKPOINTS),
        "q": np.array([[snap.q for snap in group] for group in snapshots]),
        "counts": np.array([[snap.counts for snap in group] for group in snapshots]),
        "greedy": np.array([[snap.greedy for snap in group] for group in snapshots]),
        "probabilities": np.array(matrices), "es_start_counts": runs[0].start_counts,
        "wealth_grid": c.WEALTH_GRID, "action_names": np.array(NAMES),
    }
    path = RESULTS / "task3_mc_checkpoints.npz"
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as data:
        for name, expected in arrays.items():
            np.testing.assert_array_equal(data[name], expected)

    greedy = [run.final.greedy for run in runs]
    write_csv(RESULTS / "task3_mc_final_policies.csv",
              ("wealth", "pi", "es", "epsilon_005", "epsilon_020",
               "es_agrees", "epsilon_005_agrees", "epsilon_020_agrees", "es_pi_q_loss",
               "epsilon_005_pi_q_loss", "epsilon_020_pi_q_loss"),
              [(w, NAMES[benchmark.policy[s]], *(NAMES[g[s]] for g in greedy),
                *(g[s] == benchmark.policy[s] for g in greedy),
                *(benchmark.action_values[s, benchmark.policy[s]]-benchmark.action_values[s, g[s]]
                  for g in greedy)) for s, w in enumerate(c.WEALTH_GRID)])
    write_csv(RESULTS / "task3_mc_action_values.csv", ("method", "wealth", "portfolio", "feasible",
              "estimated_q", "first_visit_count"),
              [(method.name, w, NAMES[a], MASK[s, a],
                run.final.q[s, a] if MASK[s, a] else None,
                run.final.counts[s, a] if MASK[s, a] else None)
               for method, run in zip(METHODS, runs) for s, w in enumerate(c.WEALTH_GRID)
               for a in range(c.NUM_ACTIONS)])
    check(len(test_rows) == 2*c.TEST_EPISODES, "Missing fresh test episodes.")
    write_csv(RESULTS / "task3_fresh_test_episodes.csv", ("method", "episode", "exit", "weeks"), test_rows)
    table = [(t["method"], t["low_fraction"], t["high_fraction"], t["mean_weeks"]) for t in tests]
    write_csv(RESULTS / "table2_exit_outcomes.csv",
              ("Policy", "Lower exit fraction", "Upper exit fraction", "Mean weeks to exit"), table)
    labels = (r"Greedy after exploring starts", rf"$\varepsilon$-greedy ($\varepsilon={METHODS[1].epsilon:.2f}$)")
    latex = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"Policy & Fraction $Y_\tau<L$ & Fraction $Y_\tau\ge H$ & Mean $\tau$ (weeks)\\", r"\midrule",
             *(f"{label} & {low:.4f} & {high:.4f} & {weeks:.2f}" + r"\\"
               for label, (_, low, high, weeks) in zip(labels, table)),
             r"\bottomrule", r"\end{tabular}"]
    (RESULTS / "table2_exit_outcomes.tex").write_text("\n".join(latex)+"\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5.8, 2.9), layout="constrained")
    for method, color, line, marker in zip(METHODS, ("#174778", "#a04d18", "#347362"),
                                            ("-", "--", "-."), ("o", "s", "^")):
        rows = [r for r in plotted if r["method"] == method.name]
        x = [int(r["episode"]) for r in rows]
        y = [float(r["gap"]) for r in rows]
        check(tuple(x) == c.MC_CHECKPOINTS
              and y == [r["gap"] for r in history if r["method"] == method.name],
              "Plot data disagree with saved checkpoints.")
        label = method.name if not method.epsilon else rf"$\varepsilon={method.epsilon:.2f}$"
        ax.plot(x, y, linestyle=line, marker=marker, color=color, label=label,
                linewidth=1.6, markersize=4)
    ax.set(xscale="log", xlabel=r"Training episodes, $n$", ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    tick_labels = [f"{n // 1000}k" if n >= 1000 and n % 1000 == 0 else str(n)
                   for n in c.MC_CHECKPOINTS]
    ax.set_xticks(c.MC_CHECKPOINTS, tick_labels)
    ax.grid(axis="y", alpha=.23)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    for extension in ("pdf", "png"):
        fig.savefig(RESULTS / f"exploration_sensitivity.{extension}", dpi=200)
    plt.close(fig)


def main():
    import sys

    started = perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    check(len(PAIRS) == 150 and c.MC_CHECKPOINTS[-1] == c.MC_EPISODES, "Unexpected experiment design.")

    benchmark = run_policy_iteration()
    history = []
    checkpoint_start = perf_counter()

    def report_checkpoint(method, snapshot):
        row, _ = score(method, snapshot, benchmark)
        history.append(row)
        write_csv(RESULTS / "task3_mc_history.csv", tuple(row), [item.values() for item in history])
        print(f"{method.name}｜已完成 {snapshot.episode:,} 回合｜精确价值 {row['value_x0']:.9f}｜"
              f"gap {row['gap']:.9f}｜x0 {row['greedy_x0']}｜覆盖 {row['pairs_visited']}/{len(PAIRS)}｜"
              f"平均 {row['mean_weeks']:.2f} 周｜累计 {snapshot.seconds:.2f}s｜"
              f"{row['weeks_per_second']:,.0f} 周/s", flush=True)

    runs = [train(method, c.MC_EPISODES, c.MC_CHECKPOINTS, on_checkpoint=report_checkpoint)
            for method in METHODS]
    checkpoint_elapsed = perf_counter()-checkpoint_start
    evaluated = perf_counter()
    matrices, final_stats = [], []

    for method, run in zip(METHODS, runs):
        scored = [score(method, snapshot, benchmark) for snapshot in run.snapshots]
        rows, probabilities = zip(*scored)
        check(list(rows[-1].values()) == list(next(row for row in reversed(history) if row["method"] == method.name).values()), "Final checkpoint changed on reevaluation.")
        matrices.append(probabilities)
        counts = run.final.counts
        positive = counts[counts > 0]
        counterfactual, _ = evaluate_policy(run.final.greedy)
        final_stats.append({**rows[-1], "first_greedy_x0": rows[0]["greedy_x0"],
                            "initial_policy": "greedy centered on all-P1",
                            "start_distribution": "uniform feasible pairs" if not method.epsilon else "x0",
                            "different_from_pi": N-rows[-1]["matches_pi"],
                            "positive_counts_min": int(positive.min()),
                            "positive_counts_median": float(np.median(positive)),
                            "positive_counts_max": int(positive.max()),
                            "never_updated_pairs": [[int(c.WEALTH_GRID[s]), NAMES[a]]
                                                    for s, a in np.argwhere(MASK & (counts == 0))],
                            "training_low": run.low_exits, "training_high": run.high_exits,
                            "training_length_sd": run.length_sd,
                            "greedy_only_counterfactual_value": float(counterfactual[c.X0_INDEX])})
    evaluation_seconds = perf_counter()-evaluated
    tests, test_rows = [], []
    seeds = np.random.SeedSequence(c.TEST_SEED).spawn(len(FRESH_METHOD_INDICES))
    for i, seed in zip(FRESH_METHOD_INDICES, seeds):
        rows, stats = fresh_test(METHODS[i], runs[i].final.greedy, seed)
        test_rows.extend(rows)
        tests.append(stats)
        print(f"Fresh {stats['method']}: Low {stats['low']}, High {stats['high']}, "
              f"{stats['mean_weeks']:.3f} mean weeks, {stats['seconds']:.2f}s", flush=True)
    save_results(runs, history, matrices, benchmark, test_rows, tests)
    metrics = {
        "python": sys.version.split()[0], "executable": sys.executable,
        "benchmark_x0": float(benchmark.values[c.X0_INDEX]), "pi_optimality_residual": benchmark.optimality_residual,
        "market": {"stocks": c.NUM_STOCKS, "L": c.L, "x0": c.X0, "H": c.H,
                   "grid_step": c.GRID_STEP, "alpha": c.ALPHA, "gamma": c.GAMMA, "feasible_pairs": len(PAIRS)},
        "episodes_per_run": c.MC_EPISODES, "checkpoints": c.MC_CHECKPOINTS,
        "tie_rule": "lowest feasible action index on exact Q ties",
        "final_training": final_stats, "training_and_checkpoint_wall_seconds": checkpoint_elapsed, "post_training_evaluation_seconds": evaluation_seconds,
        "test_base_seed": c.TEST_SEED, "test_episodes_per_policy": c.TEST_EPISODES, "fresh_tests": tests,
        "validation": {"benchmark_computed_without_prior_files": True,
                       "exact_evaluation_on_frozen_checkpoint_copies": True, "raw_gaps_retained": True,
                       "max_checkpoint_residual": max(row["evaluation_residual"] for row in history),
                       "snapshot_archive_and_plot_data_verified": True, "all_episodes_reached_exit": True},
        "script_seconds_before_metrics": perf_counter()-started,
    }
    payload = json.dumps(metrics, indent=2, allow_nan=False)
    (RESULTS / "task3_mc_metrics.json").write_text(payload+"\n", encoding="utf-8")
    print(f"Completed {len(history)} checks, benchmark={metrics['benchmark_x0']:.15f}, "
          f"script elapsed={metrics['script_seconds_before_metrics']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
