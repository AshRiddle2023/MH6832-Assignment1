"""Run fixed-policy episode-length pilots from the configured initial state."""

import csv
from functools import partial
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as c
import market_env as m

EPISODES_PER_POLICY = 1_000
RESULTS = Path(__file__).resolve().parent / "results"


def fixed(state, rng, action):
    return action


def maximum_exposure(state, rng):
    # max keeps the first action on ties; feasible indices are ascending.
    return max(m.feasible_actions(state), key=c.PORTFOLIO_COSTS.__getitem__)


def uniform_random(state, rng):
    actions = m.feasible_actions(state)
    return actions[rng.integers(len(actions))]


POLICIES = (
    ("Conservative", partial(fixed, action=0)),
    ("Balanced", partial(fixed, action=1)),
    ("Growth", partial(fixed, action=2)),
    ("Maximum exposure", maximum_exposure),
    ("Uniform random", uniform_random),
)


def run_policy(name, policy, seed):
    rng = np.random.default_rng(seed)
    recorded = []
    visits = np.zeros((c.NUM_NONTERMINAL_STATES, c.NUM_ACTIONS), dtype=np.int64)
    start = perf_counter()
    for number in range(1, EPISODES_PER_POLICY + 1):
        episode = m.run_episode(c.X0_INDEX, policy, rng)
        exit_type = {c.LOW_STATE: "Low", c.HIGH_STATE: "High"}[episode.exit_state]
        recorded.append({"policy": name, "episode": number, "weeks": episode.weeks, "exit": exit_type})
        for state, action, _ in episode.records:
            visits[state, action] += 1
    runtime = perf_counter() - start

    lengths = np.array([row["weeks"] for row in recorded])
    low = sum(row["exit"] == "Low" for row in recorded)
    high = sum(row["exit"] == "High" for row in recorded)
    p90, p95, p99 = np.percentile(lengths, [90, 95, 99])
    states = np.flatnonzero(visits.sum(axis=1))
    summary = {
        "policy": name, "episodes": lengths.size, "mean": lengths.mean(),
        "median": np.median(lengths), "sd": lengths.std(ddof=1),
        "min": lengths.min(), "p90": p90, "p95": p95, "p99": p99, "max": lengths.max(),
        "low": low, "high": high, "low_fraction": low / lengths.size, "high_fraction": high / lengths.size,
        "weeks": lengths.sum(), "states": states.size, "pairs": np.count_nonzero(visits),
        "min_visited_wealth": c.WEALTH_GRID[states.min()], "max_visited_wealth": c.WEALTH_GRID[states.max()],
        "runtime_seconds": runtime, "weeks_per_second": lengths.sum() / runtime,
    }
    if (summary["episodes"] != EPISODES_PER_POLICY or summary["weeks"] != visits.sum()
            or not np.isclose(summary["low_fraction"] + summary["high_fraction"], 1., atol=1e-12, rtol=0)):
        raise RuntimeError(f"Inconsistent pilot records for {name}.")
    return summary, recorded


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_results(summaries, episodes):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for summary in summaries:
        name = summary["policy"]
        lengths = sorted(row["weeks"] for row in episodes if row["policy"] == name)
        ax.step(lengths, np.arange(1, len(lengths) + 1) / len(lengths), where="post", label=name)
    ax.set(xscale="log", xlabel="Weeks to exit (log scale)", ylabel="Cumulative fraction",
           title="Pilot episode length distributions")
    ax.legend()
    fig.savefig(RESULTS / "pilot_episode_lengths.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    names = [row["policy"] for row in summaries]
    low = [row["low_fraction"] for row in summaries]
    high = [row["high_fraction"] for row in summaries]
    x = np.arange(len(names))
    ax.bar(x, low, label="Low")
    ax.bar(x, high, bottom=low, label="High")
    for position, fraction in zip(x, high):
        ax.text(position, 1.02, f"{fraction:.1%} High", ha="center", fontsize=9)
    ax.set(ylim=(0, 1.12), ylabel="Fraction of episodes", title="Pilot exits by policy")
    ax.set_xticks(x, names, rotation=12, ha="right")
    ax.legend(loc="lower right")
    fig.savefig(RESULTS / "pilot_exit_fractions.png", dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Spawn independent, reproducible streams in the declared policy order.
    seeds = np.random.SeedSequence(c.PILOT_SEED).spawn(len(POLICIES))
    m.enumerate_market()
    summaries, episodes = [], []
    for (name, policy), seed in zip(POLICIES, seeds):
        summary, recorded = run_policy(name, policy, seed)
        summaries.append(summary)
        episodes.extend(recorded)
        print(f"{name}: {summary['weeks']} weeks, {summary['high']} High, "
              f"{summary['runtime_seconds']:.3f} s, spawn key {seed.spawn_key}", flush=True)
    write_csv(RESULTS / "pilot_summary.csv", summaries)
    write_csv(RESULTS / "pilot_episodes.csv", episodes)
    plot_results(summaries, episodes)


if __name__ == "__main__":
    main()
