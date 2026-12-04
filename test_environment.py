"""Validate the market configuration and print numerical diagnostics."""

from decimal import Decimal
from importlib.metadata import version
from itertools import product
import sys

import numpy as np

import config as c

# Encode the specified decimal market in exact thousandths of a dollar.
UNITS_PER_DOLLAR = 1_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def money_units(values):
    scaled = [Decimal(str(value)) * UNITS_PER_DOLLAR for value in values]
    require(all(value == value.to_integral_value() for value in scaled),
            "Values must be representable in exact thousandths.")
    return np.array(scaled, dtype=np.int64)


def validate_market():
    require(c.NUM_STOCKS >= 10, "At least ten stocks are required.")
    for name in ("INITIAL_PRICES", "UP_RETURNS", "DOWN_RETURNS", "UP_PROBABILITIES"):
        values = getattr(c, name)
        require(values.shape == (c.NUM_STOCKS,) and np.isfinite(values).all(),
                f"{name} must contain one finite entry per stock.")
    require(np.all(c.INITIAL_PRICES > 0), "Initial prices must be positive.")
    require(np.all(c.UP_RETURNS > 0), "Up returns must be positive.")
    require(np.all((-1 < c.DOWN_RETURNS) & (c.DOWN_RETURNS < 0)),
            "Down returns must be in (-1, 0).")
    p = c.UP_PROBABILITIES
    require(np.all((0 < p) & (p < 1)), "Up probabilities must be in (0, 1).")
    require(np.unique(p).size == c.NUM_STOCKS, "Up probabilities must be distinct.")
    require(np.isfinite(c.ALPHA) and c.ALPHA > 0, "Alpha must be finite and positive.")
    require(0 < c.GAMMA < 1, "Gamma must be in (0, 1).")


def validate_grid_and_actions():
    grid = c.WEALTH_GRID
    require(0 < c.L < c.X0 < c.H, "Require 0 < L < X0 < H.")
    require(grid.ndim == 1 and grid.size > 0 and np.isfinite(grid).all(),
            "The grid must be a nonempty vector of finite wealth levels.")
    require(np.all(np.diff(grid) > 0), "Grid points must be strictly increasing.")
    require(grid[0] == c.L, "The first grid point must equal L.")
    require(np.all((c.L <= grid) & (grid < c.H)), "Grid points must lie in [L, H).")
    require(c.X0 in grid, "The grid must contain X0.")
    require(c.GRID_STEP > 0 and np.all(np.diff(grid) == c.GRID_STEP),
            "The grid must use the configured positive step.")
    require((c.NUM_NONTERMINAL_STATES, c.LOW_STATE, c.HIGH_STATE, c.NUM_STATES)
            == (grid.size, grid.size, grid.size + 1, grid.size + 2)
            and 0 <= c.X0_INDEX < grid.size and grid[c.X0_INDEX] == c.X0,
            "State counts or indices do not match the grid.")
    require(c.PORTFOLIOS.shape == (c.NUM_ACTIONS, c.NUM_STOCKS)
            and c.NUM_ACTIONS > 0
            and len(c.PORTFOLIO_NAMES) == len(c.PORTFOLIO_DESCRIPTIONS) == c.NUM_ACTIONS,
            "Portfolio dimensions or labels do not match the market.")
    require(np.all(np.isfinite(c.PORTFOLIOS) & (c.PORTFOLIOS >= 0)),
            "Allocations must be finite and nonnegative.")
    require(np.array_equal(c.PORTFOLIO_COSTS, c.PORTFOLIOS.sum(axis=1)),
            "Costs must equal the sum of allocations.")
    require(np.all(c.PORTFOLIO_COSTS > 0), "Every portfolio must invest positive dollars.")
    require(c.PORTFOLIO_COSTS.min() <= c.L, "At least one portfolio must be feasible at L.")
    feasible = c.PORTFOLIO_COSTS[None, :] <= grid[:, None]
    require(np.all(feasible.any(axis=1)), "Every wealth state needs a feasible portfolio.")
    return feasible


def risk_return(feasible_at_start):
    p = c.UP_PROBABILITIES
    means = p * c.UP_RETURNS + (1 - p) * c.DOWN_RETURNS
    variances = p * (1 - p) * (c.UP_RETURNS - c.DOWN_RETURNS) ** 2
    portfolio_means = c.PORTFOLIOS @ means
    portfolio_variances = c.PORTFOLIOS**2 @ variances
    ordered_pairs = [
        (c.PORTFOLIO_NAMES[a], c.PORTFOLIO_NAMES[b])
        for a in feasible_at_start for b in feasible_at_start
        if portfolio_means[a] > portfolio_means[b] and portfolio_variances[a] > portfolio_variances[b]
    ]
    require(ordered_pairs, "X0 needs a strictly higher-mean, higher-variance portfolio pair.")
    return means, variances, portfolio_means, portfolio_variances, ordered_pairs


def high_path(grid_units, up_units):
    portfolio = c.PORTFOLIO_NAMES.index("P4")
    require(c.PORTFOLIO_COSTS[portfolio] <= c.X0, "P4 must be feasible at X0.")
    gain = int(c.PORTFOLIOS[portfolio] @ up_units)
    wealth = int(grid_units[c.X0_INDEX])
    lower, upper = money_units([c.L, c.H])
    path = []
    for _ in grid_units:
        require(c.PORTFOLIO_COSTS[portfolio] * UNITS_PER_DOLLAR <= wealth,
                "P4 became infeasible on the proposed all-up path.")
        raw = wealth + gain
        require(raw >= lower, "The proposed all-up path reached Low.")
        if raw >= upper:
            path.append((wealth, raw, "High"))
            break
        next_wealth = grid_units[np.searchsorted(grid_units, raw, side="right") - 1]
        require(next_wealth > wealth, "The proposed all-up path did not advance.")
        path.append((wealth, raw, f"{next_wealth / UNITS_PER_DOLLAR:g}"))
        wealth = next_wealth
    require(path[-1][2] == "High", "The proposed path did not reach High.")
    weekly_probability = float(np.prod(c.UP_PROBABILITIES))
    path_probability = weekly_probability ** len(path)
    require(path_probability > 0, "The all-up path must have positive probability.")
    return gain / UNITS_PER_DOLLAR, path, weekly_probability, path_probability


def projection_diagnostics(grid_units, up_units, down_units, means, variances, actions):
    outcomes = np.array(list(product((False, True), repeat=c.NUM_STOCKS)))
    probabilities = np.where(outcomes, c.UP_PROBABILITIES, 1 - c.UP_PROBABILITIES).prod(axis=1)
    require(np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-12),
            "Weekly scenario probabilities must sum to one.")
    gains = np.where(outcomes, up_units, down_units) @ c.PORTFOLIOS.T
    dollar_gains = gains / UNITS_PER_DOLLAR
    scenario_means = probabilities @ dollar_gains
    scenario_variances = probabilities @ (dollar_gains - scenario_means) ** 2
    np.testing.assert_allclose(scenario_means, means, rtol=0, atol=1e-12)
    np.testing.assert_allclose(scenario_variances, variances, rtol=0, atol=1e-12)

    x0 = grid_units[c.X0_INDEX]
    lower, upper = money_units([c.L, c.H])
    rows = []
    for action in actions:
        raw = x0 + gains[:, action]
        low, high = raw < lower, raw >= upper
        continuing = ~(low | high)
        projected = grid_units[np.searchsorted(grid_units, raw[continuing], side="right") - 1]
        weights = probabilities[continuing]
        conditional_change = (weights @ (projected - x0) / weights.sum() / UNITS_PER_DOLLAR
                              if weights.size else float("nan"))
        same, down, up = (weights[mask].sum() for mask in
                          (projected == x0, projected < x0, projected > x0))
        exits = probabilities[low].sum(), probabilities[high].sum()
        require(np.isclose(same + down + up + sum(exits), 1, rtol=0, atol=1e-12),
                "Projection event probabilities must sum to one.")
        rows.append((c.PORTFOLIO_NAMES[action], scenario_means[action], conditional_change,
                     *exits, same, down, up))
    return probabilities, rows


def main():
    validate_market()
    feasible = validate_grid_and_actions()
    actions = np.flatnonzero(feasible[c.X0_INDEX])
    means, variances, gains, gain_variances, pairs = risk_return(actions)
    grid_units = money_units(c.WEALTH_GRID)
    up_units = money_units(c.UP_RETURNS)
    down_units = money_units(c.DOWN_RETURNS)
    gain, path, weekly_probability, path_probability = high_path(grid_units, up_units)
    probabilities, diagnostics = projection_diagnostics(
        grid_units, up_units, down_units, gains, gain_variances, actions)

    counts = feasible.sum(axis=1)
    unique_counts, frequencies = np.unique(counts, return_counts=True)
    total = int(counts.sum())
    require(total == np.count_nonzero(feasible) == unique_counts @ frequencies,
            "Independent feasibility counts disagree.")

    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    print(", ".join(f"{package} {version(package)}" for package in ("numpy", "matplotlib")))
    print("PASS: all 21 required configuration checks and numerical cross-checks.")
    print("\n| Stock | E[return] (%) | Var (decimal return squared) | SD (%) |")
    print("|---|---:|---:|---:|")
    for i, (mean, variance) in enumerate(zip(means, variances), 1):
        print(f"| S{i} | {mean * 100:.4f} | {variance:.9f} | {np.sqrt(variance) * 100:.4f} |")
    print("\n| Portfolio | Cost ($) | E[gain] ($) | Var ($²) | SD ($) |")
    print("|---|---:|---:|---:|---:|")
    for name, cost, mean, variance in zip(c.PORTFOLIO_NAMES, c.PORTFOLIO_COSTS, gains, gain_variances):
        print(f"| {name} | {cost} | {mean:.6f} | {variance:.9f} | {np.sqrt(variance):.6f} |")
    print("\nStrict higher-mean / higher-variance pairs:", ", ".join(f"{a} > {b}" for a, b in pairs))
    print("\nFeasible counts at every grid point:")
    for wealth, count in zip(c.WEALTH_GRID, counts):
        print(f"{wealth}: {count}", end="; " if wealth != c.WEALTH_GRID[-1] else "\n")
    for wealth in (40, 60, 70, 79):
        row = feasible[np.searchsorted(c.WEALTH_GRID, wealth)]
        names = ", ".join(name for name, allowed in zip(c.PORTFOLIO_NAMES, row) if allowed)
        print(f"Wealth {wealth}: {names}")
    for count, frequency in zip(unique_counts, frequencies):
        print(f"{frequency} states with {count} feasible actions.")
    print(f"Total feasible state-action pairs: {total}")

    print(f"\nAll-up witness: P4 from {c.X0}; gain = {gain:.3f} dollars per week.")
    print("| Week | Starting wealth | Raw wealth | Projected state |")
    print("|---:|---:|---:|---:|")
    for week, (wealth, raw, projected) in enumerate(path, 1):
        print(f"| {week} | {wealth / UNITS_PER_DOLLAR:g} | {raw / UNITS_PER_DOLLAR:.3f} | {projected} |")
    print(f"All-up weekly probability: {weekly_probability:.12g}")
    print(f"All-up path probability ({len(path)} weeks): {path_probability:.12g}")
    print(f"Scenarios: {probabilities.size}; total probability: {probabilities.sum():.16g}")
    print("\n| Portfolio | E[raw gain] ($) | E[projected change given continuation] ($) | P(Low) | P(High) | P(same) | P(lower) | P(higher) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, *values in diagnostics:
        print("| " + " | ".join([name, *(f"{value:.6f}" for value in values)]) + " |")



def validate_common_mdp():
    """Run six common MDP validation groups after the configuration checks."""
    import math
    import unittest

    import market_env as m

    exact = m.build_exact_model()
    market = m.enumerate_market()
    n, a = c.NUM_NONTERMINAL_STATES, c.NUM_ACTIONS
    selected = [(c.X0_INDEX, j) for j in range(4)] + [(0, 1), (n - 1, 4)]

    class EnvironmentTests(unittest.TestCase):
        def test_projection_and_feasibility(self):
            dollars = [39.99, 40, 60.60, 61, 79.999, 80, 80.01]
            np.testing.assert_array_equal(m.project_units(m.money_units(dollars)),
                                          [c.LOW_STATE, 0, 20, 21, 39, c.HIGH_STATE, c.HIGH_STATE])
            self.assertEqual(m.FEASIBLE.shape, (c.NUM_STATES, a))
            self.assertEqual(int(m.FEASIBLE.sum()), 150)
            self.assertEqual(m.feasible_actions(19), (0, 1, 2))
            self.assertEqual(m.feasible_actions(20), (0, 1, 2, 3))
            self.assertEqual(m.feasible_actions(29), (0, 1, 2, 3))
            self.assertEqual(m.feasible_actions(30), (0, 1, 2, 3, 4))
            for state in (c.LOW_STATE, c.HIGH_STATE):
                self.assertEqual(m.feasible_actions(state), ())
                with self.assertRaises(ValueError):
                    m.step(state, 0, None)
            with self.assertRaises(ValueError):
                m.step(0, 3, None)

        def test_market_distribution(self):
            up, returns, p = market
            self.assertEqual(up.shape, (1024, 10))
            self.assertEqual(np.unique(returns, axis=0).shape[0], 1024)
            self.assertTrue(np.all(p > 0))
            np.testing.assert_allclose(p.sum(), 1, atol=1e-12, rtol=0)
            np.testing.assert_allclose(p @ up, c.UP_PROBABILITIES, atol=1e-12, rtol=0)
            means, _, gains, variances, _ = risk_return(np.flatnonzero(m.FEASIBLE[c.X0_INDEX]))
            np.testing.assert_allclose(p @ returns, means, atol=1e-12, rtol=0)
            dollar_gains = returns @ c.PORTFOLIOS.T
            np.testing.assert_allclose(p @ dollar_gains, gains, atol=1e-12, rtol=0)
            np.testing.assert_allclose(p @ (dollar_gains - gains)**2, variances, atol=1e-12, rtol=0)

        def test_transition_and_reward_arrays(self):
            self.assertIs(exact, m.build_exact_model())
            self.assertEqual((c.LOW_STATE, c.HIGH_STATE), (n, n + 1))
            self.assertEqual(exact.P.shape, (n, a, c.NUM_STATES))
            self.assertEqual(exact.R.shape, (n, a))
            self.assertEqual(exact.P_continuing.shape, (n, a, n))
            mask = m.FEASIBLE[:n]
            self.assertTrue(mask.any(axis=1).all())
            self.assertTrue(np.all(exact.P >= 0))
            self.assertTrue(np.all(exact.P[~mask] == 0))
            self.assertTrue(np.all(exact.R[~mask] == 0))
            rows = exact.P.sum(axis=-1)
            np.testing.assert_allclose(rows[mask], 1, atol=1e-12, rtol=0)
            exits = exact.P[:, :, n:].sum(axis=-1)
            np.testing.assert_allclose(exact.P_continuing.sum(axis=-1), rows - exits, atol=1e-12, rtol=0)
            self.assertTrue(np.any((exits > 0) & (exact.P_continuing.sum(axis=-1) < 1)))
            self.assertTrue(np.all((exact.R[mask] > 0) & (exact.R[mask] < 1)))
            print(f"Exact P/R/continuing: {exact.P.shape}, {exact.R.shape}, {exact.P_continuing.shape}; "
                  f"max feasible row error={np.max(np.abs(rows[mask]-1)):.3g}", flush=True)

        def test_all_outcomes_for_selected_pairs(self):
            terminal_outcomes = 0
            for state, action in selected:
                trades = [m.trade_for_outcome(state, action, up) for up in market.up]
                direct_raw = c.WEALTH_GRID[state] + market.returns @ c.PORTFOLIOS[action]
                rewards = np.array([t.reward for t in trades])
                next_states = [t.next_state for t in trades]
                terminal_outcomes += sum(t.terminated for t in trades)
                np.testing.assert_allclose([t.raw_wealth for t in trades], direct_raw, atol=1e-12, rtol=0)
                np.testing.assert_allclose(rewards, 1 - np.exp(-c.ALPHA * direct_raw), atol=1e-14, rtol=0)
                np.testing.assert_allclose(market.probabilities @ rewards, exact.R[state, action],
                                           atol=1e-12, rtol=0)
                direct = np.bincount(next_states, weights=market.probabilities, minlength=c.NUM_STATES)
                np.testing.assert_allclose(direct, exact.P[state, action], atol=1e-12, rtol=0)
                # Exercise the sampler's binary outcome encoding for every joint outcome.
                class FixedDraw:
                    def __init__(self, up):
                        self.draw = np.where(up, 0., 1.)
                    def random(self, size):
                        return self.draw

                for up, trade in zip(market.up, trades):
                    self.assertEqual(m.step(state, action, FixedDraw(up)), trade)
            self.assertGreater(terminal_outcomes, 0)
            print(f"Outcome-level trades checked: {len(selected) * 1024}; terminal: {terminal_outcomes}", flush=True)

        def test_empirical_consistency(self):
            sample_size = 50_000
            rng = np.random.default_rng(2061)
            # Hoeffding + union bound over 3 groups of 42 probabilities and 3 rewards.
            bound = math.sqrt(math.log(2 * 3 * (c.NUM_STATES + 1) / .01) / (2 * sample_size))
            for state, action in [(0, 1), (20, 3), (39, 4)]:
                trades = [m.step(state, action, rng) for _ in range(sample_size)]
                observed = np.bincount([t.next_state for t in trades], minlength=c.NUM_STATES) / sample_size
                probability_error = np.max(np.abs(observed - exact.P[state, action]))
                reward_error = abs(np.mean([t.reward for t in trades]) - exact.R[state, action])
                # Bound the reward using the range from all-down and all-up.
                reward_range = m.trade_for_outcome(state, action, market.up[-1]).reward - m.trade_for_outcome(
                    state, action, market.up[0]).reward
                reward_bound = bound * reward_range
                self.assertLessEqual(probability_error, bound)
                self.assertLessEqual(reward_error, reward_bound)
                print(f"Sampling s={state} a={action} n={sample_size}: "
                      f"max probability error {probability_error:.8f} <= {bound:.8f}; "
                      f"reward error {reward_error:.8f} <= {reward_bound:.8f}", flush=True)

        def test_episodes(self):
            class ConstantDraw:
                def __init__(self, value):
                    self.value = value
                def random(self, size):
                    return np.full(size, self.value)

            def p1(state, rng):
                return 0

            def p4(state, rng):
                return 3

            def check_episode(episode, up):
                seen = []
                for state, action, reward in episode.records:
                    self.assertIn(action, m.feasible_actions(state))
                    trade = m.trade_for_outcome(state, action, np.full(c.NUM_STOCKS, up))
                    self.assertEqual(reward, trade.reward)
                    seen.append(trade)
                self.assertEqual(episode.weeks, len(seen))
                self.assertTrue(all(not trade.terminated for trade in seen[:-1]))
                self.assertTrue(seen[-1].terminated)
                self.assertEqual(seen[-1].next_state, episode.exit_state)
                self.assertGreater(seen[-1].reward, 0)
                self.assertEqual([t.next_state for t in seen[:-1]], [r[0] for r in episode.records[1:]])

            low = m.run_episode(n - 1, p1, ConstantDraw(1.))
            high = m.run_episode(c.X0_INDEX, p4, ConstantDraw(0.))
            self.assertEqual((low.exit_state, low.weeks), (c.LOW_STATE, 40))
            self.assertEqual((high.exit_state, high.weeks), (c.HIGH_STATE, 4))
            check_episode(low, False)
            check_episode(high, True)
            first = m.run_episode(20, p1, np.random.default_rng(41), first_action=3)
            second = m.run_episode(20, p1, np.random.default_rng(41), first_action=3)
            self.assertEqual(first, second)
            self.assertEqual(first.records[0][1], 3)
            with self.assertRaises(ValueError):
                m.run_episode(0, p1, None, first_action=3)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EnvironmentTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
    validate_common_mdp()
