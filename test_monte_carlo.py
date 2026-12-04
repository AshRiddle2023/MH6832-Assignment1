"""Algorithm checks for Task 3 using separate test-only seeds."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

import config as c
import market_env as market
import task3_monte_carlo as mc


class MonteCarloTests(unittest.TestCase):
    def test_discounted_returns(self):
        g = c.GAMMA
        np.testing.assert_allclose(mc.discounted_returns([(0, 0, 1.), (0, 1, 2.), (0, 0, 4.)]),
                                   [1+2*g+4*g*g, 2+4*g, 4.], atol=1e-14, rtol=0)

    def test_first_visit(self):
        q, n, greedy = mc.initialize()
        g = c.GAMMA
        mc.learn_episode([(0, 0, 1.), (1, 1, 2.), (0, 0, 4.)], q, n, greedy)
        self.assertEqual((n[0, 0], n[1, 1], n.sum()), (1, 1, 2))
        self.assertAlmostEqual(q[0, 0], 1+2*g+4*g*g)
        self.assertAlmostEqual(q[1, 1], 2+4*g)

    def test_incremental_mean(self):
        q, n, greedy = mc.initialize()
        for value in (1., 3., 0.5, 2.):
            mc.learn_episode([(0, 1, value)], q, n, greedy)
        self.assertEqual(n[0, 1], 4)
        self.assertAlmostEqual(q[0, 1], np.mean([1., 3., 0.5, 2.]))

    def test_initialization(self):
        q, n, greedy = mc.initialize()
        q2, n2, greedy2 = mc.initialize()
        self.assertTrue(np.all(q == 0) and np.all(n == 0) and np.all(greedy == 0))
        self.assertTrue(mc.MASK[mc.STATES, greedy].all())
        for left, right in zip((q, n, greedy), (q2, n2, greedy2)):
            self.assertFalse(np.shares_memory(left, right))

    def test_exploring_starts(self):
        self.assertEqual(len(mc.PAIRS), 150)
        self.assertEqual(set(mc.PAIRS), set(map(tuple, np.argwhere(mc.MASK))))
        rng = np.random.default_rng(5400)
        draws = np.zeros_like(mc.MASK, dtype=int)
        for _ in range(60_000):
            draws[mc.sample_start(rng)] += 1
        expected = 60_000 / 150
        self.assertTrue(np.all(draws[~mc.MASK] == 0))
        self.assertLess(np.max(abs(draws[mc.MASK]-expected)), 6*np.sqrt(expected*(1-1/150)))
        _, _, greedy = mc.initialize()
        episode = market.run_episode(c.X0_INDEX, mc.action_selector(greedy, 0.), rng, first_action=3)
        self.assertEqual(episode.records[0][1], 3)
        self.assertTrue(all(action == 0 for _, action, _ in episode.records[1:]))

    def test_epsilon_probabilities_and_sampling(self):
        _, _, greedy = mc.initialize()
        greedy[c.X0_INDEX] = 3
        rng = np.random.default_rng(5401)
        for epsilon, p4 in zip(c.EPSILON_VALUES, (.9625, .85)):
            matrix = mc.policy_matrix(greedy, epsilon)
            np.testing.assert_allclose(matrix.sum(axis=1), 1., rtol=0, atol=1e-14)
            self.assertTrue(np.all(matrix[~mc.MASK] == 0))
            self.assertAlmostEqual(matrix[c.X0_INDEX, 3], p4)
            select = mc.action_selector(greedy, epsilon)
            for state in (0, c.X0_INDEX, 30):
                actions = mc.ACTIONS[state]
                for action in actions:
                    expect = epsilon/len(actions)+(1-epsilon)*(action == greedy[state])
                    self.assertAlmostEqual(matrix[state, action], expect)
                n = 25_000
                counts = np.bincount([select(state, rng) for _ in range(n)], minlength=c.NUM_ACTIONS)
                self.assertTrue(np.all(counts[~mc.MASK[state]] == 0))
                p = matrix[state, list(actions)]
                self.assertTrue(np.all(np.abs(counts[list(actions)]-n*p) <= 6*np.sqrt(n*p*(1-p))))

    def test_policy_changes_only_after_episode(self):
        q, n, greedy = mc.initialize()
        select = mc.action_selector(greedy, 0.)
        self.assertEqual(select(0, None), 0)
        records = [(0, 1, 2.), (0, 0, 0.1)]
        self.assertEqual(select(0, None), 0)
        mc.learn_episode(records, q, n, greedy)
        self.assertEqual(select(0, None), 1)
        self.assertTrue(np.all(greedy[1:] == 0))
        self.assertEqual(n.sum(), 2)

    def test_exit_trade(self):
        class AllDown:
            def random(self, size):
                return np.ones(size)

        def policy(state, rng):
            self.assertEqual(state, 0)
            return 0

        episode = market.run_episode(0, policy, AllDown())
        self.assertEqual((episode.exit_state, episode.weeks), (c.LOW_STATE, 1))
        self.assertTrue(mc.MASK[episode.records[0][:2]])
        self.assertGreater(episode.records[-1][2], 0.)
        self.assertEqual(mc.discounted_returns(episode.records), [episode.records[0][2]])

    def test_exact_evaluation(self):
        pi = mc.run_policy_iteration()
        np.testing.assert_array_equal(mc.evaluate_policy(pi.policy)[0], pi.values)
        np.testing.assert_array_equal(mc.evaluate_policy(mc.policy_matrix(pi.policy, 0.))[0], pi.values)
        scored = []
        for method in mc.METHODS:
            q, n, _ = mc.initialize()
            row, probabilities = mc.score(method, mc.Snapshot(10, q, n, pi.policy, 10, 1, 1.), pi)
            self.assertEqual(row["gap"], pi.values[c.X0_INDEX]-row["value_x0"])
            self.assertAlmostEqual(row["value_x0"], mc.evaluate_policy(probabilities)[0][c.X0_INDEX])
            scored.append(row["value_x0"])
        self.assertEqual(scored[0], pi.values[c.X0_INDEX])
        self.assertEqual(len(set(scored)), 3)

    def test_no_information_leakage_and_reproducibility(self):
        pi = mc.run_policy_iteration()
        for i, method in enumerate(mc.METHODS):
            method = replace(method, seed=5410+i)
            # Reject any call into the exact evaluator or model during training.
            with patch.object(mc, "evaluate_policy", side_effect=AssertionError), \
                 patch.object(mc, "run_policy_iteration", side_effect=AssertionError), \
                 patch.object(market, "build_exact_model", side_effect=AssertionError):
                plain = mc.train(method, 25, ())
                saved = mc.train(method, 25, (10, 25))
                repeated = mc.train(method, 25, (10, 25))
            for left, right in ((plain, saved), (saved, repeated)):
                for attr in ("q", "counts", "greedy"):
                    np.testing.assert_array_equal(getattr(left.final, attr), getattr(right.final, attr))
                np.testing.assert_array_equal(left.start_counts, right.start_counts)
                self.assertEqual((left.final.weeks, left.final.max_weeks, left.low_exits, left.high_exits),
                                 (right.final.weeks, right.final.max_weeks, right.low_exits, right.high_exits))
            before = saved.final.q.copy()
            for start, end in zip(saved.snapshots, repeated.snapshots):
                first = mc.score(method, start, pi)[0]
                second = mc.score(method, end, pi)[0]
                self.assertEqual(first["value_x0"], second["value_x0"])
            np.testing.assert_array_equal(saved.final.q, before)



    def test_batched_es_matches_shared_simulator_and_rng(self):
        plain = np.random.default_rng(5430)
        batched = np.random.default_rng(5430)
        _, _, greedy = mc.initialize()
        for _ in range(30):
            initial, first = mc.sample_start(plain)
            self.assertEqual((initial, first), mc.sample_start(batched))
            expected = market.run_episode(initial, mc.action_selector(greedy, 0.), plain, first_action=first)
            actual = mc.sampled_greedy_episode(initial, first, greedy, batched, batch_size=13)
            self.assertEqual(expected, actual)
            self.assertEqual(plain.bit_generator.state, batched.bit_generator.state)



if __name__ == "__main__":
    unittest.main(verbosity=2)
