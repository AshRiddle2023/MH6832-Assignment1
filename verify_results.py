"""Verify archived assignment results without replaying full Monte Carlo training."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import config as c
import market_env as env
import task1_value_iteration as vi
import task2_policy_iteration as pi
import task3_monte_carlo as mc

ROOT = Path(__file__).resolve().parent / "results"
ATOL = 1e-12


def close(a, b, tol=ATOL):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def metadata(filename):
    return json.loads((ROOT / filename).read_text(encoding="utf-8"))


def check_tex(filename, data):
    source = (ROOT / filename).read_text(encoding="utf-8")
    for tokens in data:
        assert any(all(token in field for token, field in zip(tokens, line.split(" & ")))
                   and len(tokens) == len(line.split(" & ")) for line in source.splitlines()), tokens


def audit_dp(model):
    v, p = vi.run_value_iteration(), pi.run_policy_iteration()
    checks = vi.validate_result(v, model)
    checks.update(pi.validate(p, model))
    delta = np.abs(v.values-p.values)
    assert delta.max() <= c.COMPARISON_TOLERANCE
    np.testing.assert_array_equal(v.policy, p.policy)
    vh, ph = rows("task1_vi_history.csv"), rows("task2_pi_history.csv")
    assert [int(r["sweep"]) for r in vh] == list(range(v.sweeps+1))
    assert vh[0]["max_update_difference"] == ""
    close([float(r["value_x0"]) for r in vh], [r[1] for r in v.history])
    close([float(r["max_update_difference"]) for r in vh[1:]], [r[2] for r in v.history[1:]])
    assert [int(r["round"]) for r in ph] == list(range(len(p.rounds)))
    for k, r in enumerate(ph):
        close([float(r["value_x0"]), float(r["evaluation_residual"])],
              [p.rounds[k].values[c.X0_INDEX], p.rounds[k].evaluation_residual])
        assert int(r["changed_next"]) == p.rounds[k].changed
    for file, val, pol, value_field, name_field in [
        ("task1_vi_policy.csv", v.values, v.policy, "value", "portfolio"),
        ("task2_pi_policy.csv", p.values, p.policy, "pi_value", "pi_portfolio"),
    ]:
        data = rows(file)
        close([float(r[value_field]) for r in data], val)
        assert [r[name_field] for r in data] == [c.PORTFOLIO_NAMES[a] for a in pol]
    for file, q in [("task1_vi_action_values.csv", v.action_values),
                    ("task2_pi_action_values.csv", p.action_values)]:
        data = rows(file)
        assert len(data) == q.size
        for r in data:
            s, a = int(r["state_index"]), int(r["action_index"])
            assert (r["feasible"] == "True") == bool(mc.MASK[s, a])
            if mc.MASK[s, a]:
                close(float(r["q"]), q[s, a])
            else:
                assert r["q"] == ""
    with np.load(ROOT / "task2_pi_benchmark.npz", allow_pickle=False) as data:
        close(data["value"], p.values)
        np.testing.assert_array_equal(data["policy"], p.policy)
        np.testing.assert_array_equal(data["wealth_grid"], c.WEALTH_GRID)
        np.testing.assert_array_equal(data["action_names"], c.PORTFOLIO_NAMES)
    for r in rows("task2_pi_policy_history.csv"):
        s = int(r["state_index"])
        assert [r[f"round_{k}"] for k in range(len(p.rounds))] == [
            c.PORTFOLIO_NAMES[x.policy[s]] for x in p.rounds]
    table = rows("table1_policy_choices.csv")
    for row in table:
        s = list(c.WEALTH_GRID).index(int(row["Wealth"]))
        assert list(row.values())[1:] == [c.PORTFOLIO_NAMES[p.rounds[j].policy[s]] for j in (0, 1, -1)]
    check_tex("table1_policy_choices.tex", [tuple(r.values()) for r in table])
    vm, pm = metadata("task1_vi_metrics.json"), metadata("task2_pi_metrics.json")
    assert vm["sweeps"] == v.sweeps and pm["policy_evaluations"] == len(p.rounds)
    close([vm["value_x0"], vm["stopping_difference"], vm["bellman_residual"],
           pm["v_star_x0"], pm["optimality_residual"], pm["comparison"]["max_abs_difference"]],
          [v.values[c.X0_INDEX], v.stopping_difference, v.residual,
           p.values[c.X0_INDEX], p.optimality_residual, delta.max()])
    return v, p, {
        "vi": {"sweeps": v.sweeps, "x0": float(v.values[c.X0_INDEX]),
               "stop": v.stopping_difference, "residual": v.residual,
               "seconds": v.runtime_seconds},
        "pi": {"evaluations": len(p.rounds), "improvements": len(p.rounds)-1,
               "x0": float(p.values[c.X0_INDEX]), "residual": p.optimality_residual,
               "seconds": p.runtime_seconds},
        "max_difference": float(delta.max()), "matching_actions": len(c.WEALTH_GRID),
        "checks": checks,
    }


def probabilities(greedy, epsilon):
    matrix = np.zeros(mc.MASK.shape)
    for s in range(len(greedy)):
        feasible = env.feasible_actions(s)
        assert greedy[s] in feasible
        for a in feasible:
            matrix[s, a] = epsilon / len(feasible) + (1-epsilon) * (a == greedy[s])
    close(matrix.sum(axis=1), 1)
    return matrix


def audit_checkpoints(model, optimum):
    archived = rows("task3_mc_history.csv")
    recorded = metadata("task3_mc_metrics.json")
    close(recorded["benchmark_x0"], optimum.values[c.X0_INDEX])
    verified, matrices, runs = [], [], []
    with np.load(ROOT / "task3_mc_checkpoints.npz", allow_pickle=False) as data:
        assert len(archived) == 18
        np.testing.assert_array_equal(data["episodes"], c.MC_CHECKPOINTS)
        np.testing.assert_array_equal(data["method_names"], [m.name for m in mc.METHODS])
        np.testing.assert_array_equal(data["action_names"], c.PORTFOLIO_NAMES)
        np.testing.assert_array_equal(data["wealth_grid"], c.WEALTH_GRID)
        starts = data["es_start_counts"]
        assert starts.sum() == c.MC_EPISODES and np.all(starts[mc.MASK] > 0)
        assert np.all(starts[~mc.MASK] == 0)
        for i, method in enumerate(mc.METHODS):
            method_matrices, snapshots = [], []
            for j, n in enumerate(c.MC_CHECKPOINTS):
                row = archived[i*len(c.MC_CHECKPOINTS)+j]
                q, counts, greedy = (data[key][i, j] for key in ("q", "counts", "greedy"))
                matrix = probabilities(greedy, method.epsilon)
                close(matrix, data["probabilities"][i, j])
                assert np.isfinite(q).all() and np.all((counts >= 0) & (counts <= n))
                assert not counts[~mc.MASK].any() and not q[counts == 0].any()
                if snapshots:
                    assert np.all(counts >= snapshots[-1].counts)
                expected = np.where(mc.MASK, q, -np.inf).argmax(axis=1)
                np.testing.assert_array_equal(expected, greedy)
                value, residual = pi.evaluate_policy(matrix, model)
                x0 = float(value[c.X0_INDEX])
                gap = float(optimum.values[c.X0_INDEX]-x0)
                assert gap >= -ATOL
                close([x0, gap], [float(row["value_x0"]), float(row["gap"])])
                name = c.PORTFOLIO_NAMES[greedy[c.X0_INDEX]]
                coverage = int(np.count_nonzero(counts))
                agreement = int(np.count_nonzero(greedy == optimum.policy))
                assert (row["method"], int(row["episode"]), row["greedy_x0"],
                        int(row["seed"]), float(row["epsilon"])) == (
                            method.name, n, name, method.seed, method.epsilon)
                assert tuple(map(int, [row["pairs_visited"], row["matches_pi"], row["first_visit_updates"],
                                      row["states_visited"]])) == (
                    coverage, agreement, counts.sum(), np.count_nonzero(counts.any(axis=1)))
                verified.append(dict(method=method.name, episode=n, epsilon=method.epsilon,
                                     seed=method.seed, value_x0=x0, gap=gap, greedy_x0=name,
                                     pairs_visited=coverage, states_visited=int(counts.any(axis=1).sum()),
                                     first_visit_updates=int(counts.sum()), matches_pi=agreement,
                                     evaluation_residual=residual))
                snapshots.append(mc.Snapshot(n, q, counts, greedy, int(row["weeks"]), int(row["max_weeks"]),
                                             float(row["training_seconds"])))
                method_matrices.append(matrix)
            final = recorded["final_training"][i]
            close([final["value_x0"], final["gap"]], [x0, gap])
            assert (final["greedy_x0"], final["pairs_visited"], final["matches_pi"], final["weeks"]) == (
                name, coverage, agreement, snapshots[-1].weeks)
            matrices.append(method_matrices)
            runs.append(mc.Training(snapshots, snapshots[-1], starts if i == 0 else np.zeros_like(starts),
                                    final["training_low"], final["training_high"], final["training_length_sd"]))
    aliases = ("es", "epsilon_005", "epsilon_020")
    for s, row in enumerate(rows("task3_mc_final_policies.csv")):
        assert int(row["wealth"]) == c.WEALTH_GRID[s]
        assert row["pi"] == c.PORTFOLIO_NAMES[optimum.policy[s]]
        for alias, run in zip(aliases, runs):
            a = run.final.greedy[s]
            assert row[alias] == c.PORTFOLIO_NAMES[a]
            close(float(row[alias+"_pi_q_loss"]), optimum.action_values[s, optimum.policy[s]] -
                  optimum.action_values[s, a])
    for row in rows("task3_mc_action_values.csv"):
        i = next(i for i, m in enumerate(mc.METHODS) if m.name == row["method"])
        s = list(c.WEALTH_GRID).index(int(row["wealth"]))
        a = c.PORTFOLIO_NAMES.index(row["portfolio"])
        if mc.MASK[s, a]:
            close(float(row["estimated_q"]), runs[i].final.q[s, a])
            assert int(row["first_visit_count"]) == runs[i].final.counts[s, a]
        else:
            assert row["estimated_q"] == row["first_visit_count"] == ""
    return verified, matrices, runs


def audit_fresh(model, matrices):
    raw = rows("task3_fresh_test_episodes.csv")
    official = rows("table2_exit_outcomes.csv")
    recorded = metadata("task3_mc_metrics.json")
    assert recorded["test_base_seed"] == c.TEST_SEED
    assert len(raw) == 2*c.TEST_EPISODES
    stats, records = [], []
    seeds = np.random.SeedSequence(c.TEST_SEED).spawn(2)
    for i, method in enumerate(mc.METHODS[:2]):
        group = [r for r in raw if r["method"] == method.name]
        assert [int(r["episode"]) for r in group] == list(range(1, c.TEST_EPISODES+1))
        assert all(r["exit"] in {"Low", "High"} for r in group)
        length = np.array([int(r["weeks"]) for r in group])
        assert (length > 0).all()
        low = sum(r["exit"] == "Low" for r in group)
        n = len(group)
        stat = dict(method=method.name, episodes=n, low=low, high=n-low,
                    low_fraction=low/n, high_fraction=1-low/n, mean_weeks=float(length.mean()),
                    mean_se=float(length.std(ddof=1)/np.sqrt(n)), high_se=float(np.sqrt((low/n)*(1-low/n)/n)))
        old = recorded["fresh_tests"][i]
        assert old["seed_spawn_key"] == list(seeds[i].spawn_key)
        for key in ("episodes", "low", "high", "low_fraction", "high_fraction", "mean_weeks"):
            close(stat[key], old[key])
        close([float(official[i][k]) for k in list(official[i])[1:]],
              [stat[k] for k in ("low_fraction", "high_fraction", "mean_weeks")])
        full = (matrices[i][-1][:, :, None] * model.P).sum(axis=1)
        nstate = c.NUM_NONTERMINAL_STATES
        system = np.eye(nstate)-full[:, :nstate]
        rhs = np.stack([np.ones(nstate), full[:, c.LOW_STATE], full[:, c.HIGH_STATE]], axis=1)
        solved = np.linalg.solve(system, rhs)
        residual = float(np.max(np.abs(system @ solved-rhs)))
        close(solved[:, 1:].sum(axis=1), 1, tol=1e-9)
        exact = dict(zip(("mean_weeks", "low_fraction", "high_fraction"), map(float, solved[c.X0_INDEX])))
        close(list(exact.values()), [old["exact_exits"][key] for key in exact], tol=1e-7)
        reached, frontier = set(), {c.X0_INDEX}
        while frontier:
            s = frontier.pop()
            if s not in reached:
                reached.add(s)
                frontier.update(set(np.flatnonzero(full[s, :nstate]))-reached)
        possible_high = any(full[s, c.HIGH_STATE] > 0 for s in reached)
        stats.append({**stat, "exact": exact, "residual": residual, "condition": float(np.linalg.cond(system)),
                      "reachable_wealth": [int(c.WEALTH_GRID[s]) for s in sorted(reached)],
                      "structural_high_possible": possible_high,
                      "high_step_at_79": float(full[-1, c.HIGH_STATE])})
        records.extend((r["method"], int(r["episode"]), r["exit"], int(r["weeks"])) for r in group)
    assert not stats[0]["structural_high_possible"] and stats[1]["structural_high_possible"]
    check_tex("table2_exit_outcomes.tex", [("", f"{r['low_fraction']:.4f}", f"{r['high_fraction']:.4f}",
                                          f"{r['mean_weeks']:.2f}") for r in stats])
    return stats, records


def audit_sampling(final_greedy, optimum):
    lengths = []
    for state, action, batch, seed, greedy in [
        (0, 1, 2, 6201, np.zeros(c.NUM_NONTERMINAL_STATES, dtype=int)),
        (39, 3, 7, 6202, np.zeros(c.NUM_NONTERMINAL_STATES, dtype=int)),
        (38, 0, 17, 6203, np.zeros(c.NUM_NONTERMINAL_STATES, dtype=int)),
        (c.X0_INDEX, int(final_greedy[c.X0_INDEX]), 2048, 6204, final_greedy),
    ]:
        a, b = np.random.default_rng(seed), np.random.default_rng(seed)
        expected = env.run_episode(state, mc.action_selector(greedy, 0.), a, first_action=action)
        actual = mc.sampled_greedy_episode(state, action, greedy, b, batch_size=batch)
        assert expected == actual and a.bit_generator.state == b.bit_generator.state
        lengths.append(actual.weeks)
        qa, na, ga = mc.initialize()
        qb, nb, gb = mc.initialize()
        mc.learn_episode(expected.records, qa, na, ga)
        mc.learn_episode(actual.records, qb, nb, gb)
        np.testing.assert_array_equal(qa, qb)
        np.testing.assert_array_equal(na, nb)
        np.testing.assert_array_equal(ga, gb)
        g = mc.discounted_returns(actual.records)
        assert np.isfinite(g).all() and max(g) <= 1/(1-c.GAMMA)
    assert max(lengths) > 2048
    for i, method in enumerate(mc.METHODS):
        test = mc.Method(method.name, method.epsilon, 6210+i)
        plain = mc.train(test, 25, (10, 25))
        scored = mc.train(test, 25, (10, 25), on_checkpoint=lambda m, s: mc.score(m, s, optimum))
        for x, y in zip(plain.snapshots, scored.snapshots):
            for key in ("q", "counts", "greedy"):
                np.testing.assert_array_equal(getattr(x, key), getattr(y, key))
            assert (x.weeks, x.max_weeks) == (y.weeks, y.max_weeks)
        np.testing.assert_array_equal(plain.start_counts, scored.start_counts)
        assert (plain.low_exits, plain.high_exits) == (scored.low_exits, scored.high_exits)
    return {"seeded_episode_lengths": lengths, "batch_sizes": [2, 7, 17, 2048],
            "callback_isolation_methods": 3, "episodes_per_smoke_run": 25}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", type=Path, help="Copy regenerated Figure 3 and Table 2 into a new directory.")
    args = parser.parse_args()
    model = env.build_exact_model()
    _, optimum, dp = audit_dp(model)
    verified, matrices, runs = audit_checkpoints(model, optimum)
    fresh, records = audit_fresh(model, matrices)
    sampling = audit_sampling(runs[0].final.greedy, optimum)
    x0 = c.X0_INDEX
    benchmark = float(optimum.values[x0])
    costs = []
    for i, run in enumerate(runs):
        deterministic = float(pi.evaluate_policy(run.final.greedy, model)[0][x0])
        stochastic = verified[(i+1)*len(c.MC_CHECKPOINTS)-1]["value_x0"]
        costs.append({"method": mc.METHODS[i].name, "deterministic_value": deterministic,
                      "greedy_loss": benchmark-deterministic, "retained_exploration_loss": deterministic-stochastic,
                      "gap_pct": 100*(benchmark-stochastic)/benchmark, "weeks": run.final.weeks})
    report = {"dp": dp, "sampling": sampling, "fresh": fresh, "exploration": costs,
              "total_training_weeks": sum(r.final.weeks for r in runs),
              "weeks_ratios_es_to_epsilon": [runs[0].final.weeks/r.final.weeks for r in runs[1:]]}
    # Recreate the original archived presentation using the same renderer in scratch space.
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        with patch.object(mc, "RESULTS", dest):
            mc.save_results(runs, [{**r, "gap": float(r["gap"])} for r in rows("task3_mc_history.csv")],
                            matrices, optimum, records, fresh)
        import matplotlib.image as mpimg
        identical_pixels = np.array_equal(mpimg.imread(dest/"exploration_sensitivity.png"),
                                          mpimg.imread(ROOT/"exploration_sensitivity.png"))
        report["figure3_png_pixel_match"] = identical_pixels
        if not identical_pixels:
            print("Note: regenerated PNG differs at the pixel level. Numerical checks still apply.")
        for name in ("table2_exit_outcomes.csv", "table2_exit_outcomes.tex"):
            with (dest/name).open(encoding="utf-8") as recreated, (ROOT/name).open(encoding="utf-8") as saved:
                if name.endswith(".csv"):
                    for a, b in zip(csv.reader(recreated), csv.reader(saved), strict=True):
                        assert a[0] == b[0]
                        if a[0] == "Policy":
                            assert a == b
                        else:
                            close(list(map(float, a[1:])), list(map(float, b[1:])))
                else:
                    assert recreated.read() == saved.read()
        if args.regenerate:
            args.regenerate.mkdir(parents=True, exist_ok=False)
            for name in ("exploration_sensitivity.pdf", "exploration_sensitivity.png",
                         "table2_exit_outcomes.csv", "table2_exit_outcomes.tex"):
                (args.regenerate/name).write_bytes((dest/name).read_bytes())
    vi.write_csv(ROOT/"final_verified_mc_checkpoints.csv", tuple(verified[0]),
                 [r.values() for r in verified])
    payload = json.dumps(report, indent=2, allow_nan=False)
    (ROOT/"final_verified_metrics.json").write_text(payload+"\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
