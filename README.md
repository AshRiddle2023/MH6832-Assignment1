# MH6832 Assignment 1 · Portfolio optimization in a binomial market

This project compares value iteration, policy iteration and first-visit Monte Carlo control. The objective is to maximize expected cumulative discounted weekly utility until wealth exits the permitted interval. Monte Carlo uses exploring starts (ES) and two fixed epsilon-greedy runs.

## Setup

The tested environment is 64-bit Windows 10, CPython 3.11.17, NumPy 2.4.6 and Matplotlib 3.11.2. Python 3.11 is supported by both pinned releases. From the repository root, create a virtual environment and install the dependencies.

```sh
python -m venv .venv
```

On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Then run:

```sh
python -m pip install -r requirements.txt
```

On systems where the interpreter command is `python3`, use it to create the environment. If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` directly for the commands below. The plotting scripts use a non-interactive backend.

## Full reproduction

Run each command independently from the repository root. All use the same configuration and model. Task 2 recomputes VI for comparison, and Task 3 recomputes the PI benchmark. Each command writes its own files in `results/` and replaces previous outputs with the same names.

| Command | Outputs in `results/` |
|---|---|
| `python task1_value_iteration.py` | Figure 1 `value_iteration.pdf` and `.png`, plus `task1_vi_history.csv`, `task1_vi_policy.csv`, `task1_vi_action_values.csv` and `task1_vi_metrics.json` |
| `python task2_policy_iteration.py` | Figure 2 `policy_iteration.pdf` and `.png`, Table 1 `table1_policy_choices.csv` and `.tex`, plus `task2_pi_history.csv`, `task2_pi_policy.csv`, `task2_pi_policy_history.csv`, `task2_pi_action_values.csv`, `task2_pi_metrics.json` and `task2_pi_benchmark.npz` |
| `python task3_monte_carlo.py` | Figure 3 `exploration_sensitivity.pdf` and `.png`, Table 2 `table2_exit_outcomes.csv` and `.tex`, plus `task3_mc_history.csv`, `task3_mc_checkpoints.npz`, `task3_mc_final_policies.csv`, `task3_mc_action_values.csv`, `task3_mc_metrics.json` and `task3_fresh_test_episodes.csv` |

**Task 3 runtime.** The official run trains for 50,000 complete episodes per method (150,000 total) and tests two frozen policies for 10,000 fresh episodes each. Training sampled 5,500,381,867 trading weeks. The recorded full runtime was about 8,332 seconds (2.31 hours), including interruption-related wall time. Hardware and system activity affect runtime. Some learned policies retain high wealth without crossing the upper exit, allowing the model to accumulate utility for many weeks before exit. The default command retains the full budget and runs each episode to its actual exit.

## Quick and archived verification

```sh
python test_environment.py
python test_monte_carlo.py
python -B verify_results.py
python -B verify_results.py --regenerate verified_outputs
```

The first two commands check the MDP, first-visit updates, exploration, sampled and exact dynamics, and seeded short training. They leave official files intact. The third uses existing archives to recompute the PI benchmark, independently value all 18 frozen checkpoint policies and recalculate Table 2. It writes `results/final_verified_mc_checkpoints.csv` and `results/final_verified_metrics.json`. The fourth also exports Figure 3 (PDF/PNG) and Table 2 (CSV/TeX) into a **new** directory named `verified_outputs`. A pixel-level rendering difference is reported separately from numerical checks because fonts and rendering libraries can vary across platforms.

Quick tests use small budgets. Archive verification uses previously recorded training snapshots and fresh-test records. Full Task 3 reproduction requires the full training command above.

## Configuration

Ten stocks yield 1,024 joint weekly outcomes. Wealth uses the unit-dollar grid 40–79, with \(L=40, x_0=60, H=80\). Five fixed-dollar portfolios give 150 feasible state-action pairs. Utility and weekly discount parameters are \(\alpha=0.02\) and \(\gamma=0.95\).

VI starts from zero and stops at an all-state update tolerance of `1e-10`. PI starts with P1 everywhere, solves each policy value directly, and retains the current action within `1e-12` of the maximum. The evaluation residual threshold is `1e-12` and the VI–PI comparison threshold is `1e-8`.

MC starts with zero Q and visit counts, breaking exact ties by the lowest feasible action index. ES draws uniformly from all 150 feasible initial pairs. The fixed rates 0.05 and 0.20 start from wealth 60. Training seeds in ES, 0.05, 0.20 order are 2027, 2028 and 2029. Checkpoints are 100, 500, 1,000, 5,000, 10,000 and 50,000 episodes. At each checkpoint, the frozen policy is valued under the known law from 60, retaining the specified epsilon for stochastic policies. Fresh testing starts at the same initial wealth and uses the first and second children of `SeedSequence(2030).spawn(2)` for ES and epsilon 0.05. The five-policy pilot uses seed 2026 with spawned streams and 1,000 episodes per policy.

## Key results

| Method | Value at initial wealth | Result |
|---|---:|---|
| VI | 14.825758012408826 | 446 sweeps, P4 |
| PI | 14.825758014202886 | 3 improvements, P4 |
| ES | 14.7052196471 | Final gap 0.120538 |
| Epsilon 0.05 | 14.6388104025 | Final gap 0.186948 |
| Epsilon 0.20 | 14.4336655575 | Final gap 0.392092 |

VI and PI agree on all 40 actions. The largest value difference is \(1.81568\times10^{-9}\).

| Fresh-test policy | Low fraction | High fraction | Mean weeks |
|---|---:|---:|---:|
| Final ES greedy | 1.0000 | 0.0000 | 126,318.58 |
| Final epsilon 0.05 | 0.0634 | 0.9366 | 3,174.57 |

## Repository map

```text
config.py                       Market and experiment settings
market_env.py                   Exact and sampling MDP
task1_value_iteration.py        Value iteration
task2_policy_iteration.py       Policy iteration and exact policy evaluation
task3_monte_carlo.py             First-visit learning, scoring and fresh testing
pilot_experiment.py             Five-policy pilot
test_environment.py             Configuration and MDP checks
test_monte_carlo.py              Learning, sampling and isolation checks
verify_results.py               Archived numerical verification and export
results/                        Official figures, tables and numerical archives
SUPPLEMENTARY.md                Extended experimental evidence
```

[Figure 1](results/value_iteration.pdf) · [Figure 2](results/policy_iteration.pdf) · [Table 1](results/table1_policy_choices.csv) · [Figure 3](results/exploration_sensitivity.pdf) · [Table 2](results/table2_exit_outcomes.csv) · [PI benchmark](results/task2_pi_benchmark.npz) · [MC snapshots](results/task3_mc_checkpoints.npz) · [Checkpoint audit](results/final_verified_mc_checkpoints.csv).

[Supplementary material](SUPPLEMENTARY.md) documents diagnostics supporting the separate two-page report.
