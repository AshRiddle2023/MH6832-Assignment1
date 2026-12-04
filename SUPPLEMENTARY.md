# Supplementary experimental evidence

## Market and portfolios

Weekly binomial returns are independent across stocks and weeks. All initial prices are 100. Wealth starts at 60, uses the unit-dollar grid from 40 to 79, and exits below 40 or at least 80. We use CARA utility with alpha 0.02 and a weekly discount factor of 0.95.

| Stock | Up (%) | Down (%) | P(up) | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | 2 | -1.5 | .54 | 4 | 4 | 0 | 0 | 7 |
| S2 | 2.5 | -2 | .55 | 4 | 4 | 0 | 0 | 7 |
| S3 | 3 | -2.5 | .56 | 4 | 4 | 0 | 0 | 7 |
| S4 | 4 | -3 | .51 | 2 | 4 | 2 | 0 | 7 |
| S5 | 4.5 | -3.5 | .53 | 2 | 4 | 2 | 0 | 7 |
| S6 | 5 | -4 | .57 | 2 | 4 | 4 | 5 | 7 |
| S7 | 6 | -5 | .58 | 2 | 4 | 4 | 5 | 7 |
| S8 | 8 | -7 | .59 | 0 | 4 | 8 | 10 | 7 |
| S9 | 10 | -9 | .60 | 0 | 4 | 10 | 20 | 7 |
| S10 | 12 | -11 | .61 | 0 | 4 | 10 | 20 | 7 |

| Portfolio | Cost ($) | Mean weekly gain ($) | Variance ($²) | SD ($) |
|---|---:|---:|---:|---:|
| P1 | 20 | 0.134200 | 0.055819880 | 0.236262 |
| P2 | 40 | 0.501800 | 0.575905880 | 0.758885 |
| P3 | 40 | 0.817600 | 2.563427920 | 1.601071 |
| P4 | 60 | 1.396500 | 9.167160750 | 3.027732 |
| P5 | 70 | 0.878150 | 1.763711757 | 1.328048 |

Under independence, gain variance is the sum of each stock's return variance weighted by squared holdings. The budget constraint gives 3 actions at 40–59, 4 at 60–69 and 5 at 70–79, for 150 feasible pairs. With P4 and four all-up weeks, projected wealth follows 60 → 65 → 70 → 75 → High. The final raw wealth is 80.75 and the path probability is about \(1.061\times10^{-10}\).

## Projection and pilot

At wealth 60, P1–P4 have expected projected changes of −0.310255, 0.012286, 0.308245 and 0.879728 dollars, respectively. None exits in one week from 60, so conditional and unconditional changes coincide here. P1 has positive raw mean but an all-up gain of only $0.69. Its projected wealth cannot rise on the unit grid.

Each pilot policy ran for 1,000 episodes from 60. Maximum exposure selects the largest feasible investment cost, breaking ties by lowest index. Uniform random samples feasible actions equally.

| Policy | Mean weeks | Median | P95 | Maximum | Low / High |
|---|---:|---:|---:|---:|---:|
| Always P1 | 67.77 | 67 | 90.00 | 115 | 1.000 / 0.000 |
| Always P2 | 616.31 | 474.5 | 1604.40 | 3517 | 0.312 / 0.688 |
| Always P3 | 65.00 | 56 | 146.10 | 316 | 0.002 / 0.998 |
| Maximum exposure | 106.17 | 44.5 | 418.30 | 1221 | 0.103 / 0.897 |
| Uniform random | 126.80 | 87 | 369.05 | 1028 | 0.208 / 0.792 |

The pilot showed sufficiently varied exit behavior at manageable cost and supported keeping the configuration. Learned policies later produced much longer episodes. [Pilot statistics](results/pilot_summary.csv) · [Episode-length curves](results/pilot_episode_lengths.png) · [Exit fractions](results/pilot_exit_fractions.png).

## Dynamic programming diagnostics

VI reached the stopping threshold at sweep 446 with an update difference of \(9.55822\times10^{-11}\) and residual of \(9.08038\times10^{-11}\). The stopping-based and residual-based error bounds are \(1.81606\times10^{-9}\) and \(1.81608\times10^{-9}\). PI used four solves, with evaluation residuals of \(3.55\times10^{-15}\) in rounds 0–2 and \(1.78\times10^{-15}\) in round 3. Its policy agrees with VI at all 40 states. The largest value difference is \(1.81568\times10^{-9}\).

The optimal action by wealth is P3 at 40, P2 at 41–43, P3 at 44–59, P4 at 60–74, P5 at 75–76, P2 at 77, and P1 at 78–79.

| Action at 60 | Expected immediate utility | Discounted continuation | Q under PI |
|---|---:|---:|---:|
| P1 | 0.699610 | 14.040362 | 14.739972 |
| P2 | 0.701779 | 14.073120 | 14.774899 |
| P3 | 0.703539 | 14.089877 | 14.793415 |
| P4 | 0.706561 | 14.119197 | 14.825758 |

[VI convergence](results/task1_vi_history.csv) · [PI convergence and residuals](results/task2_pi_history.csv) · [Full PI action values](results/task2_pi_action_values.csv).

## Monte Carlo learning

Each cell contains exact frozen policy value / optimality gap / greedy action at initial wealth.

| Episodes | ES | Epsilon 0.05 | Epsilon 0.20 |
|---:|---|---|---|
| 100 | 13.934784 / 0.890974 / P4 | 14.482432 / 0.343326 / P4 | 14.149116 / 0.676642 / P3 |
| 500 | 14.181517 / 0.644241 / P2 | 14.552985 / 0.272773 / P4 | 14.270471 / 0.555287 / P4 |
| 1,000 | 14.190830 / 0.634928 / P2 | 14.532176 / 0.293582 / P4 | 14.368097 / 0.457661 / P4 |
| 5,000 | 14.604561 / 0.221197 / P2 | 14.594781 / 0.230977 / P4 | 14.425139 / 0.400619 / P4 |
| 10,000 | 14.614059 / 0.211699 / P2 | 14.616697 / 0.209061 / P4 | 14.429380 / 0.396378 / P4 |
| 50,000 | 14.705220 / 0.120538 / P3 | 14.638810 / 0.186948 / P4 | 14.433666 / 0.392092 / P4 |

All methods reached 150/150 pairs. ES, epsilon 0.05 and epsilon 0.20 matched PI at 28, 30 and 25 states, respectively. Positive first-visit update counts (minimum, median, maximum) were (305, 407.5, 45,845), (147, 10,319.5, 49,640) and (220, 16,195, 49,146). At wealth 74, P4 and P5 differ by about 0.000363 under PI. Sampling variation can obscure such differences and agreement in actions can differ from agreement in policy value.

The final stochastic gap decomposes into the deterministic loss of the learned greedy policy and the additional loss from retaining exploration. For epsilon 0.05, these are 0.144179 and 0.042769. For epsilon 0.20, they are 0.241828 and 0.150264. The decomposition uses frozen-policy counterfactuals. Figure 3 uses the actual stochastic policies.

## Exits and persistent wealth dynamics

| Final policy | Observed Low / High | Observed mean weeks | Model Low / High | Model mean weeks |
|---|---:|---:|---:|---:|
| ES greedy | 1.0000 / 0.0000 | 126,318.58 | 1.000000 / 0.000000 | 126,030.90 |
| Epsilon 0.05 | 0.0634 / 0.9366 | 3,174.57 | 0.067766 / 0.932234 | 3,162.11 |

The undiscounted absorbing-chain equations yield the model estimates. System condition numbers are approximately 4.02e5 and 1.03e4, with maximum residuals 2.91e-11 and 6.82e-13. The mean-week simulation standard errors are 1,274.29 and 30.99. The epsilon 0.05 observed High fraction has a standard error of about 0.244 percentage points.

Under final ES, no reachable state has a positive probability of a one-step High transition. Both learned greedy vectors choose P1 at 78–79. Continued exploration can instead select higher-exposure portfolios and reach High. Terminal entry ends subsequent utility, so the cumulative weekly objective may favor prolonged trading. The exceptionally long horizons reflect the stylized projection and reward structure.

## Cost, limitations and validation

The three equal episode budgets consumed 5,296,772,951, 168,687,929 and 34,920,987 simulated trading weeks, respectively. ES used about 31.4 and 151.7 times as many weeks. The observed gaps compare specified seeds at equal episode counts. They provide no statistical ranking of sample efficiency.

Validation covers first chronological visits, terminal rewards, policy feasibility, scenario enumeration, sampled dynamics and training/evaluation isolation. The optimized ES simulator samples independent stock outcomes in batches, then advances sequentially along the realized outcomes. If exit occurs before batch end, it restores the batch-start RNG and consumes only the realized prefix. Comparison against the sequential implementation verified trades, rewards, terminal states, first-visit updates and RNG state, including a 113,297-week diagnostic episode.

The archived benchmark, checkpoints and fresh-test records are independently checkable with the [README commands](README.md#quick-and-archived-verification). Full reproduction runs all official episodes again. [Independent numerical metrics](results/final_verified_metrics.json).
