"""Shared market parameters and preliminary experiment settings."""

import numpy as np

NUM_STOCKS = 10
INITIAL_PRICES = np.full(NUM_STOCKS, 100.0)
UP_RETURNS = np.array([.020, .025, .030, .040, .045, .050, .060, .080, .100, .120])
DOWN_RETURNS = np.array([-.015, -.020, -.025, -.030, -.035, -.040, -.050, -.070, -.090, -.110])
UP_PROBABILITIES = np.array([.54, .55, .56, .51, .53, .57, .58, .59, .60, .61])

L, X0, H = 40, 60, 80
GRID_STEP = 1
WEALTH_GRID = np.arange(L, H, GRID_STEP)
NUM_NONTERMINAL_STATES = WEALTH_GRID.size
LOW_STATE = NUM_NONTERMINAL_STATES
HIGH_STATE = LOW_STATE + 1
NUM_STATES = HIGH_STATE + 1
X0_INDEX = int(np.searchsorted(WEALTH_GRID, X0))

PORTFOLIO_NAMES = ("P1", "P2", "P3", "P4", "P5")
PORTFOLIO_DESCRIPTIONS = ("Conservative", "Balanced", "Growth", "Aggressive", "High exposure")
# Rows are portfolios; columns are stocks S1 through S10. Entries are dollars.
PORTFOLIOS = np.array([
    [4, 4, 4, 2, 2, 2, 2, 0, 0, 0],
    [4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
    [0, 0, 0, 2, 2, 4, 4, 8, 10, 10],
    [0, 0, 0, 0, 0, 5, 5, 10, 20, 20],
    [7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
])
PORTFOLIO_COSTS = PORTFOLIOS.sum(axis=1)
NUM_ACTIONS = PORTFOLIOS.shape[0]

ALPHA = .02
GAMMA = .95
VI_TOLERANCE = 1e-10
PI_TIE_TOLERANCE = 1e-12
COMPARISON_TOLERANCE = 1e-8

EPSILON_VALUES = (.05, .20)
MC_CHECKPOINTS = (100, 500, 1_000, 5_000, 10_000, 50_000)
MC_EPISODES = 50_000
TEST_EPISODES = 10_000

PILOT_SEED = 2026
ES_SEED = 2027
EPSILON_1_SEED = 2028
EPSILON_2_SEED = 2029
TEST_SEED = 2030
