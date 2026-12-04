"""Common exact and sampled dynamics for the binomial market."""

from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from itertools import product
from operator import index
from typing import NamedTuple

import numpy as np

import config as c

# Integer-dollar allocations times returns in thousandths yield exact money units.
UNITS_PER_DOLLAR = 1_000


def money_units(values):
    """Convert exact decimal inputs to integer units; reject finer precision."""
    scaled = [Decimal(str(value)) * UNITS_PER_DOLLAR for value in values]
    if any(not value.is_finite() or value != value.to_integral_value() for value in scaled):
        raise ValueError("Expected finite values representable in thousandths.")
    return np.array(scaled, dtype=np.int64)


_GRID = money_units(c.WEALTH_GRID)
_LOWER, _UPPER = money_units([c.L, c.H])
_UP = money_units(c.UP_RETURNS)
_DOWN = money_units(c.DOWN_RETURNS)
if not np.array_equal(c.PORTFOLIOS, c.PORTFOLIOS.astype(np.int64)):
    raise ValueError("The fixed-point kernel requires integer-dollar allocations.")

FEASIBLE = np.zeros((c.NUM_STATES, c.NUM_ACTIONS), dtype=bool)
FEASIBLE[:c.NUM_NONTERMINAL_STATES] = c.PORTFOLIO_COSTS <= c.WEALTH_GRID[:, None]
FEASIBLE.setflags(write=False)
_ACTIONS = tuple(tuple(map(int, np.flatnonzero(row))) for row in FEASIBLE)


def feasible_actions(state):
    """Return action indices; terminal states have an empty tuple."""
    state = index(state)
    if not 0 <= state < c.NUM_STATES:
        raise ValueError(f"Unknown state {state}.")
    return _ACTIONS[state]


def utility(wealth):
    """Evaluate immediate utility on raw dollar wealth."""
    return -np.expm1(-c.ALPHA * np.asarray(wealth))


def project_units(raw_units):
    """Project integer monetary units downward, vectorized over outcomes."""
    grid_index = np.searchsorted(_GRID, raw_units, side="right") - 1
    return np.where(raw_units < _LOWER, c.LOW_STATE,
                    np.where(raw_units >= _UPPER, c.HIGH_STATE, grid_index))


class MarketOutcomes(NamedTuple):
    up: np.ndarray
    returns: np.ndarray
    probabilities: np.ndarray


@cache
def enumerate_market():
    """Return outcomes in binary order, with stock S1 as the highest bit."""
    up = np.array(list(product((False, True), repeat=c.NUM_STOCKS)))
    returns = np.where(up, _UP, _DOWN) / UNITS_PER_DOLLAR
    probabilities = np.where(up, c.UP_PROBABILITIES, 1 - c.UP_PROBABILITIES).prod(axis=1)
    for array in (up, returns, probabilities):
        array.setflags(write=False)
    return MarketOutcomes(up, returns, probabilities)


@cache
def _outcome_tables():
    market = enumerate_market()
    gains = np.where(market.up, _UP, _DOWN) @ c.PORTFOLIOS.astype(np.int64).T
    raw = _GRID[:, None, None] + gains.T[None, :, :]
    return project_units(raw), utility(raw / UNITS_PER_DOLLAR), raw


class ExactModel(NamedTuple):
    P: np.ndarray
    R: np.ndarray

    @property
    def P_continuing(self):
        return self.P[:, :, :c.NUM_NONTERMINAL_STATES]


@cache
def build_exact_model():
    """Aggregate outcome probabilities and utilities once per configuration."""
    probability = enumerate_market().probabilities
    states, rewards, _ = _outcome_tables()
    transitions = np.zeros((*states.shape[:2], c.NUM_STATES))
    expected_rewards = np.zeros(states.shape[:2])
    for state, action in zip(*np.nonzero(FEASIBLE[:c.NUM_NONTERMINAL_STATES])):
        transitions[state, action] = np.bincount(
            states[state, action], weights=probability, minlength=c.NUM_STATES)
        expected_rewards[state, action] = probability @ rewards[state, action]
    transitions.setflags(write=False)
    expected_rewards.setflags(write=False)
    return ExactModel(transitions, expected_rewards)


class Trade(NamedTuple):
    next_state: int
    reward: float
    terminated: bool
    raw_wealth: float


def _check_trade(state, action):
    state, action = index(state), index(action)
    if not 0 <= state < c.NUM_NONTERMINAL_STATES:
        raise ValueError(f"Trading requires a non-terminal state, got {state}.")
    if action not in _ACTIONS[state]:
        raise ValueError(f"Action {action} is infeasible at state {state}.")
    return state, action


def _as_trade(next_state, reward, raw_units):
    next_state = int(next_state)
    return Trade(next_state, float(reward), next_state >= c.NUM_NONTERMINAL_STATES,
                 raw_units / UNITS_PER_DOLLAR)


def trade_for_outcome(state, action, stock_up):
    """Apply one supplied Boolean outcome through the shared projection rule."""
    state, action = _check_trade(state, action)
    stock_up = np.asarray(stock_up)
    if stock_up.shape != (c.NUM_STOCKS,) or stock_up.dtype != np.bool_:
        raise ValueError("Provide one Boolean outcome per stock.")
    raw = _GRID[state] + c.PORTFOLIOS[action] @ np.where(stock_up, _UP, _DOWN)
    return _as_trade(project_units(raw), utility(raw / UNITS_PER_DOLLAR), raw)


_OUTCOME_BITS = 2 ** np.arange(c.NUM_STOCKS - 1, -1, -1)


def step(state, action, rng):
    """Sample independent stock outcomes and return the realized trade."""
    state, action = _check_trade(state, action)
    outcome = (rng.random(c.NUM_STOCKS) < c.UP_PROBABILITIES) @ _OUTCOME_BITS
    states, rewards, raw = _outcome_tables()
    key = state, action, outcome
    return _as_trade(states[key], rewards[key], raw[key])


@dataclass
class Episode:
    records: list[tuple[int, int, float]]
    exit_state: int

    @property
    def weeks(self):
        return len(self.records)


def run_episode(initial_state, policy, rng, first_action=None):
    """Run to exit using policy(state, rng); record (S_t, A_t, R_{t+1})."""
    state = index(initial_state)
    if not 0 <= state < c.NUM_NONTERMINAL_STATES:
        raise ValueError("An episode must start at a non-terminal state.")
    records = []
    action = policy(state, rng) if first_action is None else first_action
    while True:
        trade = step(state, action, rng)
        records.append((state, int(action), trade.reward))
        if trade.terminated:
            return Episode(records, trade.next_state)
        state = trade.next_state
        action = policy(state, rng)
