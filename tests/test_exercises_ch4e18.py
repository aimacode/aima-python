"""Tests for the exercises new in the 4th edition, chapter 18 (Multiagent Decision Making)."""
import itertools
import math
import random
from fractions import Fraction

import numpy as np

from aima.game_theory import (backward_induction, dominant_strategy, is_core_empty, is_in_core,
                              mixed_nash_equilibria, pure_nash_equilibria, shapley_value,
                              solve_zero_sum_game)


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol


def outcomes(A, B):
    return [(i, j) for i in range(len(A)) for j in range(len(A[0]))]


def pareto_efficient(A, B, o):
    return not any(A[i][j] >= A[o[0]][o[1]] and B[i][j] >= B[o[0]][o[1]]
                   and (A[i][j], B[i][j]) != (A[o[0]][o[1]], B[o[0]][o[1]])
                   for i, j in outcomes(A, B))


def maximizers(A, B, welfare):
    best = max(welfare(A[i][j], B[i][j]) for i, j in outcomes(A, B))
    return [(i, j) for i, j in outcomes(A, B) if close(welfare(A[i][j], B[i][j]), best)]


# ex_3 ________________________________________________________________________

def test_ch4e18_ex3():
    # 4e/18/GLDB
    A = [[50, 0], [100, 0]]  # rows and columns: split, steal
    B = [[50, 100], [0, 0]]
    # as in the authors' answer: steal is (weakly) dominant, and every outcome but
    # (split, split) is a Nash equilibrium
    assert dominant_strategy(A, strongly=False) == 1
    assert dominant_strategy(np.transpose(B), strongly=False) == 1
    assert dominant_strategy(A) is None
    assert sorted(pure_nash_equilibria(A, B)) == [(0, 1), (1, 0), (1, 1)]
    # every outcome but (steal, steal) maximizes the utilitarian social welfare
    assert maximizers(A, B, lambda a, b: a + b) == [(0, 0), (0, 1), (1, 0)]
    # the egalitarian social welfare, the utility of the worse off, is maximized only by
    # (split, split): the authors' answer adds (steal, steal), where both get 0
    assert maximizers(A, B, min) == [(0, 0)]


# ex_4 ________________________________________________________________________

def statements(A, B):
    """The truth of the seven statements on the 2 x 2 game (A, B)."""
    ne = pure_nash_equilibria(A, B)
    d1, d2 = dominant_strategy(A), dominant_strategy(np.transpose(B))
    pe = [o for o in outcomes(A, B) if pareto_efficient(A, B, o)]
    usw = maximizers(A, B, lambda a, b: a + b)
    prod = maximizers(A, B, lambda a, b: a * b)
    positive = all(x > 0 for row in A + B for x in row)
    return [all(i == d1 for i, j in ne) if d1 is not None else True,
            (d1, d2) in ne if None not in (d1, d2) else True,
            all((i, j) == (d1, d2) for i, j in ne),
            all(o in pe for o in usw),
            all(o in usw for o in pe),
            all(o in pe for o in prod) if positive else True,
            all(o in prod for o in pe) if positive else True]


def test_ch4e18_ex4():
    # 4e/18/SWGT
    small = [all(column) for column in zip(*(statements([[a, b], [c, d]], [[e, f], [g, h]])
                                             for a, b, c, d, e, f, g, h
                                             in itertools.product(range(1, 4), repeat=8)))]
    # the statements that hold on every game with payoffs 1..3 are those that hold on
    # random games with real payoffs, and some statements fail
    rng = random.Random(4)
    games = [([[rng.uniform(0.1, 5) for _ in range(2)] for _ in range(2)],
              [[rng.uniform(0.1, 5) for _ in range(2)] for _ in range(2)]) for _ in range(3000)]
    real = [all(column) for column in zip(*(statements(A, B) for A, B in games))]
    assert small == real and not all(small)


# ex_5 ________________________________________________________________________

def pirates(n, gold=100):
    """The proposal of the fiercest of n pirates, by backward induction: a pirate votes
    for it only if it gives him more gold than the next proposal (if he is indifferent
    he votes against, for the pleasure of throwing the proposer overboard)."""
    if n == 1:
        return [gold]
    following = pirates(n - 1, gold)
    votes = math.ceil(n / 2) - 1
    bribed = sorted(range(1, n), key=lambda i: following[i - 1])[:votes]
    proposal = [0] * n
    for i in bribed:
        proposal[i] = following[i - 1] + 1
    proposal[0] = gold - sum(proposal)
    return proposal


def test_ch4e18_ex5():
    # 4e/18/PIRT
    # as in the authors' answer, for 5, 4, 3, 2 and 1 pirates
    assert pirates(5) == [98, 0, 1, 0, 1]
    assert pirates(4) == [99, 0, 1, 0]
    assert pirates(3) == [99, 0, 1]
    assert pirates(2) == [100, 0]


# ex_6 ________________________________________________________________________

def test_ch4e18_ex6():
    # 4e/18/FBPK
    first = [[65, 80, 85], [50, 55, 90], [90, 55, 50], [85, 80, 65]]
    value, S, G = solve_zero_sum_game(first)
    # as in the authors' answer: [0.5 LC, 0.5 RC] against [0.5 L, 0.5 R], outcome 75
    assert close(value, 75, 1e-6)
    assert np.allclose(S, [0.5, 0, 0, 0.5], atol=1e-6) and np.allclose(G, [0.5, 0, 0.5], atol=1e-6)
    second = [[67, 80, 85], [60, 60, 94], [94, 60, 60], [85, 80, 67]]
    value, S, G = solve_zero_sum_game(second)
    assert round(value, 2) == 76.19
    # both players use three actions, and the strategies of the authors' answer, rounded
    # to 2 digits, guarantee the value within the rounding
    assert sum(np.asarray(S) > 1e-6) >= 3 and sum(np.asarray(G) > 1e-6) == 3
    assert min(np.array([0.58, 0, 0.19, 0.23]) @ np.array(second)) > value - 0.5
    assert max(np.array(second) @ np.array([0.48, 0.04, 0.48])) < value + 0.5


# ex_7 ________________________________________________________________________

def test_ch4e18_ex7():
    # 4e/18/XFPS
    tree = (0, {'A': (2, 0), 'B': (1, {'C': (3, 1), 'D': (0, {'E': (0, 0), 'F': (1, 2)})})})
    # the normal form: rows AE, AF, BE, BF, columns C, D
    rows, columns = ['AE', 'AF', 'BE', 'BF'], ['C', 'D']

    def play(first, second):
        node, choices = tree, {0: iter(first), 1: iter(second)}
        while isinstance(node[1], dict):
            player, moves = node
            node = moves[next(choices[player])]
        return node

    A = [[play(r, c)[0] for c in columns] for r in rows]
    B = [[play(r, c)[1] for c in columns] for r in rows]
    # the equilibria found are exactly the profiles of mutual best responses
    assert_pure_equilibria(A, B, pure_nash_equilibria(A, B))
    # the plan of backward induction is subgame perfect, and gives the payoffs it returns
    payoffs, strategy = backward_induction(tree)
    assert_subgame_perfect(tree, strategy)
    assert payoffs == follow(tree, strategy)
    # and, in the normal form, it is a Nash equilibrium
    plan = rows.index(strategy[()] + strategy['B', 'D']), columns.index(strategy['B', ])
    assert plan in pure_nash_equilibria(A, B)


def assert_pure_equilibria(A, B, equilibria):
    """equilibria is the set of the profiles where each player plays a best response."""
    best = {(i, j) for i, j in outcomes(A, B)
            if A[i][j] == max(row[j] for row in A) and B[i][j] == max(B[i])}
    assert len(equilibria) == len(set(equilibria)) and set(equilibria) == best


def follow(node, strategy, history=()):
    """The payoffs of playing strategy from node, reached by history."""
    while isinstance(node[1], dict):
        action = strategy[history]
        node, history = node[1][action], history + (action,)
    return node


def assert_subgame_perfect(node, strategy, history=()):
    """At each decision node, the action of strategy is a best one for its player."""
    if isinstance(node[1], dict):
        player, moves = node
        assert strategy[history] in moves
        value = follow(node, strategy, history)[player]
        for action, subtree in moves.items():
            assert follow(subtree, strategy, history + (action,))[player] <= value
            assert_subgame_perfect(subtree, strategy, history + (action,))


# ex_8 ________________________________________________________________________

def test_ch4e18_ex8():
    # 4e/18/XFTP
    u = {'a': (3, 1), 'b': (2, 2), 'c': (1, 3)}
    tree = (0, {veto: (1, {o: u[o] for o in 'abc' if o != veto}) for veto in 'abc'})
    payoffs, strategy = backward_induction(tree)
    # as in the authors' answer: veto c, then b, with payoffs (2, 2)
    assert strategy[()] == 'c' and strategy['c', ] == 'b' and payoffs == (2, 2)


# ex_9 ________________________________________________________________________

def test_ch4e18_ex9():
    # 4e/18/PIRI
    A = [[0, 4, 5], [5, 0, 4], [4, 5, 0]]
    B = [[0, 5, 4], [4, 0, 5], [5, 4, 0]]
    assert_pure_equilibria(A, B, pure_nash_equilibria(A, B))
    equilibria = mixed_nash_equilibria(A, B)
    assert equilibria
    for x, y in equilibria:
        # x and y are distributions, each a best response to the other, so that each
        # player is indifferent among the actions it plays
        assert np.all(x >= -1e-9) and close(sum(x), 1) and np.all(y >= -1e-9) and close(sum(y), 1)
        row, column = np.array(A) @ y, x @ np.array(B)
        assert all(close(row[i], max(row)) for i in range(3) if x[i] > 1e-9)
        assert all(close(column[j], max(column)) for j in range(3) if y[j] > 1e-9)
        # the value of each player is the expected payoff of the two strategies
        assert close(x @ np.array(A) @ y, max(row)) and close(x @ np.array(B) @ y, max(column))


# ex_10 _______________________________________________________________________

def test_ch4e18_ex10():
    # 4e/18/TURO
    A = [[1, 0], [0, 2]]  # Avi, rows and columns: Turf, Rose
    B = [[5, 0], [0, 1]]  # Bailey
    assert sorted(pure_nash_equilibria(A, B)) == [(0, 0), (1, 1)]
    mixed = [(x, y) for x, y in mixed_nash_equilibria(A, B) if 0 < x[0] < 1]
    assert len(mixed) == 1
    x, y = mixed[0]
    # as in the authors' answer: Avi T with 1/6, Bailey T with 2/3, payoffs 2/3 and 5/6
    assert close(x[0], 1 / 6) and close(y[0], 2 / 3)
    assert close(x @ np.array(A) @ y, 2 / 3) and close(x @ np.array(B) @ y, 5 / 6)


# ex_11 _______________________________________________________________________

def simple_games(n):
    """Every monotone game on n players with values 0 and 1 and v(N) = 1."""
    players = range(n)
    coalitions = [frozenset(c) for k in range(n + 1) for c in itertools.combinations(players, k)]
    for bits in itertools.product((0, 1), repeat=len(coalitions)):
        v = dict(zip(coalitions, bits))
        if v[frozenset(players)] == 1 and v[frozenset()] == 0 and \
                all(v[c] <= v[d] for c in coalitions for d in coalitions if c <= d):
            yield v


def test_ch4e18_ex11():
    # 4e/18/CGNE
    players = [0, 1, 2]
    grid = [(Fraction(a, 6), Fraction(b, 6), Fraction(6 - a - b, 6))
            for a in range(7) for b in range(7 - a)]
    empty = 0
    for v in simple_games(3):
        # is_core_empty agrees with a search of the payoff vectors on a grid
        found = any(is_in_core(players, v.get, dict(enumerate(p))) for p in grid)
        assert is_core_empty(players, v.get) == (not found)
        empty += not found
    assert empty > 0


# ex_12 _______________________________________________________________________

def weighted_voting(q, weights):
    return lambda C: 1 if sum(weights[i] for i in C) >= q else 0


def test_ch4e18_ex12():
    # 4e/18/WVCG
    for q, weights, values in ((13, [7, 7, 3, 3], [1 / 3, 1 / 3, 1 / 6, 1 / 6]),
                               (10, [3, 3, 3, 3, 1, 1], [13 / 60] * 4 + [1 / 15] * 2)):
        players = list(range(len(weights)))
        v = weighted_voting(q, weights)
        phi = shapley_value(players, v)
        # as in the authors' answer
        assert all(close(phi[i], x) for i, x in zip(players, values))
        # the authors' answer does not describe the cores: both are empty, since no
        # player is in every winning coalition
        assert is_core_empty(players, v)
        assert all(v(frozenset(players) - {i}) == 1 for i in players)


# ex_13 _______________________________________________________________________

def test_ch4e18_ex13():
    # 4e/18/CGOT
    def singleton(C):
        return 1 if len(C) == 1 else 0

    coalitions = [frozenset(c) for k in range(3) for c in itertools.combinations([0, 1], k)]
    # no quota and weights in -5..5 give the singleton game
    for q, w1, w2 in itertools.product(range(-5, 6), repeat=3):
        v = weighted_voting(q, [w1, w2])
        assert any(v(C) != singleton(C) for C in coalitions)


# ex_14 _______________________________________________________________________

def test_ch4e18_ex14():
    # 4e/18/LOWG
    for n, f in ((3, lambda k: k * k), (4, lambda k: 2 * k), (3, lambda k: math.sqrt(k))):
        players = ['L'] + ['w%d' % i for i in range(n)]
        phi = shapley_value(players, lambda C: f(len(C) - 1) if 'L' in C else 0)
        landowner = sum(f(k) for k in range(n + 1)) / (n + 1)
        # as in the authors' answer
        assert close(phi['L'], landowner)
        assert all(close(phi['w%d' % i], (f(n) - landowner) / n) for i in range(n))
    phi = shapley_value(['L', 'w0', 'w1', 'w2'], lambda C: (len(C) - 1) ** 2 if 'L' in C else 0)
    assert close(phi['L'], 3.5) and round(phi['w0'], 4) == 1.8333
