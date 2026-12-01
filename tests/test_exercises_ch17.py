"""Tests for the exercises of chapter 17 (Making Complex Decisions)."""
import itertools
import math
import random

import numpy as np
from scipy.optimize import brentq

from aima.game_theory import (dominant_strategy, iterated_dominance, pure_nash_equilibria,
                              solve_zero_sum_game)
from aima.mdp import (MDP, POMDP, GridMDP, best_policy, expected_utility, policy_iteration,
                      pomdp_value_iteration, sequential_decision_environment, update_belief,
                      value_iteration)

UP, DOWN, LEFT, RIGHT = (0, 1), (0, -1), (-1, 0), (1, 0)


def grid_4x3(reward=-0.04, gamma=0.9):
    return GridMDP([[reward, reward, reward, +1], [reward, None, reward, -1], [reward, reward, reward, reward]],
                   terminals=[(3, 2), (3, 1)], gamma=gamma)


def step_distribution(mdp, dist, action):
    new = {}
    for s, p in dist.items():
        outcomes = [(1.0, s)] if s in mdp.terminals else mdp.T(s, action)
        for q, s1 in outcomes:
            new[s1] = new.get(s1, 0) + p * q
    return new


def check_action_sequence(actions):
    mdp = sequential_decision_environment
    dist = {(0, 0): 1.0}
    for a in actions:
        dist = step_distribution(mdp, dist, a)
    assert math.isclose(sum(dist.values()), 1)
    rng, runs, counts = random.Random(17), 20000, {}
    for _ in range(runs):
        s = (0, 0)
        for a in actions:
            if s not in mdp.terminals:
                u, acc = rng.random(), 0
                for q, s1 in mdp.T(s, a):
                    acc += q
                    if u < acc:
                        s = s1
                        break
        counts[s] = counts.get(s, 0) + 1
    for s in set(dist) | set(counts):
        assert abs(dist.get(s, 0) - counts.get(s, 0) / runs) < 0.015
    return dist


def test_ch17_ex1():
    # 17-Making-Complex-Decision/ex_1
    dist = check_action_sequence([UP, UP, RIGHT, RIGHT, RIGHT])
    # straight up and right (0.8^5) or around the bottom by four slips and a final move
    assert math.isclose(dist[(3, 2)], 0.8 ** 5 + 0.1 ** 4 * 0.8)
    # as in the community answer, in the (column, row) coordinates of the book, from (1,1)
    expected = {(1, 1): 0.02462, (1, 2): 0.18054, (1, 3): 0.02524, (2, 1): 0.02824, (2, 3): 0.06224,
                (3, 1): 0.02627, (3, 2): 0.04443, (3, 3): 0.17994, (4, 1): 0.08672, (4, 2): 0.01400,
                (4, 3): 0.32776}
    assert {(x + 1, y + 1): round(p, 5) for (x, y), p in dist.items()} == expected


def test_ch17_ex2():
    # 17-Making-Complex-Decision/ex_2
    dist = check_action_sequence([RIGHT, RIGHT, RIGHT, UP, UP])
    # as in the community answer (library coordinates, i.e., the book's minus one)
    expected = {(0, 0): 0.00854, (0, 1): 0.01076, (0, 2): 0.0826, (1, 0): 0.06883, (1, 2): 0.0181,
                (2, 0): 0.01547, (2, 1): 0.0672, (2, 2): 0.2113, (3, 0): 0.01344, (3, 1): 0.49856, (3, 2): 0.0052}
    assert set(dist) == set(expected)
    assert all(math.isclose(dist[s], p, abs_tol=1e-12) for s, p in expected.items())


def test_ch17_ex3():
    # 17-Making-Complex-Decision/ex_3
    mdp = grid_4x3(reward=0.5)
    pi = best_policy(mdp, value_iteration(mdp, 0.0001))
    states = sorted(mdp.states)
    P = np.zeros((len(states), len(states)))
    for i, s in enumerate(states):
        outcomes = [(1.0, s)] if s in mdp.terminals else mdp.T(s, pi[s])
        for q, s1 in outcomes:
            P[i, states.index(s1)] += q
    occupancy = np.full(len(states), 0.0)
    occupancy[states.index((0, 0))] = 1.0
    for _ in range(5000):
        occupancy = 0.5 * occupancy + 0.5 * occupancy @ P  # lazy chain: same stationary vector
    assert math.isclose(occupancy.sum(), 1) and np.allclose(occupancy @ P, occupancy, atol=1e-9)
    # with a positive reward for living the agent never ends the game
    assert all(occupancy[states.index(t)] < 1e-9 for t in mdp.terminals)
    # as in the community answer: the policy selected, and 1/5 of the time in each of five squares
    assert pi == {(0, 0): RIGHT, (1, 0): LEFT, (2, 0): LEFT, (3, 0): DOWN, (0, 1): RIGHT, (2, 1): LEFT,
                  (0, 2): RIGHT, (1, 2): LEFT, (2, 2): LEFT, (3, 1): None, (3, 2): None}
    for i, s in enumerate(states):
        assert math.isclose(occupancy[i], 0.2 if s in [(0, 0), (1, 0), (0, 1), (0, 2), (1, 2)] else 0, abs_tol=1e-9)


class SmallMDP(MDP):
    """An MDP with per-state actions given as a dict."""

    def actions(self, state):
        return [None] if state in self.terminals else list(self.transitions[state])


def bellman_policy(states, actions, T, reward, gamma, terminals, iterations=2000):
    """Value iteration for rewards R(s, a, s')."""
    U = {s: 0.0 for s in states}
    for _ in range(iterations):
        U = {s: 0.0 if s in terminals else
             max(sum(p * (reward(s, a, s1) + gamma * U[s1]) for p, s1 in T[s][a]) for a in actions(s))
             for s in states}
    return {s: max(actions(s), key=lambda a: sum(p * (reward(s, a, s1) + gamma * U[s1]) for p, s1 in T[s][a]))
            for s in states if s not in terminals}


def test_ch17_ex6():
    # 17-Making-Complex-Decision/ex_6
    gamma = 0.9
    T = {'A': {'x': [(0.7, 'B'), (0.3, 'A')], 'y': [(1.0, 'C')]},
         'B': {'x': [(0.5, 'A'), (0.5, 'End')], 'y': [(0.9, 'C'), (0.1, 'End')]},
         'C': {'x': [(1.0, 'End')], 'y': [(0.6, 'A'), (0.4, 'B')]}}
    states, terminals = ['A', 'B', 'C', 'End'], ['End']
    rng = random.Random(6)
    r_sas = {(s, a, s1): rng.uniform(-5, 5) for s in T for a in T[s] for _, s1 in T[s][a]}
    original = bellman_policy(states, lambda s: list(T[s]), T, lambda s, a, s1: r_sas[s, a, s1], gamma, terminals)
    # R(s, a) is the expected R(s, a, s')
    r_sa = {(s, a): sum(p * r_sas[s, a, s1] for p, s1 in T[s][a]) for s in T for a in T[s]}
    by_sa = bellman_policy(states, lambda s: list(T[s]), T, lambda s, a, s1: r_sa[s, a], gamma, terminals)
    assert by_sa == original
    # R(s): a pre-state (s, a) carries R(s, a); a step s -> (s, a) -> s' takes two moves,
    # so the discount becomes sqrt(gamma) and the reward of (s, a) is divided by it
    g = math.sqrt(gamma)
    transitions = {s: {a: [(1.0, (s, a))] for a in T[s]} for s in T}
    transitions.update({(s, a): {'go': T[s][a]} for s in T for a in T[s]})
    transitions['End'] = {None: []}
    reward = {s: 0.0 for s in states}
    reward.update({(s, a): r_sa[s, a] / g for s in T for a in T[s]})
    mdp = SmallMDP('A', None, ['End'], transitions, reward, states=list(transitions), gamma=g)
    U = value_iteration(mdp, 1e-9)
    by_s = {s: max(T[s], key=lambda a: U[(s, a)]) for s in T}
    assert by_s == original


def policy_for(reward):
    mdp = grid_4x3(reward, gamma=0.99)
    U = value_iteration(mdp, 1e-6)
    return mdp, U, best_policy(mdp, U)


def same_policy(r1, r2):
    """True if the greedy policies at r1 and r2 agree up to ties in expected utility."""
    mdp1, U1, pi1 = policy_for(r1)
    mdp2, U2, pi2 = policy_for(r2)
    return all(math.isclose(expected_utility(pi2[s], s, U1, mdp1), expected_utility(pi1[s], s, U1, mdp1),
                            abs_tol=1e-4) for s in mdp1.states if s not in mdp1.terminals)


def test_ch17_ex7():
    # 17-Making-Complex-Decision/ex_7
    # (near R = 0 many actions tie, so the sweep stops short of it)
    grid = list(np.linspace(-2.0, -0.1, 96))
    thresholds = []
    for lo, hi in zip(grid, grid[1:]):
        if not same_policy(lo, hi):
            for _ in range(12):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if same_policy(lo, mid) else (lo, mid)
            thresholds.append((lo + hi) / 2)
    assert thresholds  # the policy does change with the living reward
    for t in thresholds:
        assert not same_policy(t - 0.002, t + 0.002)
    for a, b in zip(thresholds, thresholds[1:]):
        inside = [a + (b - a) * k / 4 for k in (1, 2, 3)]
        assert all(same_policy(inside[0], x) for x in inside[1:])
    # as in the community answer: the policy in (1,1), (2,1), (3,1), (4,1), (3,2) inside each range of R
    # (thresholds -1.6497, -1.5643, -0.7311, -0.4526, -0.0850, -0.0448, -0.0274, -0.0221), with gamma ~ 1
    names = {UP: 'Up', DOWN: 'Down', LEFT: 'Left', RIGHT: 'Right'}
    table = {-1.8: 'Right Right Right Up Right', -1.6: 'Right Right Right Up Up', -1.1: 'Right Right Up Up Up',
             -0.6: 'Up Right Up Up Up', -0.27: 'Up Right Up Left Up', -0.065: 'Up Left Up Left Up',
             -0.036: 'Up Left Left Left Up', -0.025: 'Up Left Left Left Left', -0.012: 'Up Left Left Down Left'}
    for reward, row in table.items():
        mdp = grid_4x3(reward, gamma=0.999999)
        pi = best_policy(mdp, value_iteration(mdp, 1e-6))
        assert ' '.join(names[pi[s]] for s in [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1)]) == row
        assert all(pi[s] == a for s, a in [((0, 1), UP), ((0, 2), RIGHT), ((1, 2), RIGHT), ((2, 2), RIGHT)])
    mdp = grid_4x3(-0.06, gamma=0.999999)
    U = value_iteration(mdp, 1e-6)
    assert [round(expected_utility(a, (2, 0), U, mdp), 3) for a in (UP, LEFT)] == [0.568, 0.509]


def line_game_values(n):
    """Two-player value iteration: U_A(s) = max over A's moves of U_B, U_B = min over B's
    moves of U_A; terminal states keep their reward."""
    def moves(who, a, b):
        me, other = (a, b) if who == 'A' else (b, a)
        result = []
        for d in (-1, 1):
            t = me + d
            if t == other:
                t += d
            if 1 <= t <= n:
                result.append(('B', t, b) if who == 'A' else ('A', a, t))
        return result

    states = [(w, a, b) for w in 'AB' for a in range(1, n + 1) for b in range(1, n + 1) if a != b]
    terminal = {s: (1 if s[1] == n else -1) for s in states if s[1] == n or s[2] == 1}
    U = {s: terminal.get(s, 0) for s in states}
    while True:
        new = {s: terminal[s] if s in terminal else
               (max if s[0] == 'A' else min)(U[t] for t in moves(*s)) for s in states}
        if new == U:
            return U
        U = new


def test_ch17_ex9():
    # 17-Making-Complex-Decision/ex_9
    for n in range(3, 8):
        assert line_game_values(n)[('A', 1, n)] == (1 if n % 2 == 0 else -1)
    # as in the community answer: the final U_A / U_B of the nonterminal states for n = 4
    U = line_game_values(4)
    expected = {(1, 4): (1, -1), (2, 4): (1, 1), (3, 4): (1, 1), (1, 3): (-1, -1), (2, 3): (1, -1),
                (1, 2): (-1, -1), (3, 2): (1, -1)}
    assert {s: (U[('A',) + s], U[('B',) + s]) for s in expected} == expected


def grid_3x3(r):
    return GridMDP([[r, -1, +10], [-1, -1, -1], [-1, -1, -1]], terminals=[(2, 2)], gamma=0.99)


def test_ch17_ex10():
    # 17-Making-Complex-Decision/ex_10
    random.seed(10)
    for r in (-100, -3, 0, 3):
        mdp = grid_3x3(r)
        U = value_iteration(mdp, 1e-6)
        vi = best_policy(mdp, U)
        pi = policy_iteration(grid_3x3(r))
        for s in mdp.states:
            if s not in mdp.terminals:
                assert math.isclose(expected_utility(pi[s], s, U, mdp), expected_utility(vi[s], s, U, mdp),
                                    abs_tol=1e-2)
    # with r = +3 the agent never leaves the top-left square for the terminal
    mdp = grid_3x3(3)
    assert best_policy(mdp, value_iteration(mdp, 1e-6))[(0, 2)] in (UP, LEFT)
    # as in the community answer: policies (top row first) and utilities
    arrows = {UP: '^', DOWN: 'v', LEFT: '<', RIGHT: '>', None: '.'}
    table = {-100: ('> > . v > ^ > > ^', [-103.16, 8.46, 10, 3.51, 7.11, 8.46, 4.37, 5.79, 6.97]),
             -3: ('> > . > > ^ > > ^', [4.72, 8.46, 10, 5.56, 7.11, 8.46, 4.59, 5.79, 6.97]),
             0: ('> > . ^ ^ ^ ^ ^ ^', [8.21, 8.48, 10, 6.90, 7.23, 8.48, 5.61, 5.98, 7.00]),
             3: ('^ < . ^ < v ^ < <', [251.36, 246.45, 10, 246.45, 242.14, 230.64, 241.67, 237.93, 233.38])}
    cells = [(x, y) for y in (2, 1, 0) for x in range(3)]
    for r, (policy, utilities) in table.items():
        mdp = grid_3x3(r)
        U = value_iteration(mdp, 1e-8)
        pi = best_policy(mdp, U)
        if r == 3 and pi[(0, 2)] == LEFT:  # Up and Left into the corner tie
            pi[(0, 2)] = UP
        assert ' '.join(arrows[pi[c]] for c in cells) == policy
        assert [round(U[c], 2) for c in cells] == utilities


def corridor(gamma):
    """From S, Up gives +50 then 100 squares of -1, Down gives -50 then 100 of +1."""
    transitions = {'S': {'Up': [(1.0, ('U', 1))], 'Down': [(1.0, ('D', 1))]}, 'End': {None: []}}
    reward = {'S': 0, 'End': 0}
    for row, first, rest in (('U', 50, -1), ('D', -50, 1)):
        for k in range(1, 102):
            transitions[(row, k)] = {'Right': [(1.0, (row, k + 1) if k < 101 else 'End')]}
            reward[(row, k)] = first if k == 1 else rest
    return SmallMDP('S', None, ['End'], transitions, reward, states=list(transitions), gamma=gamma)


def test_ch17_ex11():
    # 17-Making-Complex-Decision/ex_11
    def closed_form(gamma, first, rest):
        return gamma * (first + rest * sum(gamma ** k for k in range(1, 101)))

    for gamma in (0.9, 0.98, 0.99):
        U = value_iteration(corridor(gamma), 1e-9)
        assert math.isclose(gamma * U[('U', 1)], closed_form(gamma, 50, -1), rel_tol=1e-6)
        assert math.isclose(gamma * U[('D', 1)], closed_form(gamma, -50, 1), rel_tol=1e-6)
    # Up is better while sum_{k=1}^{100} gamma^k < 50
    lo, hi = 0.9, 0.999999
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(mid ** k for k in range(1, 101)) < 50 else (lo, mid)
    for gamma, best in ((lo - 0.001, 'Up'), (hi + 0.001, 'Down')):
        U = value_iteration(corridor(gamma), 1e-9)
        assert best_policy(corridor(gamma), U)['S'] == best
    # as in the community answer
    assert math.isclose(lo, 0.98440, abs_tol=1e-5)
    for gamma, up in ((0.9, 36.900), (0.98, 7.348), (0.99, -12.635)):
        U = value_iteration(corridor(gamma), 1e-9)
        assert math.isclose(gamma * U[('U', 1)], up, abs_tol=1e-3)
        assert math.isclose(gamma * U[('D', 1)], -up, abs_tol=1e-3)


def test_ch17_ex12():
    # 17-Making-Complex-Decision/ex_12
    gamma = 0.999
    transitions = {1: {'a': [(0.8, 2), (0.2, 1)], 'b': [(0.1, 3), (0.9, 1)]},
                   2: {'a': [(0.8, 1), (0.2, 2)], 'b': [(0.1, 3), (0.9, 2)]}, 3: {None: []}}
    mdp = SmallMDP(1, None, [3], transitions, {1: -1, 2: -2, 3: 0}, states=[1, 2, 3], gamma=gamma)
    # policy iteration from b in both states, with exact policy evaluation
    pi = {1: 'b', 2: 'b'}
    while True:
        A, rhs = np.eye(2), np.array([-1.0, -2.0])
        for i, s in enumerate((1, 2)):
            for p, s1 in transitions[s][pi[s]]:
                if s1 != 3:
                    A[i, s1 - 1] -= gamma * p
        u = np.linalg.solve(A, rhs)
        U = {1: u[0], 2: u[1], 3: 0.0}
        new = {s: max(transitions[s], key=lambda a: sum(p * U[s1] for p, s1 in transitions[s][a])) for s in (1, 2)}
        if new == pi:
            break
        pi = new
    U_vi = value_iteration(mdp, 1e-9)
    assert best_policy(mdp, U_vi)[1] == pi[1] and best_policy(mdp, U_vi)[2] == pi[2]
    assert pi == {1: 'b', 2: 'a'}
    assert abs(U_vi[1] - U[1]) < 0.05 and abs(U_vi[2] - U[2]) < 0.05

    # as in the community answer: the steps of exact policy iteration
    def steps(gamma, pi):
        out = []
        while True:
            A, rhs = np.eye(2), np.array([-1.0, -2.0])
            for i, s in enumerate((1, 2)):
                for p, s1 in transitions[s][pi[s]]:
                    if s1 != 3:
                        A[i, s1 - 1] -= gamma * p
            u = np.linalg.solve(A, rhs)
            out.append((pi[1] + pi[2], [round(x, 2) for x in u]))
            U = {1: u[0], 2: u[1], 3: 0.0}
            new = {s: max(transitions[s], key=lambda a: sum(p * U[s1] for p, s1 in transitions[s][a]))
                   for s in (1, 2)}
            if new == pi:
                return out
            pi = new
    assert steps(1, {1: 'b', 2: 'b'}) == [('bb', [-10, -20]), ('ba', [-10, -12.5])]
    assert steps(0.9, {1: 'a', 2: 'a'}) == [('aa', [-14.68, -15.32]), ('bb', [-5.26, -10.53]), ('ba', [-5.26, -7.06])]
    # with gamma = 1 the evaluation of (a, a) is singular
    assert abs(np.linalg.det(np.array([[1 - 0.2, -0.8], [-0.8, 1 - 0.2]]))) < 1e-12


def test_ch17_ex13():
    # 17-Making-Complex-Decision/ex_13
    random.seed(13)
    mdp = grid_4x3()
    pi = policy_iteration(mdp)
    U = value_iteration(mdp, 1e-6)
    rng = random.Random(13)
    for start in [(0, 0), (2, 0), (0, 2)]:
        total = 0.0
        runs = 4000
        for _ in range(runs):
            s, discount, ret = start, 1.0, 0.0
            for _ in range(200):
                ret += discount * mdp.R(s)
                if s in mdp.terminals:
                    break
                u, acc = rng.random(), 0
                for q, s1 in mdp.T(s, pi[s]):
                    acc += q
                    if u < acc:
                        s = s1
                        break
                discount *= mdp.gamma
            total += ret
        assert abs(total / runs - U[start]) < 0.05
    # as in the community answer: the utilities of the book (gamma = 1), in book coordinates
    mdp = grid_4x3(gamma=0.999999)
    U = value_iteration(mdp, 1e-7)
    expected = {(1, 1): 0.705, (1, 2): 0.762, (1, 3): 0.812, (2, 1): 0.655, (2, 3): 0.868, (3, 1): 0.611,
                (3, 2): 0.660, (3, 3): 0.918, (4, 1): 0.388}
    assert {(x + 1, y + 1): round(U[(x, y)], 3) for (x, y) in mdp.states if (x, y) not in mdp.terminals} == expected


def test_ch17_ex15():
    # 17-Making-Complex-Decision/ex_15
    mdp = grid_4x3()
    states = sorted(mdp.states)
    n = len(states)

    def walls(s):
        return sum(mdp.go(s, d) == s for d in (UP, DOWN, LEFT, RIGHT))

    t_left = [[0.0] * n for _ in range(n)]
    for i, s in enumerate(states):
        outcomes = [(1.0, s)] if s in mdp.terminals else mdp.T(s, LEFT)
        for q, s1 in outcomes:
            t_left[i][states.index(s1)] += q
    # observation 0: one adjacent wall, 1: two walls; the sensor errs with probability 0.1
    sensor = [[0.9, 0.1] if walls(s) == 1 else [0.1, 0.9] for s in states]
    pomdp = POMDP(('0',), [t_left], [sensor], [[0] * n], tuple(map(str, states)))
    b0 = [0.0 if s in mdp.terminals else 1 / 9 for s in states]
    b1 = update_belief(pomdp, b0, '0', 0)
    predicted = [sum(b0[i] * t_left[i][j] for i in range(n)) for j in range(n)]
    expected = [predicted[j] * sensor[j][0] for j in range(n)]
    assert np.allclose(b1, [x / sum(expected) for x in expected]) and math.isclose(sum(b1), 1)
    b2 = update_belief(pomdp, b1, '0', 0)
    assert math.isclose(sum(b2), 1) and all(x >= 0 for x in b2)
    # as in the community answer (states sorted in library coordinates)
    assert math.isclose(sum(expected), 137 / 450)
    assert np.allclose(b1, [9 / 137, 5 / 137, 9 / 137, 5 / 137, 5 / 137, 45 / 137, 45 / 137, 9 / 137,
                            1 / 274, 9 / 274, 0])
    assert np.allclose(b2, [9 / 445, 29 / 3115, 9 / 445, 37 / 623, 41 / 3115, 423 / 3115, 1863 / 3115,
                            243 / 3115, 1 / 12460, 117 / 1780, 0])


def test_ch17_ex17():
    # 17-Making-Complex-Decision/ex_17
    t_prob = [[[0.9, 0.1], [0.1, 0.9]], [[0.1, 0.9], [0.9, 0.1]], [[0.9, 0.1], [0.1, 0.9]]]
    sensor = [[0.9, 0.1], [0.5, 0.5]]  # reliable in state 0, no information in state 1
    pomdp = POMDP(('0', '1', '2'), t_prob, [sensor] * 3, [[0, 1], [0, 1], [0, 1]], ('0', '1'), gamma=0.9)
    utility = pomdp_value_iteration(pomdp, epsilon=5)
    alphas = [np.asarray(v) for plans in utility.values() for v in plans]
    beliefs = np.linspace(0, 1, 101)
    envelope = np.array([max((1 - b) * a[0] + b * a[1] for a in alphas) for b in beliefs])
    assert np.all(np.diff(envelope, 2) >= -1e-9)  # the upper envelope is convex
    # every kept alpha vector is the best one somewhere on the belief line
    for a in alphas:
        assert np.any(np.isclose((1 - beliefs) * a[0] + beliefs * a[1], envelope))
    # as in the community answer: Stay ('0') and Go ('1') only; U(1) - U(0) = 1, Go below b = 0.5 and
    # Stay above, and the utilities approach U(0) = 6.5897, U(0.5) = 6.4826 within epsilon
    two = POMDP(('0', '1'), t_prob[:2], [sensor] * 2, [[0, 1], [0, 1]], ('0', '1'), gamma=0.9)
    utility = pomdp_value_iteration(two, epsilon=1)
    plans = [(action, np.asarray(v)) for action, vs in utility.items() for v in vs]
    values = np.array([(1 - beliefs) * a[0] + beliefs * a[1] for _, a in plans])
    envelope, best = values.max(axis=0), [plans[k][0] for k in values.argmax(axis=0)]
    assert math.isclose(envelope[100] - envelope[0], 1, abs_tol=1e-6)
    assert all(a == '1' for a in best[:50]) and all(a == '0' for a in best[51:])
    assert 0 < 6.5897 - envelope[0] < 1 and 0 < 6.4826 - envelope[50] < 1


def test_ch17_ex18():
    # 17-Making-Complex-Decision/ex_18
    rng = random.Random(18)
    found = 0
    for _ in range(200):
        A = [[rng.randint(0, 9) for _ in range(3)] for _ in range(3)]
        B = [[rng.randint(0, 9) for _ in range(3)] for _ in range(3)]
        row, col = dominant_strategy(A), dominant_strategy(np.array(B).T)
        if row is not None and col is not None:
            found += 1
            assert (row, col) in pure_nash_equilibria(A, B)
    assert found > 0
    coordination = [[2, 0], [0, 1]]
    assert pure_nash_equilibria(coordination, coordination) == [(0, 0), (1, 1)]
    assert dominant_strategy(coordination) is None
    # as in the community answer: in the prisoner's dilemma (rows and columns: testify, refuse)
    # testify is dominant for both players, and (testify, testify) is the only Nash equilibrium
    ali, bo = [[-5, 0], [-10, -1]], [[-5, -10], [0, -1]]
    assert dominant_strategy(ali) == 0 and dominant_strategy(np.array(bo).T) == 0
    assert pure_nash_equilibria(ali, bo) == [(0, 0)]


def check_zero_sum(payoff):
    value, x, y = solve_zero_sum_game(payoff)
    payoff = np.asarray(payoff, dtype=float)
    assert np.all(x @ payoff >= value - 1e-7)
    assert np.all(payoff @ y <= value + 1e-7)
    return value, x


def test_ch17_ex19():
    # 17-Making-Complex-Decision/ex_19
    moves = ['rock', 'paper', 'scissors', 'fire', 'water']
    beats = {('paper', 'rock'), ('rock', 'scissors'), ('scissors', 'paper'), ('water', 'fire')} | \
        {('fire', m) for m in ('rock', 'paper', 'scissors')} | {(m, 'water') for m in ('rock', 'paper', 'scissors')}
    payoff = [[1 if (a, b) in beats else -1 if (b, a) in beats else 0 for b in moves] for a in moves]
    value, x = check_zero_sum(payoff)
    assert math.isclose(value, 0, abs_tol=1e-7)  # the game is symmetric
    # as in the community answer: 1/9 for rock, paper and scissors, 1/3 for fire and water
    assert np.allclose(x, [1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3], atol=1e-6)


def test_ch17_ex20():
    # 17-Making-Complex-Decision/ex_20
    # E wins the total number of fingers when it is even, O when it is odd
    payoff = [[e + o if (e + o) % 2 == 0 else -(e + o) for o in (1, 2, 3)] for e in (1, 2, 3)]
    value, x = check_zero_sum(payoff)
    assert math.isclose(sum(x), 1)
    # as in the community answer: value 0, both players play [1/4: one; 1/2: two; 1/4: three]
    assert payoff == [[2, -3, 4], [-3, 4, -5], [4, -5, 6]]
    value, x, y = solve_zero_sum_game(payoff)
    assert math.isclose(value, 0, abs_tol=1e-7)
    assert np.allclose(x, [0.25, 0.5, 0.25]) and np.allclose(y, [0.25, 0.5, 0.25])


def test_ch17_ex22():
    # 17-Making-Complex-Decision/ex_22
    fed = [[7, 9, 6], [8, 5, 4], [3, 2, 1]]
    pol = [[1, 4, 6], [2, 5, 9], [3, 7, 8]]
    # rows: politicians contract, do nothing, expand; columns: the Fed's choices
    equilibria = pure_nash_equilibria(pol, fed)
    assert equilibria == [(2, 0)]
    for i, j in equilibria:
        assert all(pol[k][j] <= pol[i][j] for k in range(3))
        assert all(fed[i][k] <= fed[i][j] for k in range(3))
    assert iterated_dominance(pol, fed) == ([2], [0])
    # as in the community answer: (3, 3) is not Pareto optimal, the outcomes better for both are these
    better = {(fed[i][j], pol[i][j]) for i in range(3) for j in range(3) if fed[i][j] > 3 and pol[i][j] > 3}
    assert better == {(9, 4), (5, 5), (6, 6), (4, 9)}


def test_ch17_ex4():
    # 17-Making-Complex-Decision/ex_4
    R = {'a': 5, 'b': 1, 'c': 3}
    U_max = lambda seq: max(R[s] for s in seq)
    first, second = ['a'] + ['b'] * 10, ['a'] + ['c'] * 10
    assert U_max(first) == U_max(second) == 5  # as in the community answer: indifferent
    assert U_max(first[1:]) == 1 and U_max(second[1:]) == 3  # as in the community answer: tails differ
    # on augmented states (s, max so far), additive rewards m' - m telescope to the maximum
    for seq in (first, second, ['b', 'c', 'a', 'b'], ['c', 'b', 'b']):
        m, total = R[seq[0]], R[seq[0]]
        for s in seq[1:]:
            m_new = max(m, R[s])
            total, m = total + (m_new - m), m_new
        assert total == U_max(seq)  # as in the community answer


def test_ch17_ex8():
    # 17-Making-Complex-Decision/ex_8
    mdp = sequential_decision_environment

    def bellman(U):
        return {s: mdp.R(s) + mdp.gamma * max(sum(p * U[s1] for p, s1 in mdp.T(s, a)) for a in mdp.actions(s))
                for s in mdp.states}

    rng = random.Random(8)
    for _ in range(100):
        f = [rng.uniform(-5, 5) for _ in range(4)]
        g = [rng.uniform(-5, 5) for _ in range(4)]
        assert abs(max(f) - max(g)) <= max(abs(x - y) for x, y in zip(f, g)) + 1e-12  # part (a)
        U = {s: rng.uniform(-3, 3) for s in mdp.states}
        V = {s: rng.uniform(-3, 3) for s in mdp.states}
        BU, BV = bellman(U), bellman(V)
        dist = max(abs(U[s] - V[s]) for s in mdp.states)
        assert max(abs(BU[s] - BV[s]) for s in mdp.states) <= mdp.gamma * dist + 1e-12  # as in the community answer


def test_ch17_ex21():
    # 17-Making-Complex-Decision/ex_21
    refuse = lambda X: -1 / (1 - X)
    testify = lambda X: -5 * X / (1 - X)
    assert math.isclose(refuse(0.2), -1.25) and math.isclose(testify(0.2), -1.25)  # as in the community answer
    assert round(refuse(0.05), 3) == -1.053 and round(testify(0.05), 3) == -0.263  # as in the community answer
    # the same values by summing the discounted streams of payoffs
    for X in (0.05, 0.2, 0.5):
        assert math.isclose(sum(X ** t * -1 for t in range(2000)), refuse(X))
        assert math.isclose(sum(X ** t * -5 for t in range(1, 2000)), testify(X))
    assert math.isclose(brentq(lambda X: refuse(X) - testify(X), 0.01, 0.9), 0.2)  # as in the community answer


def test_ch17_ex25():
    # 17-Making-Complex-Decision/ex_25
    def expected(p, q):
        home = 2 * p + 0.22 * (2 * q + 1 * (0.9 - q) + 1 * 0.1)
        visitor = 2 * (0.78 - p) + 0.22 * (2 * (0.9 - q) + 1 * q + 1 * 0.1)
        return home, visitor

    rng = random.Random(25)
    for _ in range(200):
        p, q = rng.uniform(0, 0.78), rng.uniform(0, 0.9)
        home, visitor = expected(p, q)
        assert math.isclose(home, 2 * p + 0.22 * (1 + q))  # as in the community answer
        assert math.isclose(visitor, 1.56 - 2 * p + 0.22 * (1.9 - q))  # as in the community answer
        assert math.isclose(home + visitor, 2.198)  # as in the community answer
        pact = (1 + q > home) and (1.9 - q > visitor)
        assert pact == (0.039 + 0.39 * q < p < 0.39 + 0.39 * q)  # as in the community answer
    assert round(0.039 + 0.39 * 0.45, 2) == 0.21 and round(0.39 * 1.45, 2) == 0.57  # as in the community answer
