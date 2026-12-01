"""Tests for the exercises of chapter 21 (Reinforcement Learning)."""
import heapq
import random

import numpy as np

from aima.games import TicTacToe
from aima.mdp import MDP, GridMDP, best_policy, policy_evaluation, value_iteration
from aima.reinforcement_learning import (LinearDUEAgent, PassiveADPAgent, PassiveDUEAgent, PassiveTDAgent,
                                         QLearningAgent, linear_evaluation_player, pegasus, policy_rollout,
                                         reinforce, run_single_trial, td_self_play, tic_tac_toe_features)

north, south, west, east = (0, 1), (0, -1), (-1, 0), (1, 0)
OPTIMAL = {(0, 2): east, (1, 2): east, (2, 2): east, (3, 2): None, (0, 1): north, (2, 1): north,
           (3, 1): None, (0, 0): north, (1, 0): west, (2, 0): west, (3, 0): west}


def world_4x3():
    """The 4x3 world without discounting, as in the chapter."""
    return GridMDP([[-0.04, -0.04, -0.04, +1], [-0.04, None, -0.04, -1], [-0.04, -0.04, -0.04, -0.04]],
                   terminals=[(3, 2), (3, 1)], gamma=1.0)


def true_utilities(mdp, pi):
    return policy_evaluation(pi, {s: 0 for s in mdp.states}, mdp, k=500)


def test_ch21_ex1():
    # 21-Reinforcement-Learning/ex_1
    mdp = world_4x3()
    truth = true_utilities(mdp, OPTIMAL)
    random.seed(21)
    agents = [PassiveDUEAgent(OPTIMAL, mdp), PassiveADPAgent(OPTIMAL, mdp),
              PassiveTDAgent(OPTIMAL, mdp, alpha=lambda n: 60. / (59 + n))]
    for agent in agents:
        for _ in range(300):
            run_single_trial(agent, mdp)
            if isinstance(agent, PassiveDUEAgent):
                agent.estimate_U()
        for s in [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]:
            assert abs(agent.U[s] - truth[s]) < 0.15


class PrioritizedSweepingADPAgent(PassiveADPAgent):
    """Passive ADP that, after each transition, makes at most `budget` Bellman updates,
    taking the states in order of the size of their last change and adding the
    predecessors of every updated state to the queue."""

    def __init__(self, pi, mdp, budget=5):
        super().__init__(pi, mdp)
        self.budget = budget

    def __call__(self, percept):
        s1, r1 = percept
        mdp, s, a = self.mdp, self.s, self.a
        if s1 not in self.visited:
            self.U[s1] = mdp.reward[s1] = r1
            self.visited.add(s1)
        if s is not None:  # the model update of the ADP agent
            self.Nsa[(s, a)] += 1
            self.Ns1_sa[(s1, s, a)] += 1
            for (t, state, act), n in self.Ns1_sa.items():
                if (state, act) == (s, a):
                    mdp.P[(s, a)][t] = n / self.Nsa[(s, a)]
        queue, updates = [(0.0, s if s is not None else s1)], 0
        while queue and updates < self.budget:
            _, x = heapq.heappop(queue)
            if x in mdp.terminals or not mdp.T(x, self.pi[x]):
                continue
            new = mdp.reward[x] + mdp.gamma * sum(p * self.U.get(t, 0) for p, t in mdp.T(x, self.pi[x]))
            change = abs(new - self.U.get(x, 0))
            self.U[x] = new
            updates += 1
            for (pred, act), dist in list(mdp.P.items()):
                if x in dist and act == self.pi.get(pred):
                    heapq.heappush(queue, (-change * dist[x], pred))
        if s1 in mdp.terminals:
            self.s = self.a = None
        else:
            self.s, self.a = s1, self.pi[s1]
        return self.a


def test_ch21_ex3():
    # 21-Reinforcement-Learning/ex_3
    mdp = world_4x3()
    random.seed(3)
    full = PassiveADPAgent(OPTIMAL, mdp)
    for _ in range(150):
        run_single_trial(full, mdp)
    random.seed(3)
    sweeping = PrioritizedSweepingADPAgent(OPTIMAL, mdp, budget=8)
    for _ in range(150):
        run_single_trial(sweeping, mdp)
    for s in [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]:
        assert abs(sweeping.U[s] - full.U[s]) < 0.1
    # as in the community answer
    states = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]
    assert np.allclose([full.U[s] for s in states], [0.7013, 0.7579, 0.8064, 0.8627, 0.9136], atol=1e-4)
    assert np.allclose([sweeping.U[s] for s in states], [0.7010, 0.7576, 0.8062, 0.8626, 0.9135], atol=1e-4)
    assert max(abs(sweeping.U[s] - full.U[s]) for s in states) < 4e-4


class VacuumMDP(MDP):
    """Two squares; a state is (location, dirt in A, dirt in B), all visible to the agent;
    each step costs 0.1 per dirty square and the episode ends when both are clean."""

    def __init__(self, init):
        states = [(loc, a, b) for loc in 'AB' for a in (True, False) for b in (True, False)]
        terminals = [s for s in states if not s[1] and not s[2]]
        # a terminal state has the only action None (see MDP.actions), which leads nowhere
        transitions = {s: {None: []} if s in terminals else
                       {act: [(1.0, self.move(s, act))] for act in ('Left', 'Right', 'Suck')} for s in states}
        reward = {s: (1.0 if s in terminals else -0.1 * (s[1] + s[2]) - 0.05) for s in states}
        super().__init__(init, ['Left', 'Right', 'Suck'], terminals, transitions, reward, states, gamma=0.9)

    @staticmethod
    def move(s, act):
        loc, a, b = s
        if act == 'Suck':
            return loc, a and loc != 'A', b and loc != 'B'
        return ('A' if act == 'Left' else 'B'), a, b


def test_ch21_ex6():
    # 21-Reinforcement-Learning/ex_6
    random.seed(6)
    starts = [s for s in VacuumMDP(None).states if s[1] or s[2]]
    agent = QLearningAgent(VacuumMDP(starts[0]), Ne=3, Rplus=2, alpha=lambda n: 60. / (59 + n))
    for k in range(600):
        run_single_trial(agent, VacuumMDP(starts[k % len(starts)]))
    for start in starts:
        s, mdp = start, VacuumMDP(start)
        for _ in range(4):
            if s in mdp.terminals:
                break
            s = mdp.move(s, max(mdp.actlist, key=lambda a: agent.Q[s, a]))
        assert s in mdp.terminals
    # as in the community answer: the greedy plans are optimal and max_a Q(s, a) is the true utility
    plans = {}
    for start in starts:
        s, mdp, plans[start] = start, VacuumMDP(start), []
        while s not in mdp.terminals:
            plans[start].append(max(mdp.actlist, key=lambda a: agent.Q[s, a]))
            s = mdp.move(s, plans[start][-1])
    assert plans[('A', True, True)] == ['Suck', 'Right', 'Suck']
    assert plans[('A', False, True)] == ['Right', 'Suck'] and plans[('B', True, False)] == ['Left', 'Suck']
    assert plans[('A', True, False)] == plans[('B', False, True)] == ['Suck']
    for start, u in [(('A', True, True), 0.2225), (('A', True, False), 0.75), (('A', False, True), 0.525)]:
        mirror = ('B', start[2], start[1])
        for state in (start, mirror):
            assert abs(max(agent.Q[state, a] for a in mdp.actlist) - u) < 1e-3
    # value iteration on the same model: the greedy policy also cleans both squares
    mdp = VacuumMDP(None)
    U = value_iteration(mdp, 1e-6)
    pi = best_policy(mdp, U)
    assert all(pi[s] is None for s in mdp.terminals)
    for start in starts:
        s = start
        for _ in range(4):
            if s in mdp.terminals:
                break
            s = mdp.move(s, pi[s])
        assert s in mdp.terminals


def ten_by_ten(goal):
    grid = [[-0.04] * 10 for _ in range(10)]
    grid[9 - goal[1]][goal[0]] = 1.0
    return GridMDP(grid, terminals=[goal], gamma=1.0)


def test_ch21_ex7():
    # 21-Reinforcement-Learning/ex_7
    random.seed(7)
    mean_gap, errors = {}, {}
    for goal in [(9, 9), (4, 4)]:
        mdp = ten_by_ten(goal)
        planning = ten_by_ten(goal)
        planning.gamma = 0.999
        U = value_iteration(planning, 1e-4)
        # rounded, so that exact ties do not depend on the order of the float additions
        pi = {s: max(mdp.actions(s), key=lambda a: round(sum(p * U[t] for p, t in mdp.T(s, a)), 9))
              for s in mdp.states}
        tabular = PassiveDUEAgent(pi, mdp)
        linear = LinearDUEAgent(pi, mdp, lambda s: (1.0, s[0] / 9, s[1] / 9), alpha=0.05)
        starts = [s for s in mdp.states if s != goal]
        for _ in range(300):
            mdp.init = random.choice(starts)
            for agent in (tabular, linear):
                run_single_trial(agent, mdp)  # every trial ends in the +1 state
                assert agent.s_history[-1] == goal
                agent.estimate_U()
        linear_theta_44 = linear.theta
        seen = [s for s in tabular.U if s != goal]
        mean_gap[goal] = np.mean([abs(linear.utility(s) - tabular.U[s]) for s in seen])
        truth = policy_evaluation(pi, {s: 0 for s in mdp.states}, mdp, k=2000)
        errors[goal] = (np.mean([abs(tabular.U[s] - truth[s]) for s in seen]),
                        np.mean([abs(linear.utility(s) - truth[s]) for s in seen]))
    # U is about linear in x and y when the goal is in a corner, not when it is in the middle
    assert mean_gap[(9, 9)] < mean_gap[(4, 4)] / 2
    # as in the community answer: mean absolute errors (tabular, linear) w.r.t. the true utility
    random.seed(7)
    mdp = world_4x3()
    truth = true_utilities(mdp, OPTIMAL)
    tabular = PassiveDUEAgent(OPTIMAL, mdp)
    linear = LinearDUEAgent(OPTIMAL, mdp, lambda s: (1.0, s[0] / 3, s[1] / 2), alpha=0.05)
    starts = [s for s in mdp.states if s not in mdp.terminals]
    for _ in range(300):
        mdp.init = random.choice(starts)
        for agent in (tabular, linear):
            run_single_trial(agent, mdp)
            agent.estimate_U()
    errors['4x3'] = (np.mean([abs(tabular.U[s] - truth[s]) for s in starts]),
                     np.mean([abs(linear.utility(s) - truth[s]) for s in starts]))
    expected = {'4x3': (0.076, 0.117), (9, 9): (0.044, 0.020), (4, 4): (0.030, 0.145)}
    for world, values in expected.items():
        assert np.allclose(errors[world], values, atol=1e-3)
    assert np.allclose(linear_theta_44, [0.94, -0.08, -0.05], atol=5e-3)


def play_tic_tac_toe(game, x, o):
    state = game.initial
    while not game.terminal_test(state):
        state = game.result(state, (x if state.to_move == 'X' else o)(game, state))
    return state.utility


def test_ch21_ex9(seed=9):
    # 21-Reinforcement-Learning/ex_9
    game = TicTacToe()
    weights = td_self_play(game, tic_tac_toe_features, episodes=1500, alpha=0.02, rng=random.Random(seed))
    assert weights[2] > 0 > weights[3]  # the centre is worth having
    assert weights[7] < 0 < weights[4]  # a pair of the player to move wins
    learned = linear_evaluation_player(weights, tic_tac_toe_features, depth=2)
    untrained = linear_evaluation_player([0.0] * len(weights), tic_tac_toe_features, depth=2)
    rng = random.Random(seed)

    def random_player(game, state):
        return rng.choice(game.actions(state))

    def outcomes(player, games=100):
        """(won, drawn, lost) as X and as O against the random player."""
        as_x = [play_tic_tac_toe(game, player, random_player) for _ in range(games)]
        as_o = [-play_tic_tac_toe(game, random_player, player) for _ in range(games)]
        return [(sum(u > 0 for u in us), sum(u == 0 for u in us), sum(u < 0 for u in us))
                for us in (as_x, as_o)]

    learned_results, untrained_results = outcomes(learned), outcomes(untrained)
    learned_x, learned_o = (r[2] for r in learned_results)
    untrained_x, untrained_o = (r[2] for r in untrained_results)
    assert learned_x == 0 and learned_x + learned_o < untrained_x + untrained_o
    # as in the community answer
    assert np.allclose(weights, [0.023, 0.053, 0.478, -0.255, 0.389, -0.099, 0.053, -1.212], atol=1e-3)
    assert learned_results == [(98, 2, 0), (93, 7, 0)]
    assert untrained_results == [(88, 8, 4), (74, 19, 7)]


def test_ch21_ex11():
    # 21-Reinforcement-Learning/ex_11
    mdp = GridMDP([[-0.04, -0.04, -0.04, +1], [-0.04, None, -0.04, -1], [-0.04, -0.04, -0.04, -0.04]],
                  terminals=[(3, 2), (3, 1)], gamma=0.9)
    rng = random.Random(2111)
    scenarios = [[rng.random() for _ in range(200)] for _ in range(30)]

    def value(theta):
        return np.mean([policy_rollout(mdp, theta, rs)[0] for rs in scenarios])

    initial = value({})
    assert value(reinforce(mdp, episodes=200, alpha=0.1, rng=rng)) > initial + 0.1
    theta, best = pegasus(mdp, scenarios=20, steps=80, rng=rng)
    assert best > initial + 0.1 and value(theta) > initial


class DeterministicGridMDP(GridMDP):
    def calculate_T(self, state, action):
        return [(1.0, self.go(state, action))] if action else [(0.0, state)]


def fit_residual(states, U, features):
    X = np.array([[1.0] + [f(s) for f in features] for s in states])
    y = np.array([U[s] for s in states])
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(np.sum((X @ coefficients - y) ** 2))


def test_ch21_ex10():
    # 21-Reinforcement-Learning/ex_10
    for goal in [(9, 9), (4, 4)]:
        grid = [[-0.04] * 10 for _ in range(10)]
        grid[9 - goal[1]][goal[0]] = 1.0
        mdp = DeterministicGridMDP(grid, terminals=[goal], gamma=1.0)
        U = value_iteration(mdp, 1e-9)
        # with deterministic moves the utility is 1 minus 0.04 per step to the goal
        for s in mdp.states:
            d = abs(s[0] - goal[0]) + abs(s[1] - goal[1])
            assert abs(U[s] - (1 - 0.04 * d)) < 1e-6
        states = sorted(mdp.states)
        linear = fit_residual(states, U, [lambda s: s[0], lambda s: s[1]])
        with_distance = fit_residual(states, U, [lambda s: s[0], lambda s: s[1],
                                                 lambda s: abs(s[0] - goal[0]) + abs(s[1] - goal[1])])
        assert with_distance < 1e-9 and with_distance <= linear + 1e-9
        if goal == (9, 9):
            assert linear < 1e-9  # with the goal in a corner U is linear in x and y
        else:
            assert linear > 0.5  # x and y alone cannot fit a peak in the middle
    # as in the community answer: the least-squares plane in the book's coordinates (1 to 10)
    # and its sum of squared residuals, for (a) the +1 at (10,10), (b) with the -1 at (10,1),
    # (c) with obstacles, (d) with the wall from (5,2) to (5,9), and (e) the +1 at (5,5)
    def plane(goal, bad=None, blocked=()):
        grid = [[-0.04] * 10 for _ in range(10)]
        grid[9 - goal[1]][goal[0]] = 1.0
        if bad:
            grid[9 - bad[1]][bad[0]] = -1.0
        for x, y in blocked:
            grid[9 - y][x] = None
        mdp = DeterministicGridMDP(grid, terminals=[goal] + ([bad] if bad else []), gamma=1.0)
        U = value_iteration(mdp, 1e-9)
        states = sorted(mdp.states)
        X = np.array([[1.0, x + 1, y + 1] for x, y in states])
        y = np.array([U[s] for s in states])
        theta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return theta, float(np.sum((X @ theta - y) ** 2))

    expected = [(plane((9, 9)), [0.2, 0.04, 0.04], 0.0),
                (plane((9, 9), (9, 0)), [0.1836, 0.0311, 0.0489], 2.5307),
                (plane((9, 9), (9, 0), [(0, 1), (0, 4), (2, 6), (3, 5), (5, 4),
                                        (5, 9), (6, 1), (6, 2), (7, 3), (8, 3)]),
                 [0.1798, 0.0319, 0.0475], 2.5857),
                (plane((9, 9), (9, 0), [(4, y) for y in range(1, 9)]), [0.1796, 0.0311, 0.0494], 2.5259),
                (plane((4, 4)), [0.8667, -0.0061, -0.0061], 0.6594)]
    for (theta, sse), coefficients, residual in expected:
        assert np.allclose(theta, coefficients, atol=1e-4) and abs(sse - residual) < 1e-4
