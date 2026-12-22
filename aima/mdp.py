"""
Markov Decision Processes (Chapter 17)

First we define an MDP, and the special case of a GridMDP, in which
states are laid out in a 2-dimensional grid. We also represent a policy
as a dictionary of {state: action} pairs, and a Utility function as a
dictionary of {state: number} pairs. We then define the value_iteration
and policy_iteration algorithms.
"""

import random
from collections import defaultdict

import numpy as np
from scipy.optimize import linprog

from aima.utils import vector_add, orientations, turn_right, turn_left


class MDP:
    """A Markov Decision Process, defined by an initial state, transition model,
    and reward function. We also keep track of a gamma value, for use by
    algorithms. The transition model is represented somewhat differently from
    the text. Instead of P(s' | s, a) being a probability number for each
    state/state/action triplet, we instead have T(s, a) return a
    list of (p, s') pairs. We also keep track of the possible states,
    terminal states, and actions for each state. [Page 646]"""

    def __init__(self, init, actlist, terminals, transitions=None, reward=None, states=None, gamma=0.9):
        if not (0 < gamma <= 1):
            raise ValueError("An MDP must have 0 < gamma <= 1")

        # collect states from transitions table if not passed.
        self.states = states or self.get_states_from_transitions(transitions)

        self.init = init

        if isinstance(actlist, list):
            # if actlist is a list, all states have the same actions
            self.actlist = actlist

        elif isinstance(actlist, dict):
            # if actlist is a dict, different actions for each state
            self.actlist = actlist

        elif isinstance(actlist, set):
            # if actlist is a set, convert it to a list so actions are indexable
            self.actlist = list(actlist)

        self.terminals = terminals
        self.transitions = transitions or {}
        if not self.transitions:
            print("Warning: Transition table is empty.")

        self.gamma = gamma

        self.reward = reward or {s: 0 for s in self.states}

        # self.check_consistency()

    def R(self, state):
        """Return a numeric reward for this state."""

        return self.reward[state]

    def T(self, state, action):
        """Transition model. From a state and an action, return a list
        of (probability, result-state) pairs."""

        if not self.transitions:
            raise ValueError("Transition model is missing")
        else:
            return self.transitions[state][action]

    def actions(self, state):
        """Return a list of actions that can be performed in this state: the actions of
        actlist, or actlist[state] when actlist is a dict from states to their actions,
        and [None] in a terminal state. Override this method if you need to specialize
        by state in another way."""

        if state in self.terminals:
            return [None]
        if isinstance(self.actlist, dict):
            return self.actlist[state]
        return self.actlist

    def get_states_from_transitions(self, transitions):
        """Return the set of all states mentioned in the transition model, both as source
        states and as reachable next states (or None if transitions is not a dict)."""
        if isinstance(transitions, dict):
            s1 = set(transitions.keys())
            s2 = set(tr[1] for actions in transitions.values()
                     for effects in actions.values()
                     for tr in effects)
            return s1.union(s2)
        else:
            print('Could not retrieve states from transitions')
            return None

    def check_consistency(self):
        """Assert that the MDP is well formed: the states match those in the transitions,
        the initial and terminal states are valid, rewards are defined for every state, and
        each action's outcome probabilities sum to 1."""

        # check that all states in transitions are valid
        assert set(self.states) == self.get_states_from_transitions(self.transitions)

        # check that init is a valid state
        assert self.init in self.states

        # check reward for each state
        assert set(self.reward.keys()) == set(self.states)

        # check that all terminals are valid states
        assert all(t in self.states for t in self.terminals)

        # check that probability distributions for all actions sum to 1
        for s1, actions in self.transitions.items():
            for a in actions.keys():
                s = 0
                for o in actions[a]:
                    s += o[0]
                assert abs(s - 1) < 0.001


class MDP2(MDP):
    """
    Inherits from MDP. Handles terminal states, and transitions to and from terminal states better.
    """

    def __init__(self, init, actlist, terminals, transitions, reward=None, gamma=0.9):
        MDP.__init__(self, init, actlist, terminals, transitions, reward, gamma=gamma)

    def T(self, state, action):
        """Return a list of (probability, next-state) pairs for taking the action in the
        given state; a None action stays in place with probability 0.0."""
        if action is None:
            return [(0.0, state)]
        else:
            return self.transitions[state][action]


class GridMDP(MDP):
    """A two-dimensional grid MDP, as in [Figure 17.1]. All you have to do is
    specify the grid as a list of lists of rewards; use None for an obstacle
    (unreachable state). Also, you should specify the terminal states.
    An action is an (x, y) unit vector; e.g. (1, 0) means move east."""

    def __init__(self, grid, terminals, init=(0, 0), gamma=.9):
        grid.reverse()  # because we want row 0 on bottom, not on top
        reward = {}
        states = set()
        self.rows = len(grid)
        self.cols = len(grid[0])
        self.grid = grid
        for x in range(self.cols):
            for y in range(self.rows):
                if grid[y][x] is not None:  # a reward of 0 is a state too
                    states.add((x, y))
                    reward[(x, y)] = grid[y][x]
        self.states = states
        actlist = orientations
        transitions = {}
        for s in states:
            transitions[s] = {}
            for a in actlist:
                transitions[s][a] = self.calculate_T(s, a)
        MDP.__init__(self, init, actlist=actlist,
                     terminals=terminals, transitions=transitions,
                     reward=reward, states=states, gamma=gamma)

    def calculate_T(self, state, action):
        """Return the (probability, next-state) outcomes for the intended action: 0.8 of
        moving as intended and 0.1 each of veering to the right or left."""
        if action:
            return [(0.8, self.go(state, action)),
                    (0.1, self.go(state, turn_right(action))),
                    (0.1, self.go(state, turn_left(action)))]
        else:
            return [(0.0, state)]

    def T(self, state, action):
        """Return the list of (probability, next-state) pairs for the action in the given
        state; a falsy action stays in place with probability 0.0."""
        return self.transitions[state][action] if action else [(0.0, state)]

    def go(self, state, direction):
        """Return the state that results from going in this direction."""

        state1 = vector_add(state, direction)
        return state1 if state1 in self.states else state

    def to_grid(self, mapping):
        """Convert a mapping from (x, y) to v into a [[..., v, ...]] grid."""

        return list(reversed([[mapping.get((x, y), None)
                               for x in range(self.cols)]
                              for y in range(self.rows)]))

    def to_arrows(self, policy):
        """Render a policy as a grid of arrow characters (``>``, ``^``, ``<``, ``v``, with
        ``.`` for a None action) laid out to match the grid."""
        chars = {(1, 0): '>', (0, 1): '^', (-1, 0): '<', (0, -1): 'v', None: '.'}
        return self.to_grid({s: chars[a] for (s, a) in policy.items()})


def gen_grid(n_rows=3, n_cols=4, terminals=((3, 2), (3, 1)), main_reward=-0.04,
             terminal_rewards=(1, -1), block_coords=((1, 1),)):
    """Generate a grid (list of lists of rewards) of arbitrary size in the format
    accepted by GridMDP, e.g. GridMDP(gen_grid(...), terminals=[...]).
    n_rows, n_cols: grid dimensions.
    terminals: (x, y) coordinates of the terminal cells.
    main_reward: reward for every non-terminal, non-blocked cell.
    terminal_rewards: reward for each cell in terminals (paired by position).
    block_coords: (x, y) coordinates of obstacles (set to None / unreachable)."""
    grid = [[main_reward] * n_cols for _ in range(n_rows)]
    for (x, y), reward in zip(terminals, terminal_rewards):
        grid[y][x] = reward
    for x, y in block_coords:
        grid[y][x] = None
    grid.reverse()  # row 0 at the bottom, matching GridMDP's convention
    return grid


# ______________________________________________________________________________


""" [Figure 17.1]
A 4x3 grid environment that presents the agent with a sequential decision problem.
"""

sequential_decision_environment = GridMDP([[-0.04, -0.04, -0.04, +1],
                                           [-0.04, None, -0.04, -1],
                                           [-0.04, -0.04, -0.04, -0.04]],
                                          terminals=[(3, 2), (3, 1)])


# ______________________________________________________________________________


def q_value(mdp, s, a, U):
    """Return the Q-value of taking action ``a`` in state ``s`` given the utility estimates
    ``U``, i.e. the expected sum of the immediate reward and the discounted utility of the
    successor states. With no action it falls back to the reward of ``s``."""
    if not a:
        return mdp.R(s)
    res = 0
    for p, s_prime in mdp.T(s, a):
        res += p * (mdp.R(s) + mdp.gamma * U[s_prime])
    return res


def value_iteration(mdp, epsilon=0.001):
    """Solving an MDP by value iteration. [Figure 17.4]"""

    U1 = {s: 0 for s in mdp.states}
    R, T, gamma = mdp.R, mdp.T, mdp.gamma
    while True:
        U = U1.copy()
        delta = 0
        for s in mdp.states:
            U1[s] = R(s) + gamma * max(sum(p * U[s1] for (p, s1) in T(s, a))
                                       for a in mdp.actions(s))
            delta = max(delta, abs(U1[s] - U[s]))
        if delta <= epsilon * (1 - gamma) / gamma:
            return U


def value_iteration_sequence(mdp, k, reward=None, U0=None):
    """[Figure 17.6] The first k steps of value iteration, as the list [V_0, ..., V_k]
    of the utility estimates, each a dict from states to numbers. Each step is the
    Bellman update of the 4th edition, with the reward on the transitions:
    V_i+1(s) = max_a sum_s' P(s' | s, a) [R(s, a, s') + gamma V_i(s')].
    reward is the function R(s, a, s'); by default it is mdp.R(s), the reward of the
    state that is left, and then the update is the one of value_iteration, so that
    V_k tends to its result. A terminal state, where no action applies, has value
    R(s) with the default reward and 0 with a given one (the reward of reaching it
    being on the transitions into it). V_0 is U0, or 0 in every state.
    >>> V = value_iteration_sequence(sequential_decision_environment, 2)
    >>> V[1][(2, 2)], round(V[2][(2, 2)], 4)
    (-0.04, 0.6728)"""
    gamma = mdp.gamma
    V = [dict(U0) if U0 is not None else {s: 0 for s in mdp.states}]
    for _ in range(k):
        U, U1 = V[-1], {}
        for s in mdp.states:
            actions = [a for a in mdp.actions(s) if a is not None]
            if not actions:
                U1[s] = mdp.R(s) if reward is None else 0
            elif reward is None:
                U1[s] = mdp.R(s) + gamma * max(sum(p * U[s1] for (p, s1) in mdp.T(s, a))
                                               for a in actions)
            else:
                U1[s] = max(sum(p * (reward(s, a, s1) + gamma * U[s1]) for (p, s1) in mdp.T(s, a))
                            for a in actions)
        V.append(U1)
    return V


def best_policy(mdp, U):
    """Given an MDP and a utility function U, determine the best policy,
    as a mapping from state to action. [Equation 17.4]"""

    pi = {}
    for s in mdp.states:
        pi[s] = max(mdp.actions(s), key=lambda a: expected_utility(a, s, U, mdp))
    return pi


def expected_utility(a, s, U, mdp):
    """The expected utility of doing a in state s, according to the MDP and U."""

    return sum(p * U[s1] for (p, s1) in mdp.T(s, a))


# ______________________________________________________________________________


def policy_iteration(mdp):
    """Solve an MDP by policy iteration [Figure 17.7]"""

    U = {s: 0 for s in mdp.states}
    pi = {s: random.choice(mdp.actions(s)) for s in mdp.states}
    while True:
        U = policy_evaluation(pi, U, mdp)
        unchanged = True
        for s in mdp.states:
            a = max(mdp.actions(s), key=lambda a: expected_utility(a, s, U, mdp))
            if a != pi[s]:
                pi[s] = a
                unchanged = False
        if unchanged:
            return pi


def policy_evaluation(pi, U, mdp, k=20):
    """Return an updated utility mapping U from each state in the MDP to its
    utility, using an approximation (modified policy iteration)."""

    R, T, gamma = mdp.R, mdp.T, mdp.gamma
    for i in range(k):
        for s in mdp.states:
            U[s] = R(s) + gamma * sum(p * U[s1] for (p, s1) in T(s, pi[s]))
    return U


class POMDP(MDP):
    r"""A Partially Observable Markov Decision Process [Section 17.4], defined by
    a transition model P(s'\|s,a), actions A(s), a reward function and a sensor
    model P(e\|s), all given as matrices on the states, the actions and the
    percepts numbered from 0 (the actions are strings of these numbers):
    transitions[a][s][s'] = P(s'\|s,a), evidences[a][s'][e] = P(e\|s') (after the
    action a), and rewards[a][s][s'] = R(s,a,s') or rewards[a][s] = R(s,a), the
    reward of doing a in s (which, if it does not depend on a, is the R(s) of the
    third edition of the book). We also keep track of a gamma value, for use by
    algorithms."""

    def __init__(self, actions, transitions=None, evidences=None, rewards=None, states=None, gamma=0.95):
        """Initialize variables of the pomdp"""

        if not (0 < gamma <= 1):
            raise ValueError('A POMDP must have 0 < gamma <= 1')

        self.states = states
        self.actions = actions

        # transition model cannot be undefined
        self.t_prob = transitions or {}
        if not self.t_prob:
            print('Warning: Transition model is undefined')

        # sensor model cannot be undefined
        self.e_prob = evidences or {}
        if not self.e_prob:
            print('Warning: Sensor model is undefined')

        self.gamma = gamma
        self.rewards = rewards

    def remove_dominated_plans(self, input_values):
        """
        REMOVE-DOMINATED-PLANS of [Figure 17.16]: input_values maps each action to the
        utility vectors of the plans that start with it, and the plans kept are those
        whose vector is the best one on some belief state (see remove_dominated).
        """
        plans = prune_plans([(action, alpha) for action in input_values for alpha in input_values[action]])
        mapping = defaultdict(list)
        for action, alpha in plans:
            mapping[action].append(alpha)
        return mapping

    def remove_dominated_plans_fast(self, input_values):
        """
        Remove dominated plans using approximations, for two-state POMDPs.
        Resamples the upper boundary at intervals of 100 and
        finds the maximum values at these points.
        """

        values = [val for action in input_values for val in input_values[action]]
        values.sort(key=lambda x: x[0], reverse=True)

        best = []
        sr = 100
        for i in range(sr + 1):
            x = i / float(sr)
            maximum = (values[0][1] - values[0][0]) * x + values[0][0]
            tgt = values[0]
            for value in values:
                val = (value[1] - value[0]) * x + value[0]
                if val > maximum:
                    maximum = val
                    tgt = value

            if all(any(tgt != v) for v in best):
                best.append(np.array(tgt))

        return self.generate_mapping(best, input_values)

    def generate_mapping(self, best, input_values):
        """Generate mappings after removing dominated plans"""

        mapping = defaultdict(list)
        for value in best:
            for action in input_values:
                if any(all(value == v) for v in input_values[action]):
                    mapping[action].append(value)

        return mapping

    def max_difference(self, U1, U2):
        """MAX-DIFFERENCE(U, U') of [Figure 17.16]: the largest difference, over the
        belief states b, between the two utility functions, each the maximum over its
        plans of alpha . b; for two states it is attained at 0, at 1 or at a breakpoint
        of one of the two upper envelopes, and otherwise it is computed by the linear
        programs of alpha_advantage."""
        A1 = np.array([alpha for plans in U1.values() for alpha in plans], dtype=float)
        A2 = np.array([alpha for plans in U2.values() for alpha in plans], dtype=float)
        if A1.shape[1] == 2:
            x = np.concatenate([[0.0, 1.0], upper_envelope_2(A1)[1], upper_envelope_2(A2)[1]])
            b = np.stack([1 - x, x], axis=1)
            return float(np.max(np.abs(np.max(b @ A1.T, axis=1) - np.max(b @ A2.T, axis=1))))
        return max(0.0, max(alpha_advantage(alpha, A2) for alpha in A1),
                   max(alpha_advantage(alpha, A1) for alpha in A2))


def alpha_advantage(alpha, others):
    """Return the largest amount, over the belief states b, by which alpha . b exceeds
    max_{beta in others} beta . b, i.e., the optimal value of the linear program

        max  alpha . b - t   s.t.   t >= beta . b  (beta in others),  sum_s b(s) = 1,  b >= 0;

    it is positive if and only if alpha is better than all the others on some belief
    state, and without others it is the largest component of alpha."""
    alpha = np.asarray(alpha, dtype=float)
    if len(others) == 0:
        return float(np.max(alpha))
    n = len(alpha)
    # the variables are b(0), ..., b(n - 1) and t; linprog minimizes -(alpha . b - t)
    result = linprog(np.append(-alpha, 1.0),
                     A_ub=np.hstack([np.asarray(others, dtype=float), -np.ones((len(others), 1))]),
                     b_ub=np.zeros(len(others)), A_eq=np.append(np.ones(n), 0.0)[np.newaxis, :], b_eq=[1.0],
                     bounds=[(0, None)] * n + [(None, None)], method='highs')
    return -result.fun


def upper_envelope_2(alphas, tolerance=1e-12):
    """For two states, where the belief state is b = (1 - x, x) and each utility vector
    alpha is the line alpha(0) + (alpha(1) - alpha(0)) x on [0, 1], return the indices
    of the lines of the upper envelope, from left to right (i.e., by increasing slope),
    and the abscissae of the breakpoints between consecutive ones; a line is kept only
    if it is the best one on an interval longer than the tolerance (of two equal lines,
    the first is kept)."""
    alphas = np.asarray(alphas, dtype=float)
    intercepts, slopes = alphas[:, 0], alphas[:, 1] - alphas[:, 0]
    # by increasing slope, and for equal slopes by decreasing intercept (first index first)
    order = np.lexsort((np.arange(len(alphas)), -intercepts, slopes))
    hull, starts = [], []  # the lines of the envelope and the abscissae where they start

    def meet(i, j):
        return (intercepts[i] - intercepts[j]) / (slopes[j] - slopes[i])

    for i in order:
        if hull and slopes[i] == slopes[hull[-1]]:
            continue  # parallel to a line with a larger intercept (or equal)
        while hull:
            x = meet(hull[-1], i)
            if x <= starts[-1] + tolerance:
                hull.pop()
                starts.pop()
            else:
                break
        if not hull:
            hull.append(i)
            starts.append(-np.inf)
        elif x < 1 - tolerance:
            hull.append(i)
            starts.append(x)
    # the lines that start before 0 and are overtaken there are not on [0, 1]
    while len(hull) > 1 and starts[1] <= tolerance:
        hull.pop(0)
        starts.pop(0)
    return [int(i) for i in hull], starts[1:]


def remove_dominated(alphas, tolerance=1e-9):
    """Return the indices of the utility vectors that are the best one on some belief
    state: the upper envelope for two states, and otherwise the vectors whose
    alpha_advantage against all the others exceeds the tolerance (after discarding
    the duplicates and the vectors dominated componentwise, which is cheap)."""
    alphas = np.asarray(alphas, dtype=float)
    if alphas.shape[1] == 2:
        return upper_envelope_2(alphas)[0]
    candidates = []
    for k, alpha in enumerate(alphas):
        if not any(np.all(alpha <= alphas[j] + tolerance) for j in candidates):
            candidates = [j for j in candidates if not np.all(alphas[j] <= alpha + tolerance)]
            candidates.append(k)
    return [k for k in candidates
            if alpha_advantage(alphas[k], [alphas[j] for j in candidates if j != k]) > tolerance]


def prune_plans(plans):
    """Keep, of a list of (action, alpha) pairs, those whose utility vector alpha is the
    best one on some belief state (see remove_dominated), sorted by decreasing utility
    in state 0."""
    kept = [plans[k] for k in remove_dominated([alpha for _, alpha in plans])]
    return sorted(kept, key=lambda plan: -plan[1][0])


class Matrix:
    """Matrix operations class"""

    @staticmethod
    def add(A, B):
        """Add two matrices A and B"""

        res = []
        for i in range(len(A)):
            row = []
            for j in range(len(A[0])):
                row.append(A[i][j] + B[i][j])
            res.append(row)
        return res

    @staticmethod
    def scalar_multiply(a, B):
        """Multiply scalar a to matrix B"""

        for i in range(len(B)):
            for j in range(len(B[0])):
                B[i][j] = a * B[i][j]
        return B

    @staticmethod
    def multiply(A, B):
        """Multiply two matrices A and B element-wise"""

        matrix = []
        for i in range(len(A)):
            row = []
            for j in range(len(A[0])):
                row.append(A[i][j] * B[i][j])
            matrix.append(row)

        return matrix

    @staticmethod
    def matmul(A, B):
        """Inner-product of two matrices"""

        return [[sum(ele_a * ele_b for ele_a, ele_b in zip(row_a, col_b)) for col_b in list(zip(*B))] for row_a in A]

    @staticmethod
    def transpose(A):
        """Transpose a matrix"""

        return [list(i) for i in zip(*A)]


def pomdp_value_iteration(pomdp, epsilon=0.1):
    """[Figure 17.16] Solving a POMDP by value iteration on conditional plans. Each
    iteration builds, from the set U of plans, the plans made of an action a and, for
    each percept e, a plan p_e of U, whose utility vector is that of [Equation 17.18]

        alpha(s) = sum_s' P(s' | s, a) [R(s, a, s') + gamma sum_e P(e | s') alpha_{p_e}(s')],

    removes the dominated plans (remove_dominated_plans) and stops when
    MAX-DIFFERENCE(U, U') <= epsilon (1 - gamma) / gamma. It then returns U' (as a dict
    from each action to the utility vectors of the plans that start with it) rather
    than the U of the figure, since by the contraction property U' is within epsilon
    of the true utility function, while U is only within epsilon / gamma of it; as
    the iterates approach the true utility at the rate gamma, the error can be close
    to this bound (it is 0.93 for epsilon = 1 and gamma = 0.9 in exercise 17.17), and
    accurate utilities need a small epsilon.

    The rewards can be R(s, a, s') or R(s, a) (see POMDP); the empty plan of the first
    iteration has utility R(s) if the rewards do not depend on the action, as in the
    figure, and 0 otherwise. Any numbers of states, actions and percepts are handled:
    REMOVE-DOMINATED-PLANS and MAX-DIFFERENCE are solved exactly, through the upper
    envelope of the lines on the belief segment for two states and by linear programs
    otherwise, and the plans are combined one percept at a time, removing the
    dominated partial sums after each one (incremental pruning), which gives the same
    plans as the combination of all the percepts at once, much faster. Of course, the
    number of plans can grow exponentially with the iterations, so that only small
    POMDPs (and, with more than two states, very small ones) are solved in practice."""
    T = np.asarray(pomdp.t_prob, dtype=float)
    E = np.asarray(pomdp.e_prob, dtype=float)
    R = np.asarray(pomdp.rewards, dtype=float)
    if R.ndim == 3:  # R(s, a, s'): the expected reward of doing a in s
        R = np.sum(T * R, axis=2)
    gamma = pomdp.gamma

    alpha0 = R[0] if np.allclose(R, R[0]) else np.zeros(len(pomdp.states))
    U1 = {'': [alpha0]}
    while True:
        U = U1
        alphas = np.array([alpha for plans in U.values() for alpha in plans])
        U1 = defaultdict(list)
        for a, action in enumerate(pomdp.actions):
            # the sums R(s, a) + gamma sum_e sum_s' P(s' | s, a) P(e | s') alpha_e(s'), one e at a time
            partial = R[a][np.newaxis, :]
            for e in range(E.shape[2]):
                future = gamma * (alphas * E[a][:, e]) @ T[a].T
                partial = (partial[:, np.newaxis, :] + future[np.newaxis, :, :]).reshape(-1, len(R[a]))
                partial = partial[remove_dominated(partial)]
            U1[action] = list(partial)
        U1 = pomdp.remove_dominated_plans(U1)
        if pomdp.max_difference(U, U1) <= epsilon * (1 - gamma) / gamma:
            return U1


def update_belief(pomdp, belief, action, observation):
    """
    [Equation 17.17]
    POMDP filtering: update the belief state (a probability distribution over the
    states) after executing 'action' and perceiving 'observation'. The prediction
    step propagates the belief through the transition model and the update step
    weights it by the sensor model, then renormalizes::

        b'(s') = alpha * P(o | s') * sum_s P(s' | s, a) b(s)
    """
    transition, sensor = pomdp.t_prob[int(action)], pomdp.e_prob[int(action)]
    n = len(belief)
    # prediction: b_pred(s') = sum_s b(s) P(s' | s, a)
    predicted = [sum(belief[s] * transition[s][sp] for s in range(n)) for sp in range(n)]
    # update: weight each predicted state by the likelihood of the observation
    updated = [sensor[sp][observation] * predicted[sp] for sp in range(n)]
    total = sum(updated)
    return [b / total for b in updated] if total else predicted


def pomdp_lookahead(pomdp, belief, depth):
    """
    [Section 17.5 - Dynamic Decision Networks]
    Online decision making for a POMDP modeled as a dynamic decision network
    (DDN): the network is projected 'depth' steps into the future and solved by
    belief-state expectimax search. Decision nodes range over the belief states
    and chance nodes branch over the possible observations, with the belief
    updated by POMDP filtering ([Equation 17.17]) along each branch. Returns the
    action that maximizes the expected discounted utility from 'belief'. A
    look-ahead of depth 0 has no decision node, so no action is defined for it,
    and a depth below 1 raises ValueError.
    """
    if depth < 1:
        raise ValueError('pomdp_lookahead needs a depth of at least 1, got {}'.format(depth))

    def utility(belief, depth):
        if depth <= 0:
            return 0
        return max(q_value(belief, action, depth) for action in pomdp.actions)

    def q_value(belief, action, depth):
        # expected immediate reward of taking 'action' in the current belief
        reward = sum(belief[s] * pomdp.rewards[int(action)][s] for s in range(len(belief)))
        # expectation over the possible observations of the next belief's utility
        sensor = pomdp.e_prob[int(action)]
        predicted = [sum(belief[s] * pomdp.t_prob[int(action)][s][sp] for s in range(len(belief)))
                     for sp in range(len(belief))]
        future = 0
        for observation in range(len(sensor[0])):
            # P(observation | belief, action)
            p_o = sum(predicted[sp] * sensor[sp][observation] for sp in range(len(belief)))
            if p_o > 0:
                future += p_o * utility(update_belief(pomdp, belief, action, observation), depth - 1)
        return reward + pomdp.gamma * future

    return max(pomdp.actions, key=lambda action: q_value(belief, action, depth))


__doc__ += """
>>> pi = best_policy(sequential_decision_environment, value_iteration(sequential_decision_environment, .01))

>>> sequential_decision_environment.to_arrows(pi)
[['>', '>', '>', '.'], ['^', None, '^', '.'], ['^', '>', '^', '<']]

>>> from utils import print_table

>>> print_table(sequential_decision_environment.to_arrows(pi))
>   >      >   .
^   None   ^   .
^   >      ^   <

>>> print_table(sequential_decision_environment.to_arrows(policy_iteration(sequential_decision_environment)))
>   >      >   .
^   None   ^   .
^   >      ^   <
"""  # noqa

"""
s = { 'a' : {	'plan1' : [(0.2, 'a'), (0.3, 'b'), (0.3, 'c'), (0.2, 'd')],
                'plan2' : [(0.4, 'a'), (0.15, 'b'), (0.45, 'c')],
                'plan3' : [(0.2, 'a'), (0.5, 'b'), (0.3, 'c')],
                 },
      'b' : {	'plan1' : [(0.2, 'a'), (0.6, 'b'), (0.2, 'c'), (0.1, 'd')],
                'plan2' : [(0.6, 'a'), (0.2, 'b'), (0.1, 'c'), (0.1, 'd')],
                'plan3' : [(0.3, 'a'), (0.3, 'b'), (0.4, 'c')],
                },
        'c' : {	'plan1' : [(0.3, 'a'), (0.5, 'b'), (0.1, 'c'), (0.1, 'd')],
                'plan2' : [(0.5, 'a'), (0.3, 'b'), (0.1, 'c'), (0.1, 'd')],
                'plan3' : [(0.1, 'a'), (0.3, 'b'), (0.1, 'c'), (0.5, 'd')],
                },
    }
"""
