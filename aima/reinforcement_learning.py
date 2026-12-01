"""Reinforcement Learning (Chapter 21)"""

import math
import random
from collections import defaultdict

from aima.games import alpha_beta_cutoff_search
from aima.mdp import MDP, policy_evaluation


class PassiveDUEAgent:
    """
    Passive (non-learning) agent that uses direct utility estimation
    on a given MDP and policy::

        import sys
        from aima.mdp import sequential_decision_environment
        north = (0, 1)
        south = (0,-1)
        west = (-1, 0)
        east = (1, 0)
        policy = {(0, 2): east, (1, 2): east, (2, 2): east, (3, 2): None, (0, 1): north, (2, 1): north,
                  (3, 1): None, (0, 0): north, (1, 0): west, (2, 0): west, (3, 0): west,}
        agent = PassiveDUEAgent(policy, sequential_decision_environment)
        for i in range(200):
            run_single_trial(agent,sequential_decision_environment)
            agent.estimate_U()
        agent.U[(0, 0)] > 0.2
        True
    """

    def __init__(self, pi, mdp):
        self.pi = pi
        self.mdp = mdp
        self.U = {}
        self.s = None
        self.a = None
        self.s_history = []
        self.r_history = []
        self.init = mdp.init

    def __call__(self, percept):
        s1, r1 = percept
        self.s_history.append(s1)
        self.r_history.append(r1)
        ##
        ##
        if s1 in self.mdp.terminals:
            self.s = self.a = None
        else:
            self.s, self.a = s1, self.pi[s1]
        return self.a

    def estimate_U(self):
        """Update utility estimates from the most recent completed trial by direct
        utility estimation: average the observed reward-to-go for each visited state,
        blend it with the running estimate, and reset the trial history. Must be
        called only once the MDP has reached a terminal state."""
        # this function can be called only if the MDP has reached a terminal state
        # it will also reset the mdp history
        assert self.a is None, 'MDP is not in terminal state'
        assert len(self.s_history) == len(self.r_history)
        # calculating the utilities based on the current iteration
        U2 = {s: [] for s in set(self.s_history)}
        for i in range(len(self.s_history)):
            s = self.s_history[i]
            U2[s] += [sum(self.r_history[i:])]
        U2 = {k: sum(v) / max(len(v), 1) for k, v in U2.items()}
        # resetting history
        self.s_history, self.r_history = [], []
        # setting the new utilities to the average of the previous 
        # iteration and this one
        for k in U2.keys():
            if k in self.U.keys():
                self.U[k] = (self.U[k] + U2[k]) / 2
            else:
                self.U[k] = U2[k]
        return self.U

    def update_state(self, percept):
        """To be overridden in most cases. The default case
        assumes the percept to be of type (state, reward)"""
        return percept


class PassiveADPAgent:
    """
    [Figure 21.2]
    Passive (non-learning) agent that uses adaptive dynamic programming
    on a given MDP and policy::

        import sys
        from aima.mdp import sequential_decision_environment
        north = (0, 1)
        south = (0,-1)
        west = (-1, 0)
        east = (1, 0)
        policy = {(0, 2): east, (1, 2): east, (2, 2): east, (3, 2): None, (0, 1): north, (2, 1): north,
                  (3, 1): None, (0, 0): north, (1, 0): west, (2, 0): west, (3, 0): west,}
        agent = PassiveADPAgent(policy, sequential_decision_environment)
        for i in range(100):
            run_single_trial(agent,sequential_decision_environment)

        agent.U[(0, 0)] > 0.2
        True
        agent.U[(0, 1)] > 0.2
        True
    """

    class ModelMDP(MDP):
        """Class for implementing modified Version of input MDP with
        an editable transition model P and a custom function T."""

        def __init__(self, init, actlist, terminals, gamma, states):
            super().__init__(init, actlist, terminals, states=states, gamma=gamma)
            nested_dict = lambda: defaultdict(nested_dict)
            # StackOverflow:whats-the-best-way-to-initialize-a-dict-of-dicts-in-python
            self.P = nested_dict()

        def T(self, s, a):
            """Return a list of tuples with probabilities for states
            based on the learnt model P."""
            return [(prob, res) for (res, prob) in self.P[(s, a)].items()]

    def __init__(self, pi, mdp):
        self.pi = pi
        self.mdp = PassiveADPAgent.ModelMDP(mdp.init, mdp.actlist,
                                            mdp.terminals, mdp.gamma, mdp.states)
        self.U = {}
        self.Nsa = defaultdict(int)
        self.Ns1_sa = defaultdict(int)
        self.s = None
        self.a = None
        self.visited = set()  # keeping track of visited states

    def __call__(self, percept):
        s1, r1 = percept
        mdp = self.mdp
        R, P, terminals, pi = mdp.reward, mdp.P, mdp.terminals, self.pi
        s, a, Nsa, Ns1_sa, U = self.s, self.a, self.Nsa, self.Ns1_sa, self.U

        if s1 not in self.visited:  # Reward is only known for visited state.
            U[s1] = R[s1] = r1
            self.visited.add(s1)
        if s is not None:
            Nsa[(s, a)] += 1
            Ns1_sa[(s1, s, a)] += 1
            # for each t such that Ns′|sa [t, s, a] is nonzero
            for t in [res for (res, state, act), freq in Ns1_sa.items()
                      if (state, act) == (s, a) and freq != 0]:
                P[(s, a)][t] = Ns1_sa[(t, s, a)] / Nsa[(s, a)]

        self.U = policy_evaluation(pi, U, mdp)
        ##
        ##
        self.Nsa, self.Ns1_sa = Nsa, Ns1_sa
        if s1 in terminals:
            self.s = self.a = None
        else:
            self.s, self.a = s1, self.pi[s1]
        return self.a

    def update_state(self, percept):
        """To be overridden in most cases. The default case
        assumes the percept to be of type (state, reward)."""
        return percept


class ExploratoryADPAgent:
    """
    [Section 22.3.1]
    An active ADP agent with an exploration function: it learns the transition
    model from the outcomes it observes, as the passive ADP agent does, and keeps
    optimistic utilities ``U+(s) = R(s) + gamma * max_a f(sum_s1 P(s1 | s, a) U+(s1), N(s, a))``,
    where the exploration function f returns Rplus until the action has been tried
    Ne times in the state. It always takes the action that maximizes f, so it
    explores the actions it has not tried enough and then exploits the model.
    The utilities are updated by k sweeps of value iteration after every step.
    """

    def __init__(self, mdp, Ne, Rplus, k=20):
        self.mdp = PassiveADPAgent.ModelMDP(mdp.init, mdp.actlist, mdp.terminals, mdp.gamma, mdp.states)
        self.Ne = Ne  # number of tries before an action is trusted
        self.Rplus = Rplus  # optimistic estimate of the best possible utility
        self.k = k
        self.U = {}
        self.Nsa = defaultdict(int)
        self.Ns1_sa = defaultdict(int)
        self.s = None
        self.a = None
        self.visited = set()

    def f(self, u, n):
        """Exploration function: Rplus until the action has been tried Ne times."""
        return self.Rplus if n < self.Ne else u

    def actions_in_state(self, state):
        """Return the actions possible in the given state."""
        return [None] if state in self.mdp.terminals else self.mdp.actlist

    def expected_utility(self, s, a):
        """The expected utility of doing a in s under the learned model."""
        return sum(p * self.U.get(s1, self.Rplus) for (p, s1) in self.mdp.T(s, a))

    def optimistic_value_iteration(self):
        """Update U+ by k sweeps of value iteration over the visited states."""
        R, gamma = self.mdp.reward, self.mdp.gamma
        for _ in range(self.k):
            for s in self.visited:
                if s in self.mdp.terminals:
                    self.U[s] = R[s]
                else:
                    self.U[s] = R[s] + gamma * max(self.f(self.expected_utility(s, a), self.Nsa[(s, a)])
                                                   for a in self.actions_in_state(s))

    def __call__(self, percept):
        s1, r1 = self.update_state(percept)
        P, s, a = self.mdp.P, self.s, self.a
        if s1 not in self.visited:
            self.mdp.reward[s1] = r1
            self.visited.add(s1)
        if s is not None:
            self.Nsa[(s, a)] += 1
            self.Ns1_sa[(s1, s, a)] += 1
            for (t, state, act), freq in list(self.Ns1_sa.items()):
                if (state, act) == (s, a) and freq != 0:
                    P[(s, a)][t] = freq / self.Nsa[(s, a)]
        self.optimistic_value_iteration()
        if s1 in self.mdp.terminals:
            self.s = self.a = None
        else:
            self.s = s1
            self.a = max(self.actions_in_state(s1),
                         key=lambda a1: self.f(self.expected_utility(s1, a1), self.Nsa[(s1, a1)]))
        return self.a

    def update_state(self, percept):
        """To be overridden in most cases. The default case
        assumes the percept to be of type (state, reward)."""
        return percept


class PassiveTDAgent:
    """
    [Figure 21.4]
    The abstract class for a Passive (non-learning) agent that uses
    temporal differences to learn utility estimates. Override update_state
    method to convert percept to state and reward. The mdp being provided
    should be an instance of a subclass of the MDP Class::

        import sys
        from aima.mdp import sequential_decision_environment
        north = (0, 1)
        south = (0,-1)
        west = (-1, 0)
        east = (1, 0)
        policy = {(0, 2): east, (1, 2): east, (2, 2): east, (3, 2): None, (0, 1): north, (2, 1): north,
                  (3, 1): None, (0, 0): north, (1, 0): west, (2, 0): west, (3, 0): west,}
        agent = PassiveTDAgent(policy, sequential_decision_environment, alpha=lambda n: 60./(59+n))
        for i in range(200):
            run_single_trial(agent,sequential_decision_environment)

        agent.U[(0, 0)] > 0.2
        True
        agent.U[(0, 1)] > 0.2
        True
    """

    def __init__(self, pi, mdp, alpha=None):

        self.pi = pi
        self.U = {s: 0. for s in mdp.states}
        self.Ns = {s: 0 for s in mdp.states}
        self.s = None
        self.a = None
        self.r = None
        self.gamma = mdp.gamma
        self.terminals = mdp.terminals

        if alpha:
            self.alpha = alpha
        else:
            self.alpha = lambda n: 1 / (1 + n)  # udacity video

    def __call__(self, percept):
        s1, r1 = self.update_state(percept)
        pi, U, Ns, s, r = self.pi, self.U, self.Ns, self.s, self.r
        alpha, gamma, terminals = self.alpha, self.gamma, self.terminals
        if not Ns[s1]:
            U[s1] = r1
        if s is not None:
            Ns[s] += 1
            U[s] += alpha(Ns[s]) * (r + gamma * U[s1] - U[s])
        if s1 in terminals:
            self.s = self.a = self.r = None
        else:
            self.s, self.a, self.r = s1, pi[s1], r1
        return self.a

    def update_state(self, percept):
        """To be overridden in most cases. The default case
        assumes the percept to be of type (state, reward)."""
        return percept


class QLearningAgent:
    """
     [Figure 21.8]
     An exploratory Q-learning agent. It avoids having to learn the transition
     model because the Q-value of a state can be related directly to those of
     its neighbors::

        import sys
        from aima.mdp import sequential_decision_environment
        north = (0, 1)
        south = (0,-1)
        west = (-1, 0)
        east = (1, 0)
        policy = {(0, 2): east, (1, 2): east, (2, 2): east, (3, 2): None, (0, 1): north, (2, 1): north,
                  (3, 1): None, (0, 0): north, (1, 0): west, (2, 0): west, (3, 0): west,}
        q_agent = QLearningAgent(sequential_decision_environment, Ne=5, Rplus=2, alpha=lambda n: 60./(59+n))
        for i in range(200):
            run_single_trial(q_agent,sequential_decision_environment)

        q_agent.Q[((0, 1), (0, 1))] >= -0.5
        True
        q_agent.Q[((1, 0), (0, -1))] <= 0.5
        True
    """

    def __init__(self, mdp, Ne, Rplus, alpha=None):

        self.gamma = mdp.gamma
        self.terminals = mdp.terminals
        self.all_act = mdp.actlist
        self.Ne = Ne  # iteration limit in exploration function
        self.Rplus = Rplus  # large value to assign before iteration limit
        self.Q = defaultdict(float)
        self.Nsa = defaultdict(float)
        self.s = None
        self.a = None
        self.r = None

        if alpha:
            self.alpha = alpha
        else:
            self.alpha = lambda n: 1. / (1 + n)  # udacity video

    def f(self, u, n):
        """Exploration function. Returns fixed Rplus until
        agent has visited state, action a Ne number of times.
        Same as ADP agent in book."""
        if n < self.Ne:
            return self.Rplus
        else:
            return u

    def actions_in_state(self, state):
        """Return actions possible in given state.
        Useful for max and argmax."""
        if state in self.terminals:
            return [None]
        else:
            return self.all_act

    def __call__(self, percept):
        s1, r1 = self.update_state(percept)
        Q, Nsa, s, a, r = self.Q, self.Nsa, self.s, self.a, self.r
        alpha, gamma, terminals = self.alpha, self.gamma, self.terminals,
        actions_in_state = self.actions_in_state

        if s1 in terminals:
            Q[s1, None] = r1
        if s is not None:
            Nsa[s, a] += 1
            Q[s, a] += alpha(Nsa[s, a]) * (r + gamma * max(Q[s1, a1]
                                                           for a1 in actions_in_state(s1)) - Q[s, a])
        if s1 in terminals:
            # the trial ends here: forget s, so that the next percept starts a
            # new trial instead of updating the terminal state towards it
            self.s = self.a = self.r = None
        else:
            self.s, self.r = s1, r1
            self.a = max(actions_in_state(s1), key=lambda a1: self.f(Q[s1, a1], Nsa[s1, a1]))
        return self.a

    def update_state(self, percept):
        """To be overridden in most cases. The default case
        assumes the percept to be of type (state, reward)."""
        return percept


class SARSALearningAgent(QLearningAgent):
    """
    [Section 21.3]
    An on-policy temporal-difference control agent (SARSA: State-Action-Reward-
    State-Action). It is identical to the Q-learning agent except for the update
    rule: instead of bootstrapping on the maximum Q-value over next actions, SARSA
    bootstraps on the Q-value of the action a1 that its exploration policy will
    actually take in the next state. Being on-policy, SARSA learns the value of the
    policy it is following, exploration included, rather than that of the greedy
    policy.
    """

    def __call__(self, percept):
        s1, r1 = self.update_state(percept)
        Q, Nsa, s, a, r = self.Q, self.Nsa, self.s, self.a, self.r
        alpha, gamma, terminals = self.alpha, self.gamma, self.terminals
        actions_in_state = self.actions_in_state

        # pick the next action with the same exploration policy as Q-learning
        a1 = max(actions_in_state(s1), key=lambda a2: self.f(Q[s1, a2], Nsa[s1, a2]))

        if s1 in terminals:
            Q[s1, None] = r1
        if s is not None:
            Nsa[s, a] += 1
            # on-policy update: bootstrap on the actually-chosen next action a1
            Q[s, a] += alpha(Nsa[s, a]) * (r + gamma * Q[s1, a1] - Q[s, a])
        if s1 in terminals:
            # the trial ends here, as in the Q-learning agent
            self.s = self.a = self.r = None
        else:
            self.s, self.r = s1, r1
            self.a = a1
        return self.a


class LinearDUEAgent(PassiveDUEAgent):
    """
    [Section 21.4.1]
    Passive direct utility estimation with a linear function approximator:
    U(s) = theta . features(s), e.g. features(x, y) = (1, x, y) for a grid. At
    the end of each trial every visited state's observed reward-to-go u moves
    theta by the Widrow-Hoff rule theta <- theta + alpha (u - U(s)) features(s)
    [Equation 21.11]. Call estimate_U() after each trial, as for PassiveDUEAgent.
    """

    def __init__(self, pi, mdp, features, alpha=0.01):
        super().__init__(pi, mdp)
        self.features = features
        self.alpha = alpha
        self.theta = [0.0] * len(features(mdp.init))

    def utility(self, s):
        """The approximated utility theta . features(s)."""
        return sum(t * f for t, f in zip(self.theta, self.features(s)))

    def estimate_U(self):
        """Update theta from the reward-to-go of every state of the last trial."""
        assert self.a is None, 'MDP is not in terminal state'
        for i, s in enumerate(self.s_history):
            error = sum(self.r_history[i:]) - self.utility(s)
            self.theta = [t + self.alpha * error * f for t, f in zip(self.theta, self.features(s))]
        visited = set(self.s_history)
        self.s_history, self.r_history = [], []
        self.U = {s: self.utility(s) for s in visited | set(self.U)}
        return self.U


# ______________________________________________________________________________
# 21.5 Policy search


def softmax_policy(theta, mdp):
    """The stochastic policy pi_theta(s, a) proportional to exp(theta[s, a]),
    with theta a dict defaulting to 0 (so an empty theta is the uniform policy)."""

    def pi(s):
        actions = list(mdp.actions(s))
        weights = [math.exp(theta.get((s, a), 0.0)) for a in actions]
        total = sum(weights)
        return actions, [w / total for w in weights]

    return pi


def policy_rollout(mdp, theta, randoms, max_steps=None):
    """Run the softmax policy of theta from mdp.init, drawing every random choice
    (action, then outcome) from the sequence of numbers in [0, 1) `randoms`, which
    is how PEGASUS fixes a scenario. Returns the discounted return and the steps
    as (state, action, probability of each action, reward)."""
    pi = softmax_policy(theta, mdp)
    numbers = iter(randoms)
    s, total, discount, steps = mdp.init, 0.0, 1.0, []
    for _ in range(max_steps or len(randoms) // 2):
        r = mdp.R(s)
        total += discount * r
        if s in mdp.terminals:
            steps.append((s, None, None, r))
            break
        actions, probs = pi(s)
        a = actions[_pick(probs, next(numbers))]
        steps.append((s, a, (actions, probs), r))
        outcomes = mdp.T(s, a)
        s = outcomes[_pick([p for p, _ in outcomes], next(numbers))][1]
        discount *= mdp.gamma
    return total, steps


def _pick(probabilities, u):
    """Index chosen by the number u in [0, 1) among the given probabilities."""
    acc = 0.0
    for i, p in enumerate(probabilities):
        acc += p
        if u < acc:
            return i
    return len(probabilities) - 1


def reinforce(mdp, episodes=200, alpha=0.1, theta=None, rng=random, max_steps=100):
    """
    [Section 21.5]
    REINFORCE (Williams, 1992): after each episode of the softmax policy, move
    theta along G_t grad log pi(a_t | s_t), with G_t the discounted return from t.
    Returns theta, a dict of action preferences.
    """
    theta = dict(theta or {})
    for _ in range(episodes):
        _, steps = policy_rollout(mdp, theta, [rng.random() for _ in range(2 * max_steps)], max_steps)
        rewards = [step[3] for step in steps]
        for t, (s, a, choice, _) in enumerate(steps):
            if a is None:
                break
            g = sum(mdp.gamma ** k * r for k, r in enumerate(rewards[t:]))
            actions, probs = choice
            for b, p in zip(actions, probs):
                theta[s, b] = theta.get((s, b), 0.0) + alpha * g * ((b == a) - p)
    return theta


def pegasus(mdp, scenarios=20, steps=80, rng=random, max_steps=100):
    """
    [Section 21.5]
    PEGASUS (Ng and Jordan, 2000): fix the random numbers of a set of scenarios
    in advance, so that the value of a policy becomes a deterministic function of
    theta, and improve theta by hill climbing on the mean scenario return.
    Returns theta and its value.
    """
    fixed = [[rng.random() for _ in range(2 * max_steps)] for _ in range(scenarios)]

    def value(theta):
        return sum(policy_rollout(mdp, theta, rs, max_steps)[0] for rs in fixed) / len(fixed)

    theta, best = {}, value({})
    states = [s for s in mdp.states if s not in mdp.terminals]
    for _ in range(steps):
        s = rng.choice(states)
        a = rng.choice(list(mdp.actions(s)))
        candidate = dict(theta)
        candidate[s, a] = candidate.get((s, a), 0.0) + rng.choice([-1.0, 1.0])
        v = value(candidate)
        if v > best:
            theta, best = candidate, v
    return theta, best


def run_single_trial(agent_program, mdp):
    """Execute trial for given agent_program
    and mdp. mdp should be an instance of subclass
    of mdp.MDP """

    def take_single_action(mdp, s, a):
        """
        Select outcome of taking action a
        in state s. Weighted Sampling.
        """
        x = random.uniform(0, 1)
        cumulative_probability = 0.0
        for probability_state in mdp.T(s, a):
            probability, state = probability_state
            cumulative_probability += probability
            if x < cumulative_probability:
                break
        return state

    current_state = mdp.init
    while True:
        current_reward = mdp.R(current_state)
        percept = (current_state, current_reward)
        next_action = agent_program(percept)
        if next_action is None:
            break
        current_state = take_single_action(mdp, current_state, next_action)


# ______________________________________________________________________________
# Exercise 21.9: TD learning of an evaluation function by self-play


def tic_tac_toe_features(state):
    """Features of a tic-tac-toe state, for an evaluation from the point of view of X: the
    number of lines holding one X and no O, and one O and no X; who holds the centre; and
    the number of lines holding two X and no O, and two O and no X, counted separately when
    X and when O is to move (a pair of the player to move wins at once)."""
    lines = ([[(x, y) for x in range(1, 4)] for y in range(1, 4)] +
             [[(x, y) for y in range(1, 4)] for x in range(1, 4)] +
             [[(i, i) for i in range(1, 4)], [(i, 4 - i) for i in range(1, 4)]])
    f = [0.0] * 8
    turn = 0 if state.to_move == 'X' else 2
    for line in lines:
        marks = [state.board.get(square) for square in line]
        x, o = marks.count('X'), marks.count('O')
        if (x, o) == (1, 0):
            f[0] += 1
        elif (x, o) == (0, 1):
            f[1] += 1
        elif (x, o) == (2, 0):
            f[4 + turn] += 1
        elif (x, o) == (0, 2):
            f[5 + turn] += 1
    f[2] = float(state.board.get((2, 2)) == 'X')
    f[3] = float(state.board.get((2, 2)) == 'O')
    return f


def linear_evaluation(game, weights, features, state):
    """The utility of a state for the first player: the true one in a terminal state, the
    linear function weights . features(state) otherwise."""
    if game.terminal_test(state):
        return game.utility(state, game.to_move(game.initial))
    return sum(w * f for w, f in zip(weights, features(state)))


def linear_evaluation_player(weights, features, depth=0):
    """A player that chooses its move by alpha-beta search cut off after depth replies
    (with depth 0, it just looks one move ahead), evaluating the states with the linear
    function from the point of view of the player to move."""

    def player(game, state):
        sign = 1 if game.to_move(state) == game.to_move(game.initial) else -1

        def evaluate(s):
            return sign * linear_evaluation(game, weights, features, s)

        if depth == 0:
            return max(game.actions(state), key=lambda move: evaluate(game.result(state, move)))
        return alpha_beta_cutoff_search(state, game, d=depth, eval_fn=evaluate)

    return player


def td_self_play(game, features, episodes=2000, alpha=0.01, epsilon=0.1, weights=None, rng=random):
    """[Exercise 21.9] Two reinforcement learning agents, sharing one linear evaluation
    function, play each other, and after every move the weights take the generalized TD
    step of Equation 21.13 (with gamma = 1) towards the evaluation of the next state:
    theta_i <- theta_i + alpha (R + U(s') - U(s)) dU(s)/dtheta_i, where U(s) = theta . f(s)
    and the game gives a reward only when it ends, the utility of the final state for the
    first player, which is then the value of s'. Each agent moves greedily on the current
    evaluation, or at random with probability epsilon. Return the weights."""
    weights = list(weights or [0.0] * len(features(game.initial)))
    for _ in range(episodes):
        state = game.initial
        while not game.terminal_test(state):
            moves = game.actions(state)
            if rng.random() < epsilon:
                move = rng.choice(moves)
            else:
                move = linear_evaluation_player(weights, features)(game, state)
            successor = game.result(state, move)
            f = features(state)
            delta = (linear_evaluation(game, weights, features, successor) -
                     linear_evaluation(game, weights, features, state))
            weights = [w + alpha * delta * x for w, x in zip(weights, f)]
            state = successor
    return weights
