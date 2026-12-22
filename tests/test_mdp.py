import pytest

from aima.mdp import *

random.seed("aima-python")

sequential_decision_environment_1 = GridMDP([[-0.1, -0.1, -0.1, +1],
                                             [-0.1, None, -0.1, -1],
                                             [-0.1, -0.1, -0.1, -0.1]],
                                            terminals=[(3, 2), (3, 1)])

sequential_decision_environment_2 = GridMDP([[-2, -2, -2, +1],
                                             [-2, None, -2, -1],
                                             [-2, -2, -2, -2]],
                                            terminals=[(3, 2), (3, 1)])

sequential_decision_environment_3 = GridMDP([[-1.0, -0.1, -0.1, -0.1, -0.1, 0.5],
                                             [-0.1, None, None, -0.5, -0.1, -0.1],
                                             [-0.1, None, 1.0, 3.0, None, -0.1],
                                             [-0.1, -0.1, -0.1, None, None, -0.1],
                                             [0.5, -0.1, -0.1, -0.1, -0.1, -1.0]],
                                            terminals=[(2, 2), (3, 2), (0, 4), (5, 0)])


def test_gen_grid():
    # the default reproduces the canonical 4x3 Figure 17.1 grid
    assert gen_grid() == [[-0.04, -0.04, -0.04, 1],
                          [-0.04, None, -0.04, -1],
                          [-0.04, -0.04, -0.04, -0.04]]
    # and feeds GridMDP to the same optimal policy as the shipped environment
    generated = GridMDP(gen_grid(), terminals=[(3, 2), (3, 1)])
    assert (best_policy(generated, value_iteration(generated, .001)) ==
            best_policy(sequential_decision_environment,
                        value_iteration(sequential_decision_environment, .001)))
    # an arbitrary larger world places terminals and obstacles correctly
    big = gen_grid(n_rows=5, n_cols=5, terminals=[(4, 3), (4, 2)], main_reward=0.04,
                   terminal_rewards=[1, -1], block_coords=[(0, 3), (2, 3), (3, 1)])
    assert big == [[0.04, 0.04, 0.04, 0.04, 0.04],
                   [None, 0.04, None, 0.04, 1],
                   [0.04, 0.04, 0.04, 0.04, -1],
                   [0.04, 0.04, 0.04, None, 0.04],
                   [0.04, 0.04, 0.04, 0.04, 0.04]]


def test_value_iteration():
    # exact float equality on the value function is brittle across numpy/BLAS
    # versions (the values can differ in the last decimal), so compare with a
    # tolerance via pytest.approx
    # the pinned values are those at the stop, within epsilon of the converged ones
    U = value_iteration(sequential_decision_environment, .01)
    U_star = value_iteration(sequential_decision_environment, 1e-9)
    assert all(abs(U[s] - U_star[s]) < .01 for s in U)
    assert U == pytest.approx({
        (3, 2): 1.0, (3, 1): -1.0,
        (3, 0): 0.12958868267972745, (0, 1): 0.39810203830605462,
        (0, 2): 0.50928545646220924, (1, 0): 0.25348746162470537,
        (0, 0): 0.29543540628363629, (1, 2): 0.64958064617168676,
        (2, 0): 0.34461306281476806, (2, 1): 0.48643676237737926,
        (2, 2): 0.79536093684710951})

    assert value_iteration(sequential_decision_environment_1, .01) == pytest.approx({
        (3, 2): 1.0, (3, 1): -1.0,
        (3, 0): -0.0897388258468311, (0, 1): 0.146419707398967840,
        (0, 2): 0.30596200514385086, (1, 0): 0.010092796415625799,
        (0, 0): 0.00633408092008296, (1, 2): 0.507390193380827400,
        (2, 0): 0.15072242145212010, (2, 1): 0.358309043654212570,
        (2, 2): 0.71675493618997840})

    assert value_iteration(sequential_decision_environment_2, .01) == pytest.approx({
        (3, 2): 1.0, (3, 1): -1.0,
        (3, 0): -3.5141584808407855, (0, 1): -7.8000009574737180,
        (0, 2): -6.1064293596058830, (1, 0): -7.1012549580376760,
        (0, 0): -8.5872244532783200, (1, 2): -3.9653547121245810,
        (2, 0): -5.3099468802901630, (2, 1): -3.3543366255753995,
        (2, 2): -1.7383376462930498})

    assert value_iteration(sequential_decision_environment_3, .01) == pytest.approx({
        (0, 0): 4.350592130345558, (0, 1): 3.640700980321895, (0, 2): 3.0734806370346943, (0, 3): 2.5754335063434937,
        (0, 4): -1.0,
        (1, 0): 3.640700980321895, (1, 1): 3.129579352304856, (1, 4): 2.0787517066719916,
        (2, 0): 3.0259220379893352, (2, 1): 2.5926103577982897, (2, 2): 1.0, (2, 4): 2.507774181360808,
        (3, 0): 2.5336747364500076, (3, 2): 3.0, (3, 3): 2.292172805400873, (3, 4): 2.996383110867515,
        (4, 0): 2.1014575936349886, (4, 3): 3.1297590518608907, (4, 4): 3.6408806798779287,
        (5, 0): -1.0, (5, 1): 2.5756132058995282, (5, 2): 3.0736603365907276, (5, 3): 3.6408806798779287,
        (5, 4): 4.350771829901593})


def test_value_iteration_sequence():
    mdp = sequential_decision_environment
    V = value_iteration_sequence(mdp, 3)
    assert len(V) == 4 and V[0] == {s: 0 for s in mdp.states}
    # V_1 is the reward of each state, and V_2(3,3) = -0.04 + 0.9 (0.8 * 1 - 0.1 * 0.04 - 0.1 * 0.04)
    assert V[1] == {s: mdp.R(s) for s in mdp.states}
    assert V[2][(2, 2)] == pytest.approx(-0.04 + 0.9 * (0.8 - 0.008))
    # with the default reward the sequence tends to the result of value_iteration
    U = value_iteration(mdp, 1e-9)
    assert value_iteration_sequence(mdp, 300)[-1] == pytest.approx(U)

    # [Figure 17.3] the utilities of the 4x3 world for gamma = 1, with the rewards on
    # the transitions: -0.04 for each step and +1 or -1 for the one into a terminal
    world = GridMDP(gen_grid(), terminals=[(3, 2), (3, 1)], gamma=1)

    def reward(s, a, s1):
        return world.R(s) + (world.R(s1) if s1 in world.terminals else 0)

    U = value_iteration_sequence(world, 200, reward=reward)[-1]
    assert U[(3, 2)] == U[(3, 1)] == 0
    assert {s: round(u, 3) for s, u in U.items() if s not in world.terminals} == {
        (0, 2): 0.812, (1, 2): 0.868, (2, 2): 0.918,
        (0, 1): 0.762, (2, 1): 0.660,
        (0, 0): 0.705, (1, 0): 0.655, (2, 0): 0.611, (3, 0): 0.388}


def test_policy_iteration():
    assert policy_iteration(sequential_decision_environment) == {
        (0, 0): (0, 1), (0, 1): (0, 1), (0, 2): (1, 0),
        (1, 0): (1, 0), (1, 2): (1, 0), (2, 0): (0, 1),
        (2, 1): (0, 1), (2, 2): (1, 0), (3, 0): (-1, 0),
        (3, 1): None, (3, 2): None}

    assert policy_iteration(sequential_decision_environment_1) == {
        (0, 0): (0, 1), (0, 1): (0, 1), (0, 2): (1, 0),
        (1, 0): (1, 0), (1, 2): (1, 0), (2, 0): (0, 1),
        (2, 1): (0, 1), (2, 2): (1, 0), (3, 0): (-1, 0),
        (3, 1): None, (3, 2): None}

    assert policy_iteration(sequential_decision_environment_2) == {
        (0, 0): (1, 0), (0, 1): (0, 1), (0, 2): (1, 0),
        (1, 0): (1, 0), (1, 2): (1, 0), (2, 0): (1, 0),
        (2, 1): (1, 0), (2, 2): (1, 0), (3, 0): (0, 1),
        (3, 1): None, (3, 2): None}


def test_policy_evaluation():
    mdp = sequential_decision_environment
    pi = best_policy(mdp, value_iteration(mdp, .001))
    # with enough sweeps the estimate solves U(s) = R(s) + gamma * sum_s1 P(s1 | s, pi(s)) U(s1)
    U = policy_evaluation(pi, {s: 0 for s in mdp.states}, mdp, k=200)
    for s in mdp.states:
        assert U[s] == pytest.approx(mdp.R(s) + mdp.gamma * sum(p * U[s1] for p, s1 in mdp.T(s, pi[s])))
    # and the utilities of the optimal policy are the optimal utilities
    assert U == pytest.approx(value_iteration(mdp, .0001), abs=1e-4)
    # a worse policy (always go left) is worth less in the start state
    left = {s: (-1, 0) if a is not None else None for s, a in pi.items()}
    assert policy_evaluation(left, {s: 0 for s in mdp.states}, mdp, k=200)[(0, 0)] < U[(0, 0)]


def test_best_policy():
    pi = best_policy(sequential_decision_environment, value_iteration(sequential_decision_environment, .01))
    assert sequential_decision_environment.to_arrows(pi) == [['>', '>', '>', '.'],
                                                             ['^', None, '^', '.'],
                                                             ['^', '>', '^', '<']]

    pi_1 = best_policy(sequential_decision_environment_1, value_iteration(sequential_decision_environment_1, .01))
    assert sequential_decision_environment_1.to_arrows(pi_1) == [['>', '>', '>', '.'],
                                                                 ['^', None, '^', '.'],
                                                                 ['^', '>', '^', '<']]

    pi_2 = best_policy(sequential_decision_environment_2, value_iteration(sequential_decision_environment_2, .01))
    assert sequential_decision_environment_2.to_arrows(pi_2) == [['>', '>', '>', '.'],
                                                                 ['^', None, '>', '.'],
                                                                 ['>', '>', '>', '^']]

    pi_3 = best_policy(sequential_decision_environment_3, value_iteration(sequential_decision_environment_3, .01))
    assert sequential_decision_environment_3.to_arrows(pi_3) == [['.', '>', '>', '>', '>', '>'],
                                                                 ['v', None, None, '>', '>', '^'],
                                                                 ['v', None, '.', '.', None, '^'],
                                                                 ['v', '<', 'v', None, None, '^'],
                                                                 ['<', '<', '<', '<', '<', '.']]


def test_transition_model():
    transition_model = {'a': {'plan1': [(0.2, 'a'), (0.3, 'b'), (0.3, 'c'), (0.2, 'd')],
                              'plan2': [(0.4, 'a'), (0.15, 'b'), (0.45, 'c')],
                              'plan3': [(0.2, 'a'), (0.5, 'b'), (0.3, 'c')],
                              },
                        'b': {'plan1': [(0.2, 'a'), (0.6, 'b'), (0.2, 'c'), (0.1, 'd')],
                              'plan2': [(0.6, 'a'), (0.2, 'b'), (0.1, 'c'), (0.1, 'd')],
                              'plan3': [(0.3, 'a'), (0.3, 'b'), (0.4, 'c')],
                              },
                        'c': {'plan1': [(0.3, 'a'), (0.5, 'b'), (0.1, 'c'), (0.1, 'd')],
                              'plan2': [(0.5, 'a'), (0.3, 'b'), (0.1, 'c'), (0.1, 'd')],
                              'plan3': [(0.1, 'a'), (0.3, 'b'), (0.1, 'c'), (0.5, 'd')],
                              }}

    mdp = MDP(init="a", actlist={"plan1", "plan2", "plan3"}, terminals={"d"}, states={"a", "b", "c", "d"},
              transitions=transition_model)

    assert mdp.T("a", "plan3") == [(0.2, 'a'), (0.5, 'b'), (0.3, 'c')]
    assert mdp.T("b", "plan2") == [(0.6, 'a'), (0.2, 'b'), (0.1, 'c'), (0.1, 'd')]
    assert mdp.T("c", "plan1") == [(0.3, 'a'), (0.5, 'b'), (0.1, 'c'), (0.1, 'd')]

    # a set actlist must be accepted and yield indexable per-state actions
    assert set(mdp.actions("a")) == {"plan1", "plan2", "plan3"}
    assert mdp.actions("d") == [None]


def pomdp_utility(utility, belief):
    return max(np.dot(alpha, belief) for plans in utility.values() for alpha in plans)


def grid_value_iteration(t_prob, e_prob, rewards, gamma, points=2001, tolerance=1e-7):
    """Utility of a two-state POMDP on a grid of beliefs b = (1 - x, x), by value
    iteration in belief space with linear interpolation (independently of the plans)."""
    T, E, R = (np.asarray(m, dtype=float) for m in (t_prob, e_prob, rewards))
    x = np.linspace(0, 1, points)
    b = np.stack([1 - x, x], axis=1)
    U = np.zeros(points)
    while True:
        q = []
        for a in range(len(T)):
            predicted = b @ T[a]
            future = 0
            for e in range(E.shape[2]):
                joint = predicted * E[a][:, e]
                p_e = joint.sum(axis=1)
                x_next = np.divide(joint[:, 1], p_e, out=np.zeros(points), where=p_e > 0)
                future = future + p_e * np.interp(x_next, x, U)
            q.append(b @ R[a] + gamma * future)
        U1 = np.max(q, axis=0)
        if np.max(np.abs(U1 - U)) < tolerance:
            return x, U1
        U = U1


def test_pomdp_value_iteration():
    # [Section 17.4] the voicemail POMDP: action 0 saves, 1 deletes and 2 asks
    t_prob = [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]]
    e_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]]
    rewards = [[5, -10], [-20, 5], [-1, -1]]

    gamma = 0.95
    actions = ('0', '1', '2')
    states = ('0', '1')

    pomdp = POMDP(actions, t_prob, e_prob, rewards, states, gamma)
    epsilon = 5
    utility = pomdp_value_iteration(pomdp, epsilon=epsilon)
    x, exact = grid_value_iteration(t_prob, e_prob, rewards, gamma)
    approx = np.array([pomdp_utility(utility, (1 - xi, xi)) for xi in x])
    # within epsilon of the true utility
    assert np.all(np.abs(approx - exact) <= epsilon)
    # save when sure of save, delete when sure of delete, ask in between
    best = {xi: max(utility, key=lambda a: max(np.dot(alpha, (1 - xi, xi)) for alpha in utility[a]))
            for xi in (0, 0.5, 1)}
    assert best == {0: '0', 0.5: '2', 1: '1'}
    # a smaller epsilon gives a closer utility
    finer = pomdp_value_iteration(pomdp, epsilon=0.5)
    assert np.all(np.abs([pomdp_utility(finer, (1 - xi, xi)) - u for xi, u in zip(x, exact)]) <= 0.5)


def test_pomdp_value_iteration2():
    t_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[1.0, 0.0], [0.0, 1.0]]]
    e_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.85, 0.15], [0.15, 0.85]]]
    rewards = [[-100, 10], [10, -100], [-1, -1]]

    gamma = 0.95
    actions = ('0', '1', '2')
    states = ('0', '1')

    pomdp = POMDP(actions, t_prob, e_prob, rewards, states, gamma)
    for epsilon in (100, 10):
        utility = pomdp_value_iteration(pomdp, epsilon=epsilon)
        x, exact = grid_value_iteration(t_prob, e_prob, rewards, gamma)
        assert all(abs(pomdp_utility(utility, (1 - xi, xi)) - u) <= epsilon for xi, u in zip(x, exact))
        # the plans kept are not dominated: removing the dominated ones keeps them all
        alphas = [alpha for plans in utility.values() for alpha in plans]
        assert len(remove_dominated(alphas)) == len(alphas)


def test_pomdp_value_iteration_with_transition_rewards_and_three_states():
    # [Equation 17.18] rewards R(s, a, s') give the plans of their expected values R(s, a)
    t_prob = [[[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], [[0.1, 0.8, 0.1], [0.1, 0.1, 0.8], [0.8, 0.1, 0.1]]]
    transition_rewards = [[[0, 1, 2], [0, 1, 2], [0, 1, 2]], [[0, 0, 3], [1, 0, 0], [0, 0, 1]]]
    expected = [[sum(p * r for p, r in zip(t_row, r_row)) for t_row, r_row in zip(t_a, r_a)]
                for t_a, r_a in zip(t_prob, transition_rewards)]
    perfect = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]] * 2
    gamma, epsilon = 0.6, 0.1
    by_transition = pomdp_value_iteration(POMDP(('0', '1'), t_prob, perfect, transition_rewards, ('0', '1', '2'),
                                                gamma), epsilon)
    by_state = pomdp_value_iteration(POMDP(('0', '1'), t_prob, perfect, expected, ('0', '1', '2'), gamma), epsilon)
    beliefs = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1 / 3, 1 / 3, 1 / 3), (0.5, 0.2, 0.3)]
    for b in beliefs:
        assert pomdp_utility(by_transition, b) == pytest.approx(pomdp_utility(by_state, b))
    # with a perfect sensor the utility of a known state is that of the MDP
    T, R = np.array(t_prob), np.array(expected)
    U = np.zeros(3)
    for _ in range(200):
        U = np.max(R + gamma * T @ U, axis=0)
    for s in range(3):
        assert abs(pomdp_utility(by_state, np.eye(3)[s]) - U[s]) <= epsilon


def test_update_belief():
    # action '2' keeps the state (identity transition) and gives an informative
    # observation through the sensor model [[0.8, 0.2], [0.3, 0.7]]
    t_prob = [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]]
    e_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]]
    rewards = [[5, -10], [-20, 5], [-1, -1]]
    pomdp = POMDP(('0', '1', '2'), t_prob, e_prob, rewards, ('0', '1'), gamma=0.95)

    # from a uniform belief, observation 0 (more likely in state 0) shifts the
    # belief towards state 0: b'(s') ~ [0.8 * 0.5, 0.3 * 0.5] normalized
    belief = update_belief(pomdp, [0.5, 0.5], '2', 0)
    assert belief == pytest.approx([0.8 / 1.1, 0.3 / 1.1])
    assert sum(belief) == pytest.approx(1)


def test_pomdp_lookahead():
    t_prob = [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]]
    e_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]]
    rewards = [[5, -10], [-20, 5], [-1, -1]]
    pomdp = POMDP(('0', '1', '2'), t_prob, e_prob, rewards, ('0', '1'), gamma=0.95)

    # when the state is (almost) known, commit to the rewarding action: action 0
    # pays off in state 0 (reward 5), action 1 pays off in state 1 (reward 5)
    assert pomdp_lookahead(pomdp, [0.9, 0.1], depth=1) == '0'
    assert pomdp_lookahead(pomdp, [0.1, 0.9], depth=1) == '1'
    # when the state is unknown, the DDN look-ahead prefers to gather information
    # first (the sensing action 2) rather than commit blindly
    assert pomdp_lookahead(pomdp, [0.5, 0.5], depth=2) == '2'


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_mdp_rejects_bad_discount():
    with pytest.raises(ValueError):
        GridMDP([[1]], terminals=[(0, 0)], gamma=0)
    with pytest.raises(ValueError):
        GridMDP([[1]], terminals=[(0, 0)], gamma=1.5)


def test_single_terminal_state():
    mdp = GridMDP([[5]], terminals=[(0, 0)])
    U = value_iteration(mdp, .01)
    assert U == {(0, 0): 5}
    assert best_policy(mdp, U) == {(0, 0): None}
    assert policy_iteration(mdp) == {(0, 0): None}


def test_actions_by_state():
    transitions = {'a': {'stay': [(1.0, 'a')], 'go': [(1.0, 'b')]}, 'b': {'stay': [(1.0, 'b')]}}
    mdp = MDP('a', {'a': ['stay', 'go'], 'b': ['stay']}, [], transitions,
              {'a': 0, 'b': 1}, states={'a', 'b'})
    assert mdp.actions('a') == ['stay', 'go'] and mdp.actions('b') == ['stay']
    assert best_policy(mdp, value_iteration(mdp, .001))['a'] == 'go'


def test_zero_reward_square_is_a_state():
    mdp = GridMDP([[0, 1]], terminals=[(1, 0)])
    assert mdp.states == {(0, 0), (1, 0)}
    assert best_policy(mdp, value_iteration(mdp, .001))[(0, 0)] == (1, 0)


def test_deterministic_action_with_probability_one():
    transitions = {'a': {'go': [(1.0, 'b')]}, 'b': {'go': [(1.0, 'b')]}}
    mdp = MDP('a', ['go'], ['b'], transitions, {'a': -1, 'b': 0}, states={'a', 'b'})
    mdp.transitions['b'] = {None: []}
    U = value_iteration(mdp, .0001)
    assert U['a'] == pytest.approx(-1) and U['b'] == 0


def test_pomdp_lookahead_at_depth_zero_and_with_one_action():
    t_prob = [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]]
    e_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]]
    rewards = [[5, -10], [-20, 5], [-1, -1]]
    pomdp = POMDP(('0', '1', '2'), t_prob, e_prob, rewards, ('0', '1'), gamma=0.95)
    # a look-ahead of depth 0 has no decision node, hence no action (this used to recurse forever)
    with pytest.raises(ValueError):
        pomdp_lookahead(pomdp, [0.5, 0.5], depth=0)
    # with a single action, that action is the decision whatever its reward
    single = POMDP(('0',), [t_prob[1]], [e_prob[1]], [rewards[1]], ('0', '1'), gamma=0.95)
    assert pomdp_lookahead(single, [0.9, 0.1], depth=2) == '0'


def test_policy_evaluation_without_steps_at_a_terminal_and_without_states():
    pi = best_policy(sequential_decision_environment, value_iteration(sequential_decision_environment, .01))
    U = {s: 0 for s in sequential_decision_environment.states}
    # no sweep: U is returned as it is
    assert policy_evaluation(pi, dict(U), sequential_decision_environment, k=0) == U
    # a terminal state has no action, so its utility is its reward
    U = policy_evaluation(pi, dict(U), sequential_decision_environment, k=5)
    assert U[(3, 2)] == 1 and U[(3, 1)] == -1
    empty = MDP(init=None, actlist=[], terminals=[], transitions={}, states=[])
    assert policy_evaluation({}, {}, empty) == {}


def test_policy_iteration_with_ties_and_deterministic_transitions():
    # both actions lead with probability 1 to the same state: the first action is kept
    transitions = {'a': {'stay': [(1.0, 'a')], 'wait': [(1.0, 'a')], 'go': [(1.0, 'b')]},
                   'b': {'stay': [(1.0, 'b')], 'wait': [(1.0, 'b')], 'go': [(1.0, 'a')]}}
    mdp = MDP(init='a', actlist=['stay', 'wait', 'go'], terminals=[], transitions=transitions,
              reward={'a': 0, 'b': 1}, states=['a', 'b'])
    random.seed(1)
    # from a, go to b; in b, stay and wait tie, and stay is listed first
    assert policy_iteration(mdp) == {'a': 'go', 'b': 'stay'}


def test_pomdp_value_iteration_with_one_action_and_a_perfect_sensor():
    identity = [[1.0, 0.0], [0.0, 1.0]]
    # one action that is never useful to change: each state earns r / (1 - gamma)
    single = POMDP(('0',), [identity], [identity], [[5, -10]], ('0', '1'), 0.5)
    (plan,), = pomdp_value_iteration(single, epsilon=0.01).values()
    assert np.allclose(plan, [10, -20], atol=0.01)
    # with a perfect sensor the state is known, and the best plan earns 5 / (1 - gamma) in both states
    known = POMDP(('0', '1'), [identity] * 2, [identity] * 2, [[5, -10], [-10, 5]], ('0', '1'), 0.5)
    plans = [plan for plans in pomdp_value_iteration(known, epsilon=0.01).values() for plan in plans]
    assert np.isclose(max(plan[0] for plan in plans), 10, atol=0.01)
    assert np.isclose(max(plan[1] for plan in plans), 10, atol=0.01)
