import pytest

from aima.reinforcement_learning import *
from aima.mdp import sequential_decision_environment

random.seed("aima-python")

north = (0, 1)
south = (0, -1)
west = (-1, 0)
east = (1, 0)

policy = {
    (0, 2): east, (1, 2): east, (2, 2): east, (3, 2): None,
    (0, 1): north, (2, 1): north, (3, 1): None,
    (0, 0): north, (1, 0): west, (2, 0): west, (3, 0): west,
}


def test_PassiveDUEAgent():
    agent = PassiveDUEAgent(policy, sequential_decision_environment)
    for i in range(200):
        run_single_trial(agent, sequential_decision_environment)
        agent.estimate_U()
    # Agent does not always produce same results.
    # Check if results are good enough.
    # print(agent.U[(0, 0)], agent.U[(0,1)], agent.U[(1,0)])
    assert agent.U[(0, 0)] > 0.15  # In reality around 0.3
    assert agent.U[(0, 1)] > 0.15  # In reality around 0.4
    assert agent.U[(1, 0)] > 0  # In reality around 0.2


def test_PassiveADPAgent():
    agent = PassiveADPAgent(policy, sequential_decision_environment)
    for i in range(100):
        run_single_trial(agent, sequential_decision_environment)

    # Agent does not always produce same results.
    # Check if results are good enough.
    # print(agent.U[(0, 0)], agent.U[(0,1)], agent.U[(1,0)])
    assert agent.U[(0, 0)] > 0.15  # In reality around 0.3
    assert agent.U[(0, 1)] > 0.15  # In reality around 0.4
    assert agent.U[(1, 0)] > 0  # In reality around 0.2


def test_PassiveTDAgent():
    agent = PassiveTDAgent(policy, sequential_decision_environment, alpha=lambda n: 60. / (59 + n))
    for i in range(200):
        run_single_trial(agent, sequential_decision_environment)

    # Agent does not always produce same results.
    # Check if results are good enough.
    assert agent.U[(0, 0)] > 0.15  # In reality around 0.3
    assert agent.U[(0, 1)] > 0.15  # In reality around 0.35
    assert agent.U[(1, 0)] > 0.15  # In reality around 0.25


def test_QLearning():
    q_agent = QLearningAgent(sequential_decision_environment, Ne=5, Rplus=2, alpha=lambda n: 60. / (59 + n))

    for i in range(200):
        run_single_trial(q_agent, sequential_decision_environment)

    # Agent does not always produce same results.
    # Check if results are good enough.
    assert q_agent.Q[((0, 1), (0, 1))] >= -0.5  # In reality around 0.1
    assert q_agent.Q[((1, 0), (0, -1))] <= 0.5  # In reality around -0.1


def test_SARSA():
    sarsa_agent = SARSALearningAgent(sequential_decision_environment, Ne=5, Rplus=2, alpha=lambda n: 60. / (59 + n))

    for i in range(200):
        run_single_trial(sarsa_agent, sequential_decision_environment)

    # the on-policy agent does not always produce the same results; check the
    # learned Q-values are in a sensible range, as for the Q-learning agent
    assert sarsa_agent.Q[((0, 1), (0, 1))] >= -0.5  # In reality around 0.1
    assert sarsa_agent.Q[((1, 0), (0, -1))] <= 0.5  # In reality around -0.1


if __name__ == '__main__':
    pytest.main()


def test_ExploratoryADPAgent():
    from aima.mdp import value_iteration, best_policy
    mdp = sequential_decision_environment
    random.seed("aima-python")
    agent = ExploratoryADPAgent(mdp, Ne=5, Rplus=2)
    for i in range(100):
        run_single_trial(agent, mdp)
    # every action has been tried Ne times in the start state
    assert all(agent.Nsa[((0, 0), a)] >= 5 for a in mdp.actlist)
    # the learned utilities are close to the true ones (0.296 in the start state)
    U = value_iteration(mdp, .0001)
    assert agent.U[(0, 0)] == pytest.approx(U[(0, 0)], abs=0.1)
    # and the greedy policy on them is mostly the optimal one
    optimal = best_policy(mdp, U)
    learned = {s: max(mdp.actlist, key=lambda a: sum(p * agent.U.get(s1, 0) for p, s1 in mdp.T(s, a)))
               for s in mdp.states if s not in mdp.terminals}
    assert sum(learned[s] == optimal[s] for s in learned) >= 7


@pytest.mark.parametrize('agent_class', [QLearningAgent, SARSALearningAgent])
def test_td_agents_start_every_trial(agent_class):
    # after a terminal state the next trial starts from scratch: it takes at
    # least one action from the initial state instead of ending at once, and
    # the value of each terminal state stays its reward
    mdp = sequential_decision_environment
    agent = agent_class(mdp, Ne=5, Rplus=2, alpha=lambda n: 60. / (59 + n))
    actions = []

    def program(percept):
        action = agent(percept)
        actions.append(action)
        return action

    for i in range(20):
        actions.clear()
        run_single_trial(program, mdp)
        assert len(actions) > 1
    for t in mdp.terminals:
        assert agent.Q.get((t, None), mdp.R(t)) == mdp.R(t)


# Edge cases

def test_trial_starting_in_terminal_state():
    from aima.mdp import GridMDP
    mdp = GridMDP([[-0.04, 1]], terminals=[(1, 0)], init=(1, 0))
    agents = [PassiveTDAgent({(0, 0): east, (1, 0): None}, mdp), PassiveADPAgent({(0, 0): east, (1, 0): None}, mdp),
              QLearningAgent(mdp, Ne=1, Rplus=1)]
    for agent in agents:
        run_single_trial(agent, mdp)
        assert agent.s is None and agent.a is None
    assert agents[0].U[(1, 0)] == 1
    assert agents[2].Q[(1, 0), None] == 1


def test_passive_agents_on_one_step_chain():
    from aima.mdp import GridMDP
    mdp = GridMDP([[-0.04, 1]], terminals=[(1, 0)], init=(0, 0), gamma=1)
    mdp.transitions[(0, 0)][east] = [(1.0, (1, 0))]
    td = PassiveTDAgent({(0, 0): east, (1, 0): None}, mdp, alpha=lambda n: 1.0)
    run_single_trial(td, mdp)
    assert td.U[(0, 0)] == pytest.approx(-0.04 + 1)
    due = PassiveDUEAgent({(0, 0): east, (1, 0): None}, mdp)
    run_single_trial(due, mdp)
    assert due.estimate_U()[(0, 0)] == pytest.approx(0.96)


def test_td_self_play():
    from aima.games import TicTacToe
    game = TicTacToe()
    state = game.result(game.result(game.result(game.initial, (2, 2)), (1, 1)), (3, 3))
    # X in the centre and in a corner, O in the opposite corner: no pairs yet
    assert tic_tac_toe_features(state) == [5.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    state = game.result(game.result(game.result(game.initial, (2, 2)), (1, 1)), (3, 2))
    assert tic_tac_toe_features(state)[6] == 1.0  # a pair of X, with O to move
    weights = td_self_play(game, tic_tac_toe_features, episodes=20, rng=random.Random(0))
    assert len(weights) == 8
    player = linear_evaluation_player(weights, tic_tac_toe_features)
    assert player(game, state) in game.actions(state)
    assert linear_evaluation(game, weights, tic_tac_toe_features, game.result(game.initial, (1, 1))) is not None
