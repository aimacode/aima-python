import numpy as np
import pytest

from aima.game_theory import (dominates, dominant_strategy, iterated_dominance, pure_nash_equilibria, solve_zero_sum_game,
                         shapley_value, is_in_core, plurality_winner, borda_winner, condorcet_winner,
                         vickrey_auction, contract_net, alternating_offers_bargaining,
                         mixed_nash_equilibria, core_point, is_core_empty, backward_induction)
from aima.games import Fig52Game

# Prisoner's dilemma, payoffs as utilities (= minus the years in prison).
# Rows/cols: 0 = testify, 1 = refuse. Outcome indexed [Ali (row)][Bo (col)].
ALI = [[-5, 0], [-10, -1]]
BO = [[-5, -10], [0, -1]]


def test_dominates():
    # for Ali, testify (row 0) strongly dominates refuse (row 1)
    assert dominates(ALI, 0, 1, strongly=True)
    assert not dominates(ALI, 1, 0, strongly=True)


def test_dominant_strategy():
    # testify (0) is the dominant strategy for both players (transpose for Bo)
    assert dominant_strategy(ALI) == 0
    assert dominant_strategy(np.transpose(BO)) == 0
    # matching pennies has no dominant strategy
    assert dominant_strategy([[1, -1], [-1, 1]]) is None


def test_iterated_dominance():
    # iterated elimination collapses the prisoner's dilemma to (testify, testify)
    assert iterated_dominance(ALI, BO) == ([0], [0])
    # matching pennies has no dominated strategies, so nothing is removed
    assert iterated_dominance([[1, -1], [-1, 1]], [[-1, 1], [1, -1]]) == ([0, 1], [0, 1])


def test_pure_nash_equilibria():
    # the prisoner's dilemma has the unique (testify, testify) equilibrium
    assert pure_nash_equilibria(ALI, BO) == [(0, 0)]
    # matching pennies has no pure-strategy Nash equilibrium
    assert pure_nash_equilibria([[1, -1], [-1, 1]], [[-1, 1], [1, -1]]) == []
    # a coordination game has two pure-strategy Nash equilibria
    assert pure_nash_equilibria([[2, 0], [0, 1]], [[2, 0], [0, 1]]) == [(0, 0), (1, 1)]


def test_solve_zero_sum_game():
    # two-finger Morra: value -1/12 with optimal mixed strategy [7/12, 5/12]
    value, row_strategy, col_strategy = solve_zero_sum_game([[2, -3], [-3, 4]])
    assert value == pytest.approx(-1 / 12)
    assert row_strategy == pytest.approx([7 / 12, 5 / 12])
    assert col_strategy == pytest.approx([7 / 12, 5 / 12])

    # matching pennies: value 0, both players randomize uniformly
    value, row_strategy, col_strategy = solve_zero_sum_game([[1, -1], [-1, 1]])
    assert value == pytest.approx(0)
    assert row_strategy == pytest.approx([0.5, 0.5])
    assert col_strategy == pytest.approx([0.5, 0.5])


def gloves(coalition):
    """Glove market: players 1 and 2 hold a left glove, player 3 a right glove;
    a coalition is worth the number of complete pairs it can make."""
    lefts = len({1, 2} & coalition)
    rights = len({3} & coalition)
    return min(lefts, rights)


def test_shapley_value():
    phi = shapley_value([1, 2, 3], gloves)
    # the scarce right glove (player 3) captures most of the value
    assert phi == pytest.approx({1: 1 / 6, 2: 1 / 6, 3: 2 / 3})
    # the Shapley value is efficient: it distributes the whole grand-coalition value
    assert sum(phi.values()) == pytest.approx(gloves(frozenset({1, 2, 3})))


def test_is_in_core():
    # giving the whole value to the indispensable player 3 is in the core
    assert is_in_core([1, 2, 3], gloves, {1: 0, 2: 0, 3: 1})
    # splitting it with player 1 lets coalition {2, 3} object (they can make a pair)
    assert not is_in_core([1, 2, 3], gloves, {1: 0.5, 2: 0, 3: 0.5})


def test_mixed_nash_equilibria():
    # the prisoner's dilemma: only (testify, testify)
    equilibria = mixed_nash_equilibria(ALI, BO)
    assert len(equilibria) == 1
    assert equilibria[0][0] == pytest.approx([1, 0]) and equilibria[0][1] == pytest.approx([1, 0])
    # two-finger Morra as a general-sum game, with the payoff of O the negation of
    # that of E: the unique equilibrium is the maximin one, [7/12, 5/12] for both
    morra = [[2, -3], [-3, 4]]
    equilibria = mixed_nash_equilibria(morra, np.negative(morra))
    assert len(equilibria) == 1
    assert equilibria[0][0] == pytest.approx([7 / 12, 5 / 12])
    assert equilibria[0][1] == pytest.approx([7 / 12, 5 / 12])
    # the coordination game: the two pure equilibria and a mixed one, in which each
    # player is indifferent, 2 y_0 = y_1 and 2 x_0 = x_1
    equilibria = mixed_nash_equilibria([[2, 0], [0, 1]], [[2, 0], [0, 1]])
    assert [(list(x), list(y)) for x, y in equilibria[:2]] == [([1, 0], [1, 0]), ([0, 1], [0, 1])]
    assert equilibria[2][0] == pytest.approx([1 / 3, 2 / 3])
    assert equilibria[2][1] == pytest.approx([1 / 3, 2 / 3])
    # every equilibrium found is one: no pure deviation pays
    for x, y in equilibria:
        A, B = np.array([[2, 0], [0, 1]]), np.array([[2, 0], [0, 1]])
        assert (A @ y).max() == pytest.approx(x @ A @ y)
        assert (x @ B).max() == pytest.approx(x @ B @ y)


def majority(coalition):
    """The three-player majority game: any two players can split 1 between them."""
    return 1 if len(coalition) >= 2 else 0


def test_core_point():
    # in the glove market the core is the single point that gives everything to 3
    x = core_point([1, 2, 3], gloves)
    assert x == pytest.approx({1: 0, 2: 0, 3: 1})
    assert is_in_core([1, 2, 3], gloves, x)
    assert not is_core_empty([1, 2, 3], gloves)
    # in the majority game some pair always gets less than 1, so the core is empty
    assert core_point([1, 2, 3], majority) is None
    assert is_core_empty([1, 2, 3], majority)
    # a superadditive game with a large core: the point found is in it
    x = core_point('abc', lambda c: len(c) ** 2)
    assert is_in_core('abc', lambda c: len(c) ** 2, x)


def as_tree(game, state):
    """The game tree of a two-player zero-sum Game, in the form of backward_induction."""
    if game.terminal_test(state):
        return (game.utility(state, 'MAX'), game.utility(state, 'MIN'))
    player = 0 if game.to_move(state) == 'MAX' else 1
    return (player, {a: as_tree(game, game.result(state, a)) for a in game.actions(state)})


def test_backward_induction():
    # [Figure 5.2] on a zero-sum game backward induction is minimax: MAX plays a1
    # for the value 3, and MIN answers b1, c1 and d3
    game = Fig52Game()
    payoffs, strategy = backward_induction(as_tree(game, game.initial))
    assert payoffs == (3, -3)
    assert strategy == {(): 'a1', ('a1',): 'b1', ('a2',): 'c1', ('a3',): 'd3'}
    # the prisoner's dilemma played in turn, Ali first: refusing never pays
    tree = (0, {'testify': (1, {'testify': (-5, -5), 'refuse': (0, -10)}),
                'refuse': (1, {'testify': (-10, 0), 'refuse': (-1, -1)})})
    payoffs, strategy = backward_induction(tree)
    assert payoffs == (-5, -5)
    assert strategy == {(): 'testify', ('testify',): 'testify', ('refuse',): 'testify'}
    # a leaf is its own solution
    assert backward_induction((1, 2)) == ((1, 2), {})


# Condorcet's paradox (Equation 18.2): pairwise majority preference is cyclic
CONDORCET_PARADOX = [['a', 'b', 'c'], ['c', 'a', 'b'], ['b', 'c', 'a']]
# an election where plurality, Borda and Condorcet disagree
ELECTION = [['a', 'b', 'c']] * 4 + [['b', 'c', 'a']] * 3 + [['c', 'b', 'a']] * 2


def test_plurality_winner():
    assert plurality_winner(ELECTION) == 'a'  # 4 first-place votes


def test_borda_winner():
    assert borda_winner(ELECTION) == 'b'  # compromise candidate wins on points


def test_condorcet_winner():
    assert condorcet_winner(ELECTION) == 'b'  # b beats both a and c pairwise
    assert condorcet_winner(CONDORCET_PARADOX) is None  # cyclic majority: no winner


def test_vickrey_auction():
    winner, price = vickrey_auction({'a': 10, 'b': 8, 'c': 5})
    assert winner == 'a'  # highest bidder wins
    assert price == 8  # but pays the second-highest bid


def test_vickrey_auction_with_reserve_price():
    # a single bidder pays the reserve price, 0 by default
    assert vickrey_auction({'a': 10}) == ('a', 0)
    assert vickrey_auction({'a': 10}, reserve=5) == ('a', 5)
    # a bid below the reserve is not taken
    assert vickrey_auction({'a': 4}, reserve=5) == (None, None)
    # the second highest bid is below the reserve, so the winner pays the reserve
    assert vickrey_auction({'a': 10, 'b': 3}, reserve=5) == ('a', 5)
    assert vickrey_auction({'a': 10, 'b': 8}, reserve=5) == ('a', 8)


# ---------------------------------------------------------------------------
# Additional cases taken from the book and the 3rd-edition solutions manual
# ---------------------------------------------------------------------------

def test_zero_sum_game_solutions_manual_17_17():
    # Exercise 17.17 (3rd-edition solutions manual): a 5-move rock-paper-scissors-
    # fire-water zero-sum game. The worked solution gives the optimal mixed
    # strategy r = p = s = 1/9, f = w = 1/3 with game value 0.
    payoff = [[0, -1, 1, -1, 1],
              [1, 0, -1, -1, 1],
              [-1, 1, 0, -1, 1],
              [1, 1, 1, 0, -1],
              [-1, -1, -1, 1, 0]]
    value, row_strategy, col_strategy = solve_zero_sum_game(payoff)
    assert value == pytest.approx(0, abs=1e-9)
    assert row_strategy == pytest.approx([1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3])
    assert col_strategy == pytest.approx([1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 3])


def test_zero_sum_game_with_saddle_point():
    # a zero-sum game whose maximin and minimax coincide in pure strategies has a
    # saddle point: here the value is 3, attained by row 0 against column 1
    value, row_strategy, col_strategy = solve_zero_sum_game([[4, 3], [2, 1]])
    assert value == pytest.approx(3)
    assert row_strategy == pytest.approx([1, 0])
    assert col_strategy == pytest.approx([0, 1])


def test_battle_of_the_sexes():
    # a coordination game with two pure-strategy Nash equilibria, one favouring
    # each player, at the two matching outcomes
    a = [[2, 0], [0, 1]]
    b = [[1, 0], [0, 2]]
    assert pure_nash_equilibria(a, b) == [(0, 0), (1, 1)]


def test_stag_hunt():
    # the stag hunt also has two pure Nash equilibria: both hunt the stag (the
    # payoff-dominant one) or both forage alone (the risk-dominant one)
    assert pure_nash_equilibria([[3, 0], [2, 2]], [[3, 2], [0, 2]]) == [(0, 0), (1, 1)]


def test_contract_net():
    # each agent's cost for each task; None means the agent cannot do the task
    costs = {('painter', 'paint'): 10, ('painter', 'wire'): None,
             ('cheap_painter', 'paint'): 7, ('cheap_painter', 'wire'): None,
             ('electrician', 'paint'): None, ('electrician', 'wire'): 5}
    allocation = contract_net(['paint', 'wire'], ['painter', 'cheap_painter', 'electrician'],
                              bid=lambda agent, task: costs[(agent, task)])
    # the manager awards each task to the lowest-cost capable agent
    assert allocation == {'paint': ('cheap_painter', 7), 'wire': ('electrician', 5)}
    # a task nobody can do stays unallocated
    assert contract_net(['fly'], ['painter'], bid=lambda a, t: None) == {'fly': None}


def test_alternating_offers_bargaining():
    # with equal discount factors the first mover keeps 1 / (1 + gamma)
    assert alternating_offers_bargaining(0.5, 0.5) == pytest.approx((1 / 1.5, 0.5 / 1.5))
    # a totally impatient responder concedes everything (ultimatum game)
    assert alternating_offers_bargaining(0.0, 0.0) == pytest.approx((1, 0))
    # the more patient agent secures the larger share
    share_a, share_b = alternating_offers_bargaining(0.9, 0.5)
    assert share_a > share_b
    assert share_a + share_b == pytest.approx(1)


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_single_strategy_games():
    assert dominant_strategy([[3, 1]]) == 0
    assert iterated_dominance([[3, 1]], [[1, 2]]) == ([0], [1])
    assert pure_nash_equilibria([[5]], [[7]]) == [(0, 0)]
    value, x, y = solve_zero_sum_game([[4]])
    assert np.isclose(value, 4) and np.allclose(x, [1]) and np.allclose(y, [1])


def test_ties_and_weak_dominance():
    payoff = [[1, 1], [1, 1]]
    assert not dominates(payoff, 0, 1) and not dominates(payoff, 0, 1, strongly=False)
    assert dominant_strategy(payoff) is None
    assert pure_nash_equilibria(payoff, payoff) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert dominates([[1, 2], [1, 1]], 0, 1, strongly=False)


def test_cooperative_game_single_player():
    v = lambda coalition: 5 if coalition else 0
    assert shapley_value(['a'], v) == {'a': 5}
    assert is_in_core(['a'], v, {'a': 5}) and not is_in_core(['a'], v, {'a': 4})


def test_voting_single_ballot_and_auction_single_bid():
    assert plurality_winner([['b', 'a']]) == 'b'
    assert borda_winner([['b', 'a']]) == 'b'
    assert condorcet_winner([['b', 'a']]) == 'b'
    assert vickrey_auction({'x': 10}) == ('x', 0)  # a single bidder pays the reserve


def test_contract_net_without_bids():
    assert contract_net(['t'], ['a', 'b'], lambda agent, task: None) == {'t': None}
    assert contract_net([], ['a'], lambda agent, task: 1) == {}


def test_bargaining_extreme_discounts():
    assert alternating_offers_bargaining(0, 0) == (1, 0)
    share_a, share_b = alternating_offers_bargaining(0.9, 0)
    assert share_a == 1 and share_b == 0


def test_iterated_dominance_with_identical_strategies():
    # two identical rows: neither dominates the other, strongly or weakly, and both survive
    A = [[1, 2], [1, 2]]
    B = [[0, 0], [0, 0]]
    assert iterated_dominance(A, B) == ([0, 1], [0, 1])
    assert iterated_dominance(A, B, strongly=False) == ([0, 1], [0, 1])


def test_zero_sum_game_where_every_outcome_ties():
    value, row, col = solve_zero_sum_game([[3, 3], [3, 3]])
    assert value == pytest.approx(3)
    assert sum(row) == pytest.approx(1) and sum(col) == pytest.approx(1)


def test_shapley_value_and_core_of_a_game_worth_nothing():
    v = lambda coalition: 0
    assert shapley_value('ABC', v) == {'A': 0, 'B': 0, 'C': 0}
    assert is_in_core('ABC', v, {'A': 0, 'B': 0, 'C': 0})


def test_core_of_the_majority_game_is_empty():
    # any two of three players make 1: whatever the split, some pair gets less than 1
    v = lambda coalition: 1 if len(coalition) >= 2 else 0
    for payoff in ({'A': 1 / 3, 'B': 1 / 3, 'C': 1 / 3}, {'A': 1, 'B': 0, 'C': 0}, {'A': 0.5, 'B': 0.5, 'C': 0}):
        assert not is_in_core('ABC', v, payoff)


def test_contract_net_with_equal_bids():
    # the cheapest bids tie: the task goes to the first agent that made one
    assert contract_net(['t'], ['x', 'y', 'z'], lambda agent, task: {'x': 3, 'y': 2, 'z': 2}[agent]) == {'t': ('y', 2)}


def test_vickrey_auction_with_equal_bids_and_without_bids():
    assert vickrey_auction({'a': 5, 'b': 7, 'c': 7}) == ('b', 7)
    assert vickrey_auction({}) == (None, None)


def test_voting_with_ties_and_without_ballots():
    tied = [['a', 'b'], ['b', 'a']]
    assert plurality_winner(tied) == 'a' and borda_winner(tied) == 'a'
    # one voter each way: no majority, so no Condorcet winner
    assert condorcet_winner(tied) is None
    for rule in (plurality_winner, borda_winner, condorcet_winner):
        assert rule([]) is None
