import pytest

from aima.games import *

# Creating the game instances
f52 = Fig52Game()
ttt = TicTacToe()
con4 = ConnectFour()

random.seed("aima-python")


def gen_state(to_move='X', x_positions=[], o_positions=[], h=3, v=3):
    """Given whose turn it is to move, the positions of X's on the board, the
    positions of O's on the board, and, (optionally) number of rows, columns
    and how many consecutive X's or O's required to win, return the corresponding
    game state"""

    moves = set([(x, y) for x in range(1, h + 1) for y in range(1, v + 1)]) - set(x_positions) - set(o_positions)
    moves = list(moves)
    board = {}
    for pos in x_positions:
        board[pos] = 'X'
    for pos in o_positions:
        board[pos] = 'O'
    return GameState(to_move=to_move, utility=0, board=board, moves=moves)


def test_minmax_decision():
    assert minmax_decision('A', f52) == 'a1'
    assert minmax_decision('B', f52) == 'b1'
    assert minmax_decision('C', f52) == 'c1'
    assert minmax_decision('D', f52) == 'd3'


def test_iterative_deepening_alpha_beta_search():
    # deep enough, it agrees with the full alpha-beta search
    for state, move in [('A', 'a1'), ('B', 'b1'), ('C', 'c1'), ('D', 'd3')]:
        assert iterative_deepening_alpha_beta_search(state, f52, max_depth=3) == move
    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3)],
                      o_positions=[(1, 2), (3, 2)])
    assert iterative_deepening_alpha_beta_search(state, ttt, max_depth=9) == (2, 2)
    # with no time left it still returns the move of the depth-1 search
    assert iterative_deepening_alpha_beta_search(state, ttt, time_limit=0) in ttt.actions(state)


def test_alpha_beta_cutoff_search():
    # deep enough, it agrees with the full search
    for state, move in [('A', 'a1'), ('B', 'b1'), ('C', 'c1'), ('D', 'd3')]:
        assert alpha_beta_cutoff_search(state, f52, d=3) == move
    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3)], o_positions=[(1, 2), (3, 2)])
    assert alpha_beta_cutoff_search(state, ttt, d=9) == (2, 2)
    # cut off right below the root, the move is the one the evaluation function prefers
    estimate = {'B': 1, 'C': 5, 'D': 2}
    assert alpha_beta_cutoff_search('A', f52, d=0, eval_fn=lambda s: estimate[s]) == 'a2'
    assert alpha_beta_cutoff_search('A', f52, cutoff_test=lambda s, depth: depth >= 1,
                                    eval_fn=lambda s: -estimate[s]) == 'a1'


class CoinGame(StochasticGame):
    """MAX either takes 0.4 for sure, or lets a coin with P(heads) = p decide
    between utility 1 (heads) and 0 (tails), after a forced MIN move."""

    def __init__(self, p):
        self.p = p
        self.initial = StochasticGameState(to_move='MAX', utility=0, board='S', moves=None, chance=None)

    def actions(self, state):
        return {'S': ['safe', 'risky'], 'RH': ['end'], 'RT': ['end']}.get(state.board, [])

    def result(self, state, move):
        if move == 'safe':
            return StochasticGameState('MIN', 0.4, 'over', None, None)
        if move == 'risky':
            return StochasticGameState('MIN', 0, 'R', None, None)
        return StochasticGameState('MAX', 1 if state.board == 'RH' else 0, 'over', None, None)

    def terminal_test(self, state):
        return state.board == 'over'

    def utility(self, state, player):
        return state.utility if player == 'MAX' else -state.utility

    def chances(self, state):
        return ['H', 'T']

    def outcome(self, state, chance):
        return state._replace(board='R' + chance, chance=chance)

    def probability(self, chance):
        return self.p if chance == 'H' else 1 - self.p


def test_expect_minmax():
    # [Figure 5.11] the risky move is worth p, the expectation over the coin
    assert expect_minmax(CoinGame(0.5).initial, CoinGame(0.5)) == 'risky'
    assert expect_minmax(CoinGame(0.3).initial, CoinGame(0.3)) == 'safe'
    assert expect_minmax(CoinGame(0.45).initial, CoinGame(0.45)) == 'risky'


def test_game():
    # the abstract game: subclasses give actions, result and utility
    game = Game()
    with pytest.raises(NotImplementedError):
        game.actions('A')
    with pytest.raises(NotImplementedError):
        game.utility('A', 'MAX')
    # terminal_test defaults to "no moves left", to_move to the state's field
    class Countdown(Game):
        def actions(self, n):
            return [k for k in (1, 2) if k <= n]

    assert Countdown().terminal_test(0) and not Countdown().terminal_test(1)
    assert Game.to_move(ttt, gen_state(to_move='O')) == 'O'
    # [Figure 5.2] two optimal players reach B1, of utility 3 for MAX
    assert Fig52Game().play_game(alpha_beta_player, alpha_beta_player) == 3


def test_stochastic_game():
    game = StochasticGame()
    for method, args in [(game.chances, ('S',)), (game.outcome, ('S', 'H')), (game.probability, ('H',))]:
        with pytest.raises(NotImplementedError):
            method(*args)
    # play_game draws a chance before each move; the coin decides the result of the risky move
    random.seed(1)
    results = {CoinGame(0.5).play_game(lambda g, s: 'risky' if 'risky' in g.actions(s) else g.actions(s)[0],
                                       lambda g, s: g.actions(s)[0]) for _ in range(50)}
    assert results <= {0, 1}


def test_alpha_beta_search():
    assert alpha_beta_search('A', f52) == 'a1'
    assert alpha_beta_search('B', f52) == 'b1'
    assert alpha_beta_search('C', f52) == 'c1'
    assert alpha_beta_search('D', f52) == 'd3'

    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3)],
                      o_positions=[(1, 2), (3, 2)])
    assert alpha_beta_search(state, ttt) == (2, 2)

    state = gen_state(to_move='O', x_positions=[(1, 1), (3, 1), (3, 3)],
                      o_positions=[(1, 2), (3, 2)])
    assert alpha_beta_search(state, ttt) == (2, 2)

    state = gen_state(to_move='O', x_positions=[(1, 1)],
                      o_positions=[])
    assert alpha_beta_search(state, ttt) == (2, 2)

    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 1)],
                      o_positions=[(2, 2), (3, 1)])
    assert alpha_beta_search(state, ttt) == (1, 3)


def test_monte_carlo_tree_search():
    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3)],
                      o_positions=[(1, 2), (3, 2)])
    assert monte_carlo_tree_search(state, ttt) == (2, 2)

    state = gen_state(to_move='O', x_positions=[(1, 1), (3, 1), (3, 3)],
                      o_positions=[(1, 2), (3, 2)])
    assert monte_carlo_tree_search(state, ttt) == (2, 2)

    # uncomment the following when removing the 3rd edition
    # state = gen_state(to_move='O', x_positions=[(1, 1)],
    #                   o_positions=[])
    # assert monte_carlo_tree_search(state, ttt) == (2, 2)

    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 1)],
                      o_positions=[(2, 2), (3, 1)])
    assert monte_carlo_tree_search(state, ttt) == (1, 3)

    # should never lose to a random or alpha_beta player in a ttt game
    assert ttt.play_game(mcts_player, random_player) >= 0
    assert ttt.play_game(mcts_player, alpha_beta_player) >= 0

    # should never lose to a random player in a connect four game
    assert con4.play_game(mcts_player, random_player) >= 0


def test_random_tests():
    assert Fig52Game().play_game(alpha_beta_player, alpha_beta_player) == 3

    # two optimal players of TicTacToe draw
    assert ttt.play_game(alpha_beta_player, alpha_beta_player) == 0

    # The player 'X' (one who plays first) in TicTacToe never loses:
    assert ttt.play_game(alpha_beta_player, random_player) >= 0


def test_ttt_display_dimensions():
    """display prints v rows of h squares, for square and rectangular boards."""
    import io
    from contextlib import redirect_stdout

    dimensions = {TicTacToe(): (3, 3),
                  TicTacToe(h=7, v=5): (7, 5),
                  TicTacToe(h=5, v=7): (5, 7),
                  ConnectFour(): (7, 6)}
    for game, (h, v) in dimensions.items():
        output = io.StringIO()
        with redirect_stdout(output):
            game.display(game.initial)
        assert output.getvalue() == ('. ' * h + '\n') * v
    # Connect Four drops pieces from the top: the first legal moves are the
    # 7 squares of the bottom row, and a piece there opens the square above it
    c4 = ConnectFour()
    assert sorted(c4.actions(c4.initial)) == [(x, 6) for x in range(1, 8)]
    state = c4.result(c4.initial, (4, 6))
    assert (4, 5) in c4.actions(state) and (4, 4) not in c4.actions(state)


def test_recording_game():
    # recording does not change the move, and alpha-beta visits a subset of minimax's tree
    for search in (minmax_decision, alpha_beta_search):
        game = RecordingGame(Fig52Game())
        assert search('A', game) == search('A', Fig52Game()) == 'a1'
        assert game.values('MAX')[0] == 3
    minimax, alphabeta = RecordingGame(Fig52Game()), RecordingGame(Fig52Game())
    minmax_decision('A', minimax)
    alpha_beta_search('A', alphabeta)
    assert len(minimax.nodes) == 13 and len(alphabeta.nodes) == 11
    assert 'C2' not in [node['state'] for node in alphabeta.nodes]
    ttt = TicTacToe()
    state = ttt.result(ttt.initial, (1, 1))
    recorder = RecordingGame(ttt)
    assert alpha_beta_search(state, recorder) == alpha_beta_search(state, ttt)
    assert recorder.values('O')[0] == 0  # a draw with best play


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_searches_with_a_single_move():
    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3), (2, 1), (1, 3)],
                      o_positions=[(1, 2), (2, 2), (3, 1), (2, 3)])
    assert state.moves == [(3, 2)]
    for search in (minmax_decision, alpha_beta_search):
        assert search(state, ttt) == (3, 2)
    assert alpha_beta_cutoff_search(state, ttt, d=0) == (3, 2)


def test_searches_with_all_moves_tied():
    # on a full-width 1x2 board without wins every move leads to a draw
    game = TicTacToe(2, 1, 3)
    assert minmax_decision(game.initial, game) in game.actions(game.initial)
    assert alpha_beta_search(game.initial, game) in game.actions(game.initial)


def test_alpha_beta_cutoff_depth_zero_uses_eval():
    # with d=0 the search evaluates the children directly
    move = alpha_beta_cutoff_search('A', f52, d=0, eval_fn=lambda s: {'B': 1, 'C': 5, 'D': 2}.get(s, 0))
    assert move == 'a2'


def test_expect_minmax_without_actions():
    game = Backgammon()
    state = StochasticGameState(to_move='W', utility=0, board=game.initial.board, moves=[],
                                chance=(1, 1))
    assert expect_minmax(state, game) is None


def test_random_player_single_move():
    state = GameState(to_move='X', utility=0, board={}, moves=[(2, 2)])
    assert random_player(ttt, state) == (2, 2)


def test_play_game_on_one_square_board():
    game = TicTacToe(1, 1, 1)
    assert game.play_game(random_player, random_player) == 1


def won_board():
    """A tic-tac-toe state won by X with the top row, with 4 squares still empty."""
    state = ttt.initial
    for move in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)]:
        state = ttt.result(state, move)
    return state


def test_tic_tac_toe_terminal_states():
    state = won_board()
    assert ttt.terminal_test(state) and ttt.utility(state, 'X') == 1 and ttt.utility(state, 'O') == -1
    assert len(ttt.actions(state)) == 4  # the empty squares, though nobody may play them
    full = TicTacToe(1, 1, 2)
    state = full.result(full.initial, (1, 1))
    assert full.terminal_test(state) and full.utility(state, 'X') == 0


def test_searches_and_players_at_a_terminal_state():
    # a terminal state has no move to choose: every search and player returns None
    state = won_board()
    for search in (minmax_decision, alpha_beta_search, alpha_beta_cutoff_search,
                   iterative_deepening_alpha_beta_search, monte_carlo_tree_search, expect_minmax):
        assert search(state, ttt) is None
    assert random_player(ttt, state) is None
    game = CoinGame(0.5)
    assert expect_minmax(StochasticGameState('MIN', 0.4, 'over', None, None), game) is None


def test_play_game_from_a_terminal_state():
    # no move is made, and the result is the utility of the initial state for O,
    # the player to move in it
    game = TicTacToe()
    game.initial = won_board()
    assert game.play_game(random_player, random_player) == -1


def test_monte_carlo_tree_search_without_iterations_and_with_one_move():
    assert monte_carlo_tree_search(ttt.initial, ttt, N=0) is None
    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3), (2, 1), (1, 3)],
                      o_positions=[(1, 2), (2, 2), (3, 1), (2, 3)])
    assert monte_carlo_tree_search(state, ttt, N=10) == (3, 2)


def test_iterative_deepening_alpha_beta_with_one_move():
    state = gen_state(to_move='X', x_positions=[(1, 1), (3, 3), (2, 1), (1, 3)],
                      o_positions=[(1, 2), (2, 2), (3, 1), (2, 3)])
    assert iterative_deepening_alpha_beta_search(state, ttt, max_depth=3) == (3, 2)


class OneMoveCoinGame(CoinGame):
    """CoinGame in which MAX can only take the risky move."""

    def actions(self, state):
        return ['risky'] if state.board == 'S' else CoinGame.actions(self, state)


def test_expect_minmax_with_one_move_ties_and_certain_chances():
    assert expect_minmax(OneMoveCoinGame(0.1).initial, OneMoveCoinGame(0.1)) == 'risky'
    # with p = 0.4 both moves are worth 0.4: max keeps the first, safe
    assert expect_minmax(CoinGame(0.4).initial, CoinGame(0.4)) == 'safe'
    # a coin that always (never) lands heads makes the risky move worth 1 (0)
    assert expect_minmax(CoinGame(1.0).initial, CoinGame(1.0)) == 'risky'
    assert expect_minmax(CoinGame(0.0).initial, CoinGame(0.0)) == 'safe'


def test_stochastic_game_with_certain_chances():
    # play_game draws each chance with its probability, so a certain coin always decides the same way
    def risky(game, state):
        return 'risky' if 'risky' in game.actions(state) else game.actions(state)[0]

    def first(game, state):
        return game.actions(state)[0]

    random.seed(2)
    assert {CoinGame(1.0).play_game(risky, first) for _ in range(20)} == {1}
    assert {CoinGame(0.0).play_game(risky, first) for _ in range(20)} == {0}

