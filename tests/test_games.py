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

    # The player 'X' (one who plays first) in TicTacToe never loses:
    assert ttt.play_game(alpha_beta_player, alpha_beta_player) >= 0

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
