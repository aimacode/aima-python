"""Tests for the exercises new in the 4th edition, chapter 5 (Adversarial Search and Games)."""
import functools
import itertools
import random

from aima.games import (Game, TicTacToe, alpha_beta_player, alpha_beta_search, mcts_player,
                        minmax_decision)


class UniformTree(Game):
    """A tree of branching factor B and depth D whose leaves, left to right, carry the
    given values; MAX moves first and every utility call is counted."""

    def __init__(self, B, D, leaves):
        self.B, self.D, self.leaves, self.count = B, D, leaves, 0

    def actions(self, state):
        return [] if len(state) == self.D else list(range(self.B))

    def result(self, state, move):
        return state + (move,)

    def terminal_test(self, state):
        return len(state) == self.D

    def to_move(self, state):
        return 'MAX' if len(state) % 2 == 0 else 'MIN'

    def utility(self, state, player):
        self.count += 1
        index = 0
        for a in state:
            index = index * self.B + a
        return self.leaves[index]


def evaluated_leaves(B, D, leaves):
    game = UniformTree(B, D, leaves)
    alpha_beta_search((), game)
    return game.count


@functools.lru_cache(maxsize=None)
def all_counts(B, D):
    """Leaves evaluated by alpha-beta for every ordering of the leaf values 0..B^D-1."""
    return [evaluated_leaves(B, D, p) for p in itertools.permutations(range(B ** D))]


def best_first(B, D, leaves):
    """The same tree with the children of every node sorted best first for the player
    to move (MAX descending, MIN ascending), as leaf values left to right."""
    def subtree(depth, offset):
        if depth == D:
            return leaves[offset], [leaves[offset]]
        size = B ** (D - depth - 1)
        children = [subtree(depth + 1, offset + i * size) for i in range(B)]
        children.sort(key=lambda c: c[0], reverse=depth % 2 == 0)
        value = children[0][0]
        return value, [v for c in children for v in c[1]]
    return subtree(0, 0)[1]


# ex_2 ________________________________________________________________________

def test_ch4e5_ex2():
    # 4e/5/MMBD
    # the minimum over all orderings is reached by the best-first ordering, and it prunes
    for B, D in ((3, 2), (2, 3)):
        counts = all_counts(B, D)
        assert min(counts) < B ** D
        rng = random.Random(2)
        for _ in range(200):
            leaves = rng.sample(range(B ** D), B ** D)
            assert evaluated_leaves(B, D, best_first(B, D, leaves)) == min(counts)


# ex_3 ________________________________________________________________________

def test_ch4e5_ex3():
    # 4e/5/MMTD
    counts = all_counts(3, 2)
    assert 9 - min(counts) == 4  # as in the authors' answer
    assert 9 - max(counts) == 0


# ex_4 ________________________________________________________________________

def test_ch4e5_ex4():
    # 4e/5/ABTF
    rng = random.Random(4)
    for _ in range(30):
        leaves = rng.sample(range(100), 9)
        assert alpha_beta_search((), UniformTree(3, 2, leaves)) == \
            minmax_decision((), UniformTree(3, 2, leaves))
    # the number of evaluated leaves depends on the order of the children
    counts = set(all_counts(3, 2))
    assert len(counts) > 1
    # and alpha-beta never evaluates more leaves than minimax
    assert max(counts) <= 9


# ex_6 ________________________________________________________________________

def test_ch4e5_ex6():
    # 4e/5/MCTG
    ttt = TicTacToe()
    random.seed(6)
    for _ in range(2):
        assert ttt.play_game(mcts_player, alpha_beta_player) >= 0
        assert ttt.play_game(alpha_beta_player, mcts_player) <= 0


# ex_13 _______________________________________________________________________

SYMMETRIES = [lambda x, y: (x, y), lambda x, y: (4 - x, y), lambda x, y: (x, 4 - y),
              lambda x, y: (4 - x, 4 - y), lambda x, y: (y, x), lambda x, y: (4 - y, x),
              lambda x, y: (y, 4 - x), lambda x, y: (4 - y, 4 - x)]


class CountingTicTacToe(TicTacToe):
    """Tic-tac-toe that counts the expanded states and, if symmetric is set, offers one
    move for each class of moves that the symmetries of the board make equivalent."""

    def __init__(self, symmetric):
        super().__init__()
        self.symmetric, self.expanded = symmetric, 0

    def actions(self, state):
        self.expanded += 1
        if not self.symmetric:
            return state.moves
        fixing = [s for s in SYMMETRIES
                  if all(state.board.get(s(*c)) == p for c, p in state.board.items())]
        moves, seen = [], set()
        for m in state.moves:
            if m not in seen:
                moves.append(m)
                seen.update(s(*m) for s in fixing)
        return moves


def test_ch4e5_ex13():
    # 4e/5/LIMG
    full, reduced = CountingTicTacToe(False), CountingTicTacToe(True)
    state = full.result(full.initial, (1, 1))
    move = alpha_beta_search(state, full)
    reduced_move = alpha_beta_search(state, reduced)

    # the same value with fewer expanded states, as in the authors' answer
    assert ttt_value(full, full.result(state, move)) == \
        ttt_value(full, full.result(state, reduced_move))
    assert reduced.expanded < full.expanded


TTT_VALUES = {}


def ttt_value(game, state):
    """Minimax value of a tic-tac-toe state for X, memoized on the board."""
    key = (tuple(sorted(state.board.items())), state.to_move)
    if key not in TTT_VALUES:
        if game.terminal_test(state):
            TTT_VALUES[key] = game.utility(state, 'X')
        else:
            values = [ttt_value(game, game.result(state, m)) for m in state.moves]
            TTT_VALUES[key] = max(values) if state.to_move == 'X' else min(values)
    return TTT_VALUES[key]


# ex_14 _______________________________________________________________________

def test_ch4e5_ex14():
    # 4e/5/MENA
    game = TicTacToe()
    rng = random.Random(14)
    boxes = {}

    def key(state):
        return tuple(sorted(state.board.items()))

    def menace_move(state):
        beads = boxes.setdefault(key(state), {m: 4 for m in state.moves})
        if not any(beads.values()):  # an empty box is restocked
            beads.update({m: 1 for m in beads})
        moves = list(beads)
        return rng.choices(moves, weights=[beads[m] for m in moves])[0]

    def optimal_move(state):
        best = min(ttt_value(game, game.result(state, m)) for m in state.moves)
        return [m for m in state.moves if ttt_value(game, game.result(state, m)) == best][0]

    results = []
    for _ in range(2000):
        state, history = game.initial, []
        while not game.terminal_test(state):
            if state.to_move == 'X':
                m = menace_move(state)
                history.append((key(state), m))
            else:
                m = optimal_move(state)
            state = game.result(state, m)
        outcome = game.utility(state, 'X')
        for k, m in history:
            boxes[k][m] = max(0, boxes[k][m] + {1: 3, 0: 1, -1: -1}[outcome])
        results.append(outcome)
    # MENACE can never beat the optimal opponent, and it learns to lose far less often
    # (how many losses are left at the end depends on the seed, so the test asks for a tenth)
    assert max(results) <= 0
    assert results[:50].count(-1) > 0
    assert results[-200:].count(-1) <= results[:200].count(-1) / 10
