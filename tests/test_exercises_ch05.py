"""Tests for the exercises of chapter 5 (Adversarial Search)."""
import functools
import itertools
import math
import random
from collections import deque

from aima.games import (ConnectFour, Fig52Game, Game, GameState, Gomoku, StochasticGame,
                        TicTacToe, alpha_beta_cutoff_search, alpha_beta_search,
                        expect_minmax, minmax_decision)
from aima.search import EightPuzzle


def minimax_value(game, state, player, depth=math.inf, eval_fn=None):
    """Plain recursive minimax value of a state for player, cut off at depth."""
    if game.terminal_test(state):
        return game.utility(state, player)
    if depth == 0:
        return eval_fn(state)
    values = [minimax_value(game, game.result(state, a), player, depth - 1, eval_fn)
              for a in game.actions(state)]
    return max(values) if game.to_move(state) == player else min(values)


# ex_2 ________________________________________________________________________

def test_ch05_ex2():
    # 5-Adversarial-Search/ex_2
    goal = (1, 2, 3, 4, 5, 6, 7, 8, 0)
    puzzle = EightPuzzle(goal)
    distance = {goal: 0}
    frontier = deque([goal])
    while frontier:
        state = frontier.popleft()
        for action in puzzle.actions(state):
            child = puzzle.result(state, action)
            if child not in distance:
                distance[child] = distance[state] + 1
                frontier.append(child)
    assert len(distance) == math.factorial(9) // 2 == 181440  # as in the community answer
    assert len(distance) ** 2 == 32920473600  # as in the community answer

    def neighbors(state):
        return [puzzle.result(state, a) for a in puzzle.actions(state)]

    assert all(abs(distance[n] - distance[s]) == 1
               for s in distance for n in neighbors(s))  # bipartite, as in the community answer
    assert all(any(distance[n] == 3 for n in neighbors(s))
               for s in distance if distance[s] == 2)  # as in the community answer


# ex_3 ________________________________________________________________________

# the map of the figure: the path a-b-c-d, with e and f hanging from d
MAP = {'a': {'b'}, 'b': {'a', 'c'}, 'c': {'b', 'd'}, 'd': {'c', 'e', 'f'},
       'e': {'d'}, 'f': {'d'}}


class PursuitEvasion(Game):
    """Players alternate unit-time moves on MAP; the pursuer gets minus the time taken
    to meet, or -100 if the evader is still free after `bound` moves."""

    def __init__(self, pursuer, evader, bound):
        self.initial = ('P', pursuer, evader, 0)
        self.bound = bound

    def actions(self, state):
        who, p, e, t = state
        return sorted(MAP[p] if who == 'P' else MAP[e])

    def result(self, state, move):
        who, p, e, t = state
        return ('E', move, e, t + 1) if who == 'P' else ('P', p, move, t + 1)

    def terminal_test(self, state):
        return state[1] == state[2] or state[3] >= self.bound

    def utility(self, state, player):
        value = -state[3] if state[1] == state[2] else -100
        return value if player == 'P' else -value

    def to_move(self, state):
        return state[0]


def test_ch05_ex3():
    # 5-Adversarial-Search/ex_3
    for pursuer, evader in [('a', 'f'), ('b', 'e'), ('a', 'd')]:
        game = PursuitEvasion(pursuer, evader, 6)
        root = minimax_value(game, game.initial, 'P')
        for search in (minmax_decision, alpha_beta_search):
            move = search(game.initial, game)
            assert minimax_value(game, game.result(game.initial, move), 'P') == root
    # P on b, E on d: the root is worth -4 and P moves to c; cc is -2, de and df are -4,
    # as in the community answer
    game = PursuitEvasion('b', 'd', 10)
    assert minimax_value(game, game.initial, 'P') == -4
    assert minmax_decision(game.initial, game) == alpha_beta_search(game.initial, game) == 'c'
    assert minimax_value(game, ('E', 'c', 'd', 1), 'P') == -4
    assert game.utility(('P', 'c', 'c', 2), 'P') == -2
    assert minimax_value(game, ('E', 'd', 'e', 3), 'P') == -4
    assert minimax_value(game, ('E', 'd', 'f', 3), 'P') == -4


# ex_7 ________________________________________________________________________

def solved_player(game, me):
    """A player for `me` that takes minimax decisions, with the values memoized
    by position; it also gives the minimax value of the root."""
    cache = {}

    def key(state):
        board = getattr(state, 'board', None)
        return state if board is None else (tuple(sorted(board.items())), state.to_move)

    def value(state):
        k = key(state)
        if k not in cache:
            if game.terminal_test(state):
                cache[k] = game.utility(state, me)
            else:
                values = [value(game.result(state, a)) for a in game.actions(state)]
                cache[k] = max(values) if game.to_move(state) == me else min(values)
        return cache[k]

    def player(game_, state):
        return max(game.actions(state), key=lambda a: value(game.result(state, a)))

    return player, value(game.initial)


def test_ch05_ex7():
    # 5-Adversarial-Search/ex_7
    rng = random.Random(7)
    for game, me in [(TicTacToe(), 'X'), (Fig52Game(), 'MAX')]:
        max_player, root_value = solved_player(game, me)
        for _ in range(30):
            state = game.initial
            while not game.terminal_test(state):
                if game.to_move(state) == me:
                    move = max_player(game, state)
                else:
                    move = rng.choice(game.actions(state))
                state = game.result(state, move)
            assert game.utility(state, me) >= root_value
    # the tree of the community answer: minimax takes a1 and gets 5 against any MIN, while
    # against a MIN that always plays its right-hand move a2 would get 10
    leaves = {('a1', 'l'): 5, ('a1', 'r'): 5, ('a2', 'l'): 0, ('a2', 'r'): 10}

    class TwoMoves(Game):
        initial = ()

        def actions(self, state):
            return ['a1', 'a2'] if not state else ['l', 'r']

        def result(self, state, move):
            return state + (move,)

        def terminal_test(self, state):
            return len(state) == 2

        def utility(self, state, player):
            return leaves[state] if player == 'MAX' else -leaves[state]

        def to_move(self, state):
            return 'MAX' if not state else 'MIN'

    tree = TwoMoves()
    assert minmax_decision((), tree) == 'a1' and minimax_value(tree, (), 'MAX') == 5
    assert [leaves[(a, 'r')] for a in ('a1', 'a2')] == [5, 10]


# ex_8 ________________________________________________________________________

class LineGame(Game):
    """Tokens of A (starting on 1) and B (starting on n) on a line of n squares;
    a player moves to an open adjacent square or jumps over the opponent; A wins
    by reaching n, B by reaching 1."""

    def __init__(self, n):
        self.n = n
        self.initial = ('A', 1, n)

    def actions(self, state):
        who, a, b = state
        me, other = (a, b) if who == 'A' else (b, a)
        moves = []
        for d in (-1, 1):
            target = me + d
            if target == other:
                target += d
            if 1 <= target <= self.n:
                moves.append(target)
        return moves

    def result(self, state, move):
        who, a, b = state
        return ('B', move, b) if who == 'A' else ('A', a, move)

    def terminal_test(self, state):
        return state[1] == self.n or state[2] == 1

    def utility(self, state, player):
        value = 1 if state[1] == self.n else -1
        return value if player == 'A' else -value

    def to_move(self, state):
        return state[0]


def loop_aware_values(game):
    """Values for A of every state, by retrograde analysis: a state is won for the
    mover if some move wins, lost if every move loses, and stays '?' (None) when
    neither can be decided because play can loop forever."""
    states = [(w, a, b) for w in 'AB' for a in range(1, game.n + 1)
              for b in range(1, game.n + 1) if a != b]
    value = {s: game.utility(s, 'A') if game.terminal_test(s) else None for s in states}
    changed = True
    while changed:
        changed = False
        for s in states:
            if value[s] is not None:
                continue
            win = 1 if s[0] == 'A' else -1
            children = [value[game.result(s, m)] for m in game.actions(s)]
            if win in children:
                value[s] = win
            elif all(c == -win for c in children):
                value[s] = -win
            else:
                continue
            changed = True
    return value


def test_ch05_ex8():
    # 5-Adversarial-Search/ex_8
    for n in range(3, 12):
        assert loop_aware_values(LineGame(n))[LineGame(n).initial] == (1 if n % 2 == 0 else -1)
    # the backed-up values of the tree for n = 4, as in the community answer
    values = loop_aware_values(LineGame(4))
    assert values[('A', 1, 4)] == values[('B', 2, 4)] == values[('A', 2, 3)] == 1
    assert values[('B', 1, 3)] == values[('A', 1, 2)] == values[('B', 3, 2)] == -1


# ex_9 ________________________________________________________________________

LINES = [[(x, y) for x in range(1, 4)] for y in range(1, 4)] + \
        [[(x, y) for y in range(1, 4)] for x in range(1, 4)] + \
        [[(i, i) for i in range(1, 4)], [(i, 4 - i) for i in range(1, 4)]]


def linear_eval(state):
    def count(player, n):
        other = 'O' if player == 'X' else 'X'
        return sum(1 for line in LINES
                   if sum(state.board.get(c) == player for c in line) == n and
                   not any(state.board.get(c) == other for c in line))
    if state.utility:
        return state.utility
    return 3 * count('X', 2) + count('X', 1) - (3 * count('O', 2) + count('O', 1))


@functools.lru_cache(maxsize=None)
def count_games(board=(None,) * 9, player='X'):
    """Number of distinct complete games of tic-tac-toe."""
    for line in [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]:
        if board[line[0]] and board[line[0]] == board[line[1]] == board[line[2]]:
            return 1
    if all(board):
        return 1
    return sum(count_games(board[:i] + (player,) + board[i + 1:], 'O' if player == 'X' else 'X')
               for i in range(9) if not board[i])


def test_ch05_ex9():
    # 5-Adversarial-Search/ex_9
    game = TicTacToe()
    move = alpha_beta_cutoff_search(game.initial, game, cutoff_test=lambda s, d: d >= 2 or
                                    game.terminal_test(s), eval_fn=linear_eval)
    values = {a: minimax_value(game, game.result(game.initial, a), 'X', 1, linear_eval)
              for a in game.actions(game.initial)}
    assert values[move] == max(values.values())
    assert move == (2, 2) and values[(2, 2)] == 1
    # the twelve positions at depth 2, as in the community answer
    depth2 = {((2, 2), (1, 1)): 1, ((2, 2), (1, 2)): 2,
              ((1, 1), (1, 2)): 1, ((1, 1), (1, 3)): 0, ((1, 1), (2, 2)): -1,
              ((1, 1), (2, 3)): 1, ((1, 1), (3, 3)): 0,
              ((1, 2), (1, 1)): -1, ((1, 2), (2, 2)): -2, ((1, 2), (2, 1)): 0,
              ((1, 2), (3, 1)): -1, ((1, 2), (3, 2)): 0}
    for (x, o), expected in depth2.items():
        state = game.result(game.result(game.initial, x), o)
        assert linear_eval(state) == expected
    assert values[(1, 1)] == -1 and values[(1, 2)] == -2
    assert count_games() == 255168 <= math.factorial(9) * 3


# ex_10 _______________________________________________________________________

class GeneralizedTicTacToe(Game):
    def __init__(self, squares, winning):
        self.squares, self.winning = list(squares), [set(w) for w in winning]
        self.initial = GameState(to_move='X', utility=0, board={}, moves=self.squares)

    def actions(self, state):
        return state.moves

    def result(self, state, move):
        board = dict(state.board)
        board[move] = state.to_move
        won = any(w <= {s for s, p in board.items() if p == state.to_move} for w in self.winning)
        return GameState(to_move='O' if state.to_move == 'X' else 'X',
                         utility=(1 if state.to_move == 'X' else -1) if won else 0,
                         board=board, moves=[m for m in state.moves if m != move])

    def utility(self, state, player):
        return state.utility if player == 'X' else -state.utility

    def terminal_test(self, state):
        return state.utility != 0 or not state.moves


def count_nodes(game, state):
    if game.terminal_test(state):
        return 1
    return 1 + sum(count_nodes(game, game.result(state, a)) for a in game.actions(state))


def test_ch05_ex10():
    # 5-Adversarial-Search/ex_10
    for n in range(1, 7):
        game = GeneralizedTicTacToe(range(n), [])
        assert count_nodes(game, game.initial) == sum(math.factorial(n) // math.factorial(n - k)
                                                      for k in range(n + 1))
    # winning sets can only shrink the tree
    game = GeneralizedTicTacToe(range(5), [{0, 1}, {2, 3}])
    assert count_nodes(game, game.initial) < sum(math.factorial(5) // math.factorial(5 - k)
                                                 for k in range(6))
    # as in the community answer
    assert [count_nodes(g, g.initial) for g in (GeneralizedTicTacToe(range(n), []) for n in range(1, 7))] == \
        [2, 5, 16, 65, 326, 1957]
    assert count_nodes(game, game.initial) == 262

    def largest(seconds, visited):
        size = lambda n: sum(math.factorial(n) // math.factorial(n - k) for k in range(n + 1))
        return max(n for n in range(1, 40) if visited(size(n)) * 100 * n <= 2e9 * seconds)

    assert [largest(t, lambda s: s) for t in (1, 60, 3600)] == [9, 11, 12]
    assert [largest(t, math.sqrt) for t in (1, 60, 3600)] == [14, 17, 20]


# ex_11 _______________________________________________________________________

class Shuffled(Game):
    def __init__(self, game, rng):
        self.game, self.rng, self.initial = game, rng, game.initial

    def actions(self, state):
        return self.rng.sample(list(self.game.actions(state)), len(self.game.actions(state)))

    def result(self, state, move):
        return self.game.result(state, move)

    def utility(self, state, player):
        return self.game.utility(state, player)

    def terminal_test(self, state):
        return self.game.terminal_test(state)


def centre_eval(game):
    cx, cy = (game.h + 1) / 2, (game.v + 1) / 2

    def evaluate(state):
        if state.utility:
            return 100 * state.utility
        return sum((1 if p == 'X' else -1) * -(abs(x - cx) + abs(y - cy))
                   for (x, y), p in state.board.items())
    return evaluate


def test_ch05_ex11():
    # 5-Adversarial-Search/ex_11
    rng = random.Random(11)
    for game in (ConnectFour(), Gomoku(5, 5, 4)):
        state = game.initial
        for _ in range(3):
            state = game.result(state, rng.choice(game.actions(state)))
        evaluate = centre_eval(game)
        player = game.to_move(state)
        sign = 1 if player == 'X' else -1
        best = max(minimax_value(game, game.result(state, a), player, 1, lambda s: sign * evaluate(s))
                   for a in game.actions(state))
        for ordering in range(3):
            shuffled = Shuffled(game, random.Random(ordering))
            move = alpha_beta_cutoff_search(state, shuffled, d=2,
                                            eval_fn=lambda s: sign * evaluate(s))
            assert minimax_value(game, game.result(state, move), player, 1,
                                 lambda s: sign * evaluate(s)) == best


# ex_18, ex_19, ex_20 _________________________________________________________

class ChanceTree(StochasticGame):
    """An explicit game tree: 'max'/'min' nodes map moves to children, 'chance'
    nodes list (probability, child) pairs, leaves are numbers."""

    def __init__(self, tree):
        self.tree, self.initial = tree, tree

    def actions(self, node):
        return list(node[1]) if isinstance(node, tuple) and node[0] in ('max', 'min') else []

    def result(self, node, move):
        return node[1][move]

    def terminal_test(self, node):
        return not isinstance(node, tuple)

    def utility(self, node, player):
        return node if player == 'MAX' else -node

    def to_move(self, node):
        return 'MAX' if node[0] == 'max' else 'MIN'

    def chances(self, node):
        return list(node[1])

    def outcome(self, node, chance):
        return chance[1]

    def probability(self, chance):
        return chance[0]


def expectiminimax(node):
    if not isinstance(node, tuple):
        return node
    kind, children = node
    if kind == 'chance':
        return sum(p * expectiminimax(c) for p, c in children)
    values = [expectiminimax(c) for c in children.values()]
    return max(values) if kind == 'max' else min(values)


def star_alpha_beta(node, alpha, beta, low, high, counter):
    """*-alpha-beta (Section 5.5): expectiminimax with alpha-beta at the decision
    nodes and, at a chance node, a window for each child derived from the bounds
    [low, high] that every leaf value respects. With the children before it
    worth done and probability rest left after it, child i of probability p
    keeps the chance node inside (alpha, beta) only if its value is above
    (alpha - done - rest * high) / p and below (beta - done - rest * low) / p,
    so it is searched with that window, and the node is cut off as soon as a
    child falls outside it."""
    if not isinstance(node, tuple):
        counter[0] += 1
        return node
    kind, children = node
    if kind == 'chance':
        done, rest = 0.0, 1.0
        for p, child in children:
            rest -= p
            lower = (alpha - done - rest * high) / p
            upper = (beta - done - rest * low) / p
            value = star_alpha_beta(child, max(lower, low), min(upper, high), low, high, counter)
            if value <= lower:
                return done + p * value + rest * high  # an upper bound, at most alpha
            if value >= upper:
                return done + p * value + rest * low  # a lower bound, at least beta
            done += p * value
        return done
    v = -math.inf if kind == 'max' else math.inf
    for child in children.values():
        value = star_alpha_beta(child, alpha, beta, low, high, counter)
        if kind == 'max':
            v = max(v, value)
            if v >= beta:
                return v
            alpha = max(alpha, v)
        else:
            v = min(v, value)
            if v <= alpha:
                return v
            beta = min(beta, v)
    return v


def random_tree(rng, levels, low=-2, high=2):
    if not levels:
        return rng.randint(low, high)
    kind, rest = levels[0], levels[1:]
    if kind == 'chance':
        return ('chance', [(0.5, random_tree(rng, rest, low, high)) for _ in range(2)])
    return (kind, {'m%d' % i: random_tree(rng, rest, low, high) for i in range(rng.randint(2, 3))})


def leaves(node):
    if not isinstance(node, tuple):
        return 1
    children = node[1].values() if isinstance(node[1], dict) else [c for _, c in node[1]]
    return sum(leaves(c) for c in children)


TRIVIAL_TREE = ('max', {'a1': ('chance', [(0.5, ('min', {'l': 2, 'r': 2})),
                                          (0.5, ('min', {'l': 1, 'r': 2}))]),
                        'a2': ('chance', [(0.5, ('min', {'l': 0, 'r': 2})),
                                          (0.5, ('min', {'l': -1, 'r': 0}))])})


def test_ch05_ex18():
    # 5-Adversarial-Search/ex_18
    game = ChanceTree(TRIVIAL_TREE)
    assert expect_minmax(game.initial, game) == 'a1'
    assert expectiminimax(TRIVIAL_TREE) == 1.5
    counter = [0]
    assert star_alpha_beta(TRIVIAL_TREE, -math.inf, math.inf, -2, 2, counter) == 1.5
    assert counter[0] < leaves(TRIVIAL_TREE)
    # as in the community answer: the internal values, and the leaves 6, 7 and 8 pruned
    # (the leaves are searched from left to right, so the 5 evaluated are the first 5)
    assert [expectiminimax(m) for _, c in TRIVIAL_TREE[1].items() for _, m in c[1]] == [2, 1, 0, -1]
    assert [expectiminimax(c) for c in TRIVIAL_TREE[1].values()] == [1.5, -0.5]
    assert counter[0] == 5


def test_ch05_ex19():
    # 5-Adversarial-Search/ex_19
    rng = random.Random(19)
    pruned = total = 0
    for _ in range(30):
        tree = random_tree(rng, ['max', 'chance', 'min', 'chance', 'max'])
        counter = [0]
        assert math.isclose(star_alpha_beta(tree, -math.inf, math.inf, -2, 2, counter),
                            expectiminimax(tree))
        assert counter[0] <= leaves(tree)
        pruned += leaves(tree) - counter[0]
        total += leaves(tree)
    assert pruned > 0
    # the community answer has 188 leaves pruned, from a version that searched the
    # children of a chance node with the full window; with the window of each child
    # (exercise 5.18) the same trees prune 617 leaves of 1970
    assert (total, pruned) == (1970, 617)


def transform(node, a, b):
    if not isinstance(node, tuple):
        return a * node + b
    kind, children = node
    if kind == 'chance':
        return kind, [(p, transform(c, a, b)) for p, c in children]
    return kind, {m: transform(c, a, b) for m, c in children.items()}


def test_ch05_ex20():
    # 5-Adversarial-Search/ex_20
    rng = random.Random(20)
    for _ in range(30):
        tree = random_tree(rng, ['max', 'chance', 'min'], -20, 20)
        values = {m: expectiminimax(c) for m, c in tree[1].items()}
        if sorted(values.values())[-1] == sorted(values.values())[-2]:
            continue  # a tie leaves the choice to the order of the moves
        move = expect_minmax(tree, ChanceTree(tree))
        for a, b in [(2, 0), (0.5, 7), (3, -11)]:
            changed = transform(tree, a, b)
            assert expect_minmax(changed, ChanceTree(changed)) == move


def test_ch05_ex15():
    # 5-Adversarial-Search/ex_15
    # as in the community answer: with perfect move ordering alpha-beta examines
    # b^ceil(m/2) + b^floor(m/2) - 1 leaves of a uniform tree of branching b and depth m
    class OrderedTree(Game):
        def __init__(self, b, m, seed):
            rng = random.Random(seed)
            self.b, self.m, self.leaves = b, m, 0
            self.value, self.order = {}, {}

            def build(path):
                if len(path) == m:
                    self.value[path] = rng.random()
                    return self.value[path]
                vals = [build(path + (i,)) for i in range(b)]
                v = max(vals) if len(path) % 2 == 0 else min(vals)
                order = sorted(range(b), key=lambda i: vals[i], reverse=len(path) % 2 == 0)
                self.value[path], self.order[path] = v, order
                return v

            build(())
            self.initial = ()

        def actions(self, state):
            return self.order[state] if len(state) < self.m else []

        def result(self, state, move):
            return state + (move,)

        def utility(self, state, player):
            self.leaves += 1
            return self.value[state]

        def terminal_test(self, state):
            return len(state) == self.m

        def to_move(self, state):
            return 'MAX' if len(state) % 2 == 0 else 'MIN'

    for b, m in [(2, 3), (3, 4), (3, 5), (4, 4), (2, 8)]:
        game = OrderedTree(b, m, seed=b * 10 + m)
        move = alpha_beta_search(game.initial, game)
        assert game.value[(move,)] == game.value[()]
        assert game.leaves == b ** math.ceil(m / 2) + b ** (m // 2) - 1


def test_ch05_ex16():
    # 5-Adversarial-Search/ex_16
    # as in the community answer: 16-byte entries in 1 GB, nodes in three minutes, evaluations per disk seek
    entries = 2 ** 30 // 16
    assert entries == 2 ** 26 and round(entries / 1e7, 1) == 6.7
    nodes = 5_000_000 * 180
    assert nodes == 9 * 10 ** 8 and round(nodes / entries) == 13
    assert 10e-3 * 5_000_000 == 5e4 and round(0.1e-3 * 5_000_000) == 500


def test_ch05_ex17():
    # 5-Adversarial-Search/ex_17
    # as in the community answer: 16-byte entries in 2 GB, nodes in three minutes, evaluations per disk seek
    entries = 2 ** 31 // 16
    assert entries == 2 ** 27 and round(entries / 1e8, 2) == 1.34
    nodes = 10_000_000 * 180
    assert nodes == 1.8 * 10 ** 9 and round(nodes / entries) == 13
    assert 10e-3 * 10_000_000 == 1e5 and round(0.1e-3 * 10_000_000) == 1000
