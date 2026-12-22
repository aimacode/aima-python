"""Tests for the exercises new in the 4th edition, chapter 17 (Making Complex Decisions)."""
import itertools
import math
import random

from aima.mdp import MDP, POMDP, pomdp_lookahead, update_belief, value_iteration_sequence


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol


def mdp_with_rewards(transitions, gamma, terminals=()):
    """An MDP from transitions[s][a] = [(p, s', r), ...], with the reward function
    R(s, a, s') that value_iteration_sequence takes."""
    rewards = {(s, a, s1): r for s, acts in transitions.items() for a, out in acts.items()
               for p, s1, r in out}
    table = {s: {a: [(p, s1) for p, s1, r in out] for a, out in acts.items()}
             for s, acts in transitions.items()}
    for t in terminals:
        table[t] = {None: []}
    mdp = MDP(None, {s: list(acts) for s, acts in table.items()}, list(terminals), table,
              states=set(table), gamma=gamma)
    return mdp, lambda s, a, s1: rewards[s, a, s1]


def converged_at(V, s=None):
    """The first k from which V_k stays equal to the last V (in state s, or everywhere)."""
    keys = [s] if s is not None else list(V[-1])
    return next(k for k in range(len(V))
                if all(close(V[j][x], V[-1][x], 1e-9) for j in range(k, len(V)) for x in keys))


# ex_1 ________________________________________________________________________

WIDTH, HEIGHT, PIECES = 4, 4, ((1,), (1, 1))  # a square and a horizontal domino


def drop(board, piece, column):
    """The board (a tuple of column heights and of filled cells) after the piece falls
    at column, the lines cleared, and whether the game is over."""
    cells = set(board)
    base = max((max([y + 1 for x, y in cells if x == c], default=0)
                for c in range(column, column + len(piece))))
    if base >= HEIGHT:
        return board, 0, True
    cells |= {(c, base) for c in range(column, column + len(piece))}
    full = [y for y in range(HEIGHT) if all((x, y) in cells for x in range(WIDTH))]
    cells = {(x, y - sum(f < y for f in full)) for x, y in cells if y not in full}
    return tuple(sorted(cells)), len(full), False


def placements(piece):
    return list(range(WIDTH - len(piece) + 1))


def play(choose, rng, pieces=30):
    board, total = (), 0
    for _ in range(pieces):
        piece = rng.choice(PIECES)
        board, lines, over = drop(board, piece, choose(board, piece))
        total += lines
        if over:
            break
    return total


def uct(board, piece, rng, simulations=40, depth=8, C=math.sqrt(2)):
    """UCT for the Tetris MDP: decision nodes are (board, piece), the next piece is the
    chance outcome, and the rollouts are random."""
    N, Q = {}, {}

    def rollout(board, depth):
        total = 0
        for _ in range(depth):
            piece = rng.choice(PIECES)
            board, lines, over = drop(board, piece, rng.choice(placements(piece)))
            total += lines
            if over:
                break
        return total

    def simulate(board, piece, depth):
        if depth == 0:
            return 0
        node = (board, piece)
        if node not in N:
            N[node] = 0
            for a in placements(piece):
                Q[node, a] = [0, 0.0]
            after, lines, over = drop(board, piece, rng.choice(placements(piece)))
            return lines + (0 if over else rollout(after, depth - 1))
        a = max(placements(piece), key=lambda a: math.inf if Q[node, a][0] == 0 else
                Q[node, a][1] / Q[node, a][0] + C * math.sqrt(math.log(N[node]) / Q[node, a][0]))
        after, lines, over = drop(board, piece, a)
        value = lines + (0 if over else simulate(after, rng.choice(PIECES), depth - 1))
        N[node] += 1
        Q[node, a][0] += 1
        Q[node, a][1] += value
        return value

    for _ in range(simulations):
        simulate(board, piece, depth)
    return max(placements(piece), key=lambda a: Q[(board, piece), a][0])


def test_ch4e17_ex1():
    # 4e/17/UCTT
    # dropping and clearing lines
    board, lines, over = drop((), (1, 1), 0)
    board, lines, over = drop(board, (1, 1), 2)
    assert lines == 1 and board == () and not over
    # UCT clears more lines than the random policy, on the same sequences of pieces
    chooser, planner = random.Random(0), random.Random(1)
    random_policy = [play(lambda b, p: chooser.choice(placements(p)), random.Random(s), 20)
                     for s in range(4)]
    with_uct = [play(lambda b, p: uct(b, p, planner), random.Random(s), 20) for s in range(4)]
    assert sum(with_uct) > sum(random_policy)


# ex_4 ________________________________________________________________________

def cube(N, p, gamma):
    cells = list(itertools.product(range(N + 1), repeat=3))
    goal = (N, N, N)
    steps = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    transitions = {}
    for c in cells:
        if c == goal:
            continue
        transitions[c] = {'stay': [(1, c, 0)]}
        for d in steps:
            c1 = tuple(x + y for x, y in zip(c, d))
            if all(0 <= x <= N for x in c1):
                transitions[c][d] = [(p, c1, 1 if c1 == goal else 0), (1 - p, c, 0)]
    return mdp_with_rewards(transitions, gamma, terminals=[goal])


def test_ch4e17_ex4():
    # 4e/17/CUGD
    N, p, gamma = 1, 0.5, 0.9
    mdp, reward = cube(N, p, gamma)
    V = value_iteration_sequence(mdp, 400, reward)
    k = next(k for k in range(len(V)) if V[k][0, 0, 0] > 0)
    # as in the authors' answer: k = 3N, then (gamma p)^3N / gamma, and V*
    assert k == 3 * N
    assert close(V[k][0, 0, 0], (gamma * p) ** (3 * N) / gamma)
    assert close(V[-1][0, 0, 0], (gamma * p / (1 - gamma + gamma * p)) ** (3 * N) / gamma)


# ex_5 ________________________________________________________________________

def test_ch4e17_ex5():
    # 4e/17/VALG
    rng = random.Random(5)
    for _ in range(20):
        states, actions = range(4), ('a', 'b')
        transitions = {}
        for s in states:
            transitions[s] = {}
            for a in actions:
                w = [rng.random() for _ in states]
                transitions[s][a] = [(x / sum(w), s1, rng.uniform(0, 5))
                                     for x, s1 in zip(w, states)]
        mdp, reward = mdp_with_rewards(transitions, 0.8)
        V = value_iteration_sequence(mdp, 150, reward)
        # V_1 is the best expected reward of one step
        assert all(close(V[1][s], max(sum(p * r for p, s1, r in transitions[s][a])
                                      for a in actions)) for s in states)
        # with nonnegative rewards, V_k never decreases and never passes V*
        for Vk, Vk1 in zip(V, V[1:]):
            assert all(Vk[s] <= Vk1[s] + 1e-12 and Vk[s] <= V[-1][s] + 1e-9 for s in states)


# ex_6 ________________________________________________________________________

MOVES = {'up': (0, 1), 'down': (0, -1), 'left': (-1, 0), 'right': (1, 0)}


def exit_grid(cells, exits, gamma, shift=0, scale=1):
    """A deterministic grid world: moves into a wall stay, the cells in exits have the
    action exit, with their reward, to the terminal T; every other reward is 0, and
    the rewards are changed to scale * R + shift."""
    transitions = {}
    for c in cells:
        transitions[c] = {}
        for a, (dx, dy) in MOVES.items():
            c1 = (c[0] + dx, c[1] + dy)
            transitions[c][a] = [(1, c1 if c1 in cells else c, shift)]
        if c in exits:
            transitions[c]['exit'] = [(1, 'T', scale * exits[c] + shift)]
    return mdp_with_rewards(transitions, gamma, terminals=['T']), transitions


def optimal_actions(transitions, V, gamma):
    def q(s, a):
        return sum(p * (r + gamma * V[s1]) for p, s1, r in transitions[s][a])
    return {s: {a for a in acts if close(q(s, a), max(q(s, b) for b in acts), 1e-9)}
            for s, acts in transitions.items()}


GMDP = [(x, y) for x in range(4) for y in range(3) if (x, y) != (1, 1)]


def test_ch4e17_ex6():
    # 4e/17/GMDP
    # (a)(ii) a discount factor can change the optimal policy: two states with a reward of
    # 1 for each move between them, and an exit from B worth 100
    for gamma, best in ((0.5, {'exit'}), (0.999, {'move'})):
        transitions = {'A': {'move': [(1, 'B', 1)]},
                       'B': {'move': [(1, 'A', 1)], 'exit': [(1, 'T', 100)]}}
        (mdp, reward) = mdp_with_rewards(transitions, gamma, terminals=['T'])
        V = value_iteration_sequence(mdp, 20000, reward)
        assert optimal_actions(transitions, V[-1], gamma)['B'] == best
    # (b) the first grid, with A = (1, 0) and B = (0, 2)
    exits = {(3, 2): 1, (3, 0): 100}
    (mdp, reward), transitions = exit_grid(GMDP, exits, 0.5)
    V = value_iteration_sequence(mdp, 40, reward)
    # as in the authors' answer
    assert close(V[-1][1, 0], 25) and close(V[-1][0, 2], 25 / 8)
    assert converged_at(V) == 6
    policy = optimal_actions(transitions, V[-1], 0.5)
    same = []
    for name, change in (('I', dict(scale=10)), ('II', dict(shift=1)),
                         ('III', dict(square=True)), ('IV', dict(scale=0, shift=-1))):
        changed = {c: r ** 2 for c, r in exits.items()} if change.pop('square', False) else exits
        (m, rw), t = exit_grid(GMDP, changed, 0.5, **change)
        if optimal_actions(t, value_iteration_sequence(m, 200, rw)[-1], 0.5) == policy:
            same.append(name)
    assert same == ['I', 'II', 'III']
    # (c) the second grid, with an exit worth x at (0, 0); C = (1, 2)
    for x in (40, 49, 50, 51, 100, 200, 201, 250):
        (mdp, reward), transitions = exit_grid(GMDP, {**exits, (0, 0): x}, 0.5)
        V = value_iteration_sequence(mdp, 60, reward)
        left = optimal_actions(transitions, V[-1], 0.5)[1, 2] == {'left'}
        assert left == (x > 50)
        assert (converged_at(V) == 4) == (50 <= x <= 200) and converged_at(V) >= 4


# ex_8 ________________________________________________________________________

def pacman(extra=0, R_A=64, gamma=0.5, shift=0, scale=1):
    """The grid of the figure: S = (0, 1), A at the end of the top row, B = (1, 0), and
    extra cells added between C = (1, 2) and A."""
    top = [(x, 2) for x in range(3 + extra)]
    cells = top + [(0, 1), (0, 0), (1, 0)]
    A = top[-1]
    return exit_grid(cells, {A: R_A, (1, 0): 16}, gamma, shift, scale), A


def test_ch4e17_ex8():
    # 4e/17/DLR
    def run(extra=0, iterations=300, **change):
        ((mdp, reward), transitions), A = pacman(extra, **change)
        V = value_iteration_sequence(mdp, iterations, reward)
        gamma = change.get('gamma', 0.5)
        policy = optimal_actions(transitions, V[-1], gamma)
        # follow the optimal policy from S, when it is unique
        s, seen = (0, 1), set()
        while s not in seen and len(policy[s]) == 1:
            seen.add(s)
            a, = policy[s]
            if a == 'exit':
                return V, ('A' if s == A else 'B')
            s = transitions[s][a][0][1]
        return V, ('tie' if len(policy[s]) > 1 else 'never')

    V, exit_cell = run()
    S = (0, 1)
    # (a) as in the authors' answer: up, towards A, with V*(S) = 8 from k = 4, through 0, 4, 8
    assert exit_cell == 'A' and close(V[-1][S], 8)
    assert converged_at(V, S) == 4
    assert sorted({round(v[S], 9) for v in V}) == [0, 4, 8]
    # (b)(i), (ii) exit from B for gamma < 1/4 and for R(A) < 32
    assert [run(gamma=g)[1] for g in (0.2, 0.24, 0.26, 0.3)] == ['B', 'B', 'A', 'A']
    assert [run(R_A=r)[1] for r in (16, 31, 33, 64)] == ['B', 'B', 'A', 'A']
    # (iii) the changes that stop the exit from A: (B), (D), (E)
    changes = {'A': dict(shift=1), 'B': dict(shift=100), 'C': dict(shift=-1),
               'D': dict(shift=-100), 'E': dict(scale=-1), 'F': dict(scale=2)}
    assert [k for k, change in changes.items() if run(**change)[1] != 'A'] == ['B', 'D', 'E']
    # (iv) one cell more makes a tie, two make Pacman exit from B: x >= 2
    assert [run(extra=x)[1] for x in (0, 1, 2, 3)] == ['A', 'tie', 'B', 'B']
    # (c) only (D), +1 with gamma = 1, never converges
    for name, change in (('A', dict(shift=100, gamma=0.9)), ('B', dict(shift=-100, gamma=0.9)),
                         ('C', dict(shift=-1, gamma=1)), ('D', dict(shift=1, gamma=1))):
        V = run(iterations=400, **change)[0]
        assert (abs(V[-1][S] - V[-2][S]) > 1e-6) == (name == 'D')


# ex_11 _______________________________________________________________________

def voicemail():
    # [Section 17.4] action 0 saves, 1 deletes and 2 asks
    t_prob = [[[0.65, 0.35], [0.65, 0.35]], [[0.65, 0.35], [0.65, 0.35]], [[1.0, 0.0], [0.0, 1.0]]]
    e_prob = [[[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [[0.8, 0.2], [0.3, 0.7]]]
    rewards = [[5, -10], [-20, 5], [-1, -1]]
    return POMDP(('0', '1', '2'), t_prob, e_prob, rewards, ('0', '1'), 0.95)


def exact_value(pomdp, belief, depth):
    """The value of the depth-step look-ahead of pomdp_lookahead."""
    if depth == 0:
        return 0
    best = -math.inf
    for a in pomdp.actions:
        i = int(a)
        value = sum(b * pomdp.rewards[i][s] for s, b in enumerate(belief))
        predicted = [sum(belief[s] * pomdp.t_prob[i][s][s1] for s in range(2)) for s1 in range(2)]
        for o in range(2):
            p = sum(predicted[s1] * pomdp.e_prob[i][s1][o] for s1 in range(2))
            if p > 0:
                value += pomdp.gamma * p * exact_value(pomdp, update_belief(pomdp, belief, a, o),
                                                       depth - 1)
        best = max(best, value)
    return best


def pomcp(pomdp, particles, depth, simulations, rng, C=30):
    """POMCP with the POMDP as a generative model: each simulation samples a state from
    the particles of the root, and UCT runs over the histories of actions and percepts."""
    N, Q = {}, {}

    def step(s, a):
        i = int(a)
        s1 = rng.choices(range(2), pomdp.t_prob[i][s])[0]
        o = rng.choices(range(2), pomdp.e_prob[i][s1])[0]
        return s1, o, pomdp.rewards[i][s]

    def simulate(s, h, depth):
        if depth == 0:
            return 0
        if h not in N:
            N[h] = 0
            for a in pomdp.actions:
                Q[h, a] = [0, 0.0]
        a = max(pomdp.actions, key=lambda a: math.inf if Q[h, a][0] == 0 else
                Q[h, a][1] / Q[h, a][0] + C * math.sqrt(math.log(N[h]) / Q[h, a][0]))
        s1, o, r = step(s, a)
        value = r + pomdp.gamma * simulate(s1, h + ((a, o),), depth - 1)
        N[h] += 1
        Q[h, a][0] += 1
        Q[h, a][1] += value
        return value

    for _ in range(simulations):
        simulate(rng.choice(particles), (), depth)
    best = max(pomdp.actions, key=lambda a: Q[(), a][0])
    return best, Q[(), best][1] / Q[(), best][0]


def test_ch4e17_ex11():
    # 4e/17/POMC
    pomdp = voicemail()
    rng = random.Random(11)
    for belief in ([0.5, 0.5], [0.9, 0.1], [0.1, 0.9]):
        particles = rng.choices(range(2), belief, k=1000)
        action, value = pomcp(pomdp, particles, 3, 20000, rng)
        # POMCP chooses the action of the exact look-ahead, and estimates its value
        assert action == pomdp_lookahead(pomdp, belief, 3)
        assert abs(value - exact_value(pomdp, belief, 3)) < 1.5
