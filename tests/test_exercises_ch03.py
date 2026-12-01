"""Tests for the exercises of chapter 3 (Solving Problems by Searching)."""
import itertools
import math
import random
from collections import deque

from aima.csp import australia_csp, backtracking_search
from aima.search import (EightPuzzle, Graph, GraphProblem, GridProblem, InstrumentedProblem,
                         NQueensProblem, Node, PourProblem, Problem, TravelingSalesman, astar_search,
                         best_first_graph_search, breadth_first_graph_search,
                         breadth_first_tree_search, depth_first_graph_search,
                         depth_limited_search, greedy_best_first_graph_search,
                         iterative_deepening_search, recursive_best_first_search,
                         romania_map, uniform_cost_search)
from aima.utils import distance

GOAL8 = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def manhattan(node, goal=GOAL8):
    state = node.state if isinstance(node, Node) else node
    return sum(abs(i // 3 - goal.index(t) // 3) + abs(i % 3 - goal.index(t) % 3)
               for i, t in enumerate(state) if t)


def misplaced(node, goal=GOAL8):
    state = node.state if isinstance(node, Node) else node
    return sum(s != g for s, g in zip(state, goal) if s)


def scramble(moves, seed):
    rng = random.Random(seed)
    problem, state = EightPuzzle(GOAL8), GOAL8
    for _ in range(moves):
        state = problem.result(state, rng.choice(problem.actions(state)))
    return state


def optimal_8puzzle_cost(state):
    return astar_search(EightPuzzle(state), manhattan).path_cost


def bfs_cost(problem):
    """Number of steps of a shortest solution, by breadth-first search over states."""
    reached, frontier = {problem.initial: 0}, deque([problem.initial])
    while frontier:
        state = frontier.popleft()
        if problem.goal_test(state):
            return reached[state]
        for action in problem.actions(state):
            child = problem.result(state, action)
            if child not in reached:
                reached[child] = reached[state] + 1
                frontier.append(child)
    return None


def is_path(problem, node):
    """Every step of the path is a legal action of the problem."""
    path = node.path()
    return all(child.action in list(problem.actions(parent.state)) and
               problem.result(parent.state, child.action) == child.state
               for parent, child in zip(path, path[1:]))


class RecordingGoalTests(Problem):
    """Delegates to a problem and records the states in the order they are goal-tested."""

    def __init__(self, problem):
        super().__init__(problem.initial, problem.goal)
        self.problem, self.tested = problem, []

    def actions(self, state):
        return self.problem.actions(state)

    def result(self, state, action):
        return self.problem.result(state, action)

    def path_cost(self, c, s1, a, s2):
        return self.problem.path_cost(c, s1, a, s2)

    def goal_test(self, state):
        self.tested.append(state)
        return self.problem.goal_test(state)

    def h(self, node):
        return self.problem.h(node)


# ex_2 ________________________________________________________________________

class RewritingProblem(Problem):
    rules = [('AC', 'E'), ('AB', 'BC'), ('BB', 'E')] + [('E' + x, x) for x in 'ABCE']

    def actions(self, state):
        return [(i, lhs, rhs) for lhs, rhs in self.rules
                for i in range(len(state)) if state.startswith(lhs, i)]

    def result(self, state, action):
        i, lhs, rhs = action
        return state[:i] + rhs + state[i + len(lhs):]


class BoxesProblem(Problem):
    """State: (number of boxes opened, keys held); the banana is in the last box."""

    def actions(self, state):
        opened, keys = state
        return ['Open'] if opened < 6 and keys > 0 else []

    def result(self, state, action):
        return state[0] + 1, (1 if state[0] < 5 else 0)

    def goal_test(self, state):
        return state[0] == 6


class PaintingProblem(Problem):
    """State (agent square, painted squares) on a row of floor squares; one paints the
    square under oneself or moves to an adjacent unpainted floor square."""

    def __init__(self, initial, floor):
        super().__init__(initial)
        self.floor = set(floor)

    def actions(self, state):
        p, painted = state
        acts = ['Paint'] if p not in painted else []
        return acts + [q for q in (p - 1, p + 1) if q in self.floor and q not in painted]

    def result(self, state, action):
        p, painted = state
        return (p, painted | {p}) if action == 'Paint' else (action, painted)

    def goal_test(self, state):
        return state[1] == self.floor


def test_ch03_ex2():
    # 3-Solving-Problems-By-Searching/ex_2
    problem = RewritingProblem('ABBC', 'E')
    node = breadth_first_graph_search(problem)
    assert node.state == 'E'
    assert is_path(problem, node)
    # used as left-to-right rewrites, the equalities never lengthen the sequence,
    # so the space is finite and the search exhaustive: E is not reached this way
    assert breadth_first_graph_search(RewritingProblem('ABABAECCEC', 'E')) is None
    boxes = BoxesProblem((0, 1))
    assert len(breadth_first_graph_search(boxes).solution()) == 6
    # painting a row of 3 floor squares: from an end the squares are painted along a
    # Hamiltonian path (2|F| - 1 = 5 actions); from the middle there is none, and the
    # optimal solution enters the middle square twice (6 actions), as in the community
    # answer; a disconnected floor has no solution
    assert bfs_cost(PaintingProblem((0, frozenset()), [0, 1, 2])) == 5
    assert bfs_cost(PaintingProblem((1, frozenset()), [0, 1, 2])) == 6
    assert bfs_cost(PaintingProblem((0, frozenset()), [0, 2])) is None
    # as in the community answer: 58 strings are reachable, and ABBC -> AEC -> AC -> E
    assert len(reachable_states(RewritingProblem('ABABAECCEC', 'E'))) == 58
    assert node.path_states() == ['ABBC', 'AEC', 'AC', 'E']


# ex_3 ________________________________________________________________________

MAZE = ["#########",
        "#...#...#",
        "#.#.#.#.#",
        "#.#...#..",
        "#.#####.#",
        "#.......#",
        "#########"]
MOVES = {'N': (0, -1), 'E': (1, 0), 'S': (0, 1), 'W': (-1, 0)}
START = (3, 3)


def open_cell(x, y):
    return 0 <= y < len(MAZE) and 0 <= x < len(MAZE[0]) and MAZE[y][x] != '#'


def is_exit(cell):
    x, y = cell
    return x in (0, len(MAZE[0]) - 1) or y in (0, len(MAZE) - 1)


class MazeProblem(Problem):
    """Full formulation: state (cell, heading); turning is free, a step costs 1."""

    def actions(self, state):
        (x, y), heading = state
        dx, dy = MOVES[heading]
        acts = ['Turn' + d for d in MOVES if d != heading]
        return acts + (['Forward'] if open_cell(x + dx, y + dy) else [])

    def result(self, state, action):
        (x, y), heading = state
        if action == 'Forward':
            dx, dy = MOVES[heading]
            return (x + dx, y + dy), heading
        return (x, y), action[4:]

    def goal_test(self, state):
        return is_exit(state[0])

    def path_cost(self, c, s1, action, s2):
        return c + (action == 'Forward')


def turning_point(cell):
    x, y = cell
    exits = {d for d, (dx, dy) in MOVES.items() if open_cell(x + dx, y + dy)}
    return cell == START or is_exit(cell) or exits not in ({'N', 'S'}, {'E', 'W'})


class TurningPointMazeProblem(Problem):
    """Reduced formulation: from a turning point move in a direction to the next one."""

    def actions(self, cell):
        x, y = cell
        return [d for d, (dx, dy) in MOVES.items() if open_cell(x + dx, y + dy)]

    def result(self, cell, d):
        (x, y), (dx, dy) = cell, MOVES[d]
        x, y = x + dx, y + dy
        while not turning_point((x, y)):
            x, y = x + dx, y + dy
        return x, y

    def goal_test(self, cell):
        return is_exit(cell)

    def path_cost(self, c, s1, action, s2):
        return c + abs(s1[0] - s2[0]) + abs(s1[1] - s2[1])


def reachable_states(problem):
    seen, frontier = {problem.initial}, [problem.initial]
    while frontier:
        s = frontier.pop()
        for a in problem.actions(s):
            t = problem.result(s, a)
            if t not in seen:
                seen.add(t)
                frontier.append(t)
    return seen


def test_ch03_ex3():
    # 3-Solving-Problems-By-Searching/ex_3
    full = MazeProblem((START, 'N'))
    reduced = TurningPointMazeProblem(START)
    full_solution = uniform_cost_search(full)
    reduced_solution = uniform_cost_search(reduced)
    assert is_exit(full_solution.state[0]) and is_exit(reduced_solution.state)
    assert full_solution.path_cost == reduced_solution.path_cost
    assert len(reachable_states(reduced)) < len(reachable_states(full))


# ex_4 ________________________________________________________________________

class SubSquareColoring(Problem):
    """Colour the nine 3x3 sub-squares one at a time, row by row."""

    def actions(self, state):
        k = len(state)
        if k == 9:
            return []
        return [c for c in 'RB'
                if not (k % 3 and state[k - 1] == c) and not (k >= 3 and state[k - 3] == c)]

    def result(self, state, action):
        return state + (action,)

    def goal_test(self, state):
        return len(state) == 9


def test_ch03_ex4():
    # 3-Solving-Problems-By-Searching/ex_4
    problem = SubSquareColoring(())
    solutions, frontier = [], deque([()])
    while frontier:
        state = frontier.popleft()
        if problem.goal_test(state):
            solutions.append(state)
        frontier.extend(problem.result(state, a) for a in problem.actions(state))
    assert len(solutions) == 2
    for s in solutions:
        assert all(s[i] != s[i + 1] for i in range(9) if i % 3 != 2)
        assert all(s[i] != s[i + 3] for i in range(6))
    assert breadth_first_tree_search(problem).state in solutions
    # the two checkerboards, with 5 and 4 red sub-squares (45 and 36 recolourings of
    # the all-blue grid), as in the community answer
    assert sorted(solutions) == [tuple('BRBRBRBRB'), tuple('RBRBRBRBR')]
    assert sorted(9 * s.count('R') for s in solutions) == [36, 45]


# ex_5 ________________________________________________________________________

def straight_line(i, j):
    return distance(romania_map.locations[i], romania_map.locations[j])


class TwoFriendsProblem(Problem):
    """State (i, j): the friends' cities; both move each turn, the turn lasts as
    long as the longer of the two roads."""

    def actions(self, state):
        i, j = state
        return list(itertools.product(romania_map.get(i), romania_map.get(j)))

    def result(self, state, action):
        return action

    def goal_test(self, state):
        return state[0] == state[1]

    def path_cost(self, c, s1, action, s2):
        return c + max(romania_map.get(s1[0], s2[0]), romania_map.get(s1[1], s2[1]))


def test_ch03_ex5():
    # 3-Solving-Problems-By-Searching/ex_5
    def half(node):
        return straight_line(*node.state) / 2

    for start in [('Arad', 'Bucharest'), ('Oradea', 'Eforie'), ('Timisoara', 'Neamt')]:
        problem = TwoFriendsProblem(start)
        assert math.isclose(astar_search(problem, half).path_cost,
                            uniform_cost_search(problem).path_cost)
    # a chain A-B-C-D and a triangle D-E-F, friends in D and A: they meet after 3 turns,
    # and only if some friend visits a city twice, as in the community answer
    roads = {'A': 'B', 'B': 'AC', 'C': 'BD', 'D': 'CEF', 'E': 'DF', 'F': 'DE'}

    class ChainTriangle(Problem):
        def actions(self, state):
            i, j, seen_i, seen_j = state
            return [(a, b) for a in roads[i] for b in roads[j]
                    if self.goal is None or (a not in seen_i and b not in seen_j)]

        def result(self, state, action):
            (a, b), (_, _, seen_i, seen_j) = action, state
            return a, b, seen_i | {a}, seen_j | {b}

        def goal_test(self, state):
            return state[0] == state[1]

    start = ('D', 'A', frozenset('D'), frozenset('A'))
    assert len(breadth_first_graph_search(ChainTriangle(start)).solution()) == 3
    assert breadth_first_graph_search(ChainTriangle(start, 'no revisits')) is None
    # 2 D(i, j) overestimates when the friends can meet halfway along one road
    state = ('Drobeta', 'Lugoj')
    assert 2 * straight_line(*state) > uniform_cost_search(TwoFriendsProblem(state)).path_cost


# ex_6 ________________________________________________________________________

def test_ch03_ex6():
    # 3-Solving-Problems-By-Searching/ex_6
    problem = EightPuzzle(GOAL8)
    reached, frontier = {GOAL8}, deque([GOAL8])
    while frontier:
        state = frontier.popleft()
        for a in problem.actions(state):
            child = problem.result(state, a)
            if child not in reached:
                reached.add(child)
                frontier.append(child)
    assert len(reached) == math.factorial(9) // 2
    rng = random.Random(6)
    for _ in range(2000):
        state = tuple(rng.sample(range(9), 9))
        assert problem.check_solvability(state) == (state in reached)


# ex_7 ________________________________________________________________________

def test_ch03_ex7():
    # 3-Solving-Problems-By-Searching/ex_7
    def count_states(problem):
        stack, count = [problem.initial], 0
        while stack:
            state = stack.pop()
            count += 1
            stack.extend(problem.result(state, row) for row in problem.actions(state))
        return count

    def lower_bound(n):
        return math.prod(n - 3 * i for i in range((n + 2) // 3))

    assert count_states(NQueensProblem(8)) == 2057  # as in the community answer
    assert count_states(NQueensProblem(10)) == 35539  # as in the community answer
    assert round(math.factorial(8) ** (1 / 3)) == 34  # as in the community answer
    assert round(math.factorial(10) ** (1 / 3)) == 154  # as in the community answer
    for n in range(1, 40):
        assert lower_bound(n) ** 3 >= math.factorial(n)
    assert f'{math.factorial(28) ** (1 / 3):.1e}' == '6.7e+09'  # as in the community answer
    assert f'{math.factorial(30) ** (1 / 3):.1e}' == '6.4e+10'  # as in the community answer
    assert f'{math.factorial(32) ** (1 / 3):.1e}' == '6.4e+11'  # as in the community answer


# ex_8 ________________________________________________________________________

def test_ch03_ex8():
    # 3-Solving-Problems-By-Searching/ex_8
    problem = PourProblem((0, 0, 0), {1}, (12, 8, 3))
    node = breadth_first_graph_search(problem)
    assert 1 in node.state
    assert is_path(problem, node)
    # 468 states and a 3-action solution, as in the community answer
    assert len(reachable_states(problem)) <= 13 * 9 * 4 == 468
    assert node.path_states() == [(0, 0, 0), (12, 0, 0), (4, 8, 0), (1, 8, 3)]
    coloring = backtracking_search(australia_csp)
    assert all(coloring[a] != coloring[b]
               for a in australia_csp.variables for b in australia_csp.neighbors[a])


# ex_9 ________________________________________________________________________

POLYGONS = [[(2, 1), (4, 1), (4, 4), (2, 4)],
            [(5, 2), (7, 3), (6, 6)],
            [(1, 5), (3, 5), (3, 7), (1, 7)]]


def strictly_inside(p, polygon):
    signs = []
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)
        signs.append(cross)
    return all(s > 1e-9 for s in signs) or all(s < -1e-9 for s in signs)


def visible(p, q):
    for k in range(1, 400):
        t = k / 400
        point = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        if any(strictly_inside(point, poly) for poly in POLYGONS):
            return False
    return True


class VisibilityProblem(Problem):
    def __init__(self, initial, goal):
        super().__init__(initial, goal)
        self.vertices = [initial, goal] + [v for poly in POLYGONS for v in poly]

    def actions(self, state):
        return [v for v in self.vertices if v != state and visible(state, v)]

    def result(self, state, action):
        return action

    def path_cost(self, c, s1, action, s2):
        return c + distance(s1, s2)

    def h(self, node):
        return distance(node.state, self.goal)


def test_ch03_ex9():
    # 3-Solving-Problems-By-Searching/ex_9
    problem = VisibilityProblem((0, 0), (8, 7))
    a_star, ucs = astar_search(problem), uniform_cost_search(problem)
    assert math.isclose(a_star.path_cost, ucs.path_cost)
    assert a_star.path_cost > distance((0, 0), (8, 7))
    assert all(visible(a, b) for a, b in zip(a_star.path_states(), a_star.path_states()[1:]))


# ex_11 _______________________________________________________________________

class MissionariesCannibals(Problem):
    """State (missionaries, cannibals, boat) on the starting bank."""

    def __init__(self):
        super().__init__((3, 3, 1), (0, 0, 0))

    @staticmethod
    def safe(state):
        m, c, _ = state
        return 0 <= m <= 3 and 0 <= c <= 3 and (m == 0 or m >= c) and (m == 3 or 3 - m >= 3 - c)

    def actions(self, state):
        return [(dm, dc) for dm, dc in [(1, 0), (2, 0), (0, 1), (0, 2), (1, 1)]
                if self.safe(self.result(state, (dm, dc)))]

    def result(self, state, action):
        m, c, b = state
        sign = -1 if b else 1
        return m + sign * action[0], c + sign * action[1], 1 - b


def test_ch03_ex11():
    # 3-Solving-Problems-By-Searching/ex_11
    problem = MissionariesCannibals()
    node = breadth_first_graph_search(problem)
    assert len(node.solution()) == 11
    assert all(problem.safe(s) for s in node.path_states())
    assert uniform_cost_search(problem).path_cost == 11
    # as in the community answer: 20 safe states, 16 reachable, and this optimal path
    safe = [s for s in itertools.product(range(4), range(4), (0, 1)) if problem.safe(s)]
    assert len(safe) == 20 and len(reachable_states(problem)) == 16
    assert node.path_states() == [(3, 3, 1), (3, 1, 0), (3, 2, 1), (3, 0, 0), (3, 1, 1), (1, 1, 0),
                                  (2, 2, 1), (0, 2, 0), (0, 3, 1), (0, 1, 0), (1, 1, 1), (0, 0, 0)]


# ex_17 _______________________________________________________________________

def test_ch03_ex17():
    # 3-Solving-Problems-By-Searching/ex_17
    graph = Graph({'S': {'A': 1, 'G': 10}, 'A': {'B': 1}, 'B': {'C': 1}, 'C': {'D': 1},
                   'D': {'E': 1}, 'E': {}})
    depth_first = InstrumentedProblem(GraphProblem('S', 'G', graph))
    a_star = InstrumentedProblem(GraphProblem('S', 'G', graph))
    assert depth_first_graph_search(depth_first).state == 'G'
    assert astar_search(a_star, lambda n: 0).state == 'G'
    assert depth_first.succs < a_star.succs
    state = scramble(10, 17)
    assert (astar_search(EightPuzzle(state), lambda n: 0).path_cost ==
            astar_search(EightPuzzle(state), manhattan).path_cost)


# ex_18 _______________________________________________________________________

class BinaryProblem(Problem):
    def actions(self, k):
        return [2 * k, 2 * k + 1]

    def result(self, k, action):
        return action


def test_ch03_ex18():
    # 3-Solving-Problems-By-Searching/ex_18
    problem = RecordingGoalTests(BinaryProblem(1, 11))
    assert breadth_first_tree_search(problem).path_states() == [1, 2, 5, 11]
    assert problem.tested == list(range(1, 12))
    problem = RecordingGoalTests(BinaryProblem(1, 11))
    assert depth_limited_search(problem, 3).path_states() == [1, 2, 5, 11]
    assert problem.tested == [1, 2, 4, 8, 9, 5, 10, 11]
    problem = RecordingGoalTests(BinaryProblem(1, 11))
    assert iterative_deepening_search(problem).path_states() == [1, 2, 5, 11]
    assert problem.tested == [1, 1, 2, 3, 1, 2, 4, 5, 3, 6, 7, 1, 2, 4, 8, 9, 5, 10, 11]
    # searching backwards each state has the single predecessor k // 2
    path, k = [], 11
    while k >= 1:
        path.append(k)
        k //= 2
    assert path[::-1] == [1, 2, 5, 11]


# ex_19 _______________________________________________________________________

def test_ch03_ex19():
    # 3-Solving-Problems-By-Searching/ex_19
    pieces = {'straight': (12, 1, 1), 'curved': (16, 1, 1), 'fork1': (2, 2, 1), 'fork2': (2, 1, 2)}
    pegs = sum(n * p for n, p, h in pieces.values())
    holes = sum(n * h for n, p, h in pieces.values())
    assert (pegs, holes) == (34, 34)  # as in the community answer
    assert (pegs - 2, holes - 1) == (32, 33)  # as in the community answer
    assert (pegs - 1, holes - 2) == (33, 32)  # as in the community answer
    open_connectors = 2 + pieces['fork1'][0] + pieces['fork2'][0]
    assert open_connectors == 6  # as in the community answer
    bound = math.prod(open_connectors * 4 * (32 - k) for k in range(1, 32))
    assert bound == 24 ** 31 * math.factorial(31)
    assert f'{bound:.0e}' == '5e+76'  # as in the community answer
    identical = math.factorial(12) * math.factorial(16) * 2 * 2
    assert f'{identical:.0e}' == '4e+22'  # as in the community answer
    assert f'{bound / identical:.0e}' == '1e+54'  # as in the community answer


# ex_20 _______________________________________________________________________

def ids_in_place(start):
    """Iterative deepening on one mutable board, undoing each move on return."""
    board, problem = list(start), EightPuzzle(start)
    delta = {'UP': -3, 'DOWN': 3, 'LEFT': -1, 'RIGHT': 1}

    def dls(limit, path):
        if tuple(board) == GOAL8:
            return list(path)
        if limit == 0:
            return None
        blank = board.index(0)
        for action in problem.actions(tuple(board)):
            other = blank + delta[action]
            board[blank], board[other] = board[other], board[blank]
            path.append(action)
            found = dls(limit - 1, path)
            path.pop()
            board[blank], board[other] = board[other], board[blank]
            if found is not None:
                return found
        return None

    for depth in itertools.count():
        found = dls(depth, [])
        if found is not None:
            return found


def test_ch03_ex20():
    # 3-Solving-Problems-By-Searching/ex_20
    for seed in range(3):
        state = scramble(8, seed)
        copied = iterative_deepening_search(EightPuzzle(state))
        in_place = ids_in_place(state)
        assert len(copied.solution()) == len(in_place)
    # the three start states of the community answer have optimal solutions of 9, 12, 17 moves
    starts = [(1, 3, 6, 5, 2, 8, 4, 0, 7), (5, 1, 3, 4, 0, 2, 7, 8, 6), (4, 1, 2, 0, 8, 7, 6, 3, 5)]
    assert [optimal_8puzzle_cost(s) for s in starts] == [9, 12, 17]


# ex_21 _______________________________________________________________________

def expansions(search, problem, *args):
    instrumented = InstrumentedProblem(problem)
    search(instrumented, *args)
    return instrumented.succs


def iterative_lengthening_search(problem):
    limit = 0
    iterative_lengthening_search.iterations = 0
    while True:
        iterative_lengthening_search.iterations += 1
        discarded = math.inf

        def dfs(node):
            nonlocal discarded
            if problem.goal_test(node.state):
                return node
            for child in node.expand(problem):
                if child.path_cost > limit:
                    discarded = min(discarded, child.path_cost)
                else:
                    found = dfs(child)
                    if found:
                        return found
            return None

        found = dfs(Node(problem.initial))
        if found or discarded == math.inf:
            return found
        limit = discarded


def test_ch03_ex21():
    # 3-Solving-Problems-By-Searching/ex_21
    found = []
    for seed in range(2):
        problem = EightPuzzle(scramble(6, seed))
        assert iterative_lengthening_search(problem).path_cost == uniform_cost_search(problem).path_cost
        found.append((iterative_lengthening_search.iterations,
                      expansions(iterative_lengthening_search, problem), expansions(uniform_cost_search, problem)))
    rng = random.Random(21)
    cities = {i: (rng.random(), rng.random()) for i in range(5)}
    problem = TravelingSalesman(cities, (0,))
    assert math.isclose(iterative_lengthening_search(problem).path_cost,
                        uniform_cost_search(problem).path_cost)
    # as in the community answer: d + 1 iterations with unit costs, and about
    # one iteration per node with real-valued costs
    assert found == [(3, 12, 6), (7, 367, 56)]
    assert round(uniform_cost_search(problem).path_cost, 3) == 1.788
    assert expansions(iterative_lengthening_search, problem) == 1197
    assert iterative_lengthening_search.iterations == 49
    assert expansions(uniform_cost_search, problem) == 48


# ex_22 _______________________________________________________________________

class ChainProblem(Problem):
    def actions(self, k):
        return [k + 1] if k < self.goal else []

    def result(self, k, action):
        return action


def test_ch03_ex22():
    # 3-Solving-Problems-By-Searching/ex_22
    n = 40
    depth_first = InstrumentedProblem(ChainProblem(0, n))
    deepening = InstrumentedProblem(ChainProblem(0, n))
    assert depth_first_graph_search(depth_first).state == n
    assert iterative_deepening_search(deepening).state == n
    assert depth_first.goal_tests == n + 1
    assert deepening.goal_tests == (n + 1) * (n + 2) // 2


# ex_24 _______________________________________________________________________

class GridVacuumProblem(Problem):
    """State ((row, column) of the agent, frozenset of dirty cells) on an n x n grid,
    row 0 at the top."""

    moves = {'Up': (-1, 0), 'Down': (1, 0), 'Left': (0, -1), 'Right': (0, 1)}

    def __init__(self, initial, n=3):
        super().__init__(initial)
        self.n = n

    def actions(self, state):
        (r, c), dirt = state
        acts = ['Suck'] if (r, c) in dirt else []
        return acts + [a for a, (dr, dc) in self.moves.items()
                       if 0 <= r + dr < self.n and 0 <= c + dc < self.n]

    def result(self, state, action):
        (r, c), dirt = state
        if action == 'Suck':
            return (r, c), dirt - {(r, c)}
        dr, dc = self.moves[action]
        return (r + dr, c + dc), dirt

    def goal_test(self, state):
        return not state[1]

    def h(self, node):
        # one Suck per dirty cell plus the distance to the farthest one
        (r, c), dirt = node.state
        return len(dirt) + max((abs(r - x) + abs(c - y) for x, y in dirt), default=0)


def test_ch03_ex24():
    # 3-Solving-Problems-By-Searching/ex_24
    problem = GridVacuumProblem(((1, 1), frozenset({(0, 0), (0, 1), (0, 2)})))
    ucs, a_star = uniform_cost_search(problem), astar_search(problem)
    assert ucs.path_cost == a_star.path_cost == 7
    state = problem.initial
    for action in a_star.solution():
        state = problem.result(state, action)
    assert problem.goal_test(state)
    # as in the community answer: the plan, and the nodes generated by each search
    assert a_star.solution() == ['Up', 'Suck', 'Left', 'Suck', 'Right', 'Right', 'Suck']
    generated = {}
    for search in (astar_search, breadth_first_graph_search, uniform_cost_search):
        counted = InstrumentedProblem(GridVacuumProblem(problem.initial))
        search(counted)
        generated[search.__name__] = counted.states
    assert generated == {'astar_search': 64, 'breadth_first_graph_search': 114,
                         'uniform_cost_search': 145}


# ex_26 _______________________________________________________________________

def test_ch03_ex26():
    # 3-Solving-Problems-By-Searching/ex_26
    table, noise_rng = [], random.Random(26)
    for seed in range(4):
        problem = EightPuzzle(scramble(14, seed))
        assert (recursive_best_first_search(problem, manhattan).path_cost ==
                astar_search(problem, manhattan).path_cost)
        noise = {}

        def noisy(node):
            if node.state not in noise:
                noise[node.state] = noise_rng.random() * 0.1
            return manhattan(node) + noise[node.state]

        assert recursive_best_first_search(problem, noisy).path_cost == astar_search(problem, manhattan).path_cost
        table.append((astar_search(problem, manhattan).path_cost,
                      expansions(astar_search, problem, manhattan),
                      expansions(recursive_best_first_search, problem, manhattan),
                      expansions(recursive_best_first_search, problem, noisy)))
    rng = random.Random(26)
    cities = {i: (rng.random(), rng.random()) for i in range(5)}
    problem = TravelingSalesman(cities, (0,))
    assert math.isclose(recursive_best_first_search(problem).path_cost,
                        astar_search(problem).path_cost)
    # as in the community answer: (optimal cost, A*, RBFS, RBFS with noise)
    assert table == [(4, 4, 4, 4), (12, 20, 12, 21), (6, 7, 6, 10), (8, 13, 8, 8)]
    assert round(astar_search(problem).path_cost, 3) == 2.173
    assert expansions(recursive_best_first_search, problem) == 136
    assert expansions(astar_search, problem) == 42


# ex_27 _______________________________________________________________________

def test_ch03_ex27():
    # 3-Solving-Problems-By-Searching/ex_27
    problem = GraphProblem('Lugoj', 'Bucharest', romania_map)
    node = astar_search(problem)
    assert node.path_states() == ['Lugoj', 'Mehadia', 'Drobeta', 'Craiova', 'Pitesti', 'Bucharest']
    assert node.path_cost == uniform_cost_search(problem).path_cost
    f_values = [n.f for n in node.path()[1:]]
    assert f_values == sorted(f_values)
    # as in the community answer: the order of expansion, and the cost
    recording = RecordingGoalTests(GraphProblem('Lugoj', 'Bucharest', romania_map))
    astar_search(recording, recording.problem.h)
    assert recording.tested == ['Lugoj', 'Mehadia', 'Drobeta', 'Craiova', 'Timisoara', 'Pitesti', 'Bucharest']
    assert node.path_cost == 504


# ex_29 _______________________________________________________________________

class HeuristicGraphProblem(GraphProblem):
    def __init__(self, initial, goal, graph, h):
        super().__init__(initial, goal, graph)
        self.table = h

    def h(self, node):
        return self.table[node.state]


def test_ch03_ex29():
    # 3-Solving-Problems-By-Searching/ex_29
    graph = Graph({'S': {'A': 1, 'B': 1}, 'A': {'C': 1}, 'B': {'C': 3}, 'C': {'G': 10}, 'G': {}})
    h = {'S': 0, 'A': 11, 'B': 0, 'C': 0, 'G': 0}
    problem = HeuristicGraphProblem('S', 'G', graph, h)
    optimal = uniform_cost_search(problem).path_cost
    # admissible: h never exceeds the true cost to the goal
    for state in h:
        true_cost = uniform_cost_search(GraphProblem(state, 'G', graph)).path_cost
        assert h[state] <= true_cost
    # inconsistent on the edge A -> C
    assert h['A'] > graph.get('A', 'C') + h['C']
    assert astar_search(problem).path_cost > optimal
    # as in the community answer
    assert optimal == 12 and astar_search(problem).path_cost == 14
    assert astar_search(problem).path_states() == ['S', 'B', 'C', 'G']


# ex_31 _______________________________________________________________________

def test_ch03_ex31():
    # 3-Solving-Problems-By-Searching/ex_31
    problem = GraphProblem('Arad', 'Bucharest', romania_map)

    def heuristic_path(w):
        return best_first_graph_search(problem, lambda n: (2 - w) * n.path_cost + w * problem.h(n))

    assert heuristic_path(0).path_states() == uniform_cost_search(problem).path_states()
    assert heuristic_path(1).path_states() == astar_search(problem).path_states()
    assert (heuristic_path(2).path_states() ==
            greedy_best_first_graph_search(problem, problem.h).path_states())


# ex_32 _______________________________________________________________________

def test_ch03_ex32():
    # 3-Solving-Problems-By-Searching/ex_32
    origin, goal = (30, 30), (36, 26)
    problem = RecordingGoalTests(GridProblem(origin, goal, 61, 61))
    node = astar_search(problem)
    distance_to_goal = abs(goal[0] - origin[0]) + abs(goal[1] - origin[1])
    assert node.path_cost == distance_to_goal
    assert node.path_cost == len(breadth_first_graph_search(GridProblem(origin, goal, 61, 61)).solution())
    assert all(30 <= x <= 36 and 26 <= y <= 30 for x, y in problem.tested)


# ex_33 _______________________________________________________________________

class VehiclesProblem(Problem):
    """n vehicles on an n x n grid; state: tuple of (x, y) positions, y = 1 at the bottom."""

    def __init__(self, n):
        super().__init__(tuple((i, 1) for i in range(1, n + 1)),
                         tuple((n - i + 1, n) for i in range(1, n + 1)))
        self.n = n

    def inside(self, p):
        return 1 <= p[0] <= self.n and 1 <= p[1] <= self.n

    def actions(self, state):
        steps = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
        result = []
        for moves in itertools.product(steps, repeat=self.n):
            for hop in [None] + list(range(self.n)):
                new, ok = [], True
                for i, ((x, y), (dx, dy)) in enumerate(zip(state, moves)):
                    if hop == i:  # vehicle i hops over an adjacent vehicle that stays put
                        jumped = (x + dx, y + dy)
                        if (dx, dy) == (0, 0) or jumped not in state or \
                                moves[state.index(jumped)] != (0, 0):
                            ok = False
                            break
                        dx, dy = 2 * dx, 2 * dy
                    new.append((x + dx, y + dy))
                if ok and all(map(self.inside, new)) and len(set(new)) == self.n:
                    result.append(tuple(new))
        return result

    def result(self, state, action):
        return action


def test_ch03_ex33():
    # 3-Solving-Problems-By-Searching/ex_33
    for n in (2, 3):
        problem = VehiclesProblem(n)

        def h(node):
            # a vehicle covers at most two squares per step (when hopping)
            return max(math.ceil((abs(x - gx) + abs(y - gy)) / 2)
                       for (x, y), (gx, gy) in zip(node.state, problem.goal))

        assert astar_search(problem, h).path_cost == bfs_cost(problem)
    # as in the community answer, for n = 3: with vehicle 2 on its goal, vehicle 1 hops
    # over it while vehicle 3 moves up, so the true cost 1 is below max h_i = 2
    problem = VehiclesProblem(3)
    state = ((1, 3), (2, 3), (1, 2))
    assert problem.goal in problem.actions(state)
    manhattan_i = [abs(x - gx) + abs(y - gy) for (x, y), (gx, gy) in zip(state, problem.goal)]
    assert manhattan_i == [2, 0, 1]
    # over the 504 states, max h_i overestimates in 130 of them (126 if two vehicles
    # may not swap squares) and min h_i never does
    cells = list(itertools.product((1, 2, 3), repeat=2))
    predecessors = {s: [] for s in itertools.permutations(cells, 3)}
    for s in predecessors:
        for t in problem.actions(s):
            predecessors[t].append(s)
    cost, frontier = {problem.goal: 0}, deque([problem.goal])
    while frontier:
        s = frontier.popleft()
        for p in predecessors[s]:
            if p not in cost:
                cost[p] = cost[s] + 1
                frontier.append(p)
    assert len(predecessors) == len(cost) == 504
    h_i = {s: [abs(x - gx) + abs(y - gy) for (x, y), (gx, gy) in zip(s, problem.goal)]
           for s in cost}
    assert sum(max(h_i[s]) > cost[s] for s in cost) == 130
    assert not any(min(h_i[s]) > cost[s] for s in cost)


# ex_34 _______________________________________________________________________

KNIGHT = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]


class KnightsProblem(Problem):
    def __init__(self, initial, goal, size=5):
        super().__init__(initial, goal)
        self.size = size

    def moves(self, p):
        return [(p[0] + dx, p[1] + dy) for dx, dy in KNIGHT
                if 0 <= p[0] + dx < self.size and 0 <= p[1] + dy < self.size]

    def actions(self, state):
        options = [[p] + self.moves(p) for p in state]
        return [new for new in itertools.product(*options)
                if new != state and len(set(new)) == len(new)]

    def result(self, state, action):
        return action


def knight_distances(target, size=5):
    dist, frontier = {target: 0}, deque([target])
    while frontier:
        p = frontier.popleft()
        for dx, dy in KNIGHT:
            q = (p[0] + dx, p[1] + dy)
            if 0 <= q[0] < size and 0 <= q[1] < size and q not in dist:
                dist[q] = dist[p] + 1
                frontier.append(q)
    return dist


def test_ch03_ex34():
    # 3-Solving-Problems-By-Searching/ex_34
    for start, goal in [(((0, 0), (1, 0)), ((4, 4), (3, 4))), (((0, 0), (4, 4)), ((4, 4), (0, 0)))]:
        problem = KnightsProblem(start, goal)
        tables = [knight_distances(g) for g in goal]
        h = lambda node: max(t[p] for t, p in zip(tables, node.state))
        assert astar_search(problem, h).path_cost == bfs_cost(problem)
        # as in the community answer: both take 4 actions
        assert bfs_cost(problem) == 4
    # as in the community answer: the sum of the single-knight costs overestimates
    assert knight_distances((4, 4))[(0, 0)] + knight_distances((3, 4))[(1, 0)] == 6
    # and the branching factor is 9^k - 1 when the knights are far apart
    for k in (2, 3):
        far = tuple((10 * i, 10 * i) for i in range(1, k + 1))
        assert len(KnightsProblem(far, None, size=40).actions(far)) == 9 ** k - 1


# ex_35 _______________________________________________________________________

def test_ch03_ex35():
    # 3-Solving-Problems-By-Searching/ex_35
    costs = {}
    for start, goal in [('Iasi', 'Fagaras'), ('Fagaras', 'Iasi')]:
        problem = GraphProblem(start, goal, romania_map)
        greedy = greedy_best_first_graph_search(problem, problem.h)
        costs[start] = greedy.path_cost, uniform_cost_search(problem).path_cost
        assert greedy.path_cost >= costs[start][1]
    # going from Iasi the greedy search first tries the dead end Neamt
    problem = RecordingGoalTests(GraphProblem('Iasi', 'Fagaras', romania_map))
    greedy_best_first_graph_search(problem, problem.problem.h)
    assert problem.tested[1] == 'Neamt'
    # from Fagaras the straight-line distance leads straight to Iasi
    assert costs['Fagaras'][0] == costs['Fagaras'][1]
    # as in the community answer: graph search still finds the optimal 530
    assert costs['Iasi'] == (530, 530)
    # and between Arad and Bucharest greedy search is misled in both directions
    for start, goal in [('Arad', 'Bucharest'), ('Bucharest', 'Arad')]:
        problem = GraphProblem(start, goal, romania_map)
        assert greedy_best_first_graph_search(problem, problem.h).path_cost == 450
        assert uniform_cost_search(problem).path_cost == 418
    misled = 0
    for a, b in itertools.combinations(sorted(romania_map.locations), 2):
        misled += all(greedy_best_first_graph_search(p, p.h).path_cost > uniform_cost_search(p).path_cost
                      for p in (GraphProblem(a, b, romania_map), GraphProblem(b, a, romania_map)))
    assert misled == 41


# ex_36 _______________________________________________________________________

def test_ch03_ex36():
    # 3-Solving-Problems-By-Searching/ex_36
    rng = random.Random(36)
    for seed in range(8):
        state = scramble(30, seed)
        optimal = optimal_8puzzle_cost(state)
        c = 3
        noisy = {}

        def h(node):
            if node.state not in noisy:
                noisy[node.state] = manhattan(node) + rng.randint(0, c)
            return noisy[node.state]

        assert astar_search(EightPuzzle(state), h).path_cost <= optimal + c
        # as in the community answer: on these instances the noise costs nothing
        assert astar_search(EightPuzzle(state), h).path_cost == optimal
    # twice the Manhattan distance overestimates and misleads A* on this instance
    state = (4, 3, 0, 5, 2, 8, 7, 6, 1)
    assert (astar_search(EightPuzzle(state), lambda n: 2 * manhattan(n)).path_cost >
            optimal_8puzzle_cost(state))
    # as in the community answer
    assert manhattan(state) == 12 and optimal_8puzzle_cost(state) == 16
    assert astar_search(EightPuzzle(state), lambda n: 2 * manhattan(n)).path_cost == 18


# ex_37 _______________________________________________________________________

def test_ch03_ex37():
    # 3-Solving-Problems-By-Searching/ex_37
    goal = 'Bucharest'
    h = {city: straight_line(city, goal) for city in romania_map.nodes()}
    true = {city: uniform_cost_search(GraphProblem(city, goal, romania_map)).path_cost
            for city in romania_map.nodes()}
    for a in romania_map.nodes():
        assert h[a] <= true[a]
        for b, cost in romania_map.get(a).items():
            assert h[a] <= cost + h[b] + 1e-9
    inconsistent = {city: 0 for city in romania_map.nodes()}
    inconsistent['Arad'] = true['Arad']
    assert all(inconsistent[c] <= true[c] for c in true)
    assert inconsistent['Arad'] > romania_map.get('Arad', 'Sibiu') + inconsistent['Sibiu']


# ex_38 _______________________________________________________________________

def mst_cost(points):
    """Prim's algorithm on the complete Euclidean graph."""
    points = list(set(points))
    if len(points) < 2:
        return 0.0
    in_tree, total = {points[0]}, 0.0
    while len(in_tree) < len(points):
        cost, p = min((distance(a, b), b) for a in in_tree for b in points if b not in in_tree)
        in_tree.add(p)
        total += cost
    return total


def random_tsp(n, rng):
    return {i: (rng.random(), rng.random()) for i in range(n)}


def test_ch03_ex38():
    # 3-Solving-Problems-By-Searching/ex_38
    rng = random.Random(38)
    for _ in range(3):
        cities = random_tsp(6, rng)
        problem = TravelingSalesman(cities, (0,))

        def h(node):
            tour = node.state
            if len(tour) > len(cities):
                return 0.0
            rest = [cities[c] for c in cities if c not in tour]
            return mst_cost(rest + [cities[tour[-1]], cities[tour[0]]])

        brute = min(sum(distance(cities[a], cities[b]) for a, b in zip(t, t[1:]))
                    for p in itertools.permutations(range(1, 6)) for t in [(0,) + p + (0,)])
        assert math.isclose(astar_search(problem, h).path_cost, brute)
        assert math.isclose(astar_search(problem).path_cost, brute)
        # the MST heuristic dominates the straight-line distance back to the start
        for tour in [(0,), (0, 3), (0, 3, 1), (0, 3, 1, 5, 2, 4)]:
            node = Node(tour)
            assert h(node) >= distance(cities[tour[-1]], cities[0]) - 1e-12


# ex_39 _______________________________________________________________________

def gaschnig(state, goal=GOAL8):
    """Moves needed when any tile can jump into the blank."""
    state, moves = list(state), 0
    while tuple(state) != goal:
        blank = state.index(0)
        if goal[blank] != 0:
            tile = goal[blank]
            other = state.index(tile)
        else:
            other = next(i for i, t in enumerate(state) if t and t != goal[i])
        state[blank], state[other] = state[other], 0
        moves += 1
    return moves


def test_ch03_ex39():
    # 3-Solving-Problems-By-Searching/ex_39
    for seed in range(10):
        state = scramble(20, seed)
        assert misplaced(state) <= gaschnig(state) <= optimal_8puzzle_cost(state)
    state = (1, 5, 6, 4, 2, 3, 7, 0, 8)
    assert misplaced(state) < gaschnig(state) and manhattan(state) < gaschnig(state)
    assert gaschnig(state) <= optimal_8puzzle_cost(state)
    # as in the community answer
    assert (misplaced(state), manhattan(state), gaschnig(state), optimal_8puzzle_cost(state)) == (5, 5, 7, 13)


# ex_40 _______________________________________________________________________

def linear_conflict(node, goal=GOAL8):
    """Manhattan distance plus two moves for each tile that must leave its goal
    row (or column) to let the others in that line pass."""
    state = node.state if isinstance(node, Node) else node
    extra = 0
    for line in range(3):
        for axis in (0, 1):
            cells = [line * 3 + k if axis == 0 else k * 3 + line for k in range(3)]
            targets = [goal.index(state[i]) for i in cells if state[i]]
            positions = [t % 3 if axis == 0 else t // 3 for t in targets
                         if (t // 3 if axis == 0 else t % 3) == line]
            longest = max((len(c) for r in range(len(positions) + 1)
                           for c in itertools.combinations(positions, r) if list(c) == sorted(c)),
                          default=0)
            extra += 2 * (len(positions) - longest)
    return manhattan(state) + extra


def test_ch03_ex40():
    # 3-Solving-Problems-By-Searching/ex_40
    expanded = {}
    for seed in range(5):
        state = scramble(24, seed)
        costs = set()
        for name, h in [('misplaced', misplaced), ('manhattan', manhattan),
                        ('linear', linear_conflict)]:
            problem = InstrumentedProblem(EightPuzzle(state))
            costs.add(astar_search(problem, h).path_cost)
            expanded[name] = expanded.get(name, 0) + problem.succs
        assert len(costs) == 1
    assert expanded['linear'] <= expanded['manhattan'] <= expanded['misplaced']
    # with the goal of Nilsson's sequence score (blank in the centre), 181440 states are
    # reachable and the farthest are 30 moves away, as in the community answer
    centre = (1, 2, 3, 8, 0, 4, 7, 6, 5)
    problem = EightPuzzle(centre)
    depth, frontier = {centre: 0}, deque([centre])
    while frontier:
        state = frontier.popleft()
        for a in problem.actions(state):
            child = problem.result(state, a)
            if child not in depth:
                depth[child] = depth[state] + 1
                frontier.append(child)
    assert len(depth) == 181440 and max(depth.values()) == 30


def test_ch03_ex30():
    # 3-Solving-Problems-By-Searching/ex_30
    # as in the community answer: a binary tree of depth d with steps of cost 2 and every leaf a goal;
    # with h = h* - 1 off the goals, A* expands all the 2^d - 1 nodes above them
    class BinaryTree(Problem):
        def __init__(self, d):
            super().__init__(())
            self.d = d

        def actions(self, state):
            return [0, 1] if len(state) < self.d else []

        def result(self, state, action):
            return state + (action,)

        def goal_test(self, state):
            return len(state) == self.d

        def path_cost(self, c, state1, action, state2):
            return c + 2

    for d in range(1, 8):
        problem = InstrumentedProblem(BinaryTree(d))
        h = lambda node: max(2 * (d - len(node.state)) - 1, 0)  # h* - 1 off the goals, 0 on them
        assert all(1 <= math.log2(2 * (d - k)) for k in range(d))  # the error 1 is within log2 h*
        goal = astar_search(problem, h)
        assert goal.path_cost == 2 * d
        assert problem.succs == 2 ** d - 1
