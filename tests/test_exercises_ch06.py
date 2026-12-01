"""Tests for the exercises of chapter 6 (Constraint Satisfaction Problems)."""
import copy
import itertools
import random

from aima.csp import (AC3, AC3b, AC4, CSP, Crossword, MapColoringCSP, Sudoku, Zebra,
                      ac_search_solver, backtracking_search, crossword1, csp_crossword, easy1,
                      forward_checking, lcv, mac, make_arc_consistent, min_conflicts, mrv, revise,
                      parse_neighbors, topological_sort, tree_csp_solver, words1)

AUSTRALIA = 'SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: '


def is_solution(csp, assignment):
    return (assignment is not None and set(assignment) == set(csp.variables) and
            all(csp.constraint_relation(a, assignment[a], b, assignment[b])
                for a in csp.variables for b in csp.neighbors[a]))


def all_solutions(csp):
    return [dict(zip(csp.variables, values))
            for values in itertools.product(*(csp.domains[v] for v in csp.variables))
            if is_solution(csp, dict(zip(csp.variables, values)))]


def test_ch06_ex1():
    # 6-Constraint-Satisfaction-Problems/ex_1
    counts = {k: len(all_solutions(MapColoringCSP(list('RGBY')[:k], AUSTRALIA))) for k in (2, 3, 4)}
    assert counts[2] == 0 and counts[3] == 18 and counts[4] == 768
    assert backtracking_search(MapColoringCSP(list('RG'), AUSTRALIA)) is None
    for k in (3, 4):
        assert is_solution(MapColoringCSP(list('RGBY')[:k], AUSTRALIA),
                           backtracking_search(MapColoringCSP(list('RGBY')[:k], AUSTRALIA)))


def knights_csp(k, n):
    squares = [(r, c) for r in range(n) for c in range(n)]
    names = ['K%d' % i for i in range(k)]

    def ok(A, a, B, b):
        # knights are interchangeable: keep them in increasing order of square
        if (int(A[1:]) < int(B[1:])) != (a < b):
            return False
        return (abs(a[0] - b[0]), abs(a[1] - b[1])) not in ((1, 2), (2, 1))

    return CSP(names, {v: squares for v in names}, {v: [w for w in names if w != v] for v in names}, ok)


def max_knights(n):
    squares = [(r, c) for r in range(n) for c in range(n)]
    return max(len(s) for r in range(len(squares) + 1) for s in itertools.combinations(squares, r)
               if all((abs(a[0] - b[0]), abs(a[1] - b[1])) not in ((1, 2), (2, 1))
                      for a, b in itertools.combinations(s, 2)))


def test_ch06_ex2():
    # 6-Constraint-Satisfaction-Problems/ex_2
    n = 3
    bound = max_knights(n)
    assert bound == 5
    solution = backtracking_search(knights_csp(bound, n), inference=forward_checking)
    assert is_solution(knights_csp(bound, n), solution)
    assert backtracking_search(knights_csp(bound + 1, n), inference=forward_checking) is None
    # ceil(n^2 / 2) for n >= 3, and all 4 squares for n = 2, as in the community answer
    assert max_knights(2) == 4 and max_knights(4) == 8


def test_ch06_ex3():
    # 6-Constraint-Satisfaction-Problems/ex_3
    puzzle = Crossword(crossword1, words1)
    solution = ac_search_solver(puzzle)
    assert solution is not None
    for constraint in puzzle.constraints:
        assert ''.join(solution[v] for v in constraint.scope) in words1
    # the word-level formulation: words are the variables
    words = ac_search_solver(csp_crossword)
    assert all(c.holds(words) for c in csp_crossword.constraints)
    assert all(words[v] in csp_crossword.domains[v] for v in csp_crossword.domains)


def floor_plan_csp(width, height, rectangles):
    names = list(rectangles)
    domains = {r: [(x, y) for x in range(width - rectangles[r][0] + 1)
                   for y in range(height - rectangles[r][1] + 1)] for r in names}

    def apart(A, a, B, b):
        (wa, ha), (wb, hb) = rectangles[A], rectangles[B]
        return a[0] + wa <= b[0] or b[0] + wb <= a[0] or a[1] + ha <= b[1] or b[1] + hb <= a[1]

    return CSP(names, domains, {r: [s for s in names if s != r] for r in names}, apart)


def schedule_csp(classes, can_teach, rooms, slots):
    domains = {c: [(p, r, s) for p in can_teach for r in rooms for s in slots if c in can_teach[p]]
               for c in classes}

    def ok(A, a, B, b):
        return a[2] != b[2] or (a[0] != b[0] and a[1] != b[1])

    return CSP(list(classes), domains, {c: [d for d in classes if d != c] for c in classes}, ok)


def tour_csp(roads):
    cities = sorted(roads)
    n = len(cities)
    positions = list(range(n))

    def ok(A, a, B, b):
        if a == b:
            return False
        if (A - B) % n in (1, n - 1):
            return b in roads[a]
        return True

    return CSP(positions, {p: cities for p in positions}, {p: [q for q in positions if q != p] for p in positions}, ok)


def test_ch06_ex4():
    # 6-Constraint-Satisfaction-Problems/ex_4
    plan = floor_plan_csp(4, 3, {'a': (2, 2), 'b': (2, 2), 'c': (4, 1)})
    assert is_solution(plan, backtracking_search(plan, inference=forward_checking))
    plan = floor_plan_csp(3, 3, {'a': (2, 2), 'b': (2, 2)})
    assert backtracking_search(plan, inference=forward_checking) is None
    schedule = schedule_csp(['ai', 'db', 'os'], {'p1': {'ai', 'db'}, 'p2': {'os'}}, ['r1'], [9, 10, 11])
    assert is_solution(schedule, backtracking_search(schedule))
    schedule = schedule_csp(['ai', 'db', 'os'], {'p1': {'ai', 'db', 'os'}}, ['r1', 'r2'], [9, 10])
    assert backtracking_search(schedule) is None
    ring = {'a': {'b', 'd'}, 'b': {'a', 'c'}, 'c': {'b', 'd'}, 'd': {'c', 'a'}}
    tour = backtracking_search(tour_csp(ring))
    assert is_solution(tour_csp(ring), tour) and sorted(tour.values()) == sorted(ring)
    star = {'h': {'a', 'b', 'c'}, 'a': {'h'}, 'b': {'h'}, 'c': {'h'}}
    assert backtracking_search(tour_csp(star)) is None


class CryptarithmeticCSP(CSP):
    """TWO + TWO = FOUR: letters and carries are the variables; the letters are all
    different (binary constraints) and every column must add up once it is assigned."""

    letters = 'TWOFUR'
    columns = [('O', 'O', 'R', None, 'C1'), ('W', 'W', 'U', 'C1', 'C2'), ('T', 'T', 'O', 'C2', 'C3')]

    def __init__(self):
        variables = list(self.letters) + ['C1', 'C2', 'C3']
        domains = {v: list(range(10)) for v in self.letters}
        domains.update({'T': list(range(1, 10)), 'F': [1], 'C1': [0, 1], 'C2': [0, 1], 'C3': [1]})
        neighbors = {v: [w for w in self.letters if w != v] if v in self.letters else [] for v in variables}
        super().__init__(variables, domains, neighbors, lambda A, a, B, b: a != b)

    def column_ok(self, assignment):
        for a, b, s, c_in, c_out in self.columns:
            names = [a, b, s, c_out] + ([c_in] if c_in else [])
            if all(n in assignment for n in names):
                carry = assignment[c_in] if c_in else 0
                if assignment[a] + assignment[b] + carry != assignment[s] + 10 * assignment[c_out]:
                    return False
        return True

    def nconflicts(self, var, val, assignment):
        trial = dict(assignment)
        trial[var] = val
        return super().nconflicts(var, val, assignment) + (not self.column_ok(trial))


def test_ch06_ex5():
    # 6-Constraint-Satisfaction-Problems/ex_5
    csp = CryptarithmeticCSP()
    s = backtracking_search(csp, select_unassigned_variable=mrv, order_domain_values=lcv,
                            inference=forward_checking)
    assert len({s[c] for c in 'TWOFUR'}) == 6
    two = 100 * s['T'] + 10 * s['W'] + s['O']
    four = 1000 * s['F'] + 100 * s['O'] + 10 * s['U'] + s['R']
    assert two + two == four
    # the puzzle has 7 solutions, among them 734 + 734 = 1468, as in the community answer
    solutions = sorted(100 * t + 10 * w + o
                       for t, w, o, f, u, r in itertools.permutations(range(10), 6)
                       if t and f and 2 * (100 * t + 10 * w + o) == 1000 * f + 100 * o + 10 * u + r)
    assert solutions == [734, 765, 836, 846, 867, 928, 938] and two in solutions


def test_ch06_ex6():
    # 6-Constraint-Satisfaction-Problems/ex_6
    values = range(4)
    ternary = {(a, b, c) for a in values for b in values for c in values if a + b == c}
    domains = {'A': list(values), 'B': list(values), 'C': list(values),
               'U': [t for t in itertools.product(values, repeat=3) if t[0] + t[1] == t[2]]}
    position = {'A': 0, 'B': 1, 'C': 2}

    def component(X, x, Y, y):
        if X == 'U':
            return component(Y, y, X, x)
        return y[position[X]] == x

    binary = CSP(None, domains, {'A': ['U'], 'B': ['U'], 'C': ['U'], 'U': ['A', 'B', 'C']}, component)
    projected = {(s['A'], s['B'], s['C']) for s in all_solutions(binary)}
    assert projected == ternary


def test_ch06_ex7():
    # 6-Constraint-Satisfaction-Problems/ex_7
    zebra = Zebra()
    solution = backtracking_search(zebra, select_unassigned_variable=mrv, inference=forward_checking)
    assert all(zebra.nconflicts(v, solution[v], solution) == 0 for v in zebra.variables)
    # the Japanese owns the zebra and the Norwegian drinks water, as in the community answer
    assert solution['Zebra'] == solution['Japanese'] == 5
    assert solution['Water'] == solution['Norwegian'] == 1 and solution['Blue'] == 2
    # any other solution differs in some variable: forbidding each value in turn fails
    for var in zebra.variables:
        other = Zebra()
        other.domains = dict(other.domains)
        other.domains[var] = [v for v in other.domains[var] if v != solution[var]]
        assert backtracking_search(other, select_unassigned_variable=mrv,
                                   inference=forward_checking) is None


EX8 = parse_neighbors('A1: A2 H; A2: A3 H; A3: A4 H; A4: H; H: T; T: F1 F2')
ORDER = ['A1', 'H', 'A4', 'F1', 'A2', 'F2', 'A3', 'T']


def ordered_search(neighbors, order, colors, backjump):
    """Backtracking along a fixed order, chronological or with conflict-directed
    backjumping; returns (assignment or None, number of values tried)."""
    tried = [0]
    assignment = {}

    def search(i):
        if i == len(order):
            return dict(assignment), set()
        var, conflicts = order[i], set()
        for color in colors:
            tried[0] += 1
            culprits = {n for n in neighbors[var] if assignment.get(n) == color}
            if culprits:
                conflicts |= culprits
                continue
            assignment[var] = color
            result, child = search(i + 1)
            del assignment[var]
            if result is not None:
                return result, set()
            if backjump and var not in child:
                return None, child
            conflicts |= child - {var}
        return None, conflicts

    return search(0)[0], tried[0]


def test_ch06_ex8():
    # 6-Constraint-Satisfaction-Problems/ex_8
    csp = MapColoringCSP(list('RGB'), 'A1: A2 H; A2: A3 H; A3: A4 H; A4: H; H: T; T: F1 F2')
    jumping, jumping_nodes = ordered_search(EX8, ORDER, 'RGB', True)
    chronological, chronological_nodes = ordered_search(EX8, ORDER, 'RGB', False)
    assert is_solution(csp, jumping) and is_solution(csp, chronological)
    assert jumping_nodes <= chronological_nodes
    # the coloring found by hand in the community answer
    assert jumping == {'A1': 'R', 'A2': 'B', 'A3': 'R', 'A4': 'B', 'H': 'G', 'T': 'B',
                       'F1': 'R', 'F2': 'R'}


def crosses(p, q, r, s):
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 0) - (v < 0)
    if len({p, q, r, s}) < 4:
        return False
    return orient(p, q, r) * orient(p, q, s) < 0 and orient(r, s, p) * orient(r, s, q) < 0


def random_planar_map(n, rng):
    points = [(rng.random(), rng.random()) for _ in range(n)]
    edges = set()
    stuck = set()
    while len(stuck) < n:
        x = rng.randrange(n)
        candidates = sorted((j for j in range(n) if j != x and frozenset((x, j)) not in edges
                             and not any(crosses(points[x], points[j], points[a], points[b])
                                         for a, b in map(tuple, edges))),
                            key=lambda j: (points[x][0] - points[j][0]) ** 2 + (points[x][1] - points[j][1]) ** 2)
        if candidates:
            edges.add(frozenset((x, candidates[0])))
            stuck.clear()
        else:
            stuck.add(x)
    return {i: [j for j in range(n) if frozenset((i, j)) in edges] for i in range(n)}


def test_ch06_ex10():
    # 6-Constraint-Satisfaction-Problems/ex_10
    rng = random.Random(10)
    random.seed(10)
    for _ in range(4):
        neighbors = random_planar_map(10, rng)
        for k in (3, 4):
            colors = list('RGBY')[:k]
            results = [backtracking_search(CSP(None, {v: colors for v in neighbors}, neighbors,
                                               lambda A, a, B, b: a != b), inference=inference)
                       for inference in (lambda *args: True, forward_checking, mac)]
            csp = CSP(None, {v: colors for v in neighbors}, neighbors, lambda A, a, B, b: a != b)
            assert len({r is None for r in results}) == 1
            for r in results:
                assert r is None or is_solution(csp, r)
            local = min_conflicts(csp, max_steps=2000)
            assert local is None or is_solution(csp, local)
            if k == 4:
                assert results[0] is not None


def ac3_with(assignment):
    csp = MapColoringCSP(list('RGB'), AUSTRALIA)
    csp.support_pruning()
    for var, val in assignment.items():
        csp.curr_domains[var] = [val]
    consistent, _ = AC3(csp)
    return consistent, csp.curr_domains


def revise_in_order(assignment):
    csp = MapColoringCSP(list('RGB'), AUSTRALIA)
    csp.support_pruning()
    for var, val in assignment.items():
        csp.curr_domains[var] = [val]
    for xi, xj in [('SA', 'WA'), ('SA', 'V'), ('NT', 'WA'), ('NT', 'SA'), ('NSW', 'V'), ('NSW', 'SA'),
                   ('Q', 'SA'), ('Q', 'NT'), ('Q', 'NSW')]:
        revise(csp, xi, xj, [])
    return {v: ''.join(d) for v, d in csp.curr_domains.items()}


def test_ch06_ex11():
    # 6-Constraint-Satisfaction-Problems/ex_11
    consistent, domains = ac3_with({'WA': 'G', 'V': 'R'})
    assert not consistent and any(not d for d in domains.values())
    # as in the community answer: the revisions in the order of the answer empty Q
    assert revise_in_order({'WA': 'G', 'V': 'R'}) == {'SA': 'B', 'WA': 'G', 'NT': 'R', 'Q': '',
                                                      'NSW': 'G', 'V': 'R', 'T': 'RGB'}


def test_ch06_ex12():
    # 6-Constraint-Satisfaction-Problems/ex_12
    consistent, domains = ac3_with({'WA': 'R', 'V': 'B'})
    assert not consistent and any(not d for d in domains.values())
    # as in the community answer: the revisions in the order of the answer empty Q
    assert revise_in_order({'WA': 'R', 'V': 'B'}) == {'SA': 'G', 'WA': 'R', 'NT': 'B', 'Q': '',
                                                      'NSW': 'R', 'V': 'B', 'T': 'RGB'}


def random_binary_csp(rng, n=6, d=4, density=0.5, tightness=0.3):
    variables = list(range(n))
    neighbors = {v: [] for v in variables}
    allowed = {}
    for a, b in itertools.combinations(variables, 2):
        if rng.random() < density:
            neighbors[a].append(b)
            neighbors[b].append(a)
            pairs = {(x, y) for x in range(d) for y in range(d) if rng.random() > tightness}
            allowed[a, b] = pairs
            allowed[b, a] = {(y, x) for x, y in pairs}
    return CSP(variables, {v: list(range(d)) for v in variables}, neighbors,
               lambda A, a, B, b: (a, b) in allowed[A, B])


def test_ch06_ex14():
    # 6-Constraint-Satisfaction-Problems/ex_14
    rng = random.Random(14)
    checks = [0, 0, 0]
    for _ in range(30):
        csp = random_binary_csp(rng)
        results = []
        for i, algorithm in enumerate((AC3, AC3b, AC4)):
            c = copy.deepcopy(csp)
            consistent, count = algorithm(c)
            checks[i] += count
            results.append((consistent, {v: sorted(c.curr_domains[v]) for v in c.variables}
                            if consistent else None))
        assert results[0] == results[1] == results[2]
    # consistency checks of AC-3, AC-3b and AC-4, with the arcs queued in the order of
    # the variables and of their neighbors (the community answer, 2616, 1467 and 7026,
    # was computed when the queue was a set, popped in the order of the hash of the arcs)
    assert checks == [2612, 1450, 7036]


def root_to_leaf_tree_solver(csp):
    """The tree solver with the arc-consistency pass run from the root to the leaves."""
    root = csp.variables[0]
    order, parent = topological_sort(csp, root)
    csp.support_pruning()
    for Xj in order[1:]:
        if not make_arc_consistent(parent[Xj], Xj, csp):
            return None
    assignment = {root: csp.curr_domains[root][0]}
    for Xi in order[1:]:
        values = [v for v in csp.curr_domains[Xi] if csp.constraints(parent[Xi], assignment[parent[Xi]], Xi, v)]
        if not values:
            return None
        assignment[Xi] = values[0]
    return assignment


def test_ch06_ex15():
    # 6-Constraint-Satisfaction-Problems/ex_15
    def chain():
        return CSP(['A', 'B', 'C'], {'A': [2, 1], 'B': [1, 2], 'C': [1]},
                   {'A': ['B'], 'B': ['A', 'C'], 'C': ['B']}, lambda X, x, Y, y: x != y)

    assert is_solution(chain(), tree_csp_solver(chain()))
    assert root_to_leaf_tree_solver(chain()) is None
    # as in the community answer
    assert tree_csp_solver(chain()) == {'A': 1, 'B': 2, 'C': 1}


def test_ch06_ex16():
    # 6-Constraint-Satisfaction-Problems/ex_16
    random.seed(16)
    sudoku = Sudoku(easy1)
    givens = {v: d[0] for v, d in sudoku.domains.items() if len(d) == 1}
    result = min_conflicts(sudoku, max_steps=500)
    assert result is None or (not sudoku.conflicted_vars(result) and
                              all(result[v] == givens[v] for v in givens))
    # as in the community answer: stuck with 20 conflicted squares after 500 steps,
    # while the run with seed 3 solves the puzzle after 677 steps
    assert len(givens) == 32
    assert result is None and len(sudoku.conflicted_vars(sudoku.current)) == 20
    # (as in Figure 6.8 the assignment is tested at the start of each step, so the
    # solution reached by the 677th change is returned at step 678)
    random.seed(3)
    sudoku = Sudoku(easy1)
    assert min_conflicts(sudoku, max_steps=677) is None
    assert not sudoku.conflicted_vars(sudoku.current)
    random.seed(3)
    sudoku = Sudoku(easy1)
    assert not sudoku.conflicted_vars(min_conflicts(sudoku, max_steps=678))


def is_forest(nodes, edges):
    parent = {v: v for v in nodes}

    def find(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for a, b in edges:
        if a in nodes and b in nodes:
            ra, rb = find(a), find(b)
            if ra == rb:
                return False
            parent[ra] = rb
    return True


def cycle_cutset(nodes, edges):
    """Try every set of k nodes for k = 0, 1, 2, ...: O(n^k) for a cutset of size k."""
    for k in range(len(nodes) + 1):
        for cut in itertools.combinations(sorted(nodes), k):
            if is_forest(set(nodes) - set(cut), edges):
                return set(cut)


def test_ch06_ex19():
    # 6-Constraint-Satisfaction-Problems/ex_19
    australia = [(a, b) for a, bs in parse_neighbors(AUSTRALIA).items() for b in bs if a < b]
    graphs = [({'SA', 'WA', 'NT', 'Q', 'NSW', 'V', 'T'}, australia),
              (set(range(5)), [(i, j) for i, j in itertools.combinations(range(5), 2)]),
              (set(range(6)), [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])]
    for nodes, edges in graphs:
        cut = cycle_cutset(nodes, edges)
        assert is_forest(nodes - cut, edges)
        assert len(cut) == min(len(c) for r in range(len(nodes) + 1)
                               for c in itertools.combinations(nodes, r)
                               if is_forest(nodes - set(c), edges))
    assert len(cycle_cutset(*graphs[0])) == 1
    # as in the community answer
    assert [len(cycle_cutset(*g)) for g in graphs] == [1, 3, 2]
    assert cycle_cutset(*graphs[0]) == {'SA'}


def domino_csp(squares):
    """Squares are the variables, a value is the direction of the other half of
    its domino; adjacent squares must agree on whether they are paired."""
    squares = set(squares)
    moves = {'N': (-1, 0), 'S': (1, 0), 'W': (0, -1), 'E': (0, 1)}
    domains = {s: [d for d, (dr, dc) in moves.items() if (s[0] + dr, s[1] + dc) in squares] for s in squares}
    neighbors = {s: [(s[0] + dr, s[1] + dc) for dr, dc in moves.values() if (s[0] + dr, s[1] + dc) in squares]
                 for s in squares}

    def agree(A, a, B, b):
        a_to_b = (A[0] + moves[a][0], A[1] + moves[a][1]) == B
        b_to_a = (B[0] + moves[b][0], B[1] + moves[b][1]) == A
        return a_to_b == b_to_a

    return CSP(sorted(squares), domains, neighbors, agree)


def test_ch06_ex20():
    # 6-Constraint-Satisfaction-Problems/ex_20
    board = domino_csp([(r, c) for r in range(2) for c in range(5)])
    assert is_solution(board, backtracking_search(board, inference=forward_checking))
    assert len(all_solutions(board)) == 8  # as in the community answer
    six = domino_csp([(0, c) for c in range(6)])
    edges = [(a, b) for a in six.variables for b in six.neighbors[a] if a < b]
    assert is_forest(set(six.variables), edges)
    assert is_solution(six, tree_csp_solver(six))
    # as in the community answer: the only tiling of the row of 6 squares
    assert all_solutions(six) == [tree_csp_solver(domino_csp([(0, c) for c in range(6)]))]
    assert tree_csp_solver(domino_csp([(0, c) for c in range(6)])) == {(0, c): 'EW'[c % 2] for c in range(6)}
    # and the T of 4 squares has none
    assert all_solutions(domino_csp([(0, 0), (0, 1), (0, 2), (1, 1)])) == []
    # a 2x4 board without two opposite corners has 2 squares of one colour and 4 of the other
    mutilated = domino_csp([(r, c) for r in range(2) for c in range(4) if (r, c) not in ((0, 0), (1, 3))])
    assert backtracking_search(mutilated, inference=forward_checking) is None
