"""Tests for the exercises new in the 4th edition, chapter 6 (Constraint Satisfaction Problems)."""
import itertools
import random
import statistics

from aima.csp import (AC3, AC4, CSP, backtracking_search, different_values_constraint,
                      forward_checking, lcv, min_conflicts, min_conflicts_value, mrv,
                      no_arc_heuristic, revise, tree_csp_solver)
from aima.search import GraphProblem, breadth_first_graph_search, romania_map


def all_neighbors(variables):
    return {v: [w for w in variables if w != v] for v in variables}


def solutions(csp):
    """All the complete consistent assignments, by enumeration."""
    return [dict(zip(csp.variables, values))
            for values in itertools.product(*(csp.domains[v] for v in csp.variables))
            if csp.goal_test(dict(zip(csp.variables, values)))]


def is_arc_consistent(csp):
    return all(any(csp.constraints(X, x, Y, y) for y in csp.curr_domains[Y])
               for X in csp.variables for Y in csp.neighbors[X] for x in csp.curr_domains[X])


# ex_1 ________________________________________________________________________

def test_ch4e6_ex1():
    # 4e/6/MDBS
    people = ['M', 'D', 'B', 'S', 'T', 'G']

    def constraint(A, a, B, b):
        if a == b:
            return False
        for X, x in ((A, a), (B, b)):
            if X == 'G' and x not in (1, 6):  # the unary constraint, as a constraint
                return False
        pair = {A: a, B: b}
        if set(pair) in ({'B', 'M'}, {'B', 'D'}, {'S', 'T'}):
            return abs(a - b) == 1
        return True

    csp = CSP(people, {p: list(range(1, 7)) for p in people}, all_neighbors(people), constraint)
    solution = backtracking_search(csp)
    assert solution in solutions(csp)
    assert solution['G'] in (1, 6) and abs(solution['S'] - solution['T']) == 1
    assert min(solution['M'], solution['D']) < solution['B'] < max(solution['M'], solution['D'])


# ex_2 ________________________________________________________________________

def test_ch4e6_ex2():
    # 4e/6/XYAC
    def constraint(A, a, B, b):
        x, y = (a, b) if A == 'X' else (b, a)
        return x < y and x + y > 8

    csp = CSP(['X', 'Y'], {'X': list(range(1, 7)), 'Y': [2, 4, 6]},
              {'X': ['Y'], 'Y': ['X']}, constraint)
    csp.support_pruning()
    revise(csp, 'X', 'Y', [])
    # what is left of X is exactly the values with a support in Y, and Y is untouched
    assert csp.curr_domains['X'] == [x for x in range(1, 7)
                                     if any(constraint('X', x, 'Y', y) for y in [2, 4, 6])]
    assert csp.curr_domains['Y'] == [2, 4, 6]


# ex_3 ________________________________________________________________________

def random_csp(rng, n=6, d=3, density=0.5, tightness=0.4):
    """A random binary CSP: each pair of variables is constrained with probability
    density, and each constraint forbids a fraction tightness of the value pairs."""
    variables = list(range(n))
    allowed, neighbors = {}, {v: [] for v in variables}
    for a, b in itertools.combinations(variables, 2):
        if rng.random() < density:
            pairs = list(itertools.product(range(d), repeat=2))
            ok = set(rng.sample(pairs, round(len(pairs) * (1 - tightness))))
            allowed[a, b] = ok
            allowed[b, a] = {(y, x) for x, y in ok}
            neighbors[a].append(b)
            neighbors[b].append(a)
    return CSP(variables, {v: list(range(d)) for v in variables}, neighbors,
               lambda A, a, B, b: (a, b) in allowed[A, B])


def ac3_domains(csp, arcs=None):
    """The domains left by AC3 with the queue in the given order, None if it finds the CSP
    inconsistent (it then stops at once, with domains that depend on the order)."""
    csp.curr_domains = None
    if not AC3(csp, arcs, arc_heuristic=no_arc_heuristic)[0]:
        return None
    return {v: sorted(csp.curr_domains[v]) for v in csp.variables}


def test_ch4e6_ex3():
    # 4e/6/CPTF
    rng = random.Random(3)
    for _ in range(50):
        csp = random_csp(rng)
        arcs = [(X, Y) for X in csp.variables for Y in csp.neighbors[X]]
        domains = ac3_domains(csp, arcs)
        # (viii) false: any order of the queue gives the same domains, as in the authors' answer
        for _ in range(3):
            rng.shuffle(arcs)
            assert ac3_domains(csp, arcs) == domains
        # (vi) true: what forward checking removes after X0 = x, arc consistency removes too
        for x in csp.domains[0]:
            csp.curr_domains = None
            csp.support_pruning()
            forward_checking(csp, 0, x, {0: x}, [])
            fc = {v: set(csp.curr_domains[v]) for v in csp.variables}
            csp.curr_domains = None
            csp.support_pruning()
            csp.curr_domains[0] = [x]
            if AC3(csp, arc_heuristic=no_arc_heuristic)[0]:
                assert all(set(csp.curr_domains[v]) <= fc[v] for v in csp.variables)
    # (vii) false: on the chain X - Y - Z with X != Y and Y != Z, after X = 1 arc
    # consistency removes 1 from Z (through Y = {2}), forward checking does not
    chain = CSP(list('XYZ'), {'X': [1, 2], 'Y': [1, 2], 'Z': [1, 2]},
                {'X': ['Y'], 'Y': ['X', 'Z'], 'Z': ['Y']}, different_values_constraint)
    chain.support_pruning()
    forward_checking(chain, 'X', 1, {'X': 1}, [])
    assert chain.curr_domains['Z'] == [1, 2]
    # (i) false: so the CSP is not arc consistent after forward checking
    assert not is_arc_consistent(chain)
    chain.curr_domains['X'] = [1]
    AC3(chain, arc_heuristic=no_arc_heuristic)
    assert chain.curr_domains['Z'] == [1]
    # (iv) true: two search algorithms can return different solutions
    colors = CSP(list('ABC'), {v: [1, 2, 3] for v in 'ABC'}, {'A': ['B'], 'B': ['A'], 'C': []},
                 different_values_constraint)
    found = {tuple(sorted(backtracking_search(colors).items())),
             tuple(sorted(backtracking_search(colors, order_domain_values=lcv).items()))}
    random.seed(3)
    found |= {tuple(sorted(min_conflicts(colors).items())) for _ in range(20)}
    assert len(found) > 1


# ex_4 ________________________________________________________________________

def futoshiki():
    """The 4x4 Futoshiki of the figure: X11 < X12, X13 < X23, X14 < X24, X32 < X22,
    X32 < X42, with X34 = 3 and X43 = 2 as unary constraints on the domains."""
    cells = ['X%d%d' % (i, j) for i in range(1, 5) for j in range(1, 5)]
    less = {('X11', 'X12'), ('X13', 'X23'), ('X14', 'X24'), ('X32', 'X22'), ('X32', 'X42')}
    neighbors = {c: [d for d in cells if d != c and (d[1] == c[1] or d[2] == c[2])]
                 for c in cells}

    def constraint(A, a, B, b):
        if (A[1] == B[1] or A[2] == B[2]) and a == b:
            return False
        return not ((A, B) in less and a >= b or (B, A) in less and b >= a)

    domains = {c: [1, 2, 3, 4] for c in cells}
    domains.update(X34=[3], X43=[2])
    return CSP(cells, domains, neighbors, constraint)


def test_ch4e6_ex4():
    # 4e/6/FUTO
    csp = futoshiki()
    solution = backtracking_search(futoshiki(), select_unassigned_variable=mrv,
                                   inference=forward_checking)
    assert futoshiki().goal_test(solution)
    # (b) the two arcs between X14 and X24 alone keep the values AC3 keeps there
    local = futoshiki()
    local.support_pruning()
    for _ in range(2):
        revise(local, 'X14', 'X24', [])
        revise(local, 'X24', 'X14', [])
    assert AC3(csp)[0] and is_arc_consistent(csp)
    for v in ('X14', 'X24'):
        assert set(csp.curr_domains[v]) <= set(local.curr_domains[v])
    # (c)-(e) arc consistency keeps the solution and agrees with AC4
    assert all(solution[v] in csp.curr_domains[v] for v in csp.variables)
    other = futoshiki()
    AC4(other)
    assert all(sorted(other.curr_domains[v]) == sorted(csp.curr_domains[v])
               for v in csp.variables)


# ex_5 ________________________________________________________________________

def test_ch4e6_ex5():
    # 4e/6/ABCT
    def triangle(domains):
        return CSP(list('ABC'), domains, all_neighbors('ABC'), different_values_constraint)

    csp = triangle({v: [1, 2] for v in 'ABC'})
    consistent, _ = AC3(csp)
    other = triangle({v: [1, 2] for v in 'ABC'})
    assert AC4(other)[0] == consistent
    assert all(sorted(csp.curr_domains[v]) == sorted(other.curr_domains[v]) for v in 'ABC')
    assert is_arc_consistent(csp) == consistent
    assert (backtracking_search(triangle({v: [1, 2] for v in 'ABC'})) is not None) == \
        bool(solutions(triangle({v: [1, 2] for v in 'ABC'})))
    # on another instance, A = 1 makes arc consistency solve the triangle
    csp = triangle({'A': [1], 'B': [1, 2, 3], 'C': [2, 3]})
    assert AC3(csp)[0]
    assert {v: csp.curr_domains[v] for v in 'ABC'} == {'A': [1], 'B': [2, 3], 'C': [2, 3]}


# ex_7 ________________________________________________________________________

def test_ch4e6_ex7():
    # 4e/6/RCSP
    def effort(ratio, rng):
        n = 15
        csp = random_csp(rng, n=n, d=3, density=min(1, ratio / ((n - 1) / 2)), tightness=0.33)
        backtracking_search(csp)
        return csp.nassigns

    rng = random.Random(7)
    ratios = [0.5, 1, 1.5, 2, 3, 4, 7]
    # the median over the instances: their sum has a heavy tail, so its peak moves with the seed
    work = [statistics.median(effort(r, rng) for _ in range(20)) for r in ratios]
    peak = work.index(max(work))
    # the solving effort is low at both ends and peaks in a critical range,
    # as in the authors' answer
    assert 0 < peak < len(ratios) - 1
    assert work[0] < max(work) / 2 and work[-1] < max(work) / 2


# ex_8 ________________________________________________________________________

def restaurant():
    """Unary constraints as domains: B in {P, R}, C != S, D != Q."""
    def constraint(A, a, B, b):
        if {A, B} == {'A', 'C'}:
            return a == b
        return a != b

    return CSP(list('ABCD'), {'A': list('PQRS'), 'B': list('PR'), 'C': list('PQR'),
                              'D': list('PRS')},
               {'A': ['B', 'C'], 'B': ['A', 'C'], 'C': ['A', 'B', 'D'], 'D': ['C']},
               constraint)


def test_ch4e6_ex8():
    # 4e/6/BCTA
    # (b) backtracking in alphabetical order returns the first solution in that order
    csp = restaurant()
    assert backtracking_search(csp) == solutions(restaurant())[0]
    # (c) forward checking after A = P removes exactly the values that clash with it
    csp = restaurant()
    csp.support_pruning()
    removals = []
    forward_checking(csp, 'A', 'P', {'A': 'P'}, removals)
    assert sorted(removals) == sorted((B, b) for B in csp.neighbors['A'] for b in csp.domains[B]
                                      if not csp.constraints('A', 'P', B, b))
    # (d) the conflicts of B are the violated constraints, and min-conflicts takes the fewest
    current = dict.fromkeys('ABCD', 'P')
    csp = restaurant()
    for b in csp.domains['B']:
        assert csp.nconflicts('B', b, current) == sum(not csp.constraints('B', b, X, current[X])
                                                      for X in csp.neighbors['B'])
    best = min_conflicts_value(csp, 'B', current)
    assert csp.nconflicts('B', best, current) == min(csp.nconflicts('B', b, current)
                                                     for b in csp.domains['B'])


# ex_9 ________________________________________________________________________

def cutset_conditioning(csp, X):
    """Solve a CSP whose graph is a tree once X is removed: for each value of X, keep
    the values of its neighbors consistent with it and solve the rest as a tree."""
    rest = [v for v in csp.variables if v != X]
    for x in csp.domains[X]:
        domains = {v: [y for y in csp.domains[v]
                       if v not in csp.neighbors[X] or csp.constraints(X, x, v, y)]
                   for v in rest}
        tree = CSP(rest, domains, {v: [w for w in csp.neighbors[v] if w != X] for v in rest},
                   csp.constraints)
        assignment = tree_csp_solver(tree)
        if assignment is not None:
            assignment[X] = x
            return assignment
    return None


def test_ch4e6_ex9():
    # 4e/6/CGCS
    rng = random.Random(9)
    for n in range(3, 9):
        for d in (2, 3):
            cycle = {i: [(i - 1) % n, (i + 1) % n] for i in range(n)}
            allowed = {}
            for i in range(n):
                ok = {(a, b) for a in range(d) for b in range(d) if rng.random() < 0.6}
                allowed[i, (i + 1) % n] = ok
                allowed[(i + 1) % n, i] = {(b, a) for a, b in ok}
            csp = CSP(list(range(n)), {i: list(range(d)) for i in range(n)}, cycle,
                      lambda A, a, B, b: (a, b) in allowed[A, B])
            result = cutset_conditioning(csp, 0)
            # the same answer as backtracking: a solution exactly when there is one
            assert (result is None) == (backtracking_search(csp) is None)
            assert result is None or csp.goal_test(result)
    # the odd cycle with two colors has no solution, the one with three has
    for d, expected in ((2, False), (3, True)):
        odd = CSP(list(range(5)), {i: list(range(d)) for i in range(5)},
                  {i: [(i - 1) % 5, (i + 1) % 5] for i in range(5)}, different_values_constraint)
        assert (cutset_conditioning(odd, 0) is not None) == expected


# ex_11 _______________________________________________________________________

def plan_as_csp(problem, states, T):
    """The CSP of the authors' answer with S_{t+1} = Result(S_t, A_t) made binary: Z_t is
    the pair (S_t, A_t), Z_0 starts in the initial state and Z_{T-1} reaches a goal."""
    def result(state, action):
        return state if action == 'NoOp' else problem.result(state, action)

    def pairs(t):
        return [(s, a) for s in states for a in problem.actions(s) + ['NoOp']
                if (t > 0 or s == problem.initial)
                and (t < T - 1 or problem.goal_test(result(s, a)))]

    def constraint(A, a, B, b):
        if A > B:
            A, a, B, b = B, b, A, a
        return b[0] == result(*a)

    variables = list(range(T))
    neighbors = {t: [u for u in (t - 1, t + 1) if 0 <= u < T] for t in variables}
    csp = CSP(variables, {t: pairs(t) for t in variables}, neighbors, constraint)
    solution = backtracking_search(csp, inference=forward_checking)
    return None if solution is None else [solution[t][1] for t in variables]


def test_ch4e6_ex11():
    # 4e/6/SPCS
    problem = GraphProblem('Arad', 'Bucharest', romania_map)
    states = sorted(romania_map.nodes())
    shortest = len(breadth_first_graph_search(problem).solution())
    for T in range(1, shortest + 2):
        plan = plan_as_csp(problem, states, T)
        # a plan of T steps (padded with NoOp) exists exactly from the shortest length on,
        # as in the authors' answer
        assert (plan is not None) == (T >= shortest)
        if plan is not None:
            state = problem.initial
            for action in plan:
                state = state if action == 'NoOp' else problem.result(state, action)
            assert problem.goal_test(state)
            assert len([a for a in plan if a != 'NoOp']) >= shortest
