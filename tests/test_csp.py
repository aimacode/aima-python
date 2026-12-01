import pytest
from aima.utils import failure_test
from aima.csp import *
from aima.search import depth_first_tree_search
import random

random.seed("aima-python")


def test_csp_assign():
    var = 10
    val = 5
    assignment = {}
    australia_csp.assign(var, val, assignment)

    assert australia_csp.nassigns == 1
    assert assignment[var] == val


def test_csp_unassign():
    var = 10
    assignment = {var: 5}
    australia_csp.unassign(var, assignment)

    assert var not in assignment


def test_csp_nconflicts():
    map_coloring_test = MapColoringCSP(list('RGB'), 'A: B C; B: C; C: ')
    assignment = {'A': 'R', 'B': 'G'}
    var = 'C'
    val = 'R'
    assert map_coloring_test.nconflicts(var, val, assignment) == 1

    val = 'B'
    assert map_coloring_test.nconflicts(var, val, assignment) == 0

def test_csp_count_lost_values():
    map_coloring_test = MapColoringCSP(list('RGB'), 'A: B C; B: C; C: ')
    assignment = {'A': 'G'}
    var = 'C'
    val = 'R'
    assert map_coloring_test.count_lost_values(var, val, assignment) == 1

def test_csp_actions():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')

    state = {'A': '1', 'B': '2', 'C': '3'}
    assert map_coloring_test.actions(state) == []

    state = {'A': '1', 'B': '3'}
    assert map_coloring_test.actions(state) == [('C', '2')]

    state = {'A': '1', 'C': '2'}
    assert map_coloring_test.actions(state) == [('B', '3')]

    state = (('A', '1'), ('B', '3'))
    assert map_coloring_test.actions(state) == [('C', '2')]

    state = {'A': '1'}
    assert (map_coloring_test.actions(state) == [('C', '2'), ('C', '3')] or
            map_coloring_test.actions(state) == [('B', '2'), ('B', '3')])


def test_csp_result():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')

    state = (('A', '1'), ('B', '3'))
    action = ('C', '2')

    assert map_coloring_test.result(state, action) == (('A', '1'), ('B', '3'), ('C', '2'))


def test_csp_goal_test():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    state = (('A', '1'), ('B', '3'), ('C', '2'))
    assert map_coloring_test.goal_test(state)

    state = (('A', '1'), ('C', '2'))
    assert not map_coloring_test.goal_test(state)


def test_csp_support_pruning():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    map_coloring_test.support_pruning()
    assert map_coloring_test.curr_domains == {'A': ['1', '2', '3'], 'B': ['1', '2', '3'], 'C': ['1', '2', '3']}


def test_csp_suppose():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    var = 'A'
    value = '1'

    removals = map_coloring_test.suppose(var, value)

    assert removals == [('A', '2'), ('A', '3')]
    assert map_coloring_test.curr_domains == {'A': ['1'], 'B': ['1', '2', '3'], 'C': ['1', '2', '3']}


def test_csp_prune():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    removals = None
    var = 'A'
    value = '3'

    map_coloring_test.support_pruning()
    map_coloring_test.prune(var, value, removals)
    assert map_coloring_test.curr_domains == {'A': ['1', '2'], 'B': ['1', '2', '3'], 'C': ['1', '2', '3']}
    assert removals is None

    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    removals = [('A', '2')]
    map_coloring_test.support_pruning()
    map_coloring_test.prune(var, value, removals)
    assert map_coloring_test.curr_domains == {'A': ['1', '2'], 'B': ['1', '2', '3'], 'C': ['1', '2', '3']}
    assert removals == [('A', '2'), ('A', '3')]


def test_csp_choices():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    var = 'A'
    assert map_coloring_test.choices(var) == ['1', '2', '3']

    map_coloring_test.support_pruning()
    removals = None
    value = '3'
    map_coloring_test.prune(var, value, removals)
    assert map_coloring_test.choices(var) == ['1', '2']


def test_csp_infer_assignment():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    assert map_coloring_test.infer_assignment() == {}

    var = 'A'
    value = '3'
    map_coloring_test.prune(var, value, None)
    value = '1'
    map_coloring_test.prune(var, value, None)

    assert map_coloring_test.infer_assignment() == {'A': '2'}


def test_csp_restore():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    map_coloring_test.curr_domains = {'A': ['2', '3'], 'B': ['1'], 'C': ['2', '3']}
    removals = [('A', '1'), ('B', '2'), ('B', '3')]

    map_coloring_test.restore(removals)

    assert map_coloring_test.curr_domains == {'A': ['2', '3', '1'], 'B': ['1', '2', '3'], 'C': ['2', '3']}


def test_csp_conflicted_vars():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')

    current = {}
    var = 'A'
    val = '1'
    map_coloring_test.assign(var, val, current)

    var = 'B'
    val = '3'
    map_coloring_test.assign(var, val, current)

    var = 'C'
    val = '3'
    map_coloring_test.assign(var, val, current)

    conflicted_vars = map_coloring_test.conflicted_vars(current)

    assert (conflicted_vars == ['B', 'C'] or conflicted_vars == ['C', 'B'])


def test_revise():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0], 'B': [4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and (x + y) == 4

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()
    Xi = 'A'
    Xj = 'B'
    removals = []

    consistency, _ = revise(csp, Xi, Xj, removals)
    assert not consistency
    assert len(removals) == 0

    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    assert revise(csp, Xi, Xj, removals)
    assert removals == [('A', 1), ('A', 3)]


def test_AC3():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4 and y % 2 != 0
    removals = []

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    consistency, _ = AC3(csp, removals=removals)
    assert not consistency

    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4
    removals = []
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert AC3(csp, removals=removals)[0]
    assert (removals == [('A', 1), ('A', 3), ('B', 1), ('B', 3)] or
            removals == [('B', 1), ('B', 3), ('A', 1), ('A', 3)])

    domains = {'A': [2, 4], 'B': [3, 5]}
    constraints = lambda X, x, Y, y: (X == 'A' and Y == 'B') or (X == 'B' and Y == 'A') and x > y
    removals = []
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert AC3(csp, removals=removals)[0]


def test_arc_heuristics():
    csp = CSP(variables=None, domains={'A': [1, 2, 3], 'B': [1], 'C': [1, 2]},
              neighbors=parse_neighbors('A: B C; B: C'), constraints=different_values_constraint)
    csp.support_pruning()
    arcs = {('A', 'B'), ('B', 'C'), ('C', 'A')}
    assert no_arc_heuristic(csp, arcs) is arcs
    # dom/j: the arc whose second variable has the smallest domain is popped first
    queue = dom_j_up(csp, arcs)
    assert [queue.pop() for _ in range(3)] == [('A', 'B'), ('B', 'C'), ('C', 'A')]
    # the ordering changes the work AC3 does, not the result
    for heuristic in (no_arc_heuristic, dom_j_up):
        csp = MapColoringCSP(list('RGB'), 'SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ')
        removals = csp.suppose('WA', 'R') + csp.suppose('NT', 'G')
        assert AC3(csp, removals=removals, arc_heuristic=heuristic)[0]
        assert csp.infer_assignment() == {'WA': 'R', 'NT': 'G', 'SA': 'B', 'Q': 'R', 'NSW': 'G', 'V': 'R'}


def test_gac_heuristics():
    unary = Constraint(('a',), is_constraint(1))
    binary = Constraint(('a', 'b'), lambda a, b: a < b)
    ternary = Constraint(('a', 'b', 'c'), lambda a, b, c: a + b == c)
    to_do = {('a', ternary), ('b', binary), ('a', unary)}
    assert no_heuristic(to_do) is to_do
    # the pair whose constraint has the smallest scope is popped first
    queue = sat_up(to_do)
    assert [queue.pop()[1] for _ in range(3)] == [unary, binary, ternary]
    # both orderings reach the same arc-consistent domains
    csp = NaryCSP({'a': {1, 2, 3}, 'b': {1, 2, 3}, 'c': {1, 2, 3}}, [binary, ternary])
    for heuristic in (no_heuristic, sat_up):
        consistent, domains, _ = ACSolver(csp).GAC(arc_heuristic=heuristic)
        assert consistent and domains == {'a': {1}, 'b': {2}, 'c': {3}}


def test_AC3b():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4 and y % 2 != 0
    removals = []

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    consistency, _ = AC3b(csp, removals=removals)
    assert not consistency

    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4
    removals = []
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert AC3b(csp, removals=removals)[0]
    assert (removals == [('A', 1), ('A', 3), ('B', 1), ('B', 3)] or
            removals == [('B', 1), ('B', 3), ('A', 1), ('A', 3)])

    domains = {'A': [2, 4], 'B': [3, 5]}
    constraints = lambda X, x, Y, y: (X == 'A' and Y == 'B') or (X == 'B' and Y == 'A') and x > y
    removals = []
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert AC3b(csp, removals=removals)[0]


def test_AC3b_removes_reverse_arc():
    # after revising (Xi, Xj) together with its reverse arc, (Xj, Xi) is taken
    # out of the queue, so with two variables only one arc is ever popped
    from sortedcontainers import SortedSet
    popped = []

    class RecordingQueue(SortedSet):
        def pop(self, index=-1):
            arc = super().pop(index)
            popped.append(arc)
            return arc

    csp = CSP(None, {'A': [1, 2], 'B': [1, 2]}, parse_neighbors('A: B'), different_values_constraint)
    assert AC3b(csp, arc_heuristic=lambda csp, queue: RecordingQueue(queue))[0]
    assert len(popped) == 1


def test_AC4():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4 and y % 2 != 0
    removals = []

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    consistency, _ = AC4(csp, removals=removals)
    assert not consistency

    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4
    removals = []
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert AC4(csp, removals=removals)[0]
    assert (removals == [('A', 1), ('A', 3), ('B', 1), ('B', 3)] or
            removals == [('B', 1), ('B', 3), ('A', 1), ('A', 3)])

    domains = {'A': [2, 4], 'B': [3, 5]}
    constraints = lambda X, x, Y, y: (X == 'A' and Y == 'B') or (X == 'B' and Y == 'A') and x > y
    removals = []
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert AC4(csp, removals=removals)[0]


def test_first_unassigned_variable():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    assignment = {'A': '1', 'B': '2'}
    assert first_unassigned_variable(assignment, map_coloring_test) == 'C'

    assignment = {'B': '1'}
    assert (first_unassigned_variable(assignment, map_coloring_test) == 'A' or
            first_unassigned_variable(assignment, map_coloring_test) == 'C')


def test_num_legal_values():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    map_coloring_test.support_pruning()
    var = 'A'
    assignment = {}

    assert num_legal_values(map_coloring_test, var, assignment) == 3

    map_coloring_test = MapColoringCSP(list('RGB'), 'A: B C; B: C; C: ')
    assignment = {'A': 'R', 'B': 'G'}
    var = 'C'

    assert num_legal_values(map_coloring_test, var, assignment) == 1


def test_mrv():
    neighbors = parse_neighbors('A: B; B: C; C: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [4], 'C': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and x + y == 4
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    assignment = {'A': 0}

    assert mrv(assignment, csp) == 'B'

    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4], 'C': [0, 1, 2, 3, 4]}
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert (mrv(assignment, csp) == 'B' or
            mrv(assignment, csp) == 'C')

    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4, 5, 6], 'C': [0, 1, 2, 3, 4]}
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    assert mrv(assignment, csp) == 'C'


def test_unordered_domain_values():
    map_coloring_test = MapColoringCSP(list('123'), 'A: B C; B: C; C: ')
    assignment = None
    assert unordered_domain_values('A', assignment, map_coloring_test) == ['1', '2', '3']


def test_lcv():
    neighbors = parse_neighbors('A: B; B: C; C: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4, 5], 'C': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and (x + y) == 4
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    assignment = {'A': 0}

    var = 'B'

    assert lcv(var, assignment, csp) == [0, 2, 4, 1, 3, 5]
    assignment = {'A': 1}

    constraints = lambda X, x, Y, y: (x + y) % 2 == 0 and (x + y) < 5
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    assert lcv(var, assignment, csp) == [0, 1, 2, 3, 4, 5]


def test_forward_checking():
    neighbors = parse_neighbors('A: B; B: C; C: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4, 5], 'C': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: (x + y) % 2 == 0 and (x + y) < 8
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    csp.support_pruning()
    A_curr_domains = csp.curr_domains['A']
    C_curr_domains = csp.curr_domains['C']

    var = 'B'
    value = 3
    assignment = {'A': 1, 'C': '3'}
    assert forward_checking(csp, var, value, assignment, None)
    assert csp.curr_domains['A'] == A_curr_domains
    assert csp.curr_domains['C'] == C_curr_domains

    assignment = {'C': 3}

    assert forward_checking(csp, var, value, assignment, None)
    assert csp.curr_domains['A'] == [1, 3]

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    assignment = {}
    assert forward_checking(csp, var, value, assignment, None)
    assert csp.curr_domains['A'] == [1, 3]
    assert csp.curr_domains['C'] == [1, 3]

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    value = 7
    assignment = {}
    assert not forward_checking(csp, var, value, assignment, None)
    assert (csp.curr_domains['A'] == [] or csp.curr_domains['C'] == [])


def test_backtracking_search():
    assert backtracking_search(australia_csp)
    assert backtracking_search(australia_csp, select_unassigned_variable=mrv)
    assert backtracking_search(australia_csp, order_domain_values=lcv)
    assert backtracking_search(australia_csp, select_unassigned_variable=mrv, order_domain_values=lcv)
    assert backtracking_search(australia_csp, inference=forward_checking)
    assert backtracking_search(australia_csp, inference=mac)
    assert backtracking_search(usa_csp, select_unassigned_variable=mrv, order_domain_values=lcv, inference=mac)


def test_min_conflicts():
    assert min_conflicts(australia_csp)
    assert min_conflicts(france_csp)

    tests = [(usa_csp, None)] * 3
    assert failure_test(min_conflicts, tests) >= 1 / 3

    australia_impossible = MapColoringCSP(list('RG'), 'SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ')
    assert min_conflicts(australia_impossible, 1000) is None
    assert min_conflicts(NQueensCSP(2), 1000) is None
    assert min_conflicts(NQueensCSP(3), 1000) is None


def test_nqueens_csp():
    csp = NQueensCSP(8)

    assignment = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    csp.assign(5, 5, assignment)
    assert len(assignment) == 6
    csp.assign(6, 6, assignment)
    assert len(assignment) == 7
    csp.assign(7, 7, assignment)
    assert len(assignment) == 8
    assert assignment[5] == 5
    assert assignment[6] == 6
    assert assignment[7] == 7
    assert csp.nconflicts(3, 2, assignment) == 0
    assert csp.nconflicts(3, 3, assignment) == 0
    assert csp.nconflicts(1, 5, assignment) == 1
    assert csp.nconflicts(7, 5, assignment) == 2
    csp.unassign(1, assignment)
    csp.unassign(2, assignment)
    csp.unassign(3, assignment)
    assert 1 not in assignment
    assert 2 not in assignment
    assert 3 not in assignment

    assignment = {0: 0, 1: 1, 2: 4, 3: 1, 4: 6}
    csp.assign(5, 7, assignment)
    assert len(assignment) == 6
    csp.assign(6, 6, assignment)
    assert len(assignment) == 7
    csp.assign(7, 2, assignment)
    assert len(assignment) == 8
    assert assignment[5] == 7
    assert assignment[6] == 6
    assert assignment[7] == 2
    assignment = {0: 0, 1: 1, 2: 4, 3: 1, 4: 6, 5: 7, 6: 6, 7: 2}
    assert csp.nconflicts(7, 7, assignment) == 4
    assert csp.nconflicts(3, 4, assignment) == 0
    assert csp.nconflicts(2, 6, assignment) == 2
    assert csp.nconflicts(5, 5, assignment) == 3
    csp.unassign(4, assignment)
    csp.unassign(5, assignment)
    csp.unassign(6, assignment)
    assert 4 not in assignment
    assert 5 not in assignment
    assert 6 not in assignment

    for n in range(5, 9):
        csp = NQueensCSP(n)
        solution = min_conflicts(csp)
        assert not solution or sorted(solution.values()) == list(range(n))


def test_universal_dict():
    d = UniversalDict(42)
    assert d['life'] == 42


def test_parse_neighbours():
    assert parse_neighbors('X: Y Z; Y: Z') == {'Y': ['X', 'Z'], 'X': ['Y', 'Z'], 'Z': ['X', 'Y']}


def test_topological_sort():
    root = 'NT'
    Sort, Parents = topological_sort(australia_csp, root)

    assert Sort == ['NT', 'SA', 'Q', 'NSW', 'V', 'WA']
    assert Parents['NT'] is None
    assert Parents['SA'] == 'NT'
    assert Parents['Q'] == 'SA'
    assert Parents['NSW'] == 'Q'
    assert Parents['V'] == 'NSW'
    assert Parents['WA'] == 'SA'


def test_tree_csp_solver():
    australia_small = MapColoringCSP(list('RB'), 'NT: WA Q; NSW: Q V')
    tcs = tree_csp_solver(australia_small)
    assert (tcs['NT'] == 'R' and tcs['WA'] == 'B' and tcs['Q'] == 'B' and tcs['NSW'] == 'R' and tcs['V'] == 'B') or \
           (tcs['NT'] == 'B' and tcs['WA'] == 'R' and tcs['Q'] == 'R' and tcs['NSW'] == 'B' and tcs['V'] == 'R')


def test_tree_csp_solver_uses_reduced_domains():
    # the parent is checked against the domain of the child already reduced by
    # its own children: B cannot be 1 (because of C), so A must not be 2
    neighbors = parse_neighbors('A: B; B: C')
    domains = {'A': [2, 1], 'B': [1, 2], 'C': [1]}
    csp = CSP(['A', 'B', 'C'], domains, neighbors, different_values_constraint)
    assert tree_csp_solver(csp) == {'A': 1, 'B': 2, 'C': 1}
    # a falsy value is a valid assignment
    csp = CSP(['A', 'B'], {'A': [1], 'B': [0]}, parse_neighbors('A: B'), different_values_constraint)
    assert tree_csp_solver(csp) == {'A': 1, 'B': 0}


def test_ac_solver():
    assert ac_solver(csp_crossword) == {'one_across': 'has',
                                        'one_down': 'hold',
                                        'two_down': 'syntax',
                                        'three_across': 'land',
                                        'four_across': 'ant'} or {'one_across': 'bus',
                                                                  'one_down': 'buys',
                                                                  'two_down': 'search',
                                                                  'three_across': 'year',
                                                                  'four_across': 'car'}
    assert ac_solver(two_two_four) == {'T': 7, 'F': 1, 'W': 6, 'O': 5, 'U': 3, 'R': 0, 'C1': 1, 'C2': 1, 'C3': 1} or \
           {'T': 9, 'F': 1, 'W': 2, 'O': 8, 'U': 5, 'R': 6, 'C1': 1, 'C2': 0, 'C3': 1}
    assert ac_solver(send_more_money) == \
           {'S': 9, 'M': 1, 'E': 5, 'N': 6, 'D': 7, 'O': 0, 'R': 8, 'Y': 2, 'C1': 1, 'C2': 1, 'C3': 0, 'C4': 1}


def test_ac_search_solver():
    assert ac_search_solver(csp_crossword) == {'one_across': 'has',
                                               'one_down': 'hold',
                                               'two_down': 'syntax',
                                               'three_across': 'land',
                                               'four_across': 'ant'} or {'one_across': 'bus',
                                                                         'one_down': 'buys',
                                                                         'two_down': 'search',
                                                                         'three_across': 'year',
                                                                         'four_across': 'car'}
    assert ac_search_solver(two_two_four) == {'T': 7, 'F': 1, 'W': 6, 'O': 5, 'U': 3, 'R': 0,
                                              'C1': 1, 'C2': 1, 'C3': 1} or \
           {'T': 9, 'F': 1, 'W': 2, 'O': 8, 'U': 5, 'R': 6, 'C1': 1, 'C2': 0, 'C3': 1}
    assert ac_search_solver(send_more_money) == {'S': 9, 'M': 1, 'E': 5, 'N': 6, 'D': 7, 'O': 0, 'R': 8, 'Y': 2,
                                                 'C1': 1, 'C2': 1, 'C3': 0, 'C4': 1}


def _complete_and_consistent(csp, solution):
    """A solver answer is valid if every variable is assigned and the CSP holds."""
    if solution is None:
        return False
    assignment = {var: (first(val) if isinstance(val, (set, frozenset)) else val)
                  for var, val in solution.items()}
    return set(assignment) == csp.variables and csp.consistent(assignment)


def test_nary_csp():
    csp = NaryCSP({'a': {1, 2, 3}, 'b': {1, 2, 3}},
                  [Constraint(('a', 'b'), all_diff_constraint)])
    assert csp.variables == {'a', 'b'}
    assert csp.consistent({'a': 1, 'b': 2})
    assert not csp.consistent({'a': 1, 'b': 1})
    # each variable is linked back to the constraint over its scope
    assert len(csp.var_to_const['a']) == 1 and len(csp.var_to_const['b']) == 1


def test_ac_solver_classes():
    # exercise the ACSolver / ACSearchSolver classes directly (not just the wrappers)
    assert _complete_and_consistent(csp_crossword, ACSolver(csp_crossword).domain_splitting())
    solution = depth_first_tree_search(ACSearchSolver(csp_crossword))
    assert solution is not None and _complete_and_consistent(csp_crossword, solution.state)


def test_crossword():
    crossword = Crossword(crossword1, words1)
    assert _complete_and_consistent(crossword, ac_solver(crossword))


def test_crossword_large_grid_names():
    # on a 12x12 grid the cells (1, 11) and (11, 1) must be different variables
    puzzle = [['_'] * 12 for _ in range(12)]
    crossword = Crossword(puzzle, {'a' * 12})
    assert len(crossword.variables) == 144
    assert Crossword.cell(1, 11) != Crossword.cell(11, 1)


def test_kakuro():
    kakuro = Kakuro(kakuro2)
    assert _complete_and_consistent(kakuro, ac_solver(kakuro))


def test_different_values_constraint():
    assert different_values_constraint('A', 1, 'B', 2)
    assert not different_values_constraint('A', 1, 'B', 1)


def test_flatten():
    sequence = [[0, 1, 2], [4, 5]]
    assert flatten(sequence) == [0, 1, 2, 4, 5]


def test_sudoku():
    h = Sudoku(easy1)
    assert backtracking_search(h, select_unassigned_variable=mrv, inference=forward_checking) is not None
    g = Sudoku(harder1)
    assert backtracking_search(g, select_unassigned_variable=mrv, inference=forward_checking) is not None


def test_make_arc_consistent():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0], 'B': [3]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and (x + y) == 4

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()
    Xi = 'A'
    Xj = 'B'

    assert make_arc_consistent(Xi, Xj, csp) == []

    domains = {'A': [0], 'B': [4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and (x + y) == 4

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()
    Xi = 'A'
    Xj = 'B'

    assert make_arc_consistent(Xi, Xj, csp) == [0]

    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    assert make_arc_consistent(Xi, Xj, csp) == [0, 2, 4]


def test_assign_value():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and (x + y) == 4
    Xi = 'A'
    Xj = 'B'

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    assignment = {'A': 1}
    assert assign_value(Xi, Xj, csp, assignment) is None

    assignment = {'A': 2}
    assert assign_value(Xi, Xj, csp, assignment) == 2

    constraints = lambda X, x, Y, y: (x + y) == 4
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    csp.support_pruning()

    assignment = {'A': 1}
    assert assign_value(Xi, Xj, csp, assignment) == 3


def test_no_inference():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4, 5]}
    constraints = lambda X, x, Y, y: (x + y) < 8
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)

    var = 'B'
    value = 3
    assignment = {'A': 1}
    assert no_inference(csp, var, value, assignment, None)


def test_mac():
    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0], 'B': [0]}
    constraints = lambda X, x, Y, y: x % 2 == 0
    var = 'B'
    value = 0
    assignment = {'A': 0}

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    assert mac(csp, var, value, assignment, None)

    neighbors = parse_neighbors('A: B; B: ')
    domains = {'A': [0, 1, 2, 3, 4], 'B': [0, 1, 2, 3, 4]}
    constraints = lambda X, x, Y, y: x % 2 == 0 and (x + y) == 4 and y % 2 != 0
    var = 'B'
    value = 3
    assignment = {'A': 1}

    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    assert mac(csp, var, value, assignment, None) is False

    constraints = lambda X, x, Y, y: x % 2 != 0 and (x + y) == 6 and y % 2 != 0
    csp = CSP(variables=None, domains=domains, neighbors=neighbors, constraints=constraints)
    assert mac(csp, var, value, assignment, None) is True

    # a triangle cannot be colored with 2 colors: once A is red, B and C are both left
    # with green only, and MAC must see the wiped-out domain instead of searching on
    triangle = MapColoringCSP(list('RG'), 'A: B C; B: C')
    triangle.support_pruning()
    removals = triangle.suppose('A', 'R')
    assert mac(triangle, 'A', 'R', {'A': 'R'}, removals) is False
    assert backtracking_search(MapColoringCSP(list('RG'), 'A: B C; B: C'), inference=mac) is None


def test_queen_constraint():
    assert queen_constraint(0, 1, 0, 1)
    assert queen_constraint(2, 1, 4, 2)
    assert not queen_constraint(2, 1, 3, 2)


def test_zebra():
    z = Zebra()
    algorithm = min_conflicts
    #  would take very long
    ans = algorithm(z, max_steps=10000)
    assert ans is None or ans == {'Red': 3, 'Yellow': 1, 'Blue': 2, 'Green': 5, 'Ivory': 4, 'Dog': 4, 'Fox': 1,
                                  'Snails': 3, 'Horse': 2, 'Zebra': 5, 'OJ': 4, 'Tea': 2, 'Coffee': 5, 'Milk': 3,
                                  'Water': 1, 'Englishman': 3, 'Spaniard': 4, 'Norwegian': 1, 'Ukrainian': 2,
                                  'Japanese': 5, 'Kools': 1, 'Chesterfields': 2, 'Winston': 3, 'LuckyStrike': 4,
                                  'Parliaments': 5}

    #  restrict search space
    z.domains = {'Red': [3, 4], 'Yellow': [1, 2], 'Blue': [1, 2], 'Green': [4, 5], 'Ivory': [4, 5], 'Dog': [4, 5],
                 'Fox': [1, 2], 'Snails': [3], 'Horse': [2], 'Zebra': [5], 'OJ': [1, 2, 3, 4, 5],
                 'Tea': [1, 2, 3, 4, 5], 'Coffee': [1, 2, 3, 4, 5], 'Milk': [3], 'Water': [1, 2, 3, 4, 5],
                 'Englishman': [1, 2, 3, 4, 5], 'Spaniard': [1, 2, 3, 4, 5], 'Norwegian': [1],
                 'Ukrainian': [1, 2, 3, 4, 5], 'Japanese': [1, 2, 3, 4, 5], 'Kools': [1, 2, 3, 4, 5],
                 'Chesterfields': [1, 2, 3, 4, 5], 'Winston': [1, 2, 3, 4, 5], 'LuckyStrike': [1, 2, 3, 4, 5],
                 'Parliaments': [1, 2, 3, 4, 5]}
    ans = algorithm(z, max_steps=10000)
    assert ans == {'Red': 3, 'Yellow': 1, 'Blue': 2, 'Green': 5, 'Ivory': 4, 'Dog': 4, 'Fox': 1, 'Snails': 3,
                   'Horse': 2, 'Zebra': 5, 'OJ': 4, 'Tea': 2, 'Coffee': 5, 'Milk': 3, 'Water': 1, 'Englishman': 3,
                   'Spaniard': 4, 'Norwegian': 1, 'Ukrainian': 2, 'Japanese': 5, 'Kools': 1, 'Chesterfields': 2,
                   'Winston': 3, 'LuckyStrike': 4, 'Parliaments': 5}


def test_constraint_check_count():
    csp = MapColoringCSP(list('RGB'), 'SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ')
    # before solving, no assignments or checks have been made
    assert csp.nassigns == 0 and csp.nchecks == 0
    solution = backtracking_search(csp)
    assert solution is not None
    # solving performs both variable assignments and constraint (consistency) checks
    assert csp.nassigns > 0
    assert csp.nchecks > 0
    # every constraints() call is tallied
    before = csp.nchecks
    csp.constraints('WA', 'R', 'NT', 'G')
    assert csp.nchecks == before + 1


def test_record_csp():
    # recording does not change what the solvers return
    def australia():
        return MapColoringCSP(list('RGB'), 'SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ')
    for inference in (no_inference, forward_checking, mac):
        csp = australia()
        events = record_csp(csp)
        solution = backtracking_search(csp, inference=inference)
        assert solution == backtracking_search(australia(), inference=inference)
        assignment = {}
        for event in events:
            if event[0] == 'assign':
                assignment[event[1]] = event[2]
            elif event[0] == 'unassign':
                del assignment[event[1]]
        assert assignment == solution
    csp = australia()
    csp.support_pruning()
    events = record_csp(csp)
    consistent, _ = AC3(csp, removals=csp.suppose('WA', 'R') + csp.suppose('Q', 'G'))
    assert not consistent and events[:2] == [('suppose', 'WA', 'R'), ('suppose', 'Q', 'G')]
    assert all(event[0] == 'prune' for event in events[2:])
    assert [] in csp.curr_domains.values()


def test_isolated_region():
    # Tasmania has no neighbors but is still a variable of the map (Figure 6.1)
    assert 'T' in australia_csp.variables and australia_csp.neighbors['T'] == []
    csp = MapColoringCSP(list('RGB'), 'SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ')
    assert set(backtracking_search(csp)) == {'SA', 'WA', 'NT', 'Q', 'NSW', 'V', 'T'}


def test_constraints_compare_ints_by_value():
    assert all_diff_constraint(*range(1000))
    assert sum_constraint(1000)(500, 500)


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_csp_single_variable():
    csp = CSP(['X'], {'X': [1, 2]}, {'X': []}, lambda A, a, B, b: True)
    assert backtracking_search(csp) == {'X': 1}
    assert AC3(csp)[0]
    assert min_conflicts(csp) is not None
    assert tree_csp_solver(CSP(['X'], {'X': [1, 2]}, {'X': []}, lambda A, a, B, b: True)) == {'X': 1}


def test_csp_empty_domain():
    csp = CSP(['X', 'Y'], {'X': [], 'Y': [1]}, {'X': ['Y'], 'Y': ['X']}, different_values_constraint)
    assert backtracking_search(csp) is None
    assert backtracking_search(CSP(['X', 'Y'], {'X': [], 'Y': [1]}, {'X': ['Y'], 'Y': ['X']},
                                   different_values_constraint), inference=forward_checking) is None


def test_csp_without_solution():
    two_colors = MapColoringCSP(list('RG'), 'A: B C; B: C')
    assert backtracking_search(two_colors, select_unassigned_variable=mrv,
                               order_domain_values=lcv, inference=mac) is None
    assert min_conflicts(MapColoringCSP(list('RG'), 'A: B C; B: C'), max_steps=50) is None
    assert AC3(MapColoringCSP(list('R'), 'A: B'))[0] is False
    assert AC3b(MapColoringCSP(list('R'), 'A: B'))[0] is False
    assert AC4(MapColoringCSP(list('R'), 'A: B'))[0] is False


def test_csp_already_assigned_domains():
    # singleton domains that already satisfy every constraint
    csp = MapColoringCSP(list('RGB'), 'A: B; B: C')
    csp.domains = {'A': ['R'], 'B': ['G'], 'C': ['R']}
    assert backtracking_search(csp, inference=forward_checking) == {'A': 'R', 'B': 'G', 'C': 'R'}
    assert min_conflicts(csp, max_steps=1) == {'A': 'R', 'B': 'G', 'C': 'R'}
    # the loop of Figure 6.8 never runs, so there is no step at which to return it
    assert min_conflicts(csp, max_steps=0) is None


def test_nqueens_csp_small_boards():
    assert backtracking_search(NQueensCSP(1)) == {0: 0}
    assert backtracking_search(NQueensCSP(2)) is None
    assert backtracking_search(NQueensCSP(3)) is None


def test_nary_csp_without_solution():
    csp = NaryCSP({'A': {1, 2}, 'B': {1, 2}}, [Constraint(('A', 'B'), lambda a, b: a + b == 5)])
    assert ac_solver(csp) is None
    assert ac_search_solver(csp) is None


def test_arc_consistency_with_an_empty_domain_and_a_single_variable():
    # an empty domain empties its neighbor's: the CSP is inconsistent
    for ac in (AC3, AC3b, AC4):
        csp = MapColoringCSP(list('RG'), 'A: B')
        csp.domains = {'A': [], 'B': ['R', 'G']}
        assert ac(csp)[0] is False
        # a variable without neighbors has no arc to revise
        single = CSP(['X'], {'X': [1, 2]}, {'X': []}, lambda A, a, B, b: True)
        assert ac(single) == (True, 0) and single.curr_domains['X'] == [1, 2]
    csp = MapColoringCSP(list('RG'), 'A: B')
    csp.domains = {'A': [], 'B': ['R', 'G']}
    assert tree_csp_solver(csp) is None
    assert tree_csp_solver(MapColoringCSP(list('R'), 'A: B')) is None


def test_backtracking_search_without_variables():
    # the empty assignment is complete, hence a solution
    csp = CSP([], {}, {}, lambda A, a, B, b: True)
    assert csp.goal_test({})
    assert backtracking_search(csp) == {}


def test_inference_on_a_single_variable():
    for inference in (forward_checking, mac):
        csp = CSP(['X'], {'X': [1, 2]}, {'X': []}, lambda A, a, B, b: True)
        assert backtracking_search(csp, inference=inference) == {'X': 1}


def test_arc_heuristics_with_ties():
    # both arcs have second variables with domains of the same size: neither is dropped,
    # and the order does not change the result
    csp = MapColoringCSP(list('RG'), 'A: B')
    csp.support_pruning()
    queue = {('A', 'B'), ('B', 'A')}
    assert set(dom_j_up(csp, queue)) == queue == set(no_arc_heuristic(csp, set(queue)))
    for heuristic in (no_arc_heuristic, dom_j_up):
        csp = MapColoringCSP(list('RG'), 'A: B')
        assert AC3(csp, arc_heuristic=heuristic)[0] and csp.curr_domains == {'A': ['R', 'G'], 'B': ['R', 'G']}


def test_gac_heuristics_with_ties():
    # two constraints with scopes of the same size are both kept, in any order
    c1, c2 = Constraint(('A', 'B'), lambda a, b: a != b), Constraint(('B', 'C'), lambda b, c: b != c)
    to_do = {('A', c1), ('B', c2)}
    assert set(sat_up(to_do)) == to_do == set(no_heuristic(to_do))
    csp = NaryCSP({'A': {1, 2}, 'B': {1, 2}, 'C': {1, 2}}, [c1, c2])
    for heuristic in (no_heuristic, sat_up):
        assert ac_solver(csp, arc_heuristic=heuristic) in ({'A': 1, 'B': 2, 'C': 1}, {'A': 2, 'B': 1, 'C': 2})


def test_nary_csp_without_variables_with_one_and_with_an_empty_domain():
    for solver in (ac_solver, ac_search_solver):
        assert solver(NaryCSP({}, [])) == {}
        assert solver(NaryCSP({'A': {1, 2, 3}}, [Constraint(('A',), lambda a: a > 2)])) == {'A': 3}
        assert solver(NaryCSP({'A': set(), 'B': {1}}, [Constraint(('A', 'B'), lambda a, b: a != b)])) is None
    # singleton domains that satisfy the constraints need no split
    assert ac_solver(NaryCSP({'A': {1}, 'B': {2}}, [Constraint(('A', 'B'), lambda a, b: a != b)])) == {'A': 1, 'B': 2}
    assert ACSolver(NaryCSP({'A': {1}}, [])).domain_splitting() == {'A': 1}


def test_cryptarithmetic_without_solution():
    # A + B = A has no solution with B in 1..9
    csp = NaryCSP({'A': set(range(1, 10)), 'B': set(range(1, 10))},
                  [Constraint(('A', 'B'), all_diff_constraint), Constraint(('A', 'B'), lambda a, b: a + b == a)])
    assert ac_solver(csp) is None and ac_search_solver(csp) is None


def test_sudoku_already_solved_and_without_solution():
    solved = '483921657967345821251876493548132976729564138136798245372689514814253769695417382'
    sudoku = Sudoku(solved)
    assert backtracking_search(sudoku) == Sudoku(solved).infer_assignment()
    assert sudoku.nassigns == 81  # every cell is assigned once, with no backtracking
    assert AC3(Sudoku(solved))[0]
    # two 1s in the first row
    unsolvable = '11' + '.' * 79
    assert AC3(Sudoku(unsolvable))[0] is False
    assert backtracking_search(Sudoku(unsolvable), select_unassigned_variable=mrv,
                               inference=forward_checking) is None


def test_crossword_and_kakuro_without_solution_and_with_one_word_or_cell():
    assert ac_solver(Crossword([['_', '_']], {'abc'})) is None
    assert ac_solver(Crossword([['_', '_']], {'ab'})) == {'p0_0': 'a', 'p1_0': 'b'}
    # two distinct digits from 1 to 9 cannot sum to 2
    assert ac_solver(Kakuro([[['', 2], '_', '_']])) is None
    assert ac_solver(Kakuro([[['', 3], '_']])) == {'X0001': 3}


def test_arc_consistency_does_not_depend_on_the_hash_seed():
    # the arcs were queued in a set, so the checks counted changed with PYTHONHASHSEED
    import os
    import subprocess
    import sys
    code = ('from aima.csp import *; '
            'print([ac(MapColoringCSP(list("RGB"), "SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: "))[1] '
            'for ac in (AC3, AC3b, AC4)])')
    outputs = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                              env={**os.environ, 'PYTHONHASHSEED': seed}).stdout for seed in ('0', '1', '2', '3')}
    assert len(outputs) == 1 and outputs != {''}
