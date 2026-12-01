"""Tests for the exercises of chapter 10 (Classical Planning)."""
import itertools

from aima.logic import FolKB, associate, conjuncts, dpll_satisfiable, tt_entails
from aima.planning import (Action, ForwardPlan, Graph, GraphPlan, Linearize, PartialOrderPlanner,
                           PlanningProblem, air_cargo, have_cake_and_eat_cake_too, three_block_tower)
from aima.search import breadth_first_graph_search
from aima.utils import expr


def bfs_plan(problem):
    node = breadth_first_graph_search(ForwardPlan(problem))
    return None if node is None else node.solution()


def execute(problem, plan):
    """Apply the plan step by step (act checks every precondition) and return the states."""
    states = [set(problem.initial)]
    for action in plan:
        problem.act(expr(str(action)))
        states.append(set(problem.initial))
    return states


def robot_problem():
    return PlanningProblem(initial='At(Robot, R1) & At(O1, R1) & At(O2, R1) & EmptyHand',
                           goals='At(O1, R2) & At(O2, R2)',
                           actions=[Action('Go(x, y)', precond='At(Robot, x)',
                                           effect='At(Robot, y) & ~At(Robot, x)', domain='Room(x) & Room(y)'),
                                    Action('Pick(o, x)', precond='At(Robot, x) & At(o, x) & EmptyHand',
                                           effect='Holding(o) & ~At(o, x) & ~EmptyHand',
                                           domain='Obj(o) & Room(x)'),
                                    Action('Drop(o, x)', precond='At(Robot, x) & Holding(o)',
                                           effect='At(o, x) & ~Holding(o) & EmptyHand',
                                           domain='Obj(o) & Room(x)')],
                           domain='Room(R1) & Room(R2) & Obj(O1) & Obj(O2)')


def test_ch10_ex1():
    # 10-Classical-Planning/ex_1
    plan = bfs_plan(robot_problem())
    problem = robot_problem()
    for state in execute(problem, plan):
        assert sum(1 for f in state if f.op == 'Holding') <= 1
    assert problem.goal_test()
    assert len(plan) == 7
    # as in the community answer: one object at a time, so three trips
    assert sorted(a.name for a in plan) == ['Drop', 'Drop', 'Go', 'Go', 'Go', 'Pick', 'Pick']


def test_ch10_ex3():
    # 10-Classical-Planning/ex_3
    facts = [expr(s) for s in ['At(P1, JFK)', 'At(P2, SFO)', 'Plane(P1)', 'Plane(P2)',
                               'Airport(JFK)', 'Airport(SFO)']]
    fly = next(a for a in air_cargo().actions if a.name == 'Fly')
    kb = FolKB(facts)
    objects = ['P1', 'P2', 'JFK', 'SFO']
    applicable = {args for args in itertools.product(objects, repeat=3)
                  if fly.check_precond(kb, [expr(a) for a in args])}
    planes = {f.args[0] for f in facts if f.op == 'Plane'}
    airports = {f.args[0] for f in facts if f.op == 'Airport'}
    expected = {(str(f.args[0]), str(f.args[1]), str(to)) for f in facts if f.op == 'At'
                and f.args[0] in planes for to in airports if to != f.args[1]}
    assert {a for a in applicable if a[1] != a[2]} == expected
    # as in the community answer: two flights, and two more with from = to
    assert applicable == {('P1', 'JFK', 'SFO'), ('P2', 'SFO', 'JFK'), ('P1', 'JFK', 'JFK'), ('P2', 'SFO', 'SFO')}


def monkey_problem(goals='Have(Bananas)', extra=()):
    return PlanningProblem(
        initial='At(Monkey, A) & At(Bananas, B) & At(Box, C) & Height(Monkey, Low) & Height(Box, Low) & '
                'Height(Bananas, High) & Pushable(Box) & Climbable(Box) & OnFloor',
        goals=goals,
        actions=list(extra) + [Action('Go(x, y)', precond='At(Monkey, x) & OnFloor', effect='At(Monkey, y) & ~At(Monkey, x)',
                        domain='Place(x) & Place(y)'),
                 Action('Push(b, x, y)', precond='At(Monkey, x) & At(b, x) & Pushable(b) & OnFloor',
                        effect='At(b, y) & At(Monkey, y) & ~At(b, x) & ~At(Monkey, x)',
                        domain='Place(x) & Place(y)'),
                 Action('ClimbUp(b, x)', precond='At(Monkey, x) & At(b, x) & Climbable(b) & OnFloor',
                        effect='On(Monkey, b) & Height(Monkey, High) & ~Height(Monkey, Low) & ~OnFloor',
                        domain='Place(x)'),
                 Action('Grasp(o, x, h)', precond='At(Monkey, x) & At(o, x) & Height(Monkey, h) & Height(o, h)',
                        effect='Have(o)', domain='Place(x) & Level(h)')],
        domain='Place(A) & Place(B) & Place(C) & Level(Low) & Level(High)')


def test_ch10_ex4():
    # 10-Classical-Planning/ex_4
    plan = bfs_plan(monkey_problem())
    problem = monkey_problem()
    execute(problem, plan)
    assert problem.goal_test() and expr('Have(Bananas)') in problem.initial
    assert [a.name for a in plan] == ['Go', 'Push', 'ClimbUp', 'Grasp']
    # as in the community answer: grab the bananas and leave the box where it was
    climb_down = Action('ClimbDown(b)', precond='On(Monkey, b)',
                        effect='~On(Monkey, b) & ~Height(Monkey, High) & Height(Monkey, Low) & OnFloor',
                        domain='Climbable(b)')
    plan = bfs_plan(monkey_problem('Have(Bananas) & At(Box, C)', [climb_down]))
    assert list(map(str, plan)) == ['Go(A, C)', 'Push(Box, C, B)', 'ClimbUp(Box, B)', 'Grasp(Bananas, B, High)',
                                    'ClimbDown(Box)', 'Push(Box, B, C)']


def shakey_problem():
    return PlanningProblem(
        initial='At(Shakey, L1) & At(Box2, L1) & In(L1, R1) & In(D12, R1) & In(D12, R2) & In(L2, R2) & '
                'Box(Box2) & OnFloor',
        goals='At(Box2, L2)',
        actions=[Action('Go(x, y, r)', precond='At(Shakey, x) & In(x, r) & In(y, r) & OnFloor',
                        effect='At(Shakey, y) & ~At(Shakey, x)', domain='Loc(x) & Loc(y) & Room(r)'),
                 Action('Push(b, x, y, r)',
                        precond='At(Shakey, x) & At(b, x) & Box(b) & In(x, r) & In(y, r) & OnFloor',
                        effect='At(b, y) & At(Shakey, y) & ~At(b, x) & ~At(Shakey, x)',
                        domain='Loc(x) & Loc(y) & Room(r)')],
        domain='Loc(L1) & Loc(D12) & Loc(L2) & Room(R1) & Room(R2)')


def test_ch10_ex5():
    # 10-Classical-Planning/ex_5
    plan = bfs_plan(shakey_problem())
    problem = shakey_problem()
    execute(problem, plan)
    assert problem.goal_test()
    assert [a.name for a in plan] == ['Push', 'Push']
    assert [str(a) for a in plan] == ['Push(Box2, L1, D12, R1)', 'Push(Box2, D12, L2, R2)']  # as in the community answer


def test_ch10_ex8():
    # 10-Classical-Planning/ex_8
    for plan in (bfs_plan(three_block_tower()), Linearize(three_block_tower()).execute()):
        problem = three_block_tower()
        execute(problem, plan)
        assert problem.goal_test()
    pop = PartialOrderPlanner(three_block_tower())
    pop.execute(display=False)
    problem = three_block_tower()
    levels = list(reversed(list(pop.toposort(pop.convert(pop.constraints)))))
    execute(problem, [a for level in levels for a in level if a.name not in ('Start', 'Finish')])
    assert problem.goal_test()
    # a noninterleaved planner: plan for one subgoal, then for the other
    for first, second in [('On(A, B)', 'On(B, C)'), ('On(B, C)', 'On(A, B)')]:
        problem = three_block_tower()
        for goal in (first, second):
            sub = PlanningProblem(initial=associate('&', problem.initial), goals=goal, actions=problem.actions)
            execute(problem, bfs_plan(sub))
        assert expr(second) in problem.initial and expr(first) not in problem.initial
    # as in the community answer: the three-step plan, and the subplans of the noninterleaved planner
    assert [str(a) for a in bfs_plan(three_block_tower())] == ['MoveToTable(C, A)', 'Move(B, Table, C)',
                                                              'Move(A, Table, B)']
    subplans = {}
    for first, second in [('On(A, B)', 'On(B, C)'), ('On(B, C)', 'On(A, B)')]:
        problem, subplans[first] = three_block_tower(), []
        for goal in (first, second):
            sub = PlanningProblem(initial=associate('&', problem.initial), goals=goal, actions=problem.actions)
            plan = bfs_plan(sub)
            subplans[first].append([str(a) for a in plan])
            execute(problem, plan)
    assert subplans == {'On(A, B)': [['MoveToTable(C, A)', 'Move(A, Table, B)'],
                                     ['MoveToTable(A, B)', 'Move(B, Table, C)']],
                        'On(B, C)': [['Move(B, Table, C)'],
                                     ['MoveToTable(B, C)', 'MoveToTable(C, A)', 'Move(A, Table, B)']]}


def test_ch10_ex10():
    # 10-Classical-Planning/ex_10
    graph = Graph(air_cargo())
    assert set(graph.levels[0].current_state) == set(air_cargo().initial)
    for _ in range(2):
        graph.expand_graph()
    for previous, level in zip(graph.levels, graph.levels[1:]):
        assert set(previous.current_state) <= set(level.current_state)
    for level in graph.levels:
        for pair in level.state_mutexes:
            assert len(set(pair)) == 2 and set(pair) <= set(level.current_state)
    # a literal and its negation are mutex (inconsistent support), as are At(C1, SFO)
    # and In(C1, P1), whose only supports are the persistence of the one and Load
    assert {expr('At(C1, SFO)'), expr('NotAt(C1, SFO)')} in [set(m) for m in graph.levels[1].state_mutexes]
    assert {expr('At(C1, SFO)'), expr('In(C1, P1)')} in [set(m) for m in graph.levels[1].state_mutexes]
    # as in the community answer: literals per level, actions per level (besides the
    # persistence actions), the 16 mutexes of S1, and the goal first in S3
    assert [len(level.current_state) for level in graph.levels] == [10, 18, 24]
    assert [len([a for a in level.current_action_links if not str(a).startswith('P')])
             for level in graph.levels[:2]] == [4, 10]
    assert len({frozenset(m) for m in graph.levels[1].state_mutexes}) == 16
    assert not any(expr(g) in graph.levels[2].current_state for g in ('At(C1, JFK)', 'At(C2, SFO)'))
    graph.expand_graph()
    assert all(expr(g) in graph.levels[3].current_state for g in ('At(C1, JFK)', 'At(C2, SFO)'))


def test_ch10_ex11():
    # 10-Classical-Planning/ex_11
    problem = have_cake_and_eat_cake_too()
    graph = Graph(problem)
    for _ in range(4):  # the graph of this problem levels off after one level
        graph.expand_graph()
    assert set(graph.levels[-1].current_state) == set(graph.levels[-2].current_state)
    final = set(graph.levels[-1].current_state)
    # every reachable literal appears in the final level, at a level no later than its optimal plan
    search = ForwardPlan(problem)
    start = frozenset(problem.initial)
    reached, frontier = {start: 0}, [start]
    while frontier:
        state = frontier.pop(0)
        for action in search.actions(associate('&', sorted(state, key=str))):
            child = frozenset(conjuncts(search.result(associate('&', sorted(state, key=str)), action)))
            if child not in reached:
                reached[child] = reached[state] + 1
                frontier.append(child)
    cost = {}
    for state, depth in reached.items():
        for literal in state:
            cost[literal] = min(cost.get(literal, depth), depth)
    for literal, depth in cost.items():
        assert literal in final
        level = next(i for i, l in enumerate(graph.levels) if literal in l.current_state)
        assert level <= depth
    # as in the community answer
    assert final == {expr('Have(Cake)'), expr('Eaten(Cake)'), expr('NotHave(Cake)')}
    assert cost[expr('Eaten(Cake)')] == 1


def test_ch10_ex16():
    # 10-Classical-Planning/ex_16
    axioms = ('(HaveArrow1 <=> (HaveArrow0 & ~Shoot0)) & '
              '(WumpusAlive1 <=> (WumpusAlive0 & ~(Shoot0 & HaveArrow0)))')
    illegal = '%s & ~HaveArrow0 & Shoot0 & WumpusAlive0' % axioms
    assert tt_entails(expr(illegal), expr('~HaveArrow1 & WumpusAlive1'))
    # as in the community answer: with the arrow the same axioms kill the wumpus
    assert tt_entails(expr('%s & HaveArrow0 & Shoot0 & WumpusAlive0' % axioms), expr('~HaveArrow1 & ~WumpusAlive1'))


def sat_plan_disjunctive(transitions, init, goal, t_max):
    """One SAT call: states S_s_t and actions A_a_t, with the goal holding at some step."""
    states, actions = sorted(transitions), sorted({a for d in transitions.values() for a in d})

    def s(x, t):
        return 'S_%s_%d' % (x, t)

    def a(x, t):
        return 'A_%s_%d' % (x, t)

    clauses = [s(init, 0)] + ['~' + s(x, 0) for x in states if x != init]
    for t in range(t_max):
        clauses.append('(%s)' % ' | '.join(a(x, t) for x in actions))
        clauses += ['(~%s | ~%s)' % (a(x, t), a(y, t)) for x, y in itertools.combinations(actions, 2)]
        for x in states:
            for act in actions:
                if act in transitions[x]:
                    clauses.append('(~%s | ~%s | %s)' % (s(x, t), a(act, t), s(transitions[x][act], t + 1)))
                else:
                    clauses.append('(~%s | ~%s)' % (s(x, t), a(act, t)))
        clauses += ['(~%s | ~%s)' % (s(x, t + 1), s(y, t + 1)) for x, y in itertools.combinations(states, 2)]
    clauses.append('(%s)' % ' | '.join(s(goal, t) for t in range(t_max + 1)))
    model = dpll_satisfiable(expr(' & '.join(clauses)))
    if not model:
        return None
    return [next(x for x in actions if model.get(expr(a(x, t)), False)) for t in range(t_max)]


def test_ch10_ex18():
    # 10-Classical-Planning/ex_18
    transitions = {'A': {'Left': 'A', 'Right': 'B'}, 'B': {'Left': 'A', 'Right': 'C'},
                   'C': {'Left': 'B', 'Right': 'C'}}
    plan = sat_plan_disjunctive(transitions, 'A', 'C', 4)
    visited, state = ['A'], 'A'
    for action in plan:
        state = transitions[state][action]
        visited.append(state)
    assert 'C' in visited
    assert sat_plan_disjunctive(transitions, 'A', 'C', 1) is None
    # as in the community answer: the model may go on after the goal (which state it ends
    # in depends on the model DPLL finds), and with T_max = 2 the plan is Right, Right
    assert sat_plan_disjunctive(transitions, 'A', 'C', 2) == ['Right', 'Right']
