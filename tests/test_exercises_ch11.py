"""Tests for the exercises of chapter 11 (Planning and Acting in the Real World)."""
import itertools

from aima.logic import pl_true, tt_entails
from aima.planning import (Action, AngelicHLA, AngelicNode, ForwardPlan, PlanningProblem,
                           RealWorldPlanningProblem, blocks_world)
from aima.search import Problem, and_or_graph_search, breadth_first_graph_search
from aima.utils import expr


def apply(state, step):
    """Apply a ground STRIPS step (pre, add, delete) to a set of fluents, or None."""
    pre, add, delete = step
    if not pre <= state:
        return None
    return (state - delete) | add


def summarise(steps):
    """Preconditions and effects of a sequence of STRIPS steps taken as one action:
    a precondition is needed unless an earlier step of the sequence provides it."""
    pre, add, delete = set(), set(), set()
    for p, a, d in steps:
        pre |= p - add
        add, delete = (add - d) | a, (delete - a) | d
    return pre, add, delete


def test_ch11_ex3():
    # 11-Planning-And-Acting-In-The-Real-World/ex_3
    steps = [({'AtHome', 'HaveCar'}, {'AtParking'}, {'AtHome'}),
             ({'AtParking'}, {'AtSFO'}, {'AtParking'}),
             ({'AtSFO', 'HaveCash'}, {'HaveTicket'}, {'HaveCash'})]
    hla = summarise(steps)
    # as in the community answer: Pre collects the preconditions no earlier step supplies, Eff the net effect
    assert hla == ({'AtHome', 'HaveCar', 'HaveCash'}, {'AtSFO', 'HaveTicket'}, {'AtHome', 'AtParking', 'HaveCash'})
    fluents = sorted({f for step in steps for part in step for f in part})
    for r in range(len(fluents) + 1):
        for state in map(set, itertools.combinations(fluents, r)):
            primitive = state
            for step in steps:
                primitive = None if primitive is None else apply(primitive, step)
            assert apply(state, hla) == primitive


def test_ch11_ex5():
    # 11-Planning-And-Acting-In-The-Real-World/ex_5
    optimistic = AngelicHLA('Go(Home, SFO)', precond='At(Home)', effect='$+At(SFO) & $-At(Home)')
    pessimistic = AngelicHLA('Go(Home, SFO)', precond='At(Home)', effect='$+At(SFO) & ~At(Home)')
    problem = RealWorldPlanningProblem('At(Home) & Have(Cash)', 'At(SFO)', [])
    plan = AngelicNode(problem.initial, None, [optimistic], [pessimistic])
    opt = RealWorldPlanningProblem.reach_opt(problem.initial, plan)
    pes = RealWorldPlanningProblem.reach_pes(problem.initial, plan)
    for step in opt:
        assert {frozenset(s) for s in pes[step]} <= {frozenset(s) for s in opt[step]}
    assert problem.intersects_goal(opt)
    # as in the community answer: 4 optimistic and 2 pessimistic states after the HLA,
    # and the pessimistic set contains a goal state
    assert (len(opt[1]), len(pes[1])) == (4, 2)
    assert problem.intersects_goal(pes)


def assignment_problem(temporary=True):
    variables = ['X', 'Y'] + (['T'] if temporary else [])
    return PlanningProblem(initial='Value(X, A) & Value(Y, B)' + (' & Value(T, C)' if temporary else ''),
                           goals='Value(X, B) & Value(Y, A)',
                           actions=[Action('Assign(v, w, a, b)', precond='Value(v, a) & Value(w, b)',
                                           effect='Value(v, b) & ~Value(v, a)',
                                           domain='Var(v) & Var(w) & Val(a) & Val(b)')],
                           domain=' & '.join(['Var(%s)' % v for v in variables] + ['Val(A)', 'Val(B)', 'Val(C)']))


def test_ch11_ex7():
    # 11-Planning-And-Acting-In-The-Real-World/ex_7
    plan = breadth_first_graph_search(ForwardPlan(assignment_problem())).solution()
    assert len(plan) == 3
    problem = assignment_problem()
    for action in plan:
        problem.act(expr(str(action)))
    assert problem.goal_test()
    # as in the community answer: no plan with only the two variables, and T = X; X = Y; Y = T works
    assert breadth_first_graph_search(ForwardPlan(assignment_problem(temporary=False))) is None
    problem = assignment_problem()
    for action in ['Assign(T, X, C, A)', 'Assign(X, Y, A, B)', 'Assign(Y, T, B, A)']:
        problem.act(expr(action))
    assert problem.goal_test()


def move_with_conditional_effects(state, blocks):
    """Successors of a blocks-world state under the single schema Move(b, x, y), whose
    effect Clear(x) holds when x is not the table and ~Clear(y) when y is not."""
    for b, x, y in itertools.product(blocks, blocks + ['Table'], blocks + ['Table']):
        if len({b, x, y}) == 3 and ('On', b, x) in state and ('Clear', b) in state and \
                (y == 'Table' or ('Clear', y) in state):
            new = (state - {('On', b, x)}) | {('On', b, y)}
            if x != 'Table':
                new |= {('Clear', x)}
            if y != 'Table':
                new -= {('Clear', y)}
            yield 'Move(%s, %s, %s)' % (b, x, y), frozenset(new)


def conditional_plan_length(initial, goal, blocks):
    frontier, seen = [(frozenset(initial), 0)], {frozenset(initial)}
    while frontier:
        state, depth = frontier.pop(0)
        if goal <= state:
            return depth
        for _, child in move_with_conditional_effects(state, blocks):
            if child not in seen:
                seen.add(child)
                frontier.append((child, depth + 1))


def test_ch11_ex10():
    # 11-Planning-And-Acting-In-The-Real-World/ex_10
    problems = [('On(C, A) & On(A, Table) & On(B, Table) & Clear(C) & Clear(B)', 'On(A, B) & On(B, C)', 'ABC'),
                ('On(A, B) & On(B, Table) & Clear(A)', 'On(B, A)', 'AB')]
    lengths = []
    for initial, goal, blocks in problems:
        blocks = list(blocks)
        two_schemas = breadth_first_graph_search(ForwardPlan(blocks_world(initial, goal, blocks))).solution()
        as_set = {(f.op,) + tuple(map(str, f.args)) for f in blocks_world(initial, goal, blocks).initial
                  if f.op in ('On', 'Clear')}
        goal_set = {(f.op,) + tuple(map(str, f.args)) for f in blocks_world(initial, goal, blocks).goals}
        assert conditional_plan_length(as_set, goal_set, blocks) == len(two_schemas)
        lengths.append(len(two_schemas))
    assert lengths == [3, 2]  # as in the community answer


# Medication problem: a world is (dehydrated, disease, side_effect)

def drink(world):
    return False, world[1], world[2]


def medicate(world):
    return world[0], False, world[2] or world[0]


def cured(belief):
    return all(not any(w) for w in belief)


def test_ch11_ex14():
    # 11-Planning-And-Acting-In-The-Real-World/ex_14
    belief = {(True, False, False), (False, True, False)}
    for plan in ([drink, medicate],):
        worlds = belief
        for action in plan:
            worlds = {action(w) for w in worlds}
        assert cured(worlds)
    # medicating first gives the dehydrated patient the side effect
    assert not cured({drink(medicate(w)) for w in belief})
    # as in the community answer: Drink gives the two worlds (~Dehydrated, ~Disease) and (~Dehydrated, Disease),
    # and neither action alone cures
    assert {drink(w) for w in belief} == {(False, False, False), (False, True, False)}
    assert not cured({drink(w) for w in belief}) and not cured({medicate(w) for w in belief})


class MedicationWithTest(Problem):
    """States are belief states (frozensets of worlds); Test splits them by the culture."""

    def actions(self, belief):
        return ['Test', 'Medicate', 'Drink']

    def result(self, belief, action):
        if action == 'Test':
            return [b for b in (frozenset(w for w in belief if w[1]), frozenset(w for w in belief if not w[1])) if b]
        return [frozenset((drink if action == 'Drink' else medicate)(w) for w in belief)]

    def goal_test(self, belief):
        return cured(belief)


def test_ch11_ex15():
    # 11-Planning-And-Acting-In-The-Real-World/ex_15
    start = frozenset({(True, False, False), (False, True, False)})
    plan = and_or_graph_search(MedicationWithTest(start))
    assert plan[0] == 'Test'

    def run(belief, plan, used):
        """The actions used along each branch of the conditional plan."""
        if cured(belief):
            return [used]
        action, branches = plan
        return [leaf for b in MedicationWithTest(start).result(belief, action)
                for leaf in run(b, branches[b], used + [action])]

    disease, dehydration = run(start, plan, [])
    assert 'Medicate' in disease and 'Medicate' not in dehydration
    # as in the community answer: Test, then Medicate or Drink
    assert (disease, dehydration) == (['Test', 'Medicate'], ['Test', 'Drink'])


def test_ch11_ex9():
    # 11-Planning-And-Acting-In-The-Real-World/ex_9
    # as in the community answer: Flip (when L: ~L, when ~L: L) maps a 1-CNF belief state to a 1-CNF one,
    # with L negated if it is known and the belief state unchanged if it is not
    flip = '(L1 <=> ~L0) & (M1 <=> M0)'

    def possible_after(belief):
        """The assignments to L1, M1 consistent with the belief state at time 0 and the action."""
        kb = expr(flip + ' & ' + belief)
        return {(l, m) for l, m in itertools.product((True, False), repeat=2)
                if not tt_entails(kb, expr('~({}L1 & {}M1)'.format('' if l else '~', '' if m else '~')))}

    for belief, after in [('L0 & M0', '~L1 & M1'), ('~L0 & M0', 'L1 & M1'), ('M0', 'M1'), ('~M0', '~M1')]:
        expected = {(l, m) for l, m in itertools.product((True, False), repeat=2)
                    if pl_true(expr(after), {expr('L1'): l, expr('M1'): m})}
        assert possible_after(belief) == expected
