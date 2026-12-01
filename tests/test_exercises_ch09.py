"""Tests for the exercises of chapter 9 (Inference in First-Order Logic)."""
import itertools
import math
import re

import pytest

from aima.logic import (FolKB, associate, canonical_clause, conjuncts, crime_kb, d, demodulate, disjuncts,
                        fol_bc_ask, fol_factors, fol_fc_ask, fol_resolution, fol_resolvents,
                        fol_to_cnf, negate_literal, standardize_variables, subst, subsumes, unify)
from aima.utils import Expr, expr


def full_subst(theta, x):
    y = subst(theta, x)
    while y != x:
        x, y = y, subst(theta, y)
    return y


def check_unifiers(pairs):
    for a, b, unifiable in pairs:
        theta = unify(expr(a), expr(b), {})
        assert (theta is not None) == unifiable
        if theta is not None:
            assert full_subst(theta, expr(a)) == full_subst(theta, expr(b))


def test_ch09_ex4():
    # 9-Inference-In-First-Order-Logic/ex_4
    check_unifiers([('P(A, B, B)', 'P(x, y, z)', True), ('Q(y, G(A, B))', 'Q(G(x, x), y)', False),
                    ('Older(Father(y), y)', 'Older(Father(x), John)', True),
                    ('Knows(Father(y), y)', 'Knows(x, x)', False)])
    # as in the community answer
    assert unify(expr('P(A, B, B)'), expr('P(x, y, z)'), {}) == {expr('x'): expr('A'), expr('y'): expr('B'),
                                                                expr('z'): expr('B')}
    theta = unify(expr('Older(Father(y), y)'), expr('Older(Father(x), John)'), {})
    assert {v: full_subst(theta, v) for v in theta} == {expr('x'): expr('John'), expr('y'): expr('John')}


def test_ch09_ex5():
    # 9-Inference-In-First-Order-Logic/ex_5
    check_unifiers([('P(A, A, B)', 'P(x, y, z)', True), ('Q(y, G(A, B))', 'Q(G(x, x), y)', False),
                    ('Older(Father(y), y)', 'Older(Father(x), Jerry)', True),
                    ('Knows(Father(y), y)', 'Knows(x, x)', False)])
    # as in the community answer: the most general unifiers
    for a, b, mgu in [('P(A, A, B)', 'P(x, y, z)', {'x': 'A', 'y': 'A', 'z': 'B'}),
                      ('Older(Father(y), y)', 'Older(Father(x), Jerry)', {'x': 'Jerry', 'y': 'Jerry'})]:
        theta = unify(expr(a), expr(b), {})
        assert {str(v): str(full_subst(theta, t)) for v, t in theta.items()} == mgu


def generalizations(term, fresh):
    """Every term obtained from `term` by replacing some subterms with new variables."""
    options = [Expr('v%d' % next(fresh))]
    if isinstance(term, Expr) and term.args:
        options += [Expr(term.op, *args) for args in itertools.product(
            *[generalizations(a, fresh) for a in term.args])]
    elif isinstance(term, Expr):
        options.append(term)
    return options


def test_ch09_ex6():
    # 9-Inference-In-First-Order-Logic/ex_6
    base = expr('Employs(Mother(John), Father(Richard))')
    fresh = itertools.count()
    lattice = [Expr(base.op, *args) for args in itertools.product(
        *[generalizations(a, fresh) for a in base.args])]
    assert len(lattice) == 9
    for node in lattice:
        assert unify(node, base, {}) is not None
        assert subsumes(node, base)
    for parent, child in itertools.permutations(lattice, 2):
        if subsumes(parent, child) and not subsumes(child, parent):
            assert unify(parent, child, {}) is not None
    top = [n for n in lattice if all(subsumes(n, m) for m in lattice)]
    assert len(top) == 1 and all(not a.args for a in top[0].args)
    # as in the community answer: the lattice of Employs(IBM, y) has four nodes, and the
    # query Employs(x, Father(x)) unifies only with the second sentence
    ibm = [expr(s) for s in ['Employs(x, y)', 'Employs(IBM, y)', 'Employs(x, x)', 'Employs(IBM, IBM)']]
    assert all(unify(node, expr('Employs(IBM, y)'), {}) is not None for node in ibm)
    query = expr('Employs(x, Father(x))')
    assert unify(query, base, {}) is None
    theta = unify(query, expr('Employs(IBM, y)'), {})
    assert {str(v): str(full_subst(theta, t)) for v, t in theta.items()} == {'x': 'IBM', 'y': 'Father(IBM)'}


HORSES = ['Horse(Bluebeard)', 'Parent(Bluebeard, Charlie)',
          'Horse(x) ==> Mammal(x)', 'Cow(x) ==> Mammal(x)', 'Pig(x) ==> Mammal(x)',
          '(Offspring(x, y) & Horse(y)) ==> Horse(x)',
          'Offspring(x, y) ==> Parent(y, x)', 'Parent(x, y) ==> Offspring(y, x)',
          'Mammal(x) ==> Parent(G(x), x)']  # G is the Skolem function of "has a parent"


def test_ch09_ex7():
    # 9-Inference-In-First-Order-Logic/ex_7
    for query in ('Mammal(Bluebeard)', 'Horse(Charlie)'):
        assert next(fol_fc_ask(FolKB([expr(s) for s in HORSES]), expr(query))) == {}


def test_ch09_ex8():
    # 9-Inference-In-First-Order-Logic/ex_8
    assert unify(expr('P(x, F(x))'), expr('P(q, q)'), {}) is None
    clauses = conjuncts(fol_to_cnf('ForAll(x, Exists(y, P(x, y)))'))
    assert len(clauses) == 1 and clauses[0].args[1].args == (clauses[0].args[0],)
    assert not fol_resolution(clauses, expr('P(q, q)'), max_clauses=200)
    # a wrong Skolem constant instead of a function of x lets the conclusion through
    assert fol_resolution([expr('P(x, Sk0)')], expr('P(q, q)'))


def test_ch09_ex9():
    # 9-Inference-In-First-Order-Logic/ex_9
    def kb():
        return FolKB(map(expr, ['P(F(x)) ==> P(x)', 'Q(x) ==> P(F(x))', 'P(A)', 'Q(B)']))

    forward = kb()
    assert next(fol_fc_ask(forward, expr('P(B)'))) == {}
    assert list(fol_fc_ask(forward, expr('Q(A)'))) == []
    assert expr('Q(A)') not in forward.clauses
    # as in the community answer: FC stops with these facts
    assert {c for c in forward.clauses if c.op != '==>'} == set(map(expr, ['P(A)', 'Q(B)', 'P(F(B))', 'P(B)']))
    # depth-first backward chaining keeps rewriting P(B) into P(F(B)), P(F(F(B))), ...
    class Bounded(FolKB):
        goals = []

        def fetch_rules_for_goal(self, goal):
            self.goals.append(goal)
            if len(self.goals) > 50:
                raise OverflowError
            return self.clauses

    with pytest.raises(OverflowError):
        next(fol_bc_ask(Bounded(kb().clauses), expr('P(B)')))
    assert Bounded.goals[3] == expr('P(F(F(F(B))))')


def leq_axioms(a, b, c, d):
    return [expr(s) for s in ['Leq(%s, %s)' % (a, b), 'Leq(%s, %s)' % (c, d), 'Leq(x, x)',
                              'Leq(x, Plus(x, N0))', 'Leq(Plus(x, N0), x)', 'Leq(Plus(x, y), Plus(y, x))',
                              '~Leq(w, y) | ~Leq(x, z) | Leq(Plus(w, x), Plus(y, z))',
                              '~Leq(x, y) | ~Leq(y, z) | Leq(x, z)']]


def test_ch09_ex11():
    # 9-Inference-In-First-Order-Logic/ex_11
    assert fol_resolution(leq_axioms('N0', 'N3', 'N7', 'N9'), expr('Leq(N7, Plus(N3, N9))'), max_clauses=20000)


def test_ch09_ex12():
    # 9-Inference-In-First-Order-Logic/ex_12
    assert fol_resolution(leq_axioms('N0', 'N4', 'N5', 'N9'), expr('Leq(N5, Plus(N4, N9))'), max_clauses=20000)
    # as in the community answer: the three forward-chaining steps
    steps = [('(Leq(w, y) & Leq(x, z)) ==> Leq(Plus(w, x), Plus(y, z))',
              ['Leq(N0, N4)', 'Leq(N5, N9)'], 'Leq(Plus(N0, N5), Plus(N4, N9))'),
             ('(Leq(x, y) & Leq(y, z)) ==> Leq(x, z)',
              ['Leq(N5, Plus(N5, N0))', 'Leq(Plus(N5, N0), Plus(N0, N5))'], 'Leq(N5, Plus(N0, N5))'),
             ('(Leq(x, y) & Leq(y, z)) ==> Leq(x, z)',
              ['Leq(N5, Plus(N0, N5))', 'Leq(Plus(N0, N5), Plus(N4, N9))'], 'Leq(N5, Plus(N4, N9))')]
    for rule, premises, conclusion in steps:
        rule = expr(rule)
        theta = unify(rule.args[0], associate('&', [expr(p) for p in premises]), {})
        assert full_subst(theta, rule.args[1]) == expr(conclusion)
    # the premises of the second step are instances of axioms 4 and 6
    assert unify(expr('Leq(x, Plus(x, N0))'), expr('Leq(N5, Plus(N5, N0))'), {}) is not None
    assert unify(expr('Leq(Plus(x, y), Plus(y, x))'), expr('Leq(Plus(N5, N0), Plus(N0, N5))'), {}) is not None


def test_ch09_ex13():
    # 9-Inference-In-First-Order-Logic/ex_13
    clauses = [expr(s) for s in [
        'Father(F, Me)', 'Male(Me)', 'Male(Man)', 'Father(G, Man)', 'Son(G, F)',
        # brothers and sisters have I none: every son of my father is me
        '~Son(s, F) | Equal(s, Me)',
        # the son of x is a male child of x
        '~Father(x, y) | ~Male(y) | Son(y, x)']]
    assert fol_resolution(clauses, expr('Son(Man, Me)'), equality=True)


def test_ch09_ex16():
    # 9-Inference-In-First-Order-Logic/ex_16
    found = [full_subst(theta, expr('h'))
             for theta in itertools.islice(fol_bc_ask(FolKB([expr(s) for s in HORSES]), expr('Horse(h)')), 2)]
    assert found == [expr('Bluebeard'), expr('Charlie')]
    for horse in found:
        assert next(fol_fc_ask(FolKB([expr(s) for s in HORSES]), expr('Horse')(horse))) == {}
    # as in the community answer: forward chaining finds exactly these two
    assert [full_subst(t, expr('h')) for t in fol_fc_ask(FolKB([expr(s) for s in HORSES]), expr('Horse(h)'))] == found


def test_ch09_ex17():
    # 9-Inference-In-First-Order-Logic/ex_17
    theta = next(fol_bc_ask(crime_kb, expr('Criminal(x)')))
    assert full_subst(theta, expr('x')) == expr('West')
    kb = FolKB(list(crime_kb.clauses))
    assert {full_subst(t, expr('x')) for t in fol_fc_ask(kb, expr('Criminal(x)'))} == {expr('West')}
    # as in the community answer: the nonempty values of goals, in order
    import aima.logic as logic
    log, original = [], logic.fol_bc_and

    def recorded(kb, goals, theta):
        if theta is not None and goals:
            log.append([re.sub(r'v_\d+', '_', str(full_subst(theta, g))) for g in goals])
        yield from original(kb, goals, theta)

    logic.fol_bc_and = recorded
    try:
        next(fol_bc_ask(crime_kb, expr('Criminal(x)')))
    finally:
        logic.fol_bc_and = original
    assert log == [['American(x)', 'Weapon(_)', 'Sells(x, _, _)', 'Hostile(_)'],
                   ['Weapon(_)', 'Sells(West, _, _)', 'Hostile(_)'], ['Missile(_)'],
                   ['Sells(West, M1, _)', 'Hostile(_)'], ['Missile(M1)', 'Owns(Nono, M1)'],
                   ['Owns(Nono, M1)'], ['Hostile(Nono)'], ['Enemy(Nono, America)']]


MEMBER = ['P(x, Cons(x, y))', 'P(x, z) ==> P(x, Cons(y, z))']


def as_list(items):
    out = expr('Nil')
    for item in reversed(items):
        out = expr('Cons')(item, out)
    return out


def member_answers(element, items):
    kb = FolKB([expr(s) for s in MEMBER])
    query = expr('P')(element, as_list(items))
    return [full_subst(theta, expr('a')) for theta in fol_bc_ask(kb, query)]


def test_ch09_ex18():
    # 9-Inference-In-First-Order-Logic/ex_18
    # as in the community answer: the solutions in order, and none for the empty list
    assert member_answers(expr('a'), []) == []
    assert member_answers(expr('a'), [2, 1, 3]) == [2, 1, 3]
    assert member_answers(2, [1, expr('a'), 3]) == [2]


def test_ch09_ex19():
    # 9-Inference-In-First-Order-Logic/ex_19
    # as in the community answer: the solutions in order, and none for the empty list
    assert member_answers(expr('a'), []) == []
    assert member_answers(expr('a'), [1, 2, 3]) == [1, 2, 3]
    assert member_answers(2, [1, expr('a'), 3]) == [2]


def test_ch09_ex20():
    # 9-Inference-In-First-Order-Logic/ex_20
    rules = ['Select(x, Cons(x, t), t)', 'Select(x, t, r) ==> Select(x, Cons(h, t), Cons(h, r))',
             'Perm(Nil, Nil)', '(Select(h, l, r) & Perm(r, t)) ==> Perm(l, Cons(h, t))',
             'Sorted(Nil)', 'Sorted(Cons(x, Nil))',
             '(Leq(x, y) & Sorted(Cons(y, t))) ==> Sorted(Cons(x, Cons(y, t)))',
             '(Perm(l, m) & Sorted(m)) ==> Sort(l, m)']
    facts = ['Leq(%d, %d)' % (a, b) for a in range(1, 5) for b in range(a, 5)]
    kb = FolKB([expr(s) for s in facts + rules])
    for items in ([3, 1, 2], [4, 2, 2, 1], [1], []):
        theta = next(fol_bc_ask(kb, expr('Sort')(as_list(items), expr('m'))))
        assert full_subst(theta, expr('m')) == as_list(sorted(items))


def evaluate(e, x):
    if isinstance(e, (int, float)):
        return e
    if not e.args:
        return x
    values = [evaluate(a, x) for a in e.args]
    if e.op == 'log':
        return math.log(values[0])
    if e.op == '-' and len(values) == 1:
        return -values[0]
    a, b = values
    return {'+': a + b, '-': a - b, '*': a * b, '/': a / b, '**': a ** b}[e.op]


def test_ch09_ex21():
    # 9-Inference-In-First-Order-Logic/ex_21
    x = expr('x')
    # as in the community answer
    assert d(x * x - x, x) == 2 * x - 1
    assert d(x ** 3 + 2 * x, x) == 3 * x ** 2 + 2
    assert d(x ** x, x) == x * x ** (x - 1) + x ** x * Expr('log')(x)
    assert d(Expr('log')(x * x), x) == (2 * x) / x ** 2
    for f in [x * x - x, x ** 3 + 2 * x, (x + 1) / (x * x), Expr('log')(x * x), x ** x,
              x - (-x), (x * 2) / (-(x * 2)), x ** 2 / x]:
        derivative = d(f, x)
        for point in (0.7, 1.3, 2.5):
            h = 1e-6
            numeric = (evaluate(f, point + h) - evaluate(f, point - h)) / (2 * h)
            assert math.isclose(evaluate(derivative, point), numeric, rel_tol=1e-4, abs_tol=1e-6)
        for point in (0.7, 2.5):
            assert math.isclose(evaluate(f, point), evaluate(f, point))
    assert demodulate(expr('Equal(Plus(x, Zero), x)'), expr('P(Plus(Plus(A, Zero), Zero))')) == expr('P(A)')


def test_ch09_ex22():
    # 9-Inference-In-First-Order-Logic/ex_22
    edges = [('S', 'A'), ('S', 'B'), ('A', 'C'), ('B', 'C'), ('C', 'G'), ('A', 'D')]
    kb = FolKB([expr('Successor(%s, %s)' % e) for e in edges] +
               [expr('Goal(G)'), expr('Goal(x) ==> Solve(x, Cons(x, Nil))'),
                expr('(Successor(x, y) & Solve(y, p)) ==> Solve(x, Cons(x, p))')])
    path = full_subst(next(fol_bc_ask(kb, expr('Solve(S, p)'))), expr('p'))
    states = []
    while path != expr('Nil'):
        states.append(str(path.args[0]))
        path = path.args[1]
    assert states[0] == 'S' and states[-1] == 'G'
    assert all(step in edges for step in zip(states, states[1:]))
    assert states == ['S', 'A', 'C', 'G']  # as in the community answer


def bounded_forward_chaining(query, iterations):
    """Forward chaining over Ancestor(Mother(x), x) and the transitivity rule, adding at
    each iteration every consequence of the sentences known before it. Returns the
    answer substitution, or None when the bound is reached first."""
    known = [expr('Ancestor(Mother(x), x)')]
    for _ in range(iterations + 1):
        for sentence in known:
            theta = unify(standardize_variables(sentence), query, {})
            if theta is not None:
                return theta
        seen = {canonical_clause(s) for s in known}
        new = []
        for a, b in itertools.product(known, repeat=2):
            a, b = standardize_variables(a), standardize_variables(b)
            theta = unify(a.args[1], b.args[0], {})
            if theta is not None:
                c = full_subst(theta, expr('Ancestor')(a.args[0], b.args[1]))
                if canonical_clause(c) not in seen:
                    seen.add(canonical_clause(c))
                    new.append(c)
        known += new
    return None


def test_ch09_ex23():
    # 9-Inference-In-First-Order-Logic/ex_23
    theta = bounded_forward_chaining(expr('Ancestor(Mother(y), John)'), 3)
    assert full_subst(theta, expr('y')) == expr('John')
    assert bounded_forward_chaining(expr('Ancestor(Mother(John), Mother(Mother(John)))'), 3) is None
    # as in the community answer: (1) at once, (2) and (3) after one iteration, (3) with y unbound
    assert bounded_forward_chaining(expr('Ancestor(Mother(y), John)'), 0) is not None
    query = expr('Ancestor(Mother(Mother(y)), John)')
    assert bounded_forward_chaining(query, 0) is None
    assert full_subst(bounded_forward_chaining(query, 1), expr('y')) == expr('John')
    query = expr('Ancestor(Mother(Mother(Mother(y))), Mother(y))')
    assert bounded_forward_chaining(query, 0) is None
    assert full_subst(bounded_forward_chaining(query, 1), expr('y')) == expr('y')


def refute(clauses):
    """Derive the empty clause from the given clauses, using the last one as the
    negated query of the set-of-support strategy."""
    last = clauses[-1]
    query = associate('&', [negate_literal(l) for l in disjuncts(last)])
    return fol_resolution(clauses[:-1], query, max_clauses=2000)


def test_ch09_ex24():
    # 9-Inference-In-First-Order-Logic/ex_24
    clauses = conjuncts(fol_to_cnf('Exists(p, ForAll(q, S(p, q) <=> ~S(q, q)))'))
    assert len(clauses) == 2
    # as in the community answer: S(P, q) | S(q, q) and ~S(P, q) | ~S(q, q), with P the Skolem constant
    skolem = clauses[0].args[0].args[0]
    assert {canonical_clause(c) for c in clauses} == {
        canonical_clause(expr('S')(skolem, expr('q')) | expr('S(q, q)')),
        canonical_clause(~expr('S')(skolem, expr('q')) | expr('~S(q, q)'))}
    assert refute(clauses)


def test_ch09_ex26():
    # 9-Inference-In-First-Order-Logic/ex_26
    resolvents = fol_resolvents(expr('P(x) | Q(x)'), expr('~P(A) | ~Q(B)'))
    assert len({canonical_clause(r) for r in resolvents}) == 2
    # as in the community answer
    resolvents = fol_resolvents(expr('P(x) | Q(x)'), expr('~P(A) | ~P(B)'))
    assert {canonical_clause(r) for r in resolvents} == {canonical_clause(expr('Q(A) | ~P(B)')),
                                                         canonical_clause(expr('Q(B) | ~P(A)'))}


def head_inference(kind):
    premise = fol_to_cnf('ForAll(x, %s(x) ==> Animal(x))' % kind)
    negated = fol_to_cnf('~ForAll(h, Exists(x, %s(x) & HeadOf(h, x)) ==> '
                         'Exists(y, Animal(y) & HeadOf(h, y)))' % kind)
    clauses = conjuncts(premise) + conjuncts(negated)
    clauses.sort(key=lambda c: len(disjuncts(c)))
    return refute(clauses)


def head_clauses(kind):
    premise = fol_to_cnf('ForAll(x, %s(x) ==> Animal(x))' % kind)
    negated = fol_to_cnf('~ForAll(h, Exists(x, %s(x) & HeadOf(h, x)) ==> '
                         'Exists(y, Animal(y) & HeadOf(h, y)))' % kind)
    rename = lambda c: re.sub(r'Sk\d+', 'Sk', re.sub(r'v_\d+', 'v', str(c)))
    return sorted(rename(c) for c in conjuncts(premise) + conjuncts(negated))


def test_ch09_ex27():
    # 9-Inference-In-First-Order-Logic/ex_27
    assert head_inference('Horse')
    # as in the community answer: one clause for the premise, three for the negated conclusion
    assert head_clauses('Horse') == ['(Animal(v) | ~Horse(v))', '(~Animal(v) | ~HeadOf(Sk, v))',
                                     'HeadOf(Sk, Sk)', 'Horse(Sk)']


def test_ch09_ex28():
    # 9-Inference-In-First-Order-Logic/ex_28
    assert head_inference('Sheep')
    # as in the community answer
    assert head_clauses('Sheep') == ['(Animal(v) | ~Sheep(v))', '(~Animal(v) | ~HeadOf(Sk, v))',
                                     'HeadOf(Sk, Sk)', 'Sheep(Sk)']


def test_ch09_ex29():
    # 9-Inference-In-First-Order-Logic/ex_29
    a, b = 'ForAll(x, Exists(y, Geq(x, y)))', 'Exists(y, ForAll(x, Geq(x, y)))'
    assert refute(conjuncts(fol_to_cnf(b)) + conjuncts(fol_to_cnf('~' + a)))
    assert not refute(conjuncts(fol_to_cnf(a)) + conjuncts(fol_to_cnf('~' + b)))
    # as in the community answer: one step with {x/X, y/Y} in (f), the occurs check in (g)
    assert unify(expr('Geq(x, Y)'), expr('Geq(X, y)'), {}) == {expr('x'): expr('X'), expr('y'): expr('Y')}
    assert unify(expr('Geq(x, F(x))'), expr('Geq(G(y), y)'), {}) is None


def sat_clause(clauses, n):
    """The single definite clause of the community answer for a 3-SAT problem over X1..Xn."""
    body = ['Not(x{0}, n{0})'.format(i) for i in range(1, n + 1)]
    lit = lambda l: ('x{}' if l > 0 else 'n{}').format(abs(l))
    body += ['Or({}, {}, {})'.format(*map(lit, c)) for c in clauses]
    return expr(' & '.join(body) + ' ==> Satisfiable')


def test_ch09_ex10():
    # 9-Inference-In-First-Order-Logic/ex_10
    # as in the community answer: one definite clause and 9 ground facts encode any 3-SAT problem
    facts = [expr('Not(T, F)'), expr('Not(F, T)')]
    facts += [expr('Or({}, {}, {})'.format(*v)) for v in itertools.product('TF', repeat=3) if v != ('F', 'F', 'F')]
    assert len(facts) == 9
    satisfiable = [(1, 2, -3), (-1, 2, 3), (-2, -3, 1), (-1, -2, -3)]
    answer = next(fol_bc_ask(FolKB(facts + [sat_clause(satisfiable, 3)]), expr('Satisfiable')), None)
    assert answer is not None
    all_signs = [tuple(s * i for s, i in zip(signs, (1, 2, 3))) for signs in itertools.product((1, -1), repeat=3)]
    assert next(fol_bc_ask(FolKB(facts + [sat_clause(all_signs, 3)]), expr('Satisfiable')), None) is None
