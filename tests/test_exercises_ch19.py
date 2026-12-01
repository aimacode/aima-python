"""Tests for the exercises of chapter 19 (Knowledge in Learning)."""
import itertools
import math

from aima.knowledge import FOILContainer
from aima.logic import canonical_clause, conjuncts, disjuncts, fol_resolution, fol_resolvents, fol_to_cnf, unify
from aima.utils import Expr, expr


def test_ch19_ex1():
    # 19-Knowledge-In-Learning/ex_1
    determination = ('ForAll(x, ForAll(y, ForAll(n, ForAll(l, (Nationality(x, n) & Nationality(y, n) & '
                     'Language(x, l)) ==> Language(y, l)))))')
    clauses = conjuncts(fol_to_cnf(determination)) + [expr('Nationality(Fernando, Brazil)'),
                                                      expr('Nationality(Other, Brazil)'),
                                                      expr('Language(Other, Portuguese)')]
    assert fol_resolution(clauses, expr('Language(Fernando, Portuguese)'))
    assert not fol_resolution(clauses, expr('Language(Fernando, Spanish)'), max_clauses=200)
    # as in the community answer: Fernando speaks Portuguese, S is the Skolem constant of the
    # negated conclusion, and the refutation takes four binary resolution steps
    clauses = conjuncts(fol_to_cnf(determination)) + [expr('Nationality(Fernando, Brazil)'),
                                                      expr('Language(Fernando, Portuguese)'),
                                                      expr('Nationality(S, Brazil)')]
    assert fol_resolution(clauses, expr('Language(S, Portuguese)'))
    assert not fol_resolution(clauses, expr('Language(S, Spanish)'), max_clauses=200)
    step = fol_resolvents(expr('~Language(S, Portuguese)'), clauses[0])
    assert [canonical_clause(c) for c in step] == [
        canonical_clause(expr('~Nationality(x, n) | ~Nationality(S, n) | ~Language(x, Portuguese)'))]
    step = fol_resolvents(step[0], expr('Nationality(S, Brazil)'))
    second = canonical_clause(expr('~Nationality(x, Brazil) | ~Language(x, Portuguese)'))
    assert second in map(canonical_clause, step)
    step = fol_resolvents(expr('~Nationality(x, Brazil) | ~Language(x, Portuguese)'),
                          expr('Nationality(Fernando, Brazil)'))
    assert step == [expr('~Language(Fernando, Portuguese)')]
    assert fol_resolvents(step[0], expr('Language(Fernando, Portuguese)')) == [False]


def test_ch19_ex5():
    # 19-Knowledge-In-Learning/ex_5
    cases = [('P(A, B) | Q(z)', '~Q(w)', 'P(A, B)'),
             ('~P(x, y) | Q(x, y)', '~Q(u, v) | P(u, F(v))', '~P(x, y) | P(x, F(y))')]
    for c1, c2, c in cases:
        resolvents = fol_resolvents(expr(c1), expr(c2))
        assert canonical_clause(expr(c)) in {canonical_clause(r) for r in resolvents}
    # as in the community answer
    # a. no C2 exists for C1 = P(x, y) => Q(x, y): a literal of C1 always survives
    for c2 in ('P(A, B)', '~Q(A, B)', '~Q(u, v) | P(u, v)', 'Q(A, B) | P(A, B)', 'P(u, v) | ~Q(u, v)'):
        for r in fol_resolvents(expr('~P(x, y) | Q(x, y)'), expr(c2)):
            assert r is not False and canonical_clause(r) != canonical_clause(expr('P(A, B)'))
            assert any(l.op == 'Q' or (l.op == '~' and l.args[0].op == 'P') for l in disjuncts(r))
    # with the implication reversed, C2 = Q(A, B) works; b. and c.: one example of each kind
    cases = [('~Q(x, y) | P(x, y)', 'Q(A, B)', 'P(A, B)'),
             ('~Q(z) | P(A, B)', 'Q(w)', 'P(A, B)'),
             ('P(A, B) | Q(z)', '~Q(w)', 'P(A, B)'),
             ('~Q(z) | P(A, B)', 'Q(w) | P(A, B)', 'P(A, B)'),
             ('~P(x, y) | Q(x, y)', '~Q(u, v) | P(u, F(v))', '~P(x, y) | P(x, F(y))'),
             ('~P(x, y) | Q(x, F(y))', '~Q(u, v) | P(u, v)', '~P(x, y) | P(x, F(y))'),
             ('~P(x, y) | ~Q(z) | P(x, F(y))', 'Q(w)', '~P(x, y) | P(x, F(y))')]
    for c1, c2, c in cases:
        assert canonical_clause(expr(c)) in {canonical_clause(r) for r in fol_resolvents(expr(c1), expr(c2))}


def test_ch19_ex7():
    # 19-Knowledge-In-Learning/ex_7
    head = expr('T(a, b, c, d, e)')
    kb = FOILContainer([expr('P(A, B)')])
    generated = list(kb.new_literals([head, []]))
    # count the literals P(u, v) up to renaming of the new variables: each argument is one
    # of the 5 old variables or a new one, and at least one argument is old
    distinct = {tuple(arg if arg in 'abcde' else 'new' for arg in args)
                for args in itertools.product('abcdeN', repeat=2) if set(args) != {'N'}}
    assert len(generated) == len(distinct) == 35
    assert all(any(v in 'abcde' for v in map(str, l.args)) for l in generated)
    # as in the community answer: sum over k < r of C(r, k) n^(r-k) B_k, with B_k the Bell numbers
    bell = [1, 1, 2, 5]

    def count(n, r):
        return sum(math.comb(r, k) * n ** (r - k) * bell[k] for k in range(r))

    assert count(5, 2) == 35 and count(5, 3) == 230

    def up_to_renaming(literal):
        names = {}
        return tuple(str(a) if str(a) in 'abcde' else names.setdefault(str(a), len(names)) for a in literal.args)

    ternary = list(FOILContainer([expr('R(A, B, C)')]).new_literals([head, []]))
    assert len(ternary) == count(5, 3)  # one literal for each renaming of the new variables
    assert len({up_to_renaming(l) for l in ternary}) == count(5, 3)


PARENTS = [('Elizabeth', 'Anne'), ('Elizabeth', 'Andrew'), ('Philip', 'Anne'), ('Philip', 'Andrew'),
           ('Anne', 'Peter'), ('Anne', 'Zara'), ('Mark', 'Peter'), ('Mark', 'Zara'),
           ('Andrew', 'Beatrice'), ('Andrew', 'Eugenie'), ('Sarah', 'Beatrice'), ('Sarah', 'Eugenie')]


def derived(clauses, facts):
    """Least fixpoint of the learned definite clauses over the ground facts."""
    facts = set(facts)
    while True:
        new = set()
        for head, body in clauses:
            bindings = [{}]
            for literal in body:
                bindings = [theta2 for theta in bindings for fact in facts
                            for theta2 in [unify(literal, fact, dict(theta))] if theta2 is not None]
            for theta in bindings:
                new.add(Expr(head.op, *[theta.get(a, a) for a in head.args]))
        if new <= facts:
            return facts
        facts |= new


def test_ch19_ex8():
    # 19-Knowledge-In-Learning/ex_8
    people = sorted({p for pair in PARENTS for p in pair})
    children = {}
    for a, b in PARENTS:
        children.setdefault(a, set()).add(b)

    def descendants(a):
        return set().union(*[{c} | descendants(c) for c in children.get(a, ())])

    x, y = expr('x'), expr('y')
    positive = [{x: expr(a), y: expr(b)} for a in people for b in sorted(descendants(a))]
    negative = [{x: expr(a), y: expr(b)} for a in people for b in people if b not in descendants(a)]
    facts = [expr('Parent(%s, %s)' % p) for p in PARENTS]
    clauses = FOILContainer(list(facts)).foil([positive, negative], expr('Ancestor(x, y)'))
    closure = derived(clauses, facts)
    for e in positive:
        assert expr('Ancestor')(e[x], e[y]) in closure
    for e in negative:
        assert expr('Ancestor')(e[x], e[y]) not in closure
    # as in the community answer: 20 positive and 80 negative pairs, Parent(x, y) first
    # (gain 27.86); in the second clause four literals tie at 7.00, and after Parent(x, z)
    # the gain prefers Parent(z, w) (25.36) to Parent(z, y) (20.68)
    assert (len(people), len(positive), len(negative)) == (10, 20, 80)
    assert clauses[0] == [expr('Ancestor(x, y)'), [expr('Parent(x, y)')]]
    kb = FOILContainer(list(facts))
    z, w = expr('z'), expr('w')
    assert math.isclose(kb.gain(expr('Parent(x, y)'), (positive, negative)), 12 * -math.log2(0.2))
    assert math.isclose(kb.gain(expr('Parent(x, z)'), (positive, negative)), 14.7393, rel_tol=1e-4)
    for a in positive:
        if expr('Parent')(a[x], a[y]) in facts:
            kb.tell(expr('Ancestor')(a[x], a[y]))
    grand = [e for e in positive if expr('Parent')(e[x], e[y]) not in facts]
    for literal in ('Parent(x, z)', 'Parent(z, y)', 'Ancestor(x, z)', 'Ancestor(z, y)'):
        assert math.isclose(kb.gain(expr(literal), (grand, negative)), 6.9963, rel_tol=1e-4)
    extended = [sum([list(kb.extend_example(e, expr('Parent(x, z)'))) for e in examples], [])
                for examples in (grand, negative)]
    assert math.isclose(kb.gain(expr('Parent(z, y)'), extended), 8 * math.log2(6))
    assert math.isclose(kb.gain(expr('Parent(z, w)'), extended), 16 * (math.log2(6) - 1))
    # the tie of the second clause is broken in the order in which new_literals generates the
    # candidates, which does not depend on the hash seed: the clause is
    # Ancestor(x, y) <= Ancestor(x, z) & Ancestor(z, w) & Ancestor(u, y)
    names = {x: x, y: y}
    for a in [a for l in clauses[1][1] for a in l.args if a not in names]:
        names.setdefault(a, expr('zwu'[len(names) - 2]))
    body = [Expr(l.op, *[names[a] for a in l.args]) for l in clauses[1][1]]
    assert body == [expr('Ancestor(x, z)'), expr('Ancestor(z, w)'), expr('Ancestor(u, y)')]
