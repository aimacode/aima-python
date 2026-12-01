"""Tests for the exercises of chapter 19 (Knowledge in Learning)."""
import itertools

from aima.knowledge import FOILContainer
from aima.logic import canonical_clause, conjuncts, fol_resolution, fol_resolvents, fol_to_cnf, unify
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


def test_ch19_ex5():
    # 19-Knowledge-In-Learning/ex_5
    cases = [('P(A, B) | Q(z)', '~Q(w)', 'P(A, B)'),
             ('~P(x, y) | Q(x, y)', '~Q(u, v) | P(u, F(v))', '~P(x, y) | P(x, F(y))')]
    for c1, c2, c in cases:
        resolvents = fol_resolvents(expr(c1), expr(c2))
        assert canonical_clause(expr(c)) in {canonical_clause(r) for r in resolvents}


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
    # the tie of the second clause is broken in the order in which new_literals generates the
    # candidates, which does not depend on the hash seed: the clause is
    # Ancestor(x, y) <= Ancestor(x, z) & Ancestor(z, w) & Ancestor(u, y)
    names = {x: x, y: y}
    for a in [a for l in clauses[1][1] for a in l.args if a not in names]:
        names.setdefault(a, expr('zwu'[len(names) - 2]))
    body = [Expr(l.op, *[names[a] for a in l.args]) for l in clauses[1][1]]
    assert clauses[0] == [expr('Ancestor(x, y)'), [expr('Parent(x, y)')]]
    assert body == [expr('Ancestor(x, z)'), expr('Ancestor(z, w)'), expr('Ancestor(u, y)')]
