"""Tests for the exercises of chapter 8 (First-Order Logic)."""
import itertools
import math

from aima.logic import FolKB, fol_bc_ask, fol_fc_ask, subst
from aima.utils import expr

PARENTS = [('George', 'Elizabeth'), ('Mum', 'Elizabeth'), ('George', 'Margaret'), ('Mum', 'Margaret'),
           ('Spencer', 'Diana'), ('Kydd', 'Diana'),
           ('Elizabeth', 'Charles'), ('Philip', 'Charles'), ('Elizabeth', 'Anne'), ('Philip', 'Anne'),
           ('Elizabeth', 'Andrew'), ('Philip', 'Andrew'), ('Elizabeth', 'Edward'), ('Philip', 'Edward'),
           ('Diana', 'William'), ('Charles', 'William'), ('Diana', 'Harry'), ('Charles', 'Harry'),
           ('Anne', 'Peter'), ('Mark', 'Peter'), ('Anne', 'Zara'), ('Mark', 'Zara'),
           ('Andrew', 'Beatrice'), ('Sarah', 'Beatrice'), ('Andrew', 'Eugenie'), ('Sarah', 'Eugenie'),
           ('Edward', 'Louise'), ('Sophie', 'Louise'), ('Edward', 'James'), ('Sophie', 'James')]
RULES = ['(Parent(g, p) & Parent(p, c)) ==> Grandchild(c, g)',
         '(Parent(x, a) & Grandchild(c, a)) ==> Greatgrandparent(x, c)',
         'Parent(x, y) ==> Ancestor(x, y)',
         '(Parent(x, y) & Ancestor(y, z)) ==> Ancestor(x, z)']


def family_kb(rules):
    return FolKB([expr('Parent(%s, %s)' % p) for p in PARENTS] + [expr(RULES[r]) for r in rules])


def answers(generator, var):
    return {subst(theta, expr(var)) for theta in generator}


def test_ch08_ex6():
    # 8-First-Order-Logic/ex_6
    def formula(D, c, p, f):
        return D ** c * math.prod(2 ** (p[k] * D ** k) * (D + 1) ** (f[k] * D ** k) for k in p)

    def enumerate_models(D, c, p, f):
        objects = range(D)
        count = 0
        constants = itertools.product(objects, repeat=c)
        relations = [list(itertools.product([True, False], repeat=D ** k))
                     for k in p for _ in range(p[k])]
        functions = [list(itertools.product(list(objects) + [None], repeat=D ** k))
                     for k in f for _ in range(f[k])]
        for _ in itertools.product(constants, *relations, *functions):
            count += 1
        return count

    for D, c, p, f in [(2, 1, {1: 1}, {1: 1}), (2, 2, {1: 1, 2: 1}, {1: 0, 2: 0}),
                       (3, 1, {1: 1}, {1: 1}), (2, 0, {1: 0, 2: 1}, {1: 1, 2: 0})]:
        assert enumerate_models(D, c, p, f) == formula(D, c, p, f)  # as in the community answer


def test_ch08_ex17():
    # 8-First-Order-Logic/ex_17
    # forward chaining saturates the KB, so each query gets only the rules it needs
    # as in the community answer
    expected = {'Grandchild(c, Elizabeth)': ([0], {'William', 'Harry', 'Peter', 'Zara', 'Beatrice', 'Eugenie',
                                                   'Louise', 'James'}),
                'Greatgrandparent(c, Zara)': ([0, 1], {'George', 'Mum'}),
                'Ancestor(c, Eugenie)': ([2, 3], {'Andrew', 'Sarah', 'Elizabeth', 'Philip', 'George', 'Mum'})}
    for query, (rules, names) in expected.items():
        backward = answers(fol_bc_ask(family_kb(range(len(RULES))), expr(query)), 'c')
        forward = answers(fol_fc_ask(family_kb(rules), expr(query)), 'c')
        assert backward == forward == {expr(n) for n in names}


def test_ch08_ex18():
    # 8-First-Order-Logic/ex_18
    # the counter-model of the community answer, restricted to a finite slice:
    # naturals ('n', k) and extra numbers ('a', k), all NatNum
    N = 12

    def S(x):
        return (x[0], x[1] + 1)

    def plus(x, y):
        if x[0] == 'a':
            return x
        for _ in range(x[1]):
            y = S(y)
        return y

    domain = [(kind, k) for kind in 'na' for k in range(N)]
    zero = ('n', 0)
    assert all(S(x) != zero for x in domain)
    assert all(S(x) != S(y) for x in domain for y in domain if x != y)
    assert all(plus(zero, m) == m for m in domain)
    assert all(plus(S(m), n) == S(plus(m, n)) for m in domain for n in domain)
    one, a0 = ('n', 1), ('a', 0)
    assert plus(a0, one) == a0 and plus(one, a0) == ('a', 1)  # as in the community answer


GATES = (['And(%d, %d, %d)' % (a, b, a & b) for a in (0, 1) for b in (0, 1)] +
         ['Or(%d, %d, %d)' % (a, b, a | b) for a in (0, 1) for b in (0, 1)] +
         ['Xor(%d, %d, %d)' % (a, b, a ^ b) for a in (0, 1) for b in (0, 1)])
FULL_ADDER = ('(Xor(a, b, x1) & Xor(x1, c, s) & And(a, b, a1) & And(x1, c, a2) & Or(a2, a1, co))'
              ' ==> FullAdder(a, b, c, s, co)')


def bits(n, width):
    return [(n >> i) & 1 for i in range(width)]  # least significant bit first


def test_ch08_ex33():
    # 8-First-Order-Logic/ex_33
    # n-bit addition over lists of bits, least significant first
    kb = FolKB([expr(g) for g in GATES] + [expr(FULL_ADDER), expr('Add(Nil, Nil, c, Cons(c, Nil))'),
                                           expr('(FullAdder(a, b, c, s, c1) & Add(x, y, c1, z))'
                                                ' ==> Add(Cons(a, x), Cons(b, y), c, Cons(s, z))')])

    def as_list(values):
        out = expr('Nil')
        for v in reversed(values):
            out = expr('Cons')(v, out)
        return out

    # every pair of 4-bit numbers, and the carry-in on the pairs that overflow most
    cases = [(a, b, 0) for a in range(16) for b in range(16)] + [(15, b, 1) for b in range(16)]
    for a, b, c in cases:
        query = expr('Add')(as_list(bits(a, 4)), as_list(bits(b, 4)), c, expr('z'))
        theta = next(fol_bc_ask(kb, query))
        result = subst(theta, expr('z'))
        while subst(theta, result) != result:
            result = subst(theta, result)
        assert result == as_list(bits(a + b + c, 5))
    # as in the community answer: 11 + 6 = 17
    theta = next(fol_bc_ask(kb, expr('Add')(as_list([1, 1, 0, 1]), as_list([0, 1, 1, 0]), 0, expr('z'))))
    result = subst(theta, expr('z'))
    while subst(theta, result) != result:
        result = subst(theta, result)
    assert result == as_list([1, 0, 0, 0, 1])


def test_ch08_ex34():
    # 8-First-Order-Logic/ex_34
    adder4 = ('(FullAdder(a0, b0, 0, s0, c1) & FullAdder(a1, b1, c1, s1, c2) & '
              'FullAdder(a2, b2, c2, s2, c3) & FullAdder(a3, b3, c3, s3, s4))'
              ' ==> Adder4(a3, a2, a1, a0, b3, b2, b1, b0, s4, s3, s2, s1, s0)')
    kb = FolKB([expr(g) for g in GATES] + [expr(FULL_ADDER), expr(adder4)])
    for a, b, c in itertools.product((0, 1), repeat=3):
        theta = next(fol_bc_ask(kb, expr('FullAdder(%d, %d, %d, s, co)' % (a, b, c))))
        assert 2 * subst(theta, expr('co')) + subst(theta, expr('s')) == a + b + c
    outputs = expr('s4, s3, s2, s1, s0')
    for a, b in itertools.product(range(16), repeat=2):
        query = expr('Adder4')(*bits(a, 4)[::-1], *bits(b, 4)[::-1], *outputs)
        theta = next(fol_bc_ask(kb, query))
        assert [subst(theta, o) for o in outputs] == bits(a + b, 5)[::-1]


def test_ch08_ex13():
    # 8-First-Order-Logic/ex_13
    # as in the community answer: the one-directional sentence (b) gives understanding both ways,
    # and with mutual understanding leading to friendship and transitivity, friendship propagates
    kb = FolKB([expr('SpeaksLanguage(x, l) & SpeaksLanguage(y, l) ==> Understands(x, y)'),
                expr('Understands(x, y) & Understands(y, x) ==> Friend(x, y)'),
                expr('Friend(x, y) & Friend(y, z) ==> Friend(x, z)'),
                expr('SpeaksLanguage(Ann, Italian)'), expr('SpeaksLanguage(Bob, Italian)'),
                expr('SpeaksLanguage(Bob, Greek)'), expr('SpeaksLanguage(Cid, Greek)')])
    assert next(fol_fc_ask(kb, expr('Understands(Bob, Ann)')), None) is not None
    assert next(fol_fc_ask(kb, expr('Understands(Ann, Bob)')), None) is not None
    assert next(fol_fc_ask(kb, expr('Friend(Ann, Cid)')), None) is not None
    assert next(fol_fc_ask(kb, expr('Understands(Ann, Cid)')), None) is None
