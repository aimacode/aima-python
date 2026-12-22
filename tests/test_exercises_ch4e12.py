"""Tests for the exercises new in the 4th edition, chapter 12 (Quantifying Uncertainty)."""
import itertools
import math
import random
from fractions import Fraction

from aima.probability import (BayesNet, DiscreteBayesNet, JointProbDist, elimination_ask,
                              enumerate_joint, enumerate_joint_ask, enumeration_ask,
                              is_independent)

T, F = True, False


def joint(variables, table):
    P = JointProbDist(variables)
    for values, p in table.items():
        P[values] = p
    return P


def random_joint(variables, rng, scopes=None):
    """A joint over Boolean variables, the normalized product of a random positive factor
    for each scope (one scope with all the variables, i.e., a generic joint, by default)."""
    scopes = scopes or [variables]
    factors = [{v: rng.uniform(0.1, 1) for v in itertools.product([T, F], repeat=len(s))}
               for s in scopes]
    table = {}
    for values in itertools.product([T, F], repeat=len(variables)):
        event = dict(zip(variables, values))
        table[values] = math.prod(f[tuple(event[v] for v in s)] for f, s in zip(factors, scopes))
    total = sum(table.values())
    return joint(variables, {k: v / total for k, v in table.items()})


def random_net_joint(spec, rng):
    """The joint of a BayesNet with the given (variable, parents) and random CPTs."""
    net = BayesNet([(X, parents, {v: rng.uniform(0.1, 0.9)
                                  for v in itertools.product([T, F], repeat=len(parents.split()))})
                    for X, parents in spec])
    return joint(net.variables, {tuple(e[v] for v in net.variables):
                                 math.prod(n.p(e[n.variable], e) for n in net.nodes)
                                 for e in events(net.variables)})


def prob(P, event):
    """P(event) for a partial event, by summing out the other variables."""
    return enumerate_joint([v for v in P.variables if v not in event], dict(event), P)


def cond(P, event, given):
    return prob(P, {**event, **given}) / prob(P, given)


def events(variables):
    return [dict(zip(variables, values))
            for values in itertools.product([T, F], repeat=len(variables))]


def holds(P, lhs, rhs):
    """Whether lhs(e) = rhs(e) for every complete event e of P."""
    return all(math.isclose(lhs(e), rhs(e), rel_tol=1e-9) for e in events(P.variables))


def independent_given(P, X, Y, Z):
    """Whether X and Y are independent given every value of the variables in Z, by
    is_independent on the slices of the joint."""
    for z in events(Z):
        S = JointProbDist([X, Y])
        for x, y in itertools.product([T, F], repeat=2):
            S[x, y] = cond(P, {X: x, Y: y}, z)
        if not is_independent([X, Y], S):
            return False
    return True


# ex_4 ________________________________________________________________________

def test_ch4e12_ex4():
    # 4e/12/UXYI
    found = []
    for k in range(21):
        a = Fraction(k, 100)
        b = Fraction(1, 5) - a  # the table sums to 1
        P = joint(['X', 'Y'], {(T, T): Fraction(3, 5), (T, F): Fraction(1, 5),
                               (F, T): a, (F, F): b})
        if is_independent(['X', 'Y'], P, tol=0):
            found.append(P)
    assert len(found) == 1
    P = found[0]
    assert sum(P.prob.values()) == 1
    assert enumerate_joint_ask('X', {'Y': T}, P)[T] == enumerate_joint_ask('X', {}, P)[T]


# ex_5 ________________________________________________________________________

def test_ch4e12_ex5():
    # 4e/12/UXYS
    given = {(1, 1): Fraction(1, 4), (1, 2): Fraction(1, 16), (2, 1): Fraction(1, 6),
             (2, 2): Fraction(1, 24)}
    x3 = Fraction(1, 6)
    ratio = given[1, 1] / given[2, 1]  # P(X=1) / P(X=2)
    x2 = (1 - x3) / (ratio + 1)
    PX = {1: ratio * x2, 2: x2, 3: x3}
    PY = {1: given[1, 1] / PX[1], 2: given[1, 2] / PX[1]}
    PY[3] = 1 - PY[1] - PY[2]
    # as in the authors' answer
    assert PX == {1: Fraction(1, 2), 2: Fraction(1, 3), 3: Fraction(1, 6)}
    assert PY == {1: Fraction(1, 2), 2: Fraction(1, 8), 3: Fraction(3, 8)}
    P = joint(['X', 'Y'], {(x, y): PX[x] * PY[y] for x in PX for y in PY})
    assert all(P[k] == v for k, v in given.items())
    assert is_independent(['X', 'Y'], P, tol=0)
    assert [P[1, 3], P[2, 3], P[3, 1], P[3, 2], P[3, 3]] == \
        [Fraction(3, 16), Fraction(1, 8), Fraction(1, 12), Fraction(1, 48), Fraction(1, 16)]


# ex_6 ________________________________________________________________________

def test_ch4e12_ex6():
    # 4e/12/UAIB
    grid = [Fraction(k, 100) for k in range(101)]
    # (a) A and B independent, the table summing to 1
    found = []
    for x in grid:
        y = Fraction(3, 5) - x
        P = joint(['A', 'B'], {(0, 0): Fraction(1, 10), (0, 1): Fraction(3, 10),
                               (1, 0): x, (1, 1): y})
        if y >= 0 and is_independent(['A', 'B'], P, tol=0):
            found.append(P)
    assert len(found) == 1 and sum(found[0].prob.values()) == 1
    # (b) B and C independent given A, the table summing to 1: x fixes the slice A = 0,
    # and then y (with z = what is left) the slice A = 1
    known = {(0, 0, 0): Fraction(1, 100), (0, 0, 1): Fraction(2, 100),
             (0, 1, 0): Fraction(3, 100), (1, 0, 0): Fraction(1, 100), (1, 0, 1): Fraction(1, 10)}

    def independent_slice(cells):
        S = JointProbDist(['B', 'C'])
        for (b, c), p in cells.items():
            S[b, c] = p
        return all(p > 0 for p in cells.values()) and is_independent(['B', 'C'], S, tol=0)

    xs = [x for x in grid
          if independent_slice({(0, 0): known[0, 0, 0], (0, 1): known[0, 0, 1],
                                (1, 0): known[0, 1, 0], (1, 1): x})]
    assert len(xs) == 1
    left = 1 - sum(known.values()) - xs[0]
    ys = [y for y in grid
          if independent_slice({(0, 0): known[1, 0, 0], (0, 1): known[1, 0, 1],
                                (1, 0): y, (1, 1): left - y})]
    assert len(ys) == 1
    P = joint(['A', 'B', 'C'], {**known, (0, 1, 1): xs[0], (1, 1, 0): ys[0],
                                (1, 1, 1): left - ys[0]})
    assert sum(P.prob.values()) == 1
    assert independent_given(P, 'B', 'C', ['A'])


# ex_7 ________________________________________________________________________

def test_ch4e12_ex7():
    # 4e/12/UTAB
    pa, pb, pc, pd = 0.8, {T: 0.9, F: 0.6}, {T: 0.8, F: 0.8}, {T: 0.25, F: 0.5}
    chain = BayesNet([('A', '', pa), ('B', 'A', pb), ('C', 'B', pc), ('D', 'C', pd)])
    P = joint(chain.variables, {tuple(e[v] for v in chain.variables):
                                math.prod(n.p(e[n.variable], e) for n in chain.nodes)
                                for e in events(chain.variables)})
    # (a), (b) the chain rule and the sum over A, by enumeration, match the joint
    assert math.isclose(prob(P, {'A': T, 'B': F}), enumeration_ask('A', {}, chain)[T]
                        * enumeration_ask('B', {'A': T}, chain)[F])
    assert math.isclose(prob(P, {'B': T}), enumeration_ask('B', {}, chain)[T])
    # (d) with the independences of the chain, the joint is the product of the CPTs
    assert math.isclose(prob(P, {'A': T, 'B': F, 'C': T, 'D': T}),
                        math.prod(n.p(v, {'A': T, 'B': F, 'C': T, 'D': T}) for n, v
                                  in zip(chain.nodes, (T, F, T, T))))
    for e in ({}, {'D': T}, {'A': T, 'D': F}):
        assert all(math.isclose(enumeration_ask('C', e, chain)[v],
                                elimination_ask('C', e, chain)[v]) for v in (T, F))


# ex_8 ________________________________________________________________________

def test_ch4e12_ex8():
    # 4e/12/UTFA
    rng = random.Random(8)
    P = random_joint(['A', 'B', 'C'], rng)

    def p(*names):
        return lambda e: prob(P, {n: e[n] for n in names})

    def c(names, given):
        return lambda e: cond(P, {n: e[n] for n in names}, {n: e[n] for n in given})

    def times(*fs):
        return lambda e: math.prod(f(e) for f in fs)

    ABC = p('A', 'B', 'C')
    identities = {
        'i': (p('A', 'B'), times(p('A'), p('B'))),
        'ii': (c('A', 'B'), times(p('A'), p('B'))),
        'iii': (p('A', 'B'), lambda e: p('A')(e) * p('B')(e) - c('A', 'B')(e)),
        'iv': (ABC, times(c('A', 'BC'), c('B', 'C'), p('C'))),
        'v': (ABC, times(c('C', 'AB'), p('A'), p('B'))),
        'vi': (ABC, times(c('A', 'B'), c('B', 'C'), p('C'))),
        'vii': (ABC, times(c('A', 'BC'), c('B', 'AC'), c('C', 'AB'))),
        'viii': (ABC, times(c('CB', 'A'), p('A'))),
        'ix': (ABC, times(c('C', 'AB'), p('A', 'B'))),
        'x': (p('A', 'B'), lambda e: sum(cond(P, {'A': e['A']}, {'B': e['B'], 'C': v})
                                         * cond(P, {'B': e['B']}, {'C': v}) * prob(P, {'C': v})
                                         for v in (T, F)))}
    # as in the authors' answer
    assert sorted(k for k, (l, r) in identities.items() if holds(P, l, r)) == \
        ['iv', 'ix', 'viii', 'x']
    # (vii): the product is P(A,B,C)^3 / (P(A,B) P(A,C) P(B,C)); the authors' answer
    # writes 3 P(A,B,C) in the numerator
    assert holds(P, identities['vii'][1],
                 lambda e: ABC(e) ** 3 / (p('A', 'B')(e) * p('A', 'C')(e) * p('B', 'C')(e)))
    # (xi) true, as in the authors' answer; (xii) and (xiii) are true as well (the authors'
    # answer says false): Y independent of (X, Z), or all three independent, gives
    # X independent of Y given Z
    for scopes in ([['X', 'Z'], ['Y', 'Z']], [['X', 'Z'], ['Y']], [['X'], ['Y'], ['Z']]):
        Q = random_joint(['X', 'Y', 'Z'], rng, scopes)
        assert independent_given(Q, 'X', 'Y', ['Z'])
    assert not independent_given(random_joint(['X', 'Y', 'Z'], rng), 'X', 'Y', ['Z'])


# ex_9 ________________________________________________________________________

def test_ch4e12_ex9():
    # 4e/12/UABC
    rng = random.Random(9)
    # the distributions of (a), (b) and (e) built from factors satisfy their assumptions,
    # which is_independent recognizes, and a generic joint does not
    a = random_joint(['A', 'B', 'C'], rng, [['A'], ['B', 'C']])
    assert independent_given(a, 'A', 'B', ['C'])
    assert is_independent(['A', 'C'], joint(['A', 'C'], {(x, z): prob(a, {'A': x, 'C': z})
                                                         for x, z in itertools.product([T, F],
                                                                                       repeat=2)}))
    b = random_joint(['A', 'B', 'C'], rng, [['A', 'C'], ['B', 'C']])
    assert independent_given(b, 'A', 'B', ['C'])
    generic = random_joint(['A', 'B', 'C'], rng)
    assert not independent_given(generic, 'A', 'B', ['C'])
    assert not independent_given(generic, 'A', 'B', [])
    # every conditional distribution of the generic joint sums to 1 over its own variable
    for given in events(['B', 'C']):
        assert math.isclose(sum(cond(generic, {'A': v}, given) for v in (T, F)), 1)


# ex_10 _______________________________________________________________________

def test_ch4e12_ex10():
    # 4e/12/UEQV
    rng = random.Random(10)
    P = random_joint(['A', 'B', 'C'], rng)

    def p(event, given=None):
        return cond(P, event, given or {})

    # (b) P(B | A, C) from P(A), P(B | A), P(C | A, B), as in the authors' answer
    def b(e):
        def term(v):
            return p({'A': e['A']}) * p({'B': v}, {'A': e['A']}) \
                * p({'C': e['C']}, {'A': e['A'], 'B': v})
        return term(e['B']) / sum(term(v) for v in (T, F))
    assert holds(P, lambda e: p({'B': e['B']}, {'A': e['A'], 'C': e['C']}), b)
    # (c) with A and B independent, P(C) = sum_a P(a | B) P(C | a), as in the authors' answer
    Q = random_net_joint([('A', ''), ('B', ''), ('C', 'A B')], rng)
    assert holds(Q, lambda e: prob(Q, {'C': e['C']}),
                 lambda e: sum(cond(Q, {'A': v}, {'B': e['B']}) * cond(Q, {'C': e['C']}, {'A': v})
                               for v in (T, F)))


# ex_11 _______________________________________________________________________

def test_ch4e12_ex11():
    # 4e/12/USRV
    rng = random.Random(11)
    # distributions with the independences of a chain, a fork and a collider: is_independent
    # tells which of them hold, and none holds on a generic joint
    chain = random_joint(['A', 'B', 'C'], rng, [['A', 'B'], ['B', 'C']])
    collider = random_net_joint([('A', ''), ('C', ''), ('B', 'A C')], rng)
    generic = random_joint(['A', 'B', 'C'], rng)
    assert independent_given(chain, 'A', 'C', ['B'])
    assert not independent_given(chain, 'A', 'C', [])
    assert independent_given(collider, 'A', 'C', [])
    assert not independent_given(collider, 'A', 'C', ['B'])
    assert not independent_given(generic, 'A', 'C', ['B'])
    assert not independent_given(generic, 'A', 'C', [])


# ex_12 _______________________________________________________________________

def test_ch4e12_ex12():
    # 4e/12/USPT
    rng = random.Random(12)
    P = random_joint(['A', 'B', 'C', 'D'], rng)

    def p(event, given=None):
        return cond(P, event, given or {})

    # (i) P(b | D), (ii) P(A), (iii) P(A | D), as in the authors' answer
    assert holds(P, lambda e: sum(p({'A': a}, {'D': e['D']})
                                  * p({'B': e['B']}, {'A': a, 'D': e['D']}) for a in (T, F)),
                 lambda e: p({'B': e['B']}, {'D': e['D']}))
    assert holds(P, lambda e: sum(p({'A': e['A']}) * p({'B': b}, {'A': e['A']})
                                  * p({'C': c}, {'A': e['A'], 'B': b})
                                  * p({'D': d}, {'A': e['A'], 'B': b, 'C': c})
                                  for b, c, d in itertools.product([T, F], repeat=3)),
                 lambda e: p({'A': e['A']}))

    def ratio(e):
        def num(a):
            return sum(p({'A': a}, {'B': b, 'D': e['D']}) * p({'B': b}, {'D': e['D']})
                       * p({'D': e['D']}) for b in (T, F))
        return num(e['A']) / sum(num(a) for a in (T, F))
    assert holds(P, ratio, lambda e: p({'A': e['A']}, {'D': e['D']}))


# ex_13 _______________________________________________________________________

def test_ch4e12_ex13():
    # 4e/12/UFPM
    # (a) Friendly -> Night
    friendly, night = 0.75, {T: 1 - 0.9, F: 1.0}
    net = BayesNet([('Friendly', '', friendly), ('Night', 'Friendly', night)])
    posterior = enumeration_ask('Friendly', {'Night': T}, net)
    assert math.isclose(posterior[T], elimination_ask('Friendly', {'Night': T}, net)[T])
    assert math.isclose(posterior[T] + posterior[F], 1)
    # (b) Attic -> Fuzzy: the P(fuzzy | basement) that gives P(fuzzy) = 0.8, by search
    found = []
    for k in range(101):
        net = BayesNet([('Attic', '', 0.5), ('Fuzzy', 'Attic', {T: 1.0, F: k / 100})])
        if math.isclose(enumeration_ask('Fuzzy', {}, net)[T], 0.8):
            found.append(net)
    assert len(found) == 1
    assert math.isclose(enumeration_ask('Fuzzy', {'Attic': T}, found[0])[T], 1)


# ex_14 _______________________________________________________________________

def test_ch4e12_ex14():
    # 4e/12/UBRV2
    x = (Fraction(3, 4) - 1 * Fraction(1, 2)) / Fraction(1, 2)
    assert x == Fraction(1, 2)  # as in the authors' answer
    net = BayesNet([('A', '', 0.5), ('B', 'A', {T: 1.0, F: float(x)})])
    assert math.isclose(enumeration_ask('B', {}, net)[T], 0.75)


# ex_15 _______________________________________________________________________

def test_ch4e12_ex15():
    # 4e/12/UHHT
    heads = {1: 0.5, 2: 0.25, 3: 0.75}
    flips = [('Flip%d' % i, 'Coin', 'HT', {c: [h, 1 - h] for c, h in heads.items()})
             for i in (1, 2, 3)]
    net = DiscreteBayesNet([('Coin', '', [1, 2, 3], {(): [1 / 3] * 3})] + flips)
    evidence = {'Flip1': 'H', 'Flip2': 'H', 'Flip3': 'T'}
    posterior = enumeration_ask('Coin', evidence, net)
    assert math.isclose(posterior[3], 9 / 20)  # as in the authors' answer
    assert math.isclose(elimination_ask('Coin', evidence, net)[3], 9 / 20)


# ex_17 _______________________________________________________________________

def fishing():
    return DiscreteBayesNet([
        ('F', '', [T, F], {(): {T: 0.1, F: 0.9}}),
        ('W', 'F', [T, F], {T: {T: 0.2, F: 0.8}, F: {T: 0.5, F: 0.5}}),
        ('C', 'F', ['none', 'some', 'lots'], {T: [0.3, 0.4, 0.3], F: [0.7, 0.2, 0.1]}),
        ('R', 'F', [T, F], {T: {T: 0.1, F: 0.9}, F: {T: 0.4, F: 0.6}})])


def test_ch4e12_ex17():
    # 4e/12/FISH
    net = fishing()

    def good_day(r, c, w):
        return enumeration_ask('F', {'R': r, 'C': c, 'W': w}, net)[T]

    # (i) and (ii) as in the authors' answer, which rounds them to .005 and .4
    assert round(good_day(T, 'none', T), 4) == 0.0047
    assert round(good_day(F, 'lots', F), 4) == 0.4444
    # (iii) the authors' answer gives .04, taking P(R = true | F = false) = .9 for .4
    assert round(good_day(T, 'some', F), 4) == 0.0816
    # (b) P(R) and P(R | C, W) as sums over F, as in the authors' answer
    pf = {T: 0.1, F: 0.9}
    pr = {T: 0.1, F: 0.4}
    assert math.isclose(enumeration_ask('R', {}, net)[T], sum(pr[f] * pf[f] for f in (T, F)))
    pc = {T: 0.4, F: 0.2}
    pw = {T: 0.8, F: 0.5}  # P(W = false | F)
    assert math.isclose(enumeration_ask('R', {'C': 'some', 'W': F}, net)[T],
                        sum(pf[f] * pr[f] * pc[f] * pw[f] for f in (T, F))
                        / sum(pf[f] * pc[f] * pw[f] for f in (T, F)))
