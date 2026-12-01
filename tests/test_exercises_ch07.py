"""Tests for the exercises of chapter 7 (Logical Agents)."""
import contextlib
import io
import itertools
import math
import random

from aima.agents import Breeze, Explorer, Gold, Pit, Stench, Wumpus, WumpusEnvironment
from aima.logic import (OneCNFWumpusAgent, PropKB, associate, conjuncts, disjuncts, dpll_satisfiable,
                        eliminate_implications, horn_clauses_KB, move_not_inwards,
                        pl_fc_entails, pl_resolution, pl_resolve, pl_true, prop_symbols, to_cnf,
                        tt_entails, tt_true, wumpus_entailed_literals)
from aima.logic import breeze as breeze_at, pit as pit_at, stench as stench_at, wumpus as wumpus_at
from aima.probability import BayesNet, enumeration_ask
from aima.utils import expr


def models(sentence, symbols=None):
    """All models of sentence over symbols (by default its own symbols)."""
    sentence = expr(sentence)
    symbols = sorted(symbols or prop_symbols(sentence), key=str)
    return [m for values in itertools.product([True, False], repeat=len(symbols))
            for m in [dict(zip(symbols, values))] if pl_true(sentence, m)]


def resolution_entails(kb, alpha):
    base = PropKB()
    base.tell(expr(kb))
    return pl_resolution(base, expr(alpha))


def satisfiable(sentence):
    return bool(dpll_satisfiable(expr(sentence)))


def count_by_blocking(sentence, symbols):
    """Count models by calling DPLL repeatedly, each time forbidding the model found."""
    sentence, count = expr(sentence), 0
    symbols = [expr(s) for s in symbols]
    tautology = associate('&', [s | ~s for s in symbols])
    while True:
        model = dpll_satisfiable(sentence & tautology)
        if not model:
            return count
        count += 1
        sentence = sentence & associate('|', [~s if model.get(s, False) else s for s in symbols])


def test_ch07_ex1():
    # 7-Logical-Agents/ex_1
    # breeze in [2,1], stench in [1,2], nothing in [1,1]; the percepts are folded in
    kb = ('(P22 | P31) & ~(P13 | P22) & (W13 | W22) & ~(W22 | W31) & '
          '~(W13 & W22) & ~(W13 & W31) & ~(W22 & W31)')
    symbols = [expr(s) for s in ('P13', 'P22', 'P31', 'W13', 'W22', 'W31')]
    worlds = models('~(W13 & W22) & ~(W13 & W31) & ~(W22 & W31)', symbols)
    assert len(worlds) == 32
    kb_worlds = [m for m in worlds if pl_true(expr(kb), m)]
    assert kb_worlds
    for alpha in ('~P22', 'W13'):
        assert all(pl_true(expr(alpha), m) for m in kb_worlds)
        assert tt_entails(expr(kb), expr(alpha))
        assert resolution_entails(kb, alpha)
    # as in the community answer: alpha_2 holds in 16 worlds, alpha_3 in 8, the KB in one
    # (a pit in [3,1] only, the wumpus in [1,3])
    assert sum(pl_true(expr('~P22'), m) for m in worlds) == 16
    assert sum(pl_true(expr('W13'), m) for m in worlds) == 8
    assert [{str(s) for s, v in m.items() if v} for m in kb_worlds] == [{'P31', 'W13'}]


def test_ch07_ex2():
    # 7-Logical-Agents/ex_2
    kb = ('(Mythical ==> Immortal) & (~Mythical ==> (~Immortal & Mammal)) & '
          '((Immortal | Mammal) ==> Horned) & (Horned ==> Magical)')
    verdicts = {}
    for alpha in ('Mythical', 'Magical', 'Horned'):
        verdicts[alpha] = tt_entails(expr(kb), expr(alpha))
        assert verdicts[alpha] == resolution_entails(kb, alpha)
    assert verdicts == {'Mythical': False, 'Magical': True, 'Horned': True}


def random_sentence(rng, symbols, depth):
    if depth == 0 or rng.random() < 0.3:
        s = expr(rng.choice(symbols))
        return ~s if rng.random() < 0.5 else s
    op = rng.choice(['&', '|', '==>', '<=>', '~'])
    if op == '~':
        return ~random_sentence(rng, symbols, depth - 1)
    a, b = random_sentence(rng, symbols, depth - 1), random_sentence(rng, symbols, depth - 1)
    return {'&': a & b, '|': a | b, '==>': a |'==>'| b, '<=>': a |'<=>'| b}[op]


def test_ch07_ex3():
    # 7-Logical-Agents/ex_3
    rng = random.Random(3)
    symbols = ['P', 'Q', 'R']
    for _ in range(200):
        s = random_sentence(rng, symbols, 3)
        known = rng.sample(symbols, rng.randint(0, 3))
        partial = {expr(k): rng.random() < 0.5 for k in known}
        value = pl_true(s, partial)
        unknown = [expr(u) for u in symbols if u not in known]
        completions = {pl_true(s, {**partial, **dict(zip(unknown, values))})
                       for values in itertools.product([True, False], repeat=len(unknown))}
        if value is not None:
            assert completions == {value}
    # a tautology whose value the partial model cannot settle
    assert pl_true(expr('P | ~P'), {}) is None and tt_true('P | ~P')
    assert pl_true(expr('P | Q'), {expr('P'): True}) is True
    # the examples of the community answer, with P false and Q unassigned, and the three
    # sentences whose value the three-valued pl_true misses
    p_false = {expr('P'): False}
    assert pl_true(expr('P & Q'), p_false) is False and pl_true(expr('P ==> Q'), p_false) is True
    for sentence in ('P | ~P', 'P & ~P', 'P <=> P'):
        assert pl_true(expr(sentence), {}) is None


TRUE, FALSE = 'Z | ~Z', 'Z & ~Z'


def check_claim(kind, a, b=None):
    """Decide a claim twice, by truth tables and by resolution or DPLL."""
    if kind == 'entails':
        return tt_entails(expr(a), expr(b)), resolution_entails(a, b)
    if kind == 'equivalent':
        return (tt_true('(%s) <=> (%s)' % (a, b)),
                resolution_entails(a, b) and resolution_entails(b, a))
    if kind == 'satisfiable':
        return not tt_true('~(%s)' % a), satisfiable(a)
    symbols = ['A', 'B', 'C']
    return (len(models(a, [expr(s) for s in symbols])) == len(models(b, [expr(s) for s in symbols])),
            count_by_blocking(a, symbols) == count_by_blocking(b, symbols))


COMMON = [('entails', FALSE, TRUE, True), ('entails', TRUE, FALSE, False),
          ('entails', 'A & B', 'A <=> B', True), ('entails', 'A <=> B', 'A | B', False),
          ('entails', 'A <=> B', '~A | B', True)]


def test_ch07_ex4():
    # 7-Logical-Agents/ex_4
    claims = COMMON + [
        ('entails', '(A & B) ==> C', '(A ==> C) | (B ==> C)', True),
        ('equivalent', 'C | (~A & ~B)', '(A ==> C) & (B ==> C)', True),
        ('entails', '(A | B) & (~C | ~D | E)', 'A | B', True),
        ('entails', '(A | B) & (~C | ~D | E)', '(A | B) & (~D | E)', False),
        ('satisfiable', '(A | B) & ~(A ==> B)', None, True),
        ('satisfiable', '(A <=> B) & (~A | B)', None, True),
        ('same count', '(A <=> B) <=> C', '(A <=> B) | (C & ~C)', True)]
    for kind, a, b, expected in claims:
        assert check_claim(kind, a, b) == (expected, expected)


def test_ch07_ex5():
    # 7-Logical-Agents/ex_5
    claims = COMMON + [
        ('entails', '(A | B) & (~C | ~D | E)', '(A | B | C) & ((B & C & D) ==> E)', True),
        ('entails', '(A | B) & (~C | ~D | E)', '(A | B) & (~D | E)', False),
        ('satisfiable', '(A | B) & ~(A ==> B)', None, True),
        ('entails', '(A & B) ==> C', '(A ==> C) | (B ==> C)', True),
        ('equivalent', 'C | (~A & ~B)', '(A ==> C) & (B ==> C)', True),
        ('satisfiable', '(A <=> B) & (~A | B)', None, True),
        ('same count', '(A <=> B) <=> C', '(A <=> B) | (C & ~C)', True)]
    for kind, a, b, expected in claims:
        assert check_claim(kind, a, b) == (expected, expected)


def test_ch07_ex6():
    # 7-Logical-Agents/ex_6
    rng = random.Random(6)
    for _ in range(100):
        a, b = random_sentence(rng, ['A', 'B', 'C'], 2), random_sentence(rng, ['A', 'B', 'C'], 2)
        entailed = tt_entails(a, b)
        assert entailed == tt_true(a |'==>'| b)
        assert entailed == (not dpll_satisfiable(a & ~b))
        assert tt_true(a) == tt_entails(expr(TRUE), a)
        assert tt_entails(expr(FALSE), a)


def entails(a, b):
    return tt_entails(expr(a), expr(b))


def test_ch07_ex7():
    # 7-Logical-Agents/ex_7
    rng = random.Random(7)
    for _ in range(100):
        a, b, g = (random_sentence(rng, ['A', 'B', 'C'], 2) for _ in range(3))
        if tt_entails(a, g) or tt_entails(b, g):
            assert tt_entails(a & b, g)
    # counterexamples to (2) and (3)
    assert entails('A & B', 'A & B') and not entails('A', 'A & B') and not entails('B', 'A & B')
    assert entails('A | B', 'A | B') and not entails('A | B', 'A') and not entails('A | B', 'B')


def test_ch07_ex8():
    # 7-Logical-Agents/ex_8
    rng = random.Random(8)
    for _ in range(100):
        a, b, g = (random_sentence(rng, ['A', 'B', 'C'], 2) for _ in range(3))
        if tt_entails(a, g) or tt_entails(b, g):
            assert tt_entails(a & b, g)
        if tt_entails(a, b & g):
            assert tt_entails(a, b) and tt_entails(a, g)
    assert entails('A | B', 'A | B') and not entails('A | B', 'A') and not entails('A | B', 'B')


def test_ch07_ex9():
    # 7-Logical-Agents/ex_9
    symbols = ['A', 'B', 'C', 'D']
    for sentence, expected in [('B | C', 12), ('~A | ~B | ~C | ~D', 15),
                               ('(A ==> B) & A & ~B & C & D', 0)]:
        count = len(models(sentence, [expr(s) for s in symbols]))
        assert count == expected == count_by_blocking(sentence, symbols)


def test_ch07_ex10():
    # 7-Logical-Agents/ex_10
    rows = list(itertools.product([True, False], repeat=2))
    tables = list(itertools.product([True, False], repeat=len(rows)))
    assert len(tables) == 16  # as in the community answer

    def depends_on(table, i):
        out = dict(zip(rows, table))
        return any(out[r] != out[tuple(not v if j == i else v for j, v in enumerate(r))]
                   for r in rows)

    degenerate = [t for t in tables if not (depends_on(t, 0) and depends_on(t, 1))]
    assert len(degenerate) == 6  # as in the community answer
    assert len(tables) - len(degenerate) == 10  # as in the community answer
    assert tt_true(expr('(A <== B) <=> (B ==> A)'))  # as in the community answer
    assert tt_true(expr('(A & ~B) <=> ~(A ==> B)'))  # as in the community answer
    assert tt_true(expr('(A ^ B) <=> ~(A <=> B)'))  # as in the community answer


def test_ch07_ex11():
    # 7-Logical-Agents/ex_11
    equivalences = [('A & B', 'B & A'), ('A | B', 'B | A'), ('(A & B) & C', 'A & (B & C)'),
                    ('(A | B) | C', 'A | (B | C)'), ('~~A', 'A'), ('A ==> B', '~B ==> ~A'),
                    ('A ==> B', '~A | B'), ('A <=> B', '(A ==> B) & (B ==> A)'),
                    ('~(A & B)', '~A | ~B'), ('~(A | B)', '~A & ~B'),
                    ('A & (B | C)', '(A & B) | (A & C)'), ('A | (B & C)', '(A | B) & (A | C)')]
    for a, b in equivalences:
        assert tt_true('(%s) <=> (%s)' % (a, b))
    # as in the community answer: the truth table of the distributivity of & over |
    rows = list(itertools.product([True, False], repeat=3))
    left = [pl_true(expr('A & (B | C)'), dict(zip(map(expr, 'ABC'), r))) for r in rows]
    right = [pl_true(expr('(A & B) | (A & C)'), dict(zip(map(expr, 'ABC'), r))) for r in rows]
    assert left == right == [True, True, True, False, False, False, False, False]


def classify(sentence):
    valid, sat = tt_true(sentence), satisfiable(sentence)
    assert not valid or sat
    return 'valid' if valid else ('neither' if sat else 'unsatisfiable')


def test_ch07_ex12():
    # 7-Logical-Agents/ex_12
    sentences = [('Smoke ==> Smoke', 'valid'), ('Smoke ==> Fire', 'neither'),
                 ('(Smoke ==> Fire) ==> (~Smoke ==> ~Fire)', 'neither'),
                 ('Smoke | Fire | ~Fire', 'valid'),
                 ('((Smoke & Heat) ==> Fire) <=> ((Smoke ==> Fire) | (Heat ==> Fire))', 'valid'),
                 ('(Smoke ==> Fire) ==> ((Smoke & Heat) ==> Fire)', 'valid'),
                 ('Big | Dumb | (Big ==> Dumb)', 'valid')]
    for sentence, expected in sentences:
        assert classify(sentence) == expected


def test_ch07_ex13():
    # 7-Logical-Agents/ex_13
    sentences = [('Smoke ==> Smoke', 'valid'), ('Smoke ==> Fire', 'neither'),
                 ('(Smoke ==> Fire) ==> (~Smoke ==> ~Fire)', 'neither'),
                 ('Smoke | Fire | ~Fire', 'valid'),
                 ('((Smoke & Heat) ==> Fire) <=> ((Smoke ==> Fire) | (Heat ==> Fire))', 'valid'),
                 ('Big | Dumb | (Big ==> Dumb)', 'valid'), ('(Big & Dumb) | ~Dumb', 'neither')]
    for sentence, expected in sentences:
        assert classify(sentence) == expected
    # as in the community answer: the number of rows in which each sentence is true
    assert [(len(models(s)), 2 ** len(prop_symbols(expr(s)))) for s, _ in sentences] == \
        [(2, 2), (3, 4), (3, 4), (4, 4), (8, 8), (4, 4), (3, 4)]


def test_ch07_ex14():
    # 7-Logical-Agents/ex_14
    def cnf_from_false_worlds(sentence):
        """One clause C_m, true everywhere but in m, for each world m where sentence is false."""
        symbols = sorted(prop_symbols(sentence), key=str)
        clauses = []
        for values in itertools.product([True, False], repeat=len(symbols)):
            model = dict(zip(symbols, values))
            if not pl_true(sentence, model):
                clauses.append(associate('|', [~s if model[s] else s for s in symbols]))
        return clauses

    for text in ['(A <=> B) | C', 'A ==> (B & ~C)', '(A ^ B) ^ C', '(A & B) | (C & ~A)']:
        sentence = expr(text)
        clauses = cnf_from_false_worlds(sentence)
        assert len(clauses) == 2 ** 3 - len(models(sentence))
        assert tt_true(associate('&', clauses) | '<=>' | sentence)  # as in the community answer
    assert len(cnf_from_false_worlds(expr('A & ~A'))) == 2  # all 2^n clauses, as in the community answer
    assert cnf_from_false_worlds(expr('A | ~A')) == []  # empty conjunction, as in the community answer


S25 = ['A <=> (B | E)', 'E ==> D', '(C & F) ==> ~B', 'E ==> B', 'B ==> F', 'B ==> C']
S26 = ['A <=> (C | E)', 'E ==> D', '(B & F) ==> ~C', 'E ==> C', 'C ==> F', 'C ==> B']


def resolvent(a, b):
    """The literals of the single resolvent of two clauses (the empty set for the empty clause)."""
    [c] = pl_resolve(expr(a), expr(b))
    return set() if c is False or c == expr('False') else set(map(str, disjuncts(c)))


def test_ch07_ex15():
    # 7-Logical-Agents/ex_15
    kb = ' & '.join('(%s)' % s for s in S25)
    assert resolution_entails(kb, '~A & ~B')
    assert tt_entails(expr(kb), expr('~A & ~B'))
    # as in the community answer: the resolution steps
    assert {frozenset(map(str, disjuncts(c))) for c in conjuncts(to_cnf(expr(kb)))} == {
        frozenset(c) for c in [{'~A', 'B', 'E'}, {'~B', 'A'}, {'~E', 'A'}, {'~E', 'D'}, {'~C', '~F', '~B'},
                               {'~E', 'B'}, {'~B', 'F'}, {'~B', 'C'}]}
    assert resolvent('~B | F', '~C | ~F | ~B') == {'~B', '~C'}
    assert resolvent('~B | ~C', '~B | C') == {'~B'}
    assert resolvent('~B', '~E | B') == {'~E'}
    assert resolvent('~A | B | E', '~B') == {'~A', 'E'}
    assert resolvent('~A | E', '~E') == {'~A'}
    assert resolvent('A | B', '~A') == {'B'}
    assert resolvent('B', '~B') == set()


def test_ch07_ex16():
    # 7-Logical-Agents/ex_16
    for m in range(1, 4):
        for n in range(1, 3):
            ps, qs = ['P%d' % i for i in range(m)], ['Q%d' % i for i in range(n)]
            clause = ' | '.join(['~' + p for p in ps] + qs)
            implication = '(%s) ==> (%s)' % (' & '.join(ps), ' | '.join(qs))
            assert tt_true('(%s) <=> (%s)' % (clause, implication))


def test_ch07_ex17():
    # 7-Logical-Agents/ex_17
    reference = 'R ==> (E <=> C)'
    candidates = {'(R & E) <=> C': False, 'R ==> (E <=> C)': True,
                  'R ==> ((C ==> E) | ~E)': False}
    for sentence, expected in candidates.items():
        assert tt_true('(%s) <=> (%s)' % (sentence, reference)) == expected


def chain_solutions(n):
    """All solutions of the CSP of the implication chain, found by backtracking that
    keeps searching after each solution (variables X1..Xn, False before True)."""
    solutions = []

    def backtrack(assignment):
        if len(assignment) == n:
            solutions.append(tuple(assignment))
            return
        for value in (False, True):
            if assignment and assignment[-1] and not value:
                continue
            backtrack(assignment + [value])

    backtrack([])
    return solutions


def chain_sentence(n):
    return ' & '.join('(~X%d | X%d)' % (i, i + 1) for i in range(1, n))


def chain_check(n):
    symbols = [expr('X%d' % i) for i in range(1, n + 1)]
    found = {tuple(m[s] for s in symbols) for m in models(chain_sentence(n), symbols)}
    assert len(found) == n + 1
    assert set(chain_solutions(n)) == found
    # (n + 1)(n + 2) / 2 consistent nodes in the search tree, as in the community answer
    consistent = {p[:k] for p in found for k in range(n + 1)}
    assert len(consistent) == (n + 1) * (n + 2) // 2


def test_ch07_ex18():
    # 7-Logical-Agents/ex_18
    chain_check(5)


def test_ch07_ex19():
    # 7-Logical-Agents/ex_19
    chain_check(4)


def clause(symbols, signs):
    return ' | '.join(s if sign else '~' + s for s, sign in zip(symbols, signs))


def test_ch07_ex20():
    # 7-Logical-Agents/ex_20
    every = [clause('ABC', signs) for signs in itertools.product([True, False], repeat=3)]
    for five in itertools.combinations(every, 5):
        assert satisfiable(' & '.join('(%s)' % c for c in five))
    rng = random.Random(20)
    for _ in range(50):
        clauses = [clause(rng.sample('ABCD', 3), [rng.random() < 0.5 for _ in range(3)]) for _ in range(5)]
        assert satisfiable(' & '.join('(%s)' % c for c in clauses))
    assert not satisfiable(' & '.join('(%s)' % c for c in every))
    for seven in itertools.combinations(every, 7):
        assert satisfiable(' & '.join('(%s)' % c for c in seven))
        # as in the community answer: exactly one model is left
        assert len(models(' & '.join('(%s)' % c for c in seven))) == 1


def test_ch07_ex21():
    # 7-Logical-Agents/ex_21
    kb = '(A | B) & (~A | C) & (~B | D) & (~C | G) & (~D | G)'
    assert resolution_entails(kb, 'G') and tt_entails(expr(kb), expr('G'))
    # as in the community answer: the resolution chain
    assert resolvent('A | B', '~A | C') == {'B', 'C'}
    assert resolvent('B | C', '~B | D') == {'C', 'D'}
    assert resolvent('C | D', '~C | G') == {'D', 'G'}
    assert resolvent('D | G', '~D | G') == {'G'}
    assert resolvent('G', '~G') == set()
    # and 2n^2 + 1 semantically distinct clauses of two literals on n symbols
    for n in (1, 2, 3):
        names = [expr('X%d' % i) for i in range(n)]
        literals = names + [~x for x in names]
        tables = {tuple(pl_true(a | b, dict(zip(names, v))) for v in itertools.product([True, False], repeat=n))
                  for a in literals for b in literals}
        assert len(tables) == 2 * n * n + 1


def test_ch07_ex22():
    # 7-Logical-Agents/ex_22
    # two complementary pairs: every resolvent is a tautology, as in the community answer
    resolvents = pl_resolve(expr('P | Q | R'), expr('~P | ~Q | S'))
    assert len(resolvents) == 2 and all(tt_true(r) for r in resolvents)
    # one complementary pair: a single resolvent
    assert len(pl_resolve(expr('P | R'), expr('~P | S'))) == 1
    # a clause resolved with itself gives back the clause itself, as in the community answer
    for clause in ['P | ~P', 'P | ~P | Q', 'P | ~P | ~Q']:
        c = expr(clause)
        for r in pl_resolve(c, c):
            assert set(disjuncts(r)) == set(disjuncts(c))
            assert tt_true(r)  # never ~P | ~Q, and equivalent to True
    assert pl_resolve(expr('~P | ~Q'), expr('~P | ~Q')) == []


def test_ch07_ex23():
    # 7-Logical-Agents/ex_23
    left, right = '(Food ==> Party) | (Drinks ==> Party)', '(Food & Drinks) ==> Party'
    sentence = '(%s) ==> (%s)' % (left, right)
    assert tt_true(sentence) and not satisfiable('~(%s)' % sentence)
    for side in (left, right):
        assert tt_true('(%s) <=> (%s)' % (to_cnf(expr(side)), side))
    # both sides reduce to the same single clause
    assert set(disjuncts(to_cnf(expr(left)))) == set(disjuncts(to_cnf(expr(right))))
    assert pl_resolution(PropKB(), expr(sentence))


def to_dnf(sentence):
    s = move_not_inwards(eliminate_implications(expr(sentence)))

    def distribute(s):
        if s.op == '|':
            return associate('|', [distribute(a) for a in s.args])
        if s.op == '&':
            parts = [disjuncts(distribute(a)) for a in s.args]
            return associate('|', [associate('&', list(c)) for c in itertools.product(*parts)])
        return s

    return distribute(s)


def dnf_model(dnf):
    for term in disjuncts(dnf):
        literals = conjuncts(term)
        if not any(~l in literals or (l.op == '~' and l.args[0] in literals) for l in literals):
            return {l.args[0] if l.op == '~' else l: l.op != '~' for l in literals}
    return None


def test_ch07_ex24():
    # 7-Logical-Agents/ex_24
    rng = random.Random(24)
    for _ in range(50):
        s = random_sentence(rng, ['A', 'B', 'C'], 3)
        dnf = to_dnf(s)
        assert tt_true(dnf |'<=>'| s)
        model = dnf_model(dnf)
        assert (model is not None) == bool(dpll_satisfiable(s))
        if model is not None:
            assert pl_true(s, model) is not False
    sentence = '(A ==> B) & (B ==> C) & (C ==> ~A)'
    model = dnf_model(to_dnf(sentence))
    assert model is not None and bool(dpll_satisfiable(expr(sentence)))
    # as in the community answer: 8 terms, 4 of them consistent, the first one returned
    terms = disjuncts(to_dnf(sentence))
    assert len(terms) == 8
    assert sum(dnf_model(t) is not None for t in terms) == 4
    assert model == {expr('A'): False, expr('B'): True, expr('C'): True}
    assert len(models(sentence)) == 3 and all(not m[expr('A')] for m in models(sentence))


def check_clausal_form(sentences):
    conjunction = expr(' & '.join('(%s)' % s for s in sentences))
    cnf = to_cnf(conjunction)
    assert tt_true(cnf |'<=>'| conjunction)
    assert all(len(disjuncts(c)) >= 1 and all(l.op == '~' or not l.args for l in disjuncts(c))
               for c in conjuncts(cnf))
    model = dpll_satisfiable(conjunction)
    full = {**{s: False for s in prop_symbols(conjunction)}, **model}
    assert all(pl_true(expr(s), full) for s in sentences)


def test_ch07_ex25():
    # 7-Logical-Agents/ex_25
    check_clausal_form(S25)
    # as in the community answer: 8 clauses, every model has A, B, E false, and DPLL finds
    # A = B = E = false, D = true
    kb = expr(' & '.join('(%s)' % s for s in S25))
    assert len(conjuncts(to_cnf(kb))) == 8
    assert tt_entails(kb, expr('~A & ~B & ~E'))
    model = dpll_satisfiable(kb)
    assert all(model[expr(s)] is False for s in 'ABE') and model[expr('D')] is True


def test_ch07_ex26():
    # 7-Logical-Agents/ex_26
    check_clausal_form(S26)
    # as in the community answer: the calls of DPLL, branching on the symbols in alphabetical order
    import aima.logic as logic
    calls, original = [], logic.dpll

    def recorded(clauses, symbols, model, heuristic=logic.no_branching_heuristic):
        calls.append(''.join(('' if v else '~') + str(k) for k, v in sorted(model.items(), key=lambda kv: str(kv[0]))))
        return original(clauses, symbols, model, heuristic)

    sentence = expr(' & '.join('(%s)' % x for x in S26))
    logic.dpll = recorded
    try:
        model = recorded(conjuncts(to_cnf(sentence)), sorted(prop_symbols(sentence), key=str), {})
    finally:
        logic.dpll = original
    assert calls == ['', 'D', 'AD', 'ABD', 'ABCD', 'ABCD~F', 'AB~CD', 'AB~CDE', 'A~BD', 'A~BDF',
                     'A~B~CDF', 'A~B~CDEF', '~AD', '~AD~E', '~A~CD~E']
    assert model == {expr('A'): False, expr('C'): False, expr('D'): True, expr('E'): False}


def random_cnf(rng, n, m, k):
    symbols = ['X%d' % i for i in range(n)]
    return ' & '.join('(%s)' % clause(rng.sample(symbols, k), [rng.random() < 0.5 for _ in range(k)])
                      for _ in range(m))


def test_ch07_ex27():
    # 7-Logical-Agents/ex_27
    rng = random.Random(27)
    n, m, trials = 5, 30, 20
    rate = {k: sum(satisfiable(random_cnf(rng, n, m, k)) for _ in range(trials)) for k in (3, 4)}
    assert rate[4] >= rate[3]
    assert rate == {3: 9, 4: 20}  # as in the community answer


def exactly(k, names):
    """CNF saying that exactly k of the given symbols are true."""
    n = len(names)
    at_least = ['(%s)' % ' | '.join(c) for c in itertools.combinations(names, n - k + 1)] if k else []
    at_most = ['(%s)' % ' | '.join('~' + x for x in c) for c in itertools.combinations(names, k + 1)] \
        if k < n else []
    return ' & '.join(at_least + at_most) or '(Z | ~Z)'


def test_ch07_ex28():
    # 7-Logical-Agents/ex_28
    for n in range(1, 5):
        names = ['X%d' % i for i in range(n)]
        for k in range(n + 1):
            assert len(models(exactly(k, names), [expr(x) for x in names])) == math.comb(n, k)
    # C(n, k+1) + C(n, k-1) clauses: 4 for a corner showing 2, at most 112 for 8 neighbours,
    # as in the community answer
    assert exactly(2, ['X0', 'X1', 'X2']).count('(') == 4
    names = ['X%d' % i for i in range(8)]
    counts = [exactly(k, names).count('(') for k in range(9)]
    assert max(counts) == counts[4] == 112
    # a row of five squares: X1 and X3 were probed and both show 1
    kb = '~X1 & ~X3 & (%s) & (%s)' % (exactly(1, ['X2']), exactly(1, ['X2', 'X4']))
    assert not satisfiable('%s & X4' % kb)  # X4 is safe
    assert not satisfiable('%s & ~X2' % kb)  # X2 has a mine
    assert satisfiable('%s & X5' % kb) and satisfiable('%s & ~X5' % kb)


def test_ch07_ex30():
    # 7-Logical-Agents/ex_30
    assert pl_fc_entails(horn_clauses_KB, expr('Q'))
    kb = associate('&', horn_clauses_KB.clauses)
    assert not dpll_satisfiable(kb & ~expr('Q'))


def test_ch07_ex33():
    # 7-Logical-Agents/ex_33
    # A0, B0: the agent does action a, b at time 0 (lowercase names are variables)
    kb = '(S1 <=> ((S0 & A0) | (~S0 & B0))) & (A0 | B0) & ~(A0 & B0) & ~S0 & A0'
    assert resolution_entails(kb, '~S1')
    assert tt_entails(expr(kb), expr('~S1'))
    # as in the community answer: the five clauses of the axiom (plus a valid one), and the refutation
    clauses = {frozenset(map(str, disjuncts(c))) for c in conjuncts(to_cnf(expr('S1 <=> ((S0 & A0) | (~S0 & B0))')))}
    assert clauses == {frozenset(c) for c in [{'~S0', '~A0', 'S1'}, {'S0', '~B0', 'S1'}, {'~S1', 'S0', 'B0'},
                                               {'~S1', '~S0', 'A0'}, {'~S1', 'A0', 'B0'}, {'~S1', 'S0', '~S0'}]}
    assert resolvent('S1', '~S1 | S0 | B0') == {'S0', 'B0'}
    assert resolvent('S0 | B0', '~S0') == {'B0'}
    assert resolvent('B0', '~A0 | ~B0') == {'~A0'}
    assert resolvent('~A0', 'A0') == set()


def wumpus_world(agent, seed, pits=None, wumpus=None, gold=None):
    """A seeded WumpusEnvironment with the agent as the explorer, or the given world."""
    random.seed(seed)
    env = WumpusEnvironment(lambda percept: None)
    if pits is not None:
        for thing in [t for t in env.things if isinstance(t, (Pit, Breeze, Stench, Wumpus, Gold))]:
            env.delete_thing(thing)
        for x, y in pits:
            env.add_thing(Pit(), (x, y), True)
            for n in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
                env.add_thing(Breeze(), n, True)
        x, y = wumpus
        env.add_thing(Wumpus(lambda percept: ''), (x, y), True)
        for n in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
            env.add_thing(Stench(), n, True)
        env.add_thing(Gold(), gold, True)
    explorer = next(a for a in env.agents if isinstance(a, Explorer))
    explorer.program = agent.program
    return env, explorer


def full_kb(agent):
    """What the whole history of percepts entails: the literals of every perceived square."""
    literals = {}
    for square, (b, s) in agent.observations.items():
        literals.update({breeze_at(*square): b, stench_at(*square): s,
                         pit_at(*square): False, wumpus_at(*square): False})
    return wumpus_entailed_literals(4, literals)


def test_ch07_ex35():
    # 7-Logical-Agents/ex_35
    # the world of Figure 7.2: [2,1] is breezy, [1,2] is not, so only the full KB knows P(3,1)
    beliefs = {}
    for extra in (False, True):
        agent = OneCNFWumpusAgent(4, extra_symbols=extra)
        env, explorer = wumpus_world(agent, 0, pits=[(3, 1), (3, 3), (4, 4)], wumpus=(1, 3), gold=(2, 3))
        with contextlib.redirect_stdout(io.StringIO()):
            while set(agent.observations) != {(1, 1), (2, 1), (1, 2)}:
                env.step()
        beliefs[extra] = agent.belief
        assert full_kb(agent)[pit_at(3, 1)] is True and full_kb(agent)[wumpus_at(1, 3)] is True
    assert pit_at(3, 1) not in beliefs[False] and beliefs[False][wumpus_at(1, 3)] is True
    assert beliefs[True][pit_at(3, 1)] is True
    # on seeded worlds the 1-CNF belief state is sound, and with B and S it is complete
    unsafe_entries = {False: 0, True: 0}
    deaths, scores = {False: 0, True: 0}, {False: 0, True: 0}
    for seed in range(40):
        for extra in (False, True):
            agent = OneCNFWumpusAgent(4, extra_symbols=extra)
            env, explorer = wumpus_world(agent, seed)
            deadly = {t.location for t in env.things if isinstance(t, (Pit, Wumpus))}
            with contextlib.redirect_stdout(io.StringIO()):
                for _ in range(200):
                    if env.is_done():
                        break
                    known, before = full_kb(agent), explorer.location
                    env.step()
                    square = explorer.location
                    if square != before and (known.get(pit_at(*square)) or known.get(wumpus_at(*square))):
                        unsafe_entries[extra] += 1
                    if square in deadly:  # the agent died there
                        continue
                    full = full_kb(agent)
                    belief = {k: v for k, v in agent.belief.items() if k.op in ('P', 'W')}
                    assert all(full.get(k) == v for k, v in belief.items())
                    assert belief == full or not extra
            deaths[extra] += not explorer.alive
            scores[extra] += explorer.performance
    # only the agent without the extra symbols walks into squares the full KB proves unsafe
    assert unsafe_entries[True] == 0 < unsafe_entries[False]
    # as in the community answer
    assert unsafe_entries[False] == 4
    assert deaths == {False: 24, True: 21} and scores == {False: -11593, True: -8631}


def test_ch07_ex31():
    # 7-Logical-Agents/ex_31
    # as in the community answer: Locked^1 <=> Lock^0 | (Locked^0 & ~Unlock^0)
    axiom = '(Locked1 <=> (Lock0 | (Locked0 & ~Unlock0)))'
    assert tt_entails(expr(axiom + ' & Lock0 & ~Unlock0'), expr('Locked1'))
    assert tt_entails(expr(axiom + ' & Unlock0 & ~Lock0'), expr('~Locked1'))
    assert tt_entails(expr(axiom + ' & Locked0 & ~Lock0 & ~Unlock0'), expr('Locked1'))
    assert tt_entails(expr(axiom + ' & ~Locked0 & ~Lock0 & ~Unlock0'), expr('~Locked1'))


def test_ch07_ex32():
    # 7-Logical-Agents/ex_32
    # as in the community answer: after a breeze in [1,1], P(pit in [2,1]) = 0.2 / (1 - 0.8^2) = 5/9,
    # and moving there is worth at most 4/9 * 1000 - 5/9 * 1000, against -1 for climbing out
    net = BayesNet([('P12', '', 0.2), ('P21', '', 0.2),
                    ('B11', 'P12 P21', {(True, True): 1.0, (True, False): 1.0, (False, True): 1.0, (False, False): 0.0})])
    p = enumeration_ask('P21', {'B11': True}, net)[True]
    assert math.isclose(p, 5 / 9)
    assert (1 - p) * 1000 - p * 1000 < -1


def test_ch07_ex34():
    # 7-Logical-Agents/ex_34
    # as in the community answer: the orientation axioms keep exactly one orientation true
    dirs = ['East', 'North', 'West', 'South']  # counterclockwise
    axioms = []
    for i, d in enumerate(dirs):
        right_of, left_of = dirs[(i + 1) % 4], dirs[(i - 1) % 4]  # turning right from North gives East
        axioms.append('(Facing{d}1 <=> ((Facing{d}0 & ~TurnLeft0 & ~TurnRight0) | (Facing{r}0 & TurnRight0)'
                      ' | (Facing{l}0 & TurnLeft0)))'.format(d=d, r=right_of, l=left_of))

    def exactly_one(t):
        syms = ['Facing{}{}'.format(d, t) for d in dirs]
        return '({}) & {}'.format(' | '.join(syms), ' & '.join('~({} & {})'.format(a, b)
                                                                for a, b in itertools.combinations(syms, 2)))

    kb = ' & '.join(axioms + [exactly_one(0), '~(TurnLeft0 & TurnRight0)'])
    assert tt_entails(expr(kb), expr(exactly_one(1)))
    assert tt_entails(expr(kb + ' & FacingNorth0 & TurnLeft0'), expr('FacingWest1'))
    assert tt_entails(expr(kb + ' & FacingNorth0 & TurnRight0'), expr('FacingEast1'))
    assert tt_entails(expr(kb + ' & FacingSouth0 & ~TurnLeft0 & ~TurnRight0'), expr('FacingSouth1'))
