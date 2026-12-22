"""Tests for the exercises new in the 4th edition, chapter 7 (Logical Agents)."""
import itertools

from aima.logic import (conjuncts, dpll_satisfiable, expr, find_pure_symbol, pl_true,
                        prop_symbols, to_cnf, tt_entails, tt_true)


def equivalent(a, b):
    return tt_true(expr('(%s) <=> (%s)' % (a, b)))


def SAT(s):
    return bool(dpll_satisfiable(expr(s) if isinstance(s, str) else s))


# ex_2 ________________________________________________________________________

def test_ch4e7_ex2():
    # 4e/7/PENG
    logic = ['(C | B) & (~C | ~B)', 'C & ~D', '~A | ~(B & D)', 'D']
    # A = alive, B = at (0, 1), C = at (0, 0), D = Wumpus at (0, 1), as in the authors' answer
    english = {'Wumpus at (0, 1)': 'D',
               'at (0, 1) and Wumpus at (0, 1) implies not alive': '(B & D) ==> ~A',
               'at (0, 0) and no Wumpus at (0, 1)': 'C & ~D',
               'at (0, 0) or at (0, 1), not both': '(C | B) & ~(C & B)'}
    matches = {e: [f for f in logic if equivalent(s, f)] for e, s in english.items()}
    assert all(len(m) == 1 for m in matches.values())
    assert sorted(m[0] for m in matches.values()) == sorted(logic)


# ex_3 ________________________________________________________________________

def test_ch4e7_ex3():
    # 4e/7/CNFZ
    steps = {(1, 'a'): '(P <=> Q) <=> ((P ==> Q) & (Q ==> P))',
             (1, 'b'): '(P <=> Q) <=> ((P ==> Q) | (Q ==> P))',
             (1, 'c'): '(P <=> Q) <=> (P & Q)',
             (2, 'a'): '(P ==> Q) <=> (P | ~Q)',
             (2, 'b'): '(P ==> Q) <=> (~P | Q)',
             (2, 'c'): '(P ==> Q) <=> (~P & Q)',
             (3, 'a'): '~(P | Q) <=> (~P & ~Q)',
             (3, 'b'): '~(P | Q) <=> (~P | ~Q)',
             (3, 'c'): '~(P & Q) <=> (~P | ~Q)',
             (4, 'a'): '(P | (Q & R)) <=> (P | Q | R)',
             (4, 'b'): '(P | (Q & R)) <=> ((P | Q) & (P | R))',
             (4, 'c'): '(P | (Q & R)) <=> ((P & Q) | (P & R))'}
    valid = sorted(k for k, s in steps.items() if tt_true(s))
    # as in the authors' answer
    assert valid == [(1, 'a'), (2, 'b'), (3, 'a'), (3, 'c'), (4, 'b')]
    # (b) the stages of Convert-to-CNF-ish, each equivalent to the previous one but the last
    stages = ['A <=> (C | D)',
              '(A ==> (C | D)) & ((C | D) ==> A)',
              '(A | ~(C | D)) & ((C | D) | ~A)',
              '(A | (~C & ~D)) & ((C | D) | ~A)',
              '(A | ~C | ~D) & (C | D | ~A)']
    assert [equivalent(s, t) for s, t in zip(stages, stages[1:])] == [True, True, True, False]
    # (c) the worlds where input and output differ, as in the authors' answer
    A, C, D = expr('A'), expr('C'), expr('D')
    differ = [dict(A=x, C=y, D=z) for x, y, z in itertools.product([False, True], repeat=3)
              if pl_true(expr(stages[0]), {A: x, C: y, D: z})
              != pl_true(expr(stages[-1]), {A: x, C: y, D: z})]
    assert differ == [dict(A=False, C=False, D=True), dict(A=False, C=True, D=False)]
    # the library's to_cnf, unlike the -ish procedure, is equivalent to the input
    assert equivalent(stages[0], to_cnf(stages[0]))


# ex_4 ________________________________________________________________________

def test_ch4e7_ex4():
    # 4e/7/UNCL
    clauses = ['%s | %s | %s' % (a, b, c)
               for a, b, c in itertools.product(['A', '~A'], ['B', '~B'], ['C', '~C'])]
    kb = expr(' & '.join('(%s)' % c for c in clauses))
    assert dpll_satisfiable(kb) is False
    assert tt_entails(kb, expr('A & ~A'))
    # without any one of the clauses the set is satisfiable
    for c in clauses:
        assert SAT(' & '.join('(%s)' % d for d in clauses if d != c))


# ex_5 ________________________________________________________________________

def test_ch4e7_ex5():
    # 4e/7/DCSP
    clauses = conjuncts(expr('(C | D) & (C | ~A) & (~D | A) & (~B | A)'))
    symbols = sorted(prop_symbols(expr('A & B & C & D')), key=str)
    literals = {str(lit) for c in clauses for lit in (c.args if c.op == '|' else [c])}
    pure = {str(s): str(s) in literals for s in symbols
            if (str(s) in literals) != ('~%s' % s in literals)}
    assert pure == {'B': False, 'C': True}  # as in the authors' answer
    s, value = find_pure_symbol(symbols, clauses)
    assert pure[str(s)] == value


# ex_6 ________________________________________________________________________

def test_ch4e7_ex6():
    # 4e/7/LOGS
    H0 = expr('Y <=> (X1 | X2)')
    E = [expr('(X1 & X2) ==> Y'), expr('(X1 & ~X2) ==> Y'), expr('(~X1 & ~X2) ==> ~Y')]
    X1, X2, Y = expr('X1'), expr('X2'), expr('Y')
    models = [{X1: a, X2: b, Y: c} for a, b, c in itertools.product([False, True], repeat=3)]
    # (i) every labeled example is false in exactly one model
    assert all(sum(not pl_true(e, m) for m in models) == 1 for e in E)
    # (j) the truth table of the authors' answer, and H0 entails the examples
    table = [[pl_true(s, m) for s in E + [H0]] for m in models]
    T, F = True, False
    assert table == [[T, T, T, T], [T, T, F, F], [T, T, T, F], [T, T, T, T],
                     [T, F, T, F], [T, T, T, T], [F, T, T, F], [T, T, T, T]]
    examples = E[0] & E[1] & E[2]
    assert tt_entails(H0, examples)
    # (k) only (iii) implements G, as in the authors' answer: it is true exactly
    # when H entails the examples, here for H0 and for a hypothesis that misses E2
    right = set(range(4))
    for H in (H0, expr('Y <=> X2'), expr('Y <=> ~X1')):
        G = tt_entails(H, examples)
        options = [SAT(H & examples), SAT(H & ~examples), not SAT(H & ~examples),
                   not SAT(H & examples)]
        right &= {i for i in range(4) if options[i] == G}
    assert right == {2}
    # (l) the authors' answer says only (iv); (i) gives the label as well, since H and the
    # inputs of U fix Y: checked on U4 (label true under H0) and on a negative example
    for U, label in ((expr('~X1 & X2'), True), (expr('~X1 & ~X2'), False)):
        UY = expr('(%s) ==> Y' % U)
        assert tt_entails(H0 & U, Y if label else ~Y)
        assert [SAT(H0 & U & Y), not SAT(H0 | UY), not SAT(H0 & UY),
                not SAT(H0 & ~UY)] == [label, False, False, label]
