"""Tests for the exercises new in the 4th edition, chapter 13 (Probabilistic Reasoning)."""
import itertools
import math
import random
from fractions import Fraction

from aima.logic import expr, pl_true, prop_symbols
from aima.probability import (BayesNet, DecisionNetwork, DiscreteBayesNet, Factor,
                              JointProbDist, consistent_with, d_separated, elimination_ask,
                              enumerate_joint, enumeration_ask, gibbs_ask, is_independent,
                              likelihood_weighting, markov_blanket, prior_sample,
                              rejection_sampling)
from aima.search import Problem, uniform_cost_search

T, F = True, False


# helpers _____________________________________________________________________

def dag(edges, nodes='', rng=None, cpts=None):
    """A BayesNet with the edges 'A->B C->B ...' (and the isolated nodes), its CPTs
    taken from cpts or else drawn from rng; the nodes are added parents first."""
    pairs = [tuple(e.split('->')) for e in edges.split()]
    names = []
    for v in [v for p in pairs for v in p] + nodes.split():
        if v not in names:
            names.append(v)
    parents = {v: [a for a, b in pairs if b == v] for v in names}
    rng = rng or random.Random(0)
    order = []
    while len(order) < len(names):
        ready = [v for v in names if v not in order and all(p in order for p in parents[v])]
        if not ready:
            raise ValueError('the edges make a cycle: ' + edges)
        order += ready
    specs = []
    for v in order:
        if cpts and v in cpts:
            cpt = cpts[v]
        else:
            cpt = {k: rng.uniform(0.1, 0.9)
                   for k in itertools.product([T, F], repeat=len(parents[v]))}
        specs.append((v, ' '.join(parents[v]), cpt))
    return BayesNet(specs)


def edges_of(bn):
    return {(p, n.variable) for n in bn.nodes for p in n.parents}


def statements(variables, given=()):
    """Every (X, Y, Z) with X before Y in variables and Z a subset of the others,
    each Z extended with the variables of given."""
    result = []
    for X, Y in itertools.combinations(variables, 2):
        rest = [v for v in variables if v not in (X, Y)]
        for k in range(len(rest) + 1):
            for Z in itertools.combinations(rest, k):
                result.append((X, Y, tuple(Z) + tuple(given)))
    return result


def independences(bn, variables=None, given=()):
    """The (X, Y, Z) over variables (all of bn's by default) that bn's structure asserts
    by d-separation; the variables of given are added to every Z."""
    variables = sorted(variables or bn.variables)
    return {(X, Y, Z[:len(Z) - len(given)]) for X, Y, Z in statements(variables, given)
            if d_separated(bn, X, Y, Z)}


def can_represent(G, H, variables=None, given=()):
    """Whether G can represent every distribution of H: G asserts no independence that
    H does not."""
    return independences(G, variables) <= independences(H, variables, given)


def joint(bn):
    """The joint distribution of bn as a JointProbDist."""
    P = JointProbDist(bn.variables)
    for values in itertools.product([T, F], repeat=len(bn.variables)):
        e = dict(zip(bn.variables, values))
        P[values] = math.prod(n.p(e[n.variable], e) for n in bn.nodes)
    return P


def prob(P, event):
    return enumerate_joint([v for v in P.variables if v not in event], dict(event), P)


def independent(P, X, Y, Z=()):
    """Whether X and Y are independent given Z in the JointProbDist P, by is_independent
    on each slice of P with the values of Z fixed."""
    for z in itertools.product([T, F], repeat=len(Z)):
        z = dict(zip(Z, z))
        S = JointProbDist([X, Y])
        for x, y in itertools.product([T, F], repeat=2):
            S[x, y] = prob(P, {X: x, Y: y, **z}) / prob(P, z)
        if not is_independent([X, Y], S):
            return False
    return True


def fits(G, P):
    """Whether P factorizes as the product of its conditionals P(X | parents in G)."""
    parents = {n.variable: n.parents for n in G.nodes}
    for values, p in P.prob.items():
        e = dict(zip(P.variables, values))
        q = math.prod(prob(P, {v: e[v] for v in [X] + parents[X]})
                      / prob(P, {v: e[v] for v in parents[X]}) for X in parents)
        if not math.isclose(p, q, rel_tol=1e-9):
            return False
    return True


def close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


# ex_2 ________________________________________________________________________

DAGS = {1: '', 2: 'A->C', 3: 'B->A B->C', 4: 'A->B A->C B->C', 5: 'A->B B->C', 6: 'A->B C->B'}


def test_ch4e13_ex2():
    # 4e/13/DAGS
    rng = random.Random(2)
    for given in ('C->B C->A B->A', 'A->B B->C'):
        H = dag(given, rng=rng)
        P = joint(H)
        by_dsep = {g for g, s in DAGS.items() if can_represent(dag(s, 'A B C'), H)}
        # d-separation and fitting the CPTs of the graph to a generic P agree
        assert by_dsep == {g for g, s in DAGS.items() if fits(dag(s, 'A B C'), P)}


# ex_3 ________________________________________________________________________

def minimal(G, ok):
    """Whether G satisfies ok and loses it when any one of its edges is removed."""
    if not ok(G):
        return False
    for edge in edges_of(G):
        rest = ' '.join('%s->%s' % e for e in edges_of(G) - {edge})
        if ok(dag(rest, ' '.join(G.variables))):
            return False
    return True


def test_ch4e13_ex3():
    # 4e/13/ABDE
    rng = random.Random(3)
    N = dag('A->C B->C C->D C->E', rng=rng)
    P = joint(N)
    # (a) P(A, B, D, E), (b) given A = a, (c) given D = d, E = e: the nets of the authors'
    # answer represent it and no edge can be removed
    marginal = dag('A->D A->E B->D B->E D->E')
    assert minimal(marginal, lambda G: can_represent(G, N, list('ABDE')))
    Q = JointProbDist(list('ABDE'))
    for values in itertools.product([T, F], repeat=4):
        Q[values] = prob(P, dict(zip('ABDE', values)))
    assert fits(marginal, Q)
    given_a = dag('B->C C->D C->E')
    assert minimal(given_a, lambda G: can_represent(G, N, list('BCDE'), ('A',)))
    given_de = dag('A->B A->C B->C')
    assert minimal(given_de, lambda G: can_represent(G, N, list('ABC'), ('D', 'E')))


# ex_4 ________________________________________________________________________

RMVE = [('A->D B->D B->F C->F D->E E->F', [('A', 'B', 'F'), ('A', 'F', 'D'), ('B', 'C', '')]),
        ('A->B A->D B->C B->D B->E C->E C->F D->E E->F',
         [('A', 'D', 'B'), ('A', 'F', 'C'), ('C', 'D', 'B')])]


def removals(edges, relations):
    """The smallest sets of edges whose removal makes every relation (X, Y, Z) hold."""
    edges = edges.split()
    nodes = ' '.join({v for e in edges for v in e.split('->')})
    for k in range(len(edges) + 1):
        found = [set(cut) for cut in itertools.combinations(edges, k)
                 if all(d_separated(dag(' '.join(e for e in edges if e not in cut), nodes),
                                    X, Y, list(Z)) for X, Y, Z in relations)]
        if found:
            return found


def test_ch4e13_ex4():
    # 4e/13/RMVE
    rng = random.Random(4)
    for edges, relations in RMVE:
        nodes = ' '.join({v for e in edges.split() for v in e.split('->')})
        for cut in removals(edges, relations):
            P = joint(dag(' '.join(e for e in edges.split() if e not in cut), nodes, rng))
            # the relations hold in the numbers too
            assert all(independent(P, X, Y, list(Z)) for X, Y, Z in relations)
            # and no smaller cut would do
            for c in cut:
                smaller = ' '.join(e for e in edges.split() if e not in cut - {c})
                assert not all(d_separated(dag(smaller, nodes), X, Y, list(Z))
                               for X, Y, Z in relations)


# ex_5 ________________________________________________________________________

def reverse(edges):
    return ' '.join('%s->%s' % tuple(reversed(e.split('->'))) for e in edges.split())


def fewest_arrows(original, nodes):
    """The fewest arrows to add to the reversed net so that it can represent every
    distribution of the original one."""
    target = independences(dag(original, nodes))
    reversed_edges = reverse(original)
    candidates = ['%s->%s' % (a, b) for a, b in itertools.permutations(nodes.split(), 2)
                  if '%s->%s' % (a, b) not in reversed_edges.split()
                  and '%s->%s' % (b, a) not in reversed_edges.split()]
    for k in range(len(candidates) + 1):
        for extra in itertools.combinations(candidates, k):
            edges = ' '.join((reversed_edges,) + extra)
            if acyclic(edges) and independences(dag(edges, nodes)) <= target:
                return k


def acyclic(edges):
    pairs = [tuple(e.split('->')) for e in edges.split()]
    nodes = {v for p in pairs for v in p}
    done = set()
    while len(done) < len(nodes):
        ready = {v for v in nodes - done if all(a in done for a, b in pairs if b == v)}
        if not ready:
            return False
        done |= ready
    return True


def test_ch4e13_ex5():
    # 4e/13/REVB
    pairs = [('A->B', 'A B C', 'B->A'),
             ('A->B C->B', 'A B C', 'B->A B->C A->C'),
             ('D->A B->D B->E B->C', 'A B C D E', 'A->D D->B E->B C->B D->C D->E E->C')]
    for original, nodes, answer in pairs:
        G0 = dag(original, nodes)
        # the nets of the authors' answer can represent the original, with the fewest arrows
        assert can_represent(dag(answer, nodes), G0)
        assert fewest_arrows(original, nodes) == len(answer.split()) - len(original.split())


# ex_6 ________________________________________________________________________

def all_dags(nodes):
    """Every DAG over nodes, as a string of edges, fewest edges first."""
    pairs = list(itertools.combinations(nodes.split(), 2))
    found = []
    for choice in itertools.product((None, 0, 1), repeat=len(pairs)):
        edges = ' '.join('%s->%s' % ((a, b) if c == 0 else (b, a))
                         for (a, b), c in zip(pairs, choice) if c is not None)
        if acyclic(edges):
            found.append(edges)
    return sorted(found, key=lambda e: len(e.split()))


def satisfies(G, holds, fails):
    return all(d_separated(G, X, Y, list(Z)) for X, Y, Z in holds) and \
        not any(d_separated(G, X, Y, list(Z)) for X, Y, Z in fails)


def test_ch4e13_ex6():
    # 4e/13/MINB
    rng = random.Random(6)
    parts = [('A B C', [('A', 'B', '')], [('A', 'B', 'C')]),
             ('A B C D', [('A', 'D', 'C'), ('A', 'B', ''), ('B', 'C', '')], [('A', 'B', 'D')]),
             ('A B C D', [('A', 'B', ''), ('C', 'D', 'AB')], [('C', 'D', 'A'), ('C', 'D', 'B')])]
    for nodes, holds, fails in parts:
        good = [e for e in all_dags(nodes) if satisfies(dag(e, nodes), holds, fails)]
        fewest = [e for e in good if len(e.split()) == len(good[0].split())] if good else []
        # each structure with the fewest arrows meets the constraints in the numbers too
        for edges in fewest:
            P = joint(dag(edges, nodes, rng))
            assert all(independent(P, X, Y, list(Z)) for X, Y, Z in holds)
            assert not any(independent(P, X, Y, list(Z)) for X, Y, Z in fails)


# ex_7 ________________________________________________________________________

def naive_bayes_posterior(P, cls, features, e, flat=()):
    """P(cls | e) under the naive Bayes model with the class prior and the P(feature |
    cls) of P, the features in flat given the same conditional for both classes."""
    scores = {}
    for c in (T, F):
        score = prob(P, {cls: c})
        for f in features:
            if f in flat:
                score *= 0.5
            else:
                score *= prob(P, {f: e[f], cls: c}) / prob(P, {cls: c})
        scores[c] = score
    return scores[T] / sum(scores.values())


def test_ch4e13_ex7():
    # 4e/13/BFSH
    rng = random.Random(7)
    first = dag('F->W F->C W->R', rng=rng)
    second = dag('F->A F->B A->W B->R B->C', rng=rng)
    # (a) the naive Bayes assumption fails, but P(F | W, C, R) = P(F | W, C), so naive Bayes
    # with a flat P(R | F) gives the true posterior, as in the authors' answer
    assert not d_separated(first, 'W', 'R', 'F')
    assert d_separated(first, 'F', 'R', ['W', 'C'])
    P = joint(first)
    for w, c, r in itertools.product([T, F], repeat=3):
        e = {'W': w, 'C': c, 'R': r}
        assert close(enumeration_ask('F', e, first)[T],
                     naive_bayes_posterior(P, 'F', 'WCR', e, flat='R'))
    # (b) R and C are dependent given F, and naive Bayes cannot represent the posterior
    assert not d_separated(second, 'R', 'C', 'F')
    Q = JointProbDist(['F', 'W', 'C', 'R'])
    PQ = joint(second)
    for values in itertools.product([T, F], repeat=4):
        Q[values] = prob(PQ, dict(zip('FWCR', values)))
    assert any(not close(enumeration_ask('F', e, second)[T],
                         naive_bayes_posterior(Q, 'F', 'WCR', e, flat=flat))
               for e in ({'W': w, 'C': c, 'R': r}
                         for w, c, r in itertools.product([T, F], repeat=3))
               for flat in ('', 'W', 'C', 'R'))


# ex_8 ________________________________________________________________________

def test_ch4e13_ex8():
    # 4e/13/MRBL
    rng = random.Random(8)
    edges = 'A->B A->Y Y->C B->C Y->D E->D D->F C->G'
    net = dag(edges, rng=rng)
    blanket = sorted(markov_blanket(net, 'Y'))
    others = [v for v in net.variables if v not in blanket + ['Y']]
    # without Y, its children's CPTs (now given fewer parents) reset at random
    reduced = dag(' '.join(e for e in edges.split() if 'Y' not in e), 'Y',
                  rng=rng, cpts={n.variable: n.cpt for n in net.nodes
                                 if n.variable != 'Y' and 'Y' not in n.parents})
    for values in itertools.product([T, F], repeat=len(blanket)):
        mb = dict(zip(blanket, values))
        for X in others:
            assert close(enumeration_ask(X, mb, net)[T], enumeration_ask(X, mb, reduced)[T])


# ex_10 _______________________________________________________________________

BNCI = 'A->B A->C B->D B->F C->D D->E'


def test_ch4e13_ex10():
    # 4e/13/BNCI
    net = dag(BNCI, rng=random.Random(10))
    P = joint(net)
    for X, Y, Z in [('A', 'E', ''), ('B', 'C', 'A'), ('F', 'C', 'A'), ('B', 'C', 'AE')]:
        # d-separation and the numbers of a generic net agree
        assert d_separated(net, X, Y, list(Z)) == independent(P, X, Y, list(Z))


# ex_11 _______________________________________________________________________

def test_ch4e13_ex11():
    # 4e/13/CIBN
    net = dag('A->B A->C B->D C->D C->F D->F D->E E->G F->H', rng=random.Random(11))
    queries = [('B', 'C', ''), ('B', 'C', 'G'), ('B', 'C', 'H'), ('A', 'D', 'G'),
               ('A', 'D', 'H'), ('B', 'C', 'AF'), ('F', 'B', 'DA'), ('F', 'B', 'DC')]
    # only (viii) is guaranteed, the rest undetermined, as in the authors' answer
    assert [d_separated(net, X, Y, list(Z)) for X, Y, Z in queries] == [F] * 7 + [T]


# ex_12 _______________________________________________________________________

TFBN = 'A->D A->E B->D B->E B->F C->E C->F D->G D->H E->G E->H E->K F->H F->K'


def test_ch4e13_ex12():
    # 4e/13/TFBN
    net = dag(TFBN, rng=random.Random(12))
    queries = [('A', 'C', ''), ('A', 'C', 'E'), ('A', 'C', 'G'), ('A', 'K', ''),
               ('A', 'G', 'DEF'), ('A', 'B', 'DEF'), ('A', 'C', 'DFK'), ('A', 'G', 'D')]
    for X, Y, Z in queries:
        # d-separation agrees with variable elimination on a generic net
        if d_separated(net, X, Y, list(Z)):
            for e in itertools.product([T, F], repeat=len(Z)):
                e = dict(zip(Z, e))
                assert close(elimination_ask(X, {**e, Y: T}, net)[T],
                             elimination_ask(X, {**e, Y: F}, net)[T])
        else:
            assert any(not close(elimination_ask(X, {**dict(zip(Z, e)), Y: T}, net)[T],
                                 elimination_ask(X, {**dict(zip(Z, e)), Y: F}, net)[T])
                       for e in itertools.product([T, F], repeat=len(Z)))


# ex_13 _______________________________________________________________________

def test_ch4e13_ex13():
    # 4e/13/BNNT
    P = joint(dag('X->Y Y->Z', rng=random.Random(13)))

    def c(event, given=''):
        return lambda e: (prob(P, {v: e[v] for v in event + given})
                          / prob(P, {v: e[v] for v in given}))

    def product(*fs):
        return lambda e: math.prod(f(e) for f in fs)

    factorizations = [product(c('X'), c('Y', 'X'), c('Z', 'XY')),
                      product(c('X'), c('Y', 'X'), c('Z', 'Y')),
                      product(c('X'), c('Y', 'Z'), c('Z', 'X')),
                      product(c('Z'), c('Y', 'Z'), c('X', 'YZ')),
                      product(c('Z'), c('Y', 'Z'), c('X', 'Y'))]
    # (i), (ii), (iv), (v) true and (iii) false, as in the authors' answer
    assert [all(close(f(dict(zip('XYZ', v))), P[v]) for v in itertools.product([T, F], repeat=3))
            for f in factorizations] == [T, T, F, T, T]


# ex_14 _______________________________________________________________________

def test_ch4e13_ex14():
    # 4e/13/PRRV
    rng = random.Random(14)
    P = joint(dag('A->B A->C B->C', rng=rng))

    # Q is the net B <- A -> C with the conditionals of P, and it gives them back
    def given_a(P, X, a):
        return prob(P, {'A': a, X: T}) / prob(P, {'A': a})

    def make_q(P):
        return BayesNet([('A', '', prob(P, {'A': T})),
                         ('B', 'A', {a: given_a(P, 'B', a) for a in (T, F)}),
                         ('C', 'A', {a: given_a(P, 'C', a) for a in (T, F)})])

    Q = make_q(P)
    for a in (T, F):
        assert close(enumeration_ask('B', {'A': a}, Q)[T], given_a(P, 'B', a))
        assert close(enumeration_ask('C', {'A': a}, Q)[T], given_a(P, 'C', a))
    assert independent(joint(Q), 'B', 'C', ['A'])
    # when B and C are independent given A in P as well, Q is P
    P2 = joint(dag('A->B A->C', rng=rng))
    assert all(close(joint(make_q(P2))[v], P2[v]) for v in P2.prob)


# ex_15 _______________________________________________________________________

CDBV = {1: 'X->Y Y->Z', 2: 'X->Z W->Y', 3: 'X->Y W->Y Z->Y', 4: 'Y->X W->X Z->W',
        5: 'X->Y Z->W', 6: 'X->Y W->Z'}


def test_ch4e13_ex15():
    # 4e/13/CDBV
    # a joint consistent with the tables (1 is True): P(W) = .6 whatever X, and P(W | Z)
    # fixes P(Z = 0) = 2/3
    net = BayesNet([('X', '', 0.25), ('Y', 'X', {F: 0.7, T: 0.9}),
                    ('Z', '', 1 / 3), ('W', 'Z', {F: 0.8, T: 0.2})])
    for x in (T, F):
        assert close(enumeration_ask('W', {'X': x}, net)[T], 0.6)
    for z, w in ((F, 0.8), (T, 0.2)):
        assert close(enumeration_ask('W', {'Z': z}, net)[T], w)
    P = joint(net)
    # W is independent of X, and the dependences X-Y and W-Z are what a net must keep
    assert independent(P, 'W', 'X')
    assert not independent(P, 'X', 'Y') and not independent(P, 'W', 'Z')

    def ok(G):
        return not d_separated(G, 'X', 'Y') and not d_separated(G, 'W', 'Z')

    # 4, 5, 6 can represent it, and 5, 6 are minimal, as in the authors' answer
    assert [g for g, s in CDBV.items() if ok(dag(s, 'W X Y Z'))] == [4, 5, 6]
    assert [g for g, s in CDBV.items() if minimal(dag(s, 'W X Y Z'), ok)] == [5, 6]


# ex_16 _______________________________________________________________________

def test_ch4e13_ex16():
    # 4e/13/ABCE
    # the figure: centre -> top right, centre -> bottom left, top right -> top left,
    # top right -> D, D -> bottom left, bottom left -> top left
    rng = random.Random(16)
    assertions = [('A', 'B', 'DE'), ('E', 'D', 'B'), ('E', 'C', 'AB'), ('C', 'D', 'AB')]
    labelings = []
    for centre, tr, tl, bl in itertools.permutations('ABCE'):
        edges = ' '.join('%s->%s' % e for e in [(centre, tr), (centre, bl), (tr, tl), (tr, 'D'),
                                                ('D', bl), (bl, tl)])
        if all(d_separated(dag(edges), X, Y, list(Z)) for X, Y, Z in assertions):
            labelings.append(edges)
    assert labelings
    for edges in labelings:
        P = joint(dag(edges, rng=rng))
        assert all(independent(P, X, Y, list(Z)) for X, Y, Z in assertions)


# ex_17 _______________________________________________________________________

DSEP = 'A->B B->C B->D C->E C->F D->F D->G'


class DSeparationProblem(Problem):
    """The search problem of the authors' answer: a state is a node and the direction,
    'up' (entered from a child) or 'down' (entered from a parent), of an active trail
    from X; the goal is any state at Y."""

    def __init__(self, bn, X, Y, Z):
        super().__init__((X, 'up'))
        self.Y, self.Z = Y, set(Z)
        self.parents = {n.variable: n.parents for n in bn.nodes}
        self.children = {v: [w for w in bn.variables if v in self.parents[w]]
                         for v in bn.variables}
        self.ancestors = set()
        frontier = list(self.Z)
        while frontier:
            v = frontier.pop()
            if v not in self.ancestors:
                self.ancestors.add(v)
                frontier.extend(self.parents[v])

    def actions(self, state):
        v, direction = state
        moves = []
        if v not in self.Z:
            if direction == 'up':
                moves += [(p, 'up') for p in self.parents[v]]
            moves += [(c, 'down') for c in self.children[v]]
        elif direction == 'down':
            moves += [(p, 'up') for p in self.parents[v]]
        if direction == 'down' and v not in self.Z and v in self.ancestors:
            moves += [(p, 'up') for p in self.parents[v]]
        return moves

    def result(self, state, action):
        return action

    def goal_test(self, state):
        return state[0] == self.Y and state[0] not in self.Z


def test_ch4e13_ex17():
    # 4e/13/DSEP
    net = dag(DSEP)
    # (a) as in the authors' answer
    assert [v for v in 'ACDFG' if d_separated(net, 'E', v, ['B'])] == ['A', 'D', 'G']
    assert [v for v in 'ACDE' if d_separated(net, 'G', v, ['B', 'F'])] == ['A']
    # (b) the search problem finds Y exactly when X and Y are not d-separated
    for X, Y in itertools.permutations(net.variables, 2):
        for k in range(3):
            for Z in itertools.combinations([v for v in net.variables if v not in (X, Y)], k):
                found = uniform_cost_search(DSeparationProblem(net, X, Y, Z), display=False)
                assert (found is None) == d_separated(net, X, Y, Z)


# ex_18 _______________________________________________________________________

def test_ch4e13_ex18():
    # 4e/13/MUMP
    # the CPTs of the figure: P(+i) = .8, P(+r) = .4, P(+m | I, R)
    net = BayesNet([('I', '', 0.8), ('R', '', 0.4),
                    ('M', 'I R', {(T, T): 0.0, (T, F): 0.0, (F, T): 0.7, (F, F): 0.2})])
    P = joint(net)
    # (a) the rows given in the question, and the completed table sums to 1
    given = {(F, T, T): 0.056, (F, T, F): 0.024, (F, F, T): 0.024, (F, F, F): 0.096}
    for (i, r, m), p in given.items():
        assert close(P[dict(I=i, R=r, M=m)], p)
    assert close(sum(P.prob.values()), 1)
    # (b), (c) enumeration agrees with the sums over the table and with elimination
    assert close(enumeration_ask('M', {}, net)[T], prob(P, {'M': T}))
    assert close(enumeration_ask('R', {'M': T}, net)[T],
                 prob(P, {'R': T, 'M': T}) / prob(P, {'M': T}))
    assert close(enumeration_ask('R', {'M': T}, net)[T], elimination_ask('R', {'M': T}, net)[T])
    # (d) on the net of the second figure, d-separation agrees with a generic net
    big = dag('V->I V->R F->R I->M R->M', rng=random.Random(18))
    Q = joint(big)
    for X, Y, Z in [('V', 'M', 'IR'), ('V', 'M', 'R'), ('M', 'F', 'R'), ('V', 'F', ''),
                    ('V', 'F', 'M'), ('V', 'F', 'I')]:
        assert d_separated(big, X, Y, list(Z)) == independent(Q, X, Y, list(Z))


# ex_19 _______________________________________________________________________

def test_ch4e13_ex19():
    # 4e/13/NINE
    edges = ' '.join('X%d%d->X%d%d' % (i, j, i, j + 1) for i in (1, 2, 3) for j in (1, 2)) + ' ' + \
        ' '.join('X%d%d->X%d%d' % (i, j, i + 1, j) for i in (1, 2) for j in (1, 2, 3))
    net = dag(edges)
    others = [v for v in net.variables if v != 'X31']

    def separated(Z):
        return sorted(v for v in others if v not in Z and d_separated(net, 'X31', v, Z))

    # as in the authors' answer (which marks (c) to be checked: it is right)
    assert separated([]) == []
    assert separated(['X11']) == ['X12', 'X13']
    assert separated(['X11', 'X33']) == []


# ex_20 _______________________________________________________________________

def orientations(skeleton):
    """Every acyclic orientation of the undirected edges 'A-B B-C ...'."""
    pairs = [tuple(e.split('-')) for e in skeleton.split()]
    for flips in itertools.product((0, 1), repeat=len(pairs)):
        edges = ' '.join('%s->%s' % ((a, b) if f == 0 else (b, a))
                         for (a, b), f in zip(pairs, flips))
        if acyclic(edges):
            yield edges


def test_ch4e13_ex20():
    # 4e/13/EDGD
    rng = random.Random(20)
    parts = [('A-B B-C C-D C-E B-F F-G G-H',
              [('D', 'G', ''), ('D', 'E', ''), ('H', 'F', '')], [('D', 'A', '')]),
             ('B-C C-D C-E B-F F-G G-C', [('D', 'F', ''), ('D', 'E', '')], [('D', 'G', '')])]
    for skeleton, holds, fails in parts:
        found = [e for e in orientations(skeleton) if satisfies(dag(e), holds, fails)]
        assert found
        for edges in found:
            P = joint(dag(edges, rng=rng))
            assert all(independent(P, X, Y, list(Z)) for X, Y, Z in holds)
            assert not any(independent(P, X, Y, list(Z)) for X, Y, Z in fails)


# ex_21 _______________________________________________________________________

PABC = {1: '', 2: 'A->B', 3: 'A->C', 4: 'C->A', 5: 'A->B A->C C->B', 6: 'A->B A->C',
        7: 'A->C C->B', 8: 'B->C C->A'}


def test_ch4e13_ex21():
    # 4e/13/PABC
    rng = random.Random(21)
    holds = []
    for g, edges in PABC.items():
        P = joint(dag(edges, 'A B C', rng))
        numbers = all(close(prob(P, {'A': a, 'B': b}) * prob(P, {'C': c}),
                            prob(P, {'A': a}) * prob(P, {'B': b, 'C': c}))
                      for a, b, c in itertools.product([T, F], repeat=3))
        # the equation holds exactly when B is independent of A and C
        assert numbers == d_separated(dag(edges, 'A B C'), 'B', ['A', 'C'])
        if numbers:
            holds.append(g)
    assert holds == [1, 3, 4]  # as in the authors' answer


# ex_22 _______________________________________________________________________

GTEN = {1: '', 2: 'A->B', 3: 'B->C', 4: 'A->C B->C', 5: 'C->A C->B', 6: 'B->A B->C',
        7: 'C->A A->B', 8: 'C->B B->A', 9: 'A->B A->C B->C', 10: 'B->A C->A B->C'}
BTEN = {1: 'C->A', 2: 'A->B B->C', 3: 'A->B C->B'}


def test_ch4e13_ex22():
    # 4e/13/GTEN
    rng = random.Random(22)
    for b, edges in BTEN.items():
        # d-separation and fitting each G to a generic distribution of B agree
        P = joint(dag(edges, 'A B C', rng))
        assert {g for g, s in GTEN.items() if can_represent(dag(s, 'A B C'), dag(edges, 'A B C'))} \
            == {g for g, s in GTEN.items() if fits(dag(s, 'A B C'), P)}


# ex_23 _______________________________________________________________________

def doom():
    return BayesNet([('E', '', 0.4), ('M', '', 0.1),
                     ('S', 'E M', {(T, T): 1.0, (T, F): 0.8, (F, T): 0.3, (F, F): 0.1}),
                     ('B', 'M', {T: 1.0, F: 0.1})])


def test_ch4e13_ex23():
    # 4e/13/DOOM
    net = doom()
    P = joint(net)
    # as in the authors' answer
    assert round(P[dict(E=F, S=F, M=F, B=F)], 4) == 0.4374
    assert round(enumeration_ask('B', {}, net)[T], 4) == 0.19
    assert round(enumeration_ask('M', {'B': T}, net)[T], 4) == 0.5263
    assert round(enumeration_ask('M', {'S': T, 'B': T, 'E': T}, net)[T], 4) == 0.5814
    assert round(enumeration_ask('E', {'M': T}, net)[T], 4) == 0.4
    assert close(elimination_ask('M', {'S': T, 'B': T, 'E': T}, net)[T],
                 enumeration_ask('M', {'S': T, 'B': T, 'E': T}, net)[T])


# ex_24 _______________________________________________________________________

def test_ch4e13_ex24():
    # 4e/13/BGEN
    cpt = {'G': 0.1, 'A': {T: 1.0, F: 0.1}, 'B': 0.4,
           'S': {(T, T): 1.0, (T, F): 0.9, (F, T): 0.8, (F, F): 0.1}}
    net = BayesNet([('G', '', cpt['G']), ('A', 'G', cpt['A']), ('B', '', cpt['B']),
                    ('S', 'A B', cpt['S'])])
    queries = [('A', {}), ('A', {'B': T}), ('A', {'S': T, 'B': T}), ('G', {'A': T}),
               ('G', {'B': T})]
    # enumeration and elimination agree, and (a) is the product of the CPT entries
    for X, e in queries:
        assert close(enumeration_ask(X, e, net)[T], elimination_ask(X, e, net)[T])
    assert close(joint(net)[dict(G=T, A=T, B=T, S=T)],
                 cpt['G'] * cpt['A'][T] * cpt['B'] * cpt['S'][T, T])
    # G and B are d-separated, and the numbers agree
    assert d_separated(net, 'G', 'B') and d_separated(net, 'A', 'B')
    assert close(enumeration_ask('G', {'B': T}, net)[T], enumeration_ask('G', {}, net)[T])


# ex_25 _______________________________________________________________________

def test_ch4e13_ex25():
    # 4e/13/BTST
    net = BayesNet([('A', '', 0.1), ('B', '', 0.5), ('T', 'A', {T: 1.0, F: 0.2}),
                    ('S', 'A B', {(T, T): 1.0, (T, F): 0.8, (F, T): 1.0, (F, F): 0.0})])
    # as in the authors' answer
    assert close(joint(net)[dict(A=F, B=T, T=F, S=T)], 0.36)
    assert close(enumeration_ask('A', {'B': T}, net)[T], 0.1)
    assert close(enumeration_ask('A', {'T': T, 'S': T, 'B': T}, net)[T], 5 / 14)
    assert close(enumeration_ask('A', {'T': T, 'S': T}, net)[T], 0.5)
    # (e) a common cause G of A and B removes A independent of B, and B of T
    aged = dag('G->A G->B A->T A->S B->S')
    assert not d_separated(aged, 'A', 'B') and not d_separated(aged, 'B', 'T')
    # (f) on the net of the second figure: only (ii) guaranteed, as in the authors' answer
    second = dag('U->V U->W V->X W->X X->Y X->Z W->Z')
    queries = [('V', 'W', ''), ('V', 'W', 'U'), ('V', 'W', 'UY'), ('V', 'Z', 'UX'), ('X', 'Z', 'W')]
    assert [d_separated(second, X, Y, list(Z)) for X, Y, Z in queries] == [F, T, F, F, F]


# ex_26 _______________________________________________________________________

def test_ch4e13_ex26():
    # 4e/13/BJNT
    pa, pb = 0.25, 0.75
    pc = {(T, T): 1.0, (T, F): 0.0, (F, T): 0.5, (F, F): 0.0}
    net = BayesNet([('A', '', pa), ('B', '', pb), ('C', 'A B', pc)])
    P = joint(net)
    # (a) the joint is P(A) P(B) P(C | A, B)
    for a, b, c in itertools.product([T, F], repeat=3):
        assert close(P[dict(A=a, B=b, C=c)], (pa if a else 1 - pa) * (pb if b else 1 - pb)
                     * (pc[a, b] if c else 1 - pc[a, b]))
    # (b)-(d) enumeration agrees with the sums over the joint and with elimination
    assert close(enumeration_ask('C', {}, net)[T], prob(P, {'C': T}))
    assert close(enumeration_ask('A', {'B': T}, net)[T] * enumeration_ask('B', {}, net)[T],
                 prob(P, {'A': T, 'B': T}))
    assert close(enumeration_ask('A', {'B': T, 'C': T}, net)[T]
                 * elimination_ask('B', {'C': T}, net)[T],
                 prob(P, {'A': T, 'B': T, 'C': T}) / prob(P, {'C': T}))


# ex_27 _______________________________________________________________________

def test_ch4e13_ex27():
    # 4e/13/BJTW
    net = BayesNet([('A', '', 0.8), ('B', 'A', {T: 0.8, F: 0.5}), ('C', 'B', {T: 0.8, F: 0.5}),
                    ('D', 'B', {T: 0.7, F: 0.1})])
    # as in the authors' answer
    assert close(enumeration_ask('A', {}, net)[T], 0.8)
    assert close(joint(net)[dict(A=T, B=F, C=F, D=T)], 0.008)
    assert round(enumeration_ask('A', {'B': F, 'C': F, 'D': T}, net)[T], 3) == 0.615


# ex_28 _______________________________________________________________________

def test_ch4e13_ex28():
    # 4e/13/PACL
    # (a), (b) P -> W with 5 pellets out of 20
    small = BayesNet([('P', '', 5 / 20), ('W', 'P', {T: 0.7, F: 0.2})])
    assert close(enumeration_ask('W', {}, small)[T], elimination_ask('W', {}, small)[T])
    assert close(enumeration_ask('P', {'W': T}, small)[T],
                 elimination_ask('P', {'W': T}, small)[T])
    # (c), (d) the net of the figure
    net = BayesNet([('M', '', 0.5), ('P', '', 0.25),
                    ('W', 'M P', {(T, T): 0.6, (T, F): 0.1, (F, T): 0.8, (F, F): 0.3}),
                    ('B', 'P', {T: 0.8, F: 0.4})])
    P = joint(net)
    assert close(P[dict(M=F, P=T, W=T, B=F)],
                 enumeration_ask('M', {}, net)[F] * enumeration_ask('P', {'M': F}, net)[T]
                 * enumeration_ask('W', {'M': F, 'P': T}, net)[T]
                 * enumeration_ask('B', {'M': F, 'P': T, 'W': T}, net)[F])
    for X, Y, Z in [('W', 'B', ''), ('W', 'B', 'P'), ('M', 'P', ''), ('M', 'P', 'W'),
                    ('M', 'B', ''), ('M', 'B', 'P'), ('M', 'B', 'W')]:
        assert d_separated(net, X, Y, list(Z)) == independent(P, X, Y, list(Z))
    # (e)-(g) the half table of the question is the joint of the net but for its first
    # entry, .08, where the CPTs of the figure give .5 * .25 * .6 * .8 = .06
    half = {(T, T, T, T): 0.08, (T, T, T, F): 0.015, (T, T, F, T): 0.04, (T, T, F, F): 0.01,
            (T, F, T, T): 0.015, (T, F, T, F): 0.0225, (T, F, F, T): 0.135, (T, F, F, F): 0.2025}
    for (m, p, w, b), q in half.items():
        assert close(P[dict(M=m, P=p, W=w, B=b)], q) == ((m, p, w, b) != (T, T, T, T))
    assert close(P[dict(M=T, P=T, W=T, B=T)], 0.06)
    # and fighting or running is decided by a decision network on it
    decision = DecisionNetwork('Fight', enumeration_ask, actions=['fight', 'run'],
                               utility=lambda a, s: -1 if a == 'run' else (10 if s['W'] else -5),
                               utility_parents=['W'],
                               node_specs=[(n.variable, ' '.join(n.parents), n.cpt)
                                           for n in net.nodes])
    e = {'M': T, 'B': T}
    win = enumeration_ask('W', e, net)[T]
    assert close(decision.get_expected_utility('fight', e), 10 * win - 5 * (1 - win))
    assert decision.best_action(e) == max(['fight', 'run'],
                                          key=lambda a: decision.get_expected_utility(a, e))


# ex_30 _______________________________________________________________________

ELIM = ('A->G B->G G->M C->H M->H M->I I->D I->E M->L L->F L->K M->N N->J N->O J->O '
        'M->P M->Q P->R Q->R')


def ancestors(bn, variables):
    parents = {n.variable: n.parents for n in bn.nodes}
    found, frontier = set(), list(variables)
    while frontier:
        v = frontier.pop()
        if v not in found:
            found.add(v)
            frontier.extend(parents[v])
    return found


def test_ch4e13_ex30():
    # 4e/13/ELIM
    rng = random.Random(30)
    net = dag(ELIM, rng=rng)
    keep = ancestors(net, ['Q', 'E'])
    pruned = BayesNet([(n.variable, ' '.join(n.parents), n.cpt) for n in net.nodes
                       if n.variable in keep])
    # the variables that are not ancestors of the query or of the evidence can be dropped
    assert close(elimination_ask('Q', {'E': T}, net)[T], enumeration_ask('Q', {'E': T}, pruned)[T])
    assert len(keep) < len(net.variables)


# ex_31 _______________________________________________________________________

def elmu():
    return dag('U->W V->W V->X V->T W->Y X->Y T->Z', rng=random.Random(31))


def largest(trace):
    return max(len(scope) for var, scope in trace)


def test_ch4e13_ex31():
    # 4e/13/ELMU
    net = elmu()
    trace = []
    posterior = elimination_ask('Z', {'Y': T}, net, order=list('UVWTX'), trace=trace)
    # the factors of the authors' answer, +y left out
    assert [(v, sorted(s)) for v, s in trace] == \
        [('U', ['V', 'W']), ('V', ['T', 'W', 'X']), ('W', ['T', 'X']), ('T', ['X', 'Z']),
         ('X', ['Z'])]
    assert close(posterior[T], enumeration_ask('Z', {'Y': T}, net)[T])
    # (d) T, X, W, U, V keeps every factor at 2 variables, the fewest of any order
    trace = []
    elimination_ask('Z', {'Y': T}, net, order=list('TXWUV'), trace=trace)
    assert largest(trace) == 2
    best = []
    for order in itertools.permutations('UVWTX'):
        steps = []
        elimination_ask('Z', {'Y': T}, net, order=list(order), trace=steps)
        best.append(largest(steps))
    assert min(best) == 2


# ex_33 _______________________________________________________________________

class EliminationOrder(Problem):
    """The search of the authors' answer: a state is the tuple of the variables
    eliminated so far, an action eliminates one more, and its cost is the size of the
    table that the join step creates, i.e., of the product of the factors that
    mention the variable, before it is summed out."""

    def __init__(self, bn, X, e):
        self.bn, self.X, self.e = bn, X, e
        self.hidden = [v for v in bn.variables if v != X and v not in e]
        super().__init__(())

    def actions(self, state):
        return [v for v in self.hidden if v not in state]

    def result(self, state, action):
        return state + (action,)

    def goal_test(self, state):
        return len(state) == len(self.hidden)

    def path_cost(self, c, state1, action, state2):
        trace = []
        rest = [v for v in self.hidden if v not in state2]
        elimination_ask(self.X, self.e, self.bn, order=list(state2) + rest, trace=trace)
        var, scope = trace[len(state1)]
        return c + 2 ** len(scope | {var})


def test_ch4e13_ex33():
    # 4e/13/ELMO
    net = dag('A->B B->C B->D C->E D->E', rng=random.Random(33))
    problem = EliminationOrder(net, 'D', {'E': T, 'C': T})
    node = uniform_cost_search(problem)
    # first A and then B, with cost 4 + 4 = 8, as in the authors' answer
    assert node.state == ('A', 'B') and node.path_cost == 8
    # first B and then A costs 8 + 4 = 12
    cost = problem.path_cost(0, (), 'B', ('B',))
    assert problem.path_cost(cost, ('B',), 'A', ('B', 'A')) == 12


# ex_34 _______________________________________________________________________

TANB = 'Y->X1 Y->X2 Y->X3 Y->X4 Y->X5 Y->X6 X1->X2 X2->X3 X2->X4 X4->X5 X4->X6'


def test_ch4e13_ex34():
    # 4e/13/TANB
    net = dag(TANB, rng=random.Random(34))
    features = ['X%d' % i for i in range(1, 7)]
    # (a), (b) the class of largest posterior, with no evidence and with all the features
    assert enumeration_ask('Y', {}, net)[T] == elimination_ask('Y', {}, net)[T]
    for values in itertools.product([T, F], repeat=6):
        e = dict(zip(features, values))
        assert close(enumeration_ask('Y', e, net)[T], elimination_ask('Y', e, net)[T])
    # (c), (d) every order gives the same posterior; the best ones keep the factors smallest
    for X, e in (('Y', {'X5': T}), ('X3', {'X5': T})):
        exact = enumeration_ask(X, e, net)[T]
        hidden = [v for v in net.variables if v != X and v not in e]
        sizes = []
        for order in itertools.permutations(hidden):
            trace = []
            assert close(elimination_ask(X, e, net, order=list(order), trace=trace)[T], exact)
            sizes.append(largest(trace))
        assert min(sizes) < max(sizes)


# ex_35 _______________________________________________________________________

def test_ch4e13_ex35():
    # 4e/13/CHEA
    p_honest = Fraction(4, 5)
    deal = {T: [Fraction(1, 3)] * 3, F: [Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)]}
    camera = {T: Fraction(1, 4), F: Fraction(4, 5)}
    net = DiscreteBayesNet([('H', '', [T, F], {(): [float(p_honest), float(1 - p_honest)]}),
                            ('D', 'H', [5, 10, 11],
                             {h: [float(p) for p in deal[h]] for h in (T, F)}),
                            ('C', 'H', [T, F], {h: [float(camera[h]), float(1 - camera[h])]
                                                for h in (T, F)})])
    # (a), (d) enumeration agrees with elimination
    assert close(enumeration_ask('H', {'D': 11}, net)[F], elimination_ask('H', {'D': 11}, net)[F])
    e = {'D': 10, 'C': T}
    honest = enumeration_ask('H', e, net)[T]
    assert close(honest, elimination_ask('H', e, net)[T])
    # (c) the net asserts D independent of C given H, and nothing else
    assert all(close(enumeration_ask('D', {'H': h, 'C': c}, net)[d],
                     enumeration_ask('D', {'H': h}, net)[d])
               for h in (T, F) for c in (T, F) for d in (5, 10, 11))
    # (e), (f) the decision network and the value of perfect information on H
    payoff = {('arrest', F): 4, ('arrest', T): -10, ('continue', F): -2, ('continue', T): 1}
    decision = DecisionNetwork('Act', enumeration_ask, actions=['arrest', 'continue'],
                               utility=lambda a, s: payoff[a, s['H']], utility_parents=['H'],
                               node_specs=[(n.variable, ' '.join(n.parents), n.values, n.cpt)
                                           for n in net.nodes])
    for a in ('arrest', 'continue'):
        assert close(decision.get_expected_utility(a, e),
                     honest * payoff[a, T] + (1 - honest) * payoff[a, F])
    with_info = sum(p * decision.meu({**e, 'H': h})
                    for h, p in ((T, honest), (F, 1 - honest)))
    assert with_info - decision.meu(e) >= 0


# ex_36 _______________________________________________________________________

def test_ch4e13_ex36():
    # 4e/13/VELT
    f1 = Factor(['A', 'B'], {(T, T): 0.1, (T, F): 0.5, (F, T): 0.2, (F, F): 0.5})
    f3 = Factor(['B', 'D'], {(T, T): 0.2, (T, F): 0.2, (F, T): 0.5, (F, F): 0.1})
    bn = BayesNet()
    joined = f1.pointwise_product(f3, bn)
    table = {(a, b, d): round(joined.p({'A': a, 'B': b, 'D': d}), 4)
             for a, b, d in itertools.product([T, F], repeat=3)}
    # as in the authors' answer
    assert table == {(T, T, T): 0.02, (T, T, F): 0.02, (T, F, T): 0.25, (T, F, F): 0.05,
                     (F, T, T): 0.04, (F, T, F): 0.04, (F, F, T): 0.25, (F, F, F): 0.05}
    f4 = joined.sum_out('B', bn)
    summed = {(a, d): round(f4.p({'A': a, 'D': d}), 4)
              for a, d in itertools.product([T, F], repeat=2)}
    assert summed == {(T, T): 0.27, (T, F): 0.07, (F, T): 0.29, (F, F): 0.09}


# ex_37 _______________________________________________________________________

def test_ch4e13_ex37():
    # 4e/13/BPAH
    net = dag('A->D B->E C->F D->H E->H F->H', rng=random.Random(37))
    trace = []
    posterior = elimination_ask('A', {'H': T}, net, order=list('BECFD'), trace=trace)
    assert [v for v, s in trace] == list('BECFD')
    assert close(posterior[T], enumeration_ask('A', {'H': T}, net)[T])
    # each factor is over variables still to be eliminated, or the query
    for i, (v, scope) in enumerate(trace):
        assert scope <= set('BECFD'[i + 1:]) | {'A'}


# ex_38 _______________________________________________________________________

def lattice(m, n, rng):
    edges = ['V%d%d->V%d%d' % (i, j, i, j + 1) for i in range(1, m + 1) for j in range(1, n)] + \
        ['V%d%d->V%d%d' % (i, j, i + 1, j) for i in range(1, m) for j in range(1, n + 1)]
    return dag(' '.join(edges), rng=rng)


def test_ch4e13_ex38():
    # 4e/13/LATT
    m, n = 4, 5
    net = lattice(m, n, random.Random(38))
    e = {'V%d%d' % (m, n): T}
    hidden = [v for v in net.variables if v != 'V11' and v not in e]
    # eliminating row by row from the corner of the evidence keeps the factors small, and
    # gives the posterior of the default order of elimination_ask
    order = sorted(hidden, key=lambda v: (-int(v[1]), -int(v[2])))
    trace, default = [], []
    posterior = elimination_ask('V11', e, net, order=order, trace=trace)
    assert close(posterior[T], elimination_ask('V11', e, net, trace=default)[T])
    assert largest(trace) <= largest(default)


# ex_39 _______________________________________________________________________

def test_ch4e13_ex39():
    # 4e/13/CUTS
    rng = random.Random(39)
    N = dag('A->B A->C A->D A->E A->G B->E C->F D->G E->H F->H G->H', rng=rng)
    N1 = dag('B->E C->F D->G E->H F->H G->H', rng=rng)
    # (a) alphabetical elimination, as in the authors' answer
    trace = []
    elimination_ask('H', {'F': T}, N, order=list('ABCDEG'), trace=trace)
    assert sorted(max((s for v, s in trace), key=len)) == list('BCDEG')
    trace = []
    elimination_ask('H', {'F': T}, N1, order=list('BCDEG'), trace=trace)
    assert sorted(max((s for v, s in trace), key=len)) == ['G', 'H']
    # (b) with A instantiated the factors are those of N'
    for a in (T, F):
        trace = []
        elimination_ask('H', {'F': T, 'A': a}, N, order=list('BCDEG'), trace=trace)
        assert largest(trace) == 2
    # (c) the two instantiated results, weighted by P(a | +f), give P(H | +f)
    combined = sum(elimination_ask('H', {'F': T, 'A': a}, N)[T]
                   * enumeration_ask('A', {'F': T}, N)[a] for a in (T, F))
    assert close(combined, enumeration_ask('H', {'F': T}, N)[T])


# ex_40 _______________________________________________________________________

def wmc(sentence, weight):
    """Weighted model count: the sum over the models of sentence of the product of the
    weights of their literals (weight maps each symbol to its weight when true and when
    false)."""
    symbols = sorted(prop_symbols(sentence), key=str)
    total = 0
    for values in itertools.product([T, F], repeat=len(symbols)):
        model = dict(zip(symbols, values))
        if pl_true(sentence, model):
            total += math.prod(weight[str(s)][v] for s, v in model.items())
    return total


def test_ch4e13_ex40():
    # 4e/13/WMCX
    # (a) the value given in the question
    S = expr('(A | B) & (~B | ~C) & (~B | C)')
    assert close(wmc(S, {s: {T: 0.7, F: 0.3} for s in 'ABC'}), 0.21)
    # (b) a translation of the chain A -> B -> C: a parameter symbol R for each row of
    # each CPT, true exactly in the worlds that use that row, weighted by its entry
    net = dag('A->B B->C', rng=random.Random(40))
    clauses, weight = [], {}
    for node in net.nodes:
        weight[node.variable] = {T: 1, F: 1}
        for row in itertools.product([T, F], repeat=len(node.parents)):
            for value in (T, F):
                R = 'R%s%s%s' % (node.variable, 'T' if value else 'F',
                                 ''.join('T' if r else 'F' for r in row))
                world = ' & '.join([('%s' if value else '~%s') % node.variable]
                                   + [('%s' if r else '~%s') % p
                                      for p, r in zip(node.parents, row)])
                clauses.append('(%s <=> (%s))' % (R, world))
                p = node.cpt[row]
                weight[R] = {T: p if value else 1 - p, F: 1}
    S = ' & '.join(clauses)
    for evidence in ({}, {'C': T}, {'A': F, 'C': T}):
        e = ''.join(' & %s%s' % ('' if v else '~', k) for k, v in evidence.items())
        p_true = wmc(expr(S + ' & B' + e), weight)
        p_false = wmc(expr(S + ' & ~B' + e), weight)
        assert close(p_true / (p_true + p_false), enumeration_ask('B', evidence, net)[T])


# ex_41 _______________________________________________________________________

BLNK = ('A->E A->B B->C B->E B->F B->I C->D C->F C->G D->G D->K E->H E->I F->G F->I '
        'F->J G->J G->K')


def test_ch4e13_ex41():
    # 4e/13/BLNK
    net = dag(BLNK)
    blankets = {v: ''.join(sorted(markov_blanket(net, v))) for v in net.variables}
    # as in the authors' answer for A, C, G, H, I, J, K; for B, D, E, F the authors' answer
    # leaves out the other parents of a child (B: I, via E -> I and F -> I; D: F, via
    # F -> G; E: F, via F -> I; F: D and E, via D -> G and E -> I)
    assert blankets == {'A': 'BE', 'B': 'ACEFI', 'C': 'BDFG', 'D': 'CFGK', 'E': 'ABFHI',
                        'F': 'BCDEGIJ', 'G': 'CDFJK', 'H': 'E', 'I': 'BEF', 'J': 'FG',
                        'K': 'DG'}
    # given its blanket, each variable is d-separated from the rest
    for v, mb in blankets.items():
        rest = [w for w in net.variables if w != v and w not in mb]
        assert not rest or d_separated(net, v, rest, list(mb))


# ex_42 _______________________________________________________________________

def xyz():
    return BayesNet([('X', '', 2 / 5), ('Y', 'X', {T: 2 / 3, F: 3 / 4}),
                     ('Z', 'Y', {T: 1 / 3, F: 1 / 5})])


def test_ch4e13_ex42():
    # 4e/13/XYZS
    net = xyz()
    e = {'X': T, 'Z': T}
    exact = enumeration_ask('Y', e, net)[T]
    # rejection keeps exactly the samples consistent with the evidence
    samples = [dict(X=T, Y=T, Z=T), dict(X=F, Y=T, Z=T), dict(X=F, Y=F, Z=T),
               dict(X=T, Y=F, Z=F), dict(X=T, Y=F, Z=T)]
    assert all(consistent_with(s, e) == (s['X'] and s['Z']) for s in samples)
    # both samplers converge to the exact posterior
    random.seed(42)
    assert abs(rejection_sampling('Y', e, net, 20000)[T] - exact) < 0.03
    assert abs(likelihood_weighting('Y', e, net, 20000)[T] - exact) < 0.02
    assert close(exact, elimination_ask('Y', e, net)[T])


# ex_43 _______________________________________________________________________

HIJK = 'A->E B->E B->F C->F C->G D->G E->H E->I F->I F->J G->J G->K'


def test_ch4e13_ex43():
    # 4e/13/HIJK
    net = dag(HIJK, rng=random.Random(43))
    # as in the authors' answer
    assert sorted(markov_blanket(net, 'A')) == ['B', 'E']
    assert sorted(markov_blanket(net, 'F')) == ['B', 'C', 'E', 'G', 'I', 'J']
    assert sorted(markov_blanket(net, 'K')) == ['G']
    # and the Gibbs distribution of each, P(X | all the others), is the product of the
    # answer: P(A | +b, +e) ~ P(A) P(+e | A, +b), P(F | ...) ~ P(F | +b, +c) P(+i | +e, F)
    # P(+j | F, +g), P(K | +g)
    state = {v: T for v in net.variables}

    def p(X, value, event):
        return net.variable_node(X).p(value, {**event, X: value})

    def normalized(f):
        return f(T) / (f(T) + f(F))

    expected = {'A': normalized(lambda a: p('A', a, state) * p('E', T, {**state, 'A': a})),
                'F': normalized(lambda f: p('F', f, state) * p('I', T, {**state, 'F': f})
                                * p('J', T, {**state, 'F': f})),
                'K': normalized(lambda k: p('K', k, state))}
    for X, value in expected.items():
        rest = {v: T for v in net.variables if v != X}
        assert close(enumeration_ask(X, rest, net)[T], value)


# ex_44 _______________________________________________________________________

def dancing():
    return BayesNet([('S', '', 0.9), ('C', '', 0.5), ('M', 'S', {T: 0.8, F: 0.1}),
                     ('N', 'S', {T: 0.7, F: 0.9}),
                     ('D', 'C M N', {(T, T, T): 0.9, (T, T, F): 0.8, (T, F, T): 0.8,
                                     (T, F, F): 0.2, (F, T, T): 0.8, (F, T, F): 0.5,
                                     (F, F, T): 0.6, (F, F, F): 0.1})])


def test_ch4e13_ex44():
    # 4e/13/DANC
    net = dancing()
    # the likelihood weight of a sample is the product of the CPT entries of the evidence
    e = {'S': F, 'D': F}
    for sample in (dict(S=F, C=T, M=T, N=T, D=F), dict(S=F, C=T, M=F, N=F, D=F)):
        weight = math.prod(net.variable_node(v).p(x, sample) for v, x in e.items())
        assert 0 < weight < 1
    # the samplers converge to the exact posteriors
    random.seed(44)
    exact = enumeration_ask('M', e, net)[T]
    assert abs(likelihood_weighting('M', e, net, 20000)[T] - exact) < 0.02
    exact = enumeration_ask('M', {'D': T, 'S': T}, net)[T]
    assert abs(rejection_sampling('M', {'D': T, 'S': T}, net, 20000)[T] - exact) < 0.02
    assert close(exact, elimination_ask('M', {'D': T, 'S': T}, net)[T])


# ex_45 _______________________________________________________________________

def money():
    def uniform_below(k):
        return {v: (1 / k if v <= k else 0.0) for v in range(1, 101)}
    values = list(range(1, 101))
    return DiscreteBayesNet([('A', '', values, {(): [1 / 100] * 100}),
                             ('B', 'A', values, {a: uniform_below(a) for a in values}),
                             ('C', 'B', values, {b: uniform_below(b) for b in values}),
                             ('D', 'C', values, {c: uniform_below(c) for c in values})])


def test_ch4e13_ex45():
    # 4e/13/MONY
    net = money()
    PB = elimination_ask('B', {}, net)
    # (b), (c) as in the authors' answer
    for b in (1, 7, 50, 100):
        assert close(PB[b], sum(1 / a for a in range(b, 101)) / 100)
    PA = elimination_ask('A', {'B': 30}, net)
    for a in range(30, 101):
        assert close(PA[a] * a, PA[30] * 30)
    # (d) rejection keeps only the first sample, with A > 50: estimate 1
    samples = [(52, 21, 10, 5), (34, 21, 6, 3), (96, 48, 12, 2), (13, 12, 10, 1),
               (54, 12, 11, 6), (91, 32, 31, 29)]
    kept = [s for s in samples if consistent_with(dict(zip('ABCD', s)), {'D': 5})]
    assert kept == [samples[0]]
    # (e) the weights P(D = 5 | c) and the estimate, as in the authors' answer (whose
    # question renames A, B, C, D to S, J, B, X)
    samples = [(52, 21, 10, 5), (34, 21, 4, 5), (87, 12, 10, 5), (41, 12, 5, 5), (91, 32, 4, 5)]
    weights = [net.variable_node('D').p(5, dict(zip('ABCD', s))) for s in samples]
    assert [round(w, 4) for w in weights] == [0.1, 0.0, 0.1, 0.2, 0.0]
    assert close(sum(w for w, s in zip(weights, samples) if s[0] > 50) / sum(weights), 0.5)
    # and the exact value, for comparison
    PA = elimination_ask('A', {'D': 5}, net)
    assert round(sum(PA[a] for a in range(51, 101)), 3) == 0.511


# ex_46 _______________________________________________________________________

def test_ch4e13_ex46():
    # 4e/13/SMPL
    net = BayesNet([('R', '', 0.4), ('E', 'R', {T: 0.3, F: 0.6}), ('W', 'R', {T: 0.9, F: 0.2}),
                    ('M', 'E W', {(T, T): 0.1, (T, F): 0.45, (F, T): 0.35, (F, F): 0.9}),
                    ('F', 'W', {T: 0.15, F: 0.75})])
    P = joint(net)
    # the hint of the question, P(f, m) = .181, is not what the CPTs of the figure give
    assert round(prob(P, {'F': T, 'M': T}), 4) == 0.2682
    assert close(prob(P, {'F': T, 'M': T}), enumeration_ask('M', {'F': T}, net)[T]
                 * enumeration_ask('F', {}, net)[T])
    # the prior probability of a sample is the product of the CPT entries along it
    for sample in (dict(R=T, E=T, W=F, M=T, F=T), dict(R=T, E=F, W=T, M=F, F=T)):
        assert close(P[sample], math.prod(n.p(sample[n.variable], sample) for n in net.nodes))
    # and prior sampling draws them with that frequency
    random.seed(46)
    sample = dict(R=T, E=F, W=T, M=F, F=T)
    hits = sum(prior_sample(net) == sample for _ in range(20000))
    assert abs(hits / 20000 - P[sample]) < 0.005


# ex_48 _______________________________________________________________________

def test_ch4e13_ex48():
    # 4e/13/SMP2
    net = BayesNet([('A', '', 0.1), ('B', '', 0.7),
                    ('C', 'A B', {(T, T): 0.25, (F, T): 0.6, (T, F): 0.5, (F, F): 0.2}),
                    ('D', 'C', {T: 0.5, F: 0.8})])
    # (a) the fraction of rejected samples is 1 - P(+a)
    random.seed(48)
    kept = sum(prior_sample(net)['A'] for _ in range(20000))
    assert abs((1 - kept / 20000) - (1 - enumeration_ask('A', {}, net)[T])) < 0.01
    # (b), (c) likelihood weighting converges to the exact posterior
    e = {'A': T, 'D': T}
    exact = enumeration_ask('B', e, net)[F]
    assert abs(likelihood_weighting('B', e, net, 20000)[F] - exact) < 0.02
    # (d) Gibbs sampling handles the downstream evidence of P(C | +d)
    exact = enumeration_ask('C', {'D': T}, net)[T]
    assert abs(gibbs_ask('C', {'D': T}, net, 5000)[T] - exact) < 0.03


# ex_49 _______________________________________________________________________

def test_ch4e13_ex49():
    # 4e/13/ZGZG
    k = 3
    edges = ' '.join('D%d->S%d D%d->S%d' % (i, i, i, i + 1) for i in range(1, k + 1))
    net = dag(edges, rng=random.Random(49))
    symptoms = ['S%d' % j for j in range(1, k + 2)]
    # (a) D1 is independent of S4, as in the authors' answer, also in the numbers
    assert d_separated(net, 'D1', 'S4')
    assert close(enumeration_ask('D1', {'S4': T}, net)[T], enumeration_ask('D1', {}, net)[T])
    # (b) P(s1, -s2 | D1) = P(s1 | D1) sum_d2 P(d2) P(-s2 | D1, d2), as in the authors' answer
    P = joint(net)
    for d1 in (T, F):
        lhs = prob(P, {'S1': T, 'S2': F, 'D1': d1}) / prob(P, {'D1': d1})
        s1 = net.variable_node('S1').p(T, {'D1': d1})
        rhs = s1 * sum(net.variable_node('D2').p(d2, {})
                       * net.variable_node('S2').p(F, {'D1': d1, 'D2': d2}) for d2 in (T, F))
        assert close(lhs, rhs)
    # (d) with the symptoms observed, the blanket of a disease has at most two diseases
    for i in range(1, k + 1):
        assert len([v for v in markov_blanket(net, 'D%d' % i) if v not in symptoms]) <= 2
    # (g) D1 is not independent of S3 given S1, S2: the expert is wrong
    assert not d_separated(net, 'D1', 'S3', ['S1', 'S2'])


# ex_52 _______________________________________________________________________

DOOR = {1: 'Z->X Z->Y X->Y', 2: 'Z->X X->Y U->Z U->Y', 3: 'Z->Y X->Y U->Z U->X',
        4: 'Z->X Z->A X->A A->Y', 5: 'Z->X X->A A->Y U->Z U->A', 6: 'Z->A X->A A->Y U->Z U->X',
        7: 'X->Y U->Z V->Z U->X V->Y', 8: 'Z->Y X->Y', 9: 'Z->X X->Y', 10: 'Z->X X->Y U->X U->Y',
        11: 'Z->Y X->Z', 12: 'A->Z X->A A->Y', 13: 'Z->A X->A A->Y', 14: 'X->Z X->Y',
        15: 'X->Z Z->A X->Y U->A U->Y', 16: 'X->Z X->Y U->Z U->Y', 17: 'X->Z Y->Z X->Y',
        18: 'Y->Z X->Y'}


def test_ch4e13_ex52():
    # 4e/13/DOOR
    rng = random.Random(52)
    for g, edges in DOOR.items():
        # the back-door graph: the arrows out of X removed
        back_door = ' '.join(e for e in edges.split() if not e.startswith('X->'))
        net = dag(back_door, 'X Y Z', rng)
        P = joint(net)
        # d-separation of X and Y, with and without Z, agrees with the numbers
        for Z in ([], ['Z']):
            assert d_separated(net, 'X', 'Y', Z) == independent(P, 'X', 'Y', Z)
