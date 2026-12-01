"""Tests for the exercises of chapter 14 (Probabilistic Reasoning)."""
import itertools
import math
import random

import numpy as np

from aima.logic import dpll_satisfiable
from aima.probability import (BayesNet, DiscreteBayesNet, burglary, elimination_ask, enumerate_all,
                              enumeration_ask, gibbs_ask, sprinkler)
from aima.utils import expr

T, F = True, False


def same(d1, d2, values):
    return all(math.isclose(d1[v], d2[v], abs_tol=1e-12) for v in values)


def coin_posterior(biases):
    net = DiscreteBayesNet([('Coin', '', 'abc', {(): [1 / 3] * 3})] +
                           [('X%d' % i, 'Coin', [T, F], {c: [p, 1 - p] for c, p in zip('abc', biases)})
                            for i in (1, 2, 3)])
    evidence = {'X1': T, 'X2': T, 'X3': F}
    posterior = enumeration_ask('Coin', evidence, net)
    assert same(posterior, elimination_ask('Coin', evidence, net), 'abc')
    return posterior


def coins(biases):
    posterior = coin_posterior(biases)
    likelihood = {c: p * p * (1 - p) for c, p in zip('abc', biases)}
    assert max('abc', key=lambda c: posterior[c]) == max(likelihood, key=likelihood.get)
    for c in 'abc':
        assert math.isclose(posterior[c], likelihood[c] / sum(likelihood.values()))
    return max('abc', key=lambda c: posterior[c])


def test_ch14_ex1():
    # 14-Probabilistic-Reasoning/ex_1
    assert coins([0.2, 0.6, 0.8]) == 'b'
    # as in the community answer
    posterior = coin_posterior([0.2, 0.6, 0.8])
    assert [round(posterior[c], 3) for c in 'abc'] == [0.105, 0.474, 0.421]


def test_ch14_ex2():
    # 14-Probabilistic-Reasoning/ex_2
    assert coins([0.3, 0.6, 0.75]) == 'b'
    # as in the community answer
    posterior = coin_posterior([0.3, 0.6, 0.75])
    assert [round(posterior[c], 3) for c in 'abc'] == [0.181, 0.414, 0.405]


def test_ch14_ex3():
    # 14-Probabilistic-Reasoning/ex_3
    rng = random.Random(3)
    for _ in range(10):
        pz = {T: rng.random(), F: rng.random()}
        net = BayesNet([('X', '', rng.random()), ('Y', 'X', {T: rng.random(), F: rng.random()}),
                        ('Z', 'Y', pz)])
        for y in (T, F):
            assert math.isclose(enumeration_ask('Z', {'Y': y}, net)[T], pz[y])


def joint(net, event):
    return enumerate_all(net.variables, event, net)


def test_ch14_ex4():
    # 14-Probabilistic-Reasoning/ex_4
    rng = random.Random(4)
    for _ in range(5):
        def cpt(k):
            return {vs: rng.random() for vs in itertools.product((T, F), repeat=k)}
        original = BayesNet([('U', '', rng.random()), ('V', '', rng.random()), ('W', '', rng.random()),
                             ('X', 'U V', cpt(2)), ('Y', 'V W X', cpt(3))])
        # reverse X -> Y: Y gets the parents of X, X the parents of Y and Y itself
        new_y = {(u, v, w): sum(original.variable_node('Y').p(T, dict(V=v, W=w, X=x)) *
                                original.variable_node('X').p(x, dict(U=u, V=v)) for x in (T, F))
                 for u, v, w in itertools.product((T, F), repeat=3)}
        new_x = {}
        for u, v, w, y in itertools.product((T, F), repeat=4):
            py = new_y[u, v, w] if y else 1 - new_y[u, v, w]
            new_x[u, v, w, y] = (original.variable_node('Y').p(y, dict(V=v, W=w, X=T)) *
                                 original.variable_node('X').p(T, dict(U=u, V=v)) / py)
        reversed_net = BayesNet([('U', '', original.variable_node('U').cpt[()]),
                                 ('V', '', original.variable_node('V').cpt[()]),
                                 ('W', '', original.variable_node('W').cpt[()]),
                                 ('Y', 'U V W', new_y), ('X', 'U V W Y', new_x)])
        for values in itertools.product((T, F), repeat=5):
            event = dict(zip('UVWXY', values))
            assert math.isclose(joint(original, event), joint(reversed_net, event))

        def parameters(net):
            return sum(len(n.cpt) for n in net.nodes)
        assert parameters(reversed_net) >= parameters(original)
        assert (parameters(original), parameters(reversed_net)) == (15, 27)  # as in the community answer


def test_ch14_ex5():
    # 14-Probabilistic-Reasoning/ex_5
    assert math.isclose(enumeration_ask('Burglary', {'Earthquake': T}, burglary)[T], 0.001)
    alarm = enumeration_ask('Burglary', {'Alarm': T}, burglary)[T]
    both = enumeration_ask('Burglary', {'Alarm': T, 'Earthquake': T}, burglary)[T]
    assert not math.isclose(alarm, both) and both < alarm
    # as in the community answer
    quake = enumeration_ask('Earthquake', {'Alarm': T}, burglary)[T]
    assert (round(alarm, 4), round(quake, 4), round(both, 4)) == (0.3736, 0.2310, 0.0033)
    assert round(joint(burglary, {'Alarm': T, 'Burglary': T, 'Earthquake': T}) / joint(burglary, {'Alarm': T}), 5) == \
        0.00076


def test_ch14_ex6():
    # 14-Probabilistic-Reasoning/ex_6
    full = BayesNet([('A', '', 0.3), ('Y', 'A', {T: 0.8, F: 0.1}), ('C', 'Y', {T: 0.7, F: 0.2}),
                     ('D', 'A', {T: 0.6, F: 0.25})])
    without_y = BayesNet([('A', '', 0.3), ('D', 'A', {T: 0.6, F: 0.25})])
    for a, c in itertools.product((T, F), repeat=2):
        assert math.isclose(enumeration_ask('D', {'A': a, 'C': c}, full)[T],
                            enumeration_ask('D', {'A': a}, without_y)[T])


def test_ch14_ex7():
    # 14-Probabilistic-Reasoning/ex_7
    m = 0.05
    for q in (0.1, 0.5, 0.8):
        net = BayesNet([('Gf', '', q), ('Gm', '', q),
                        ('Gc', 'Gf Gm', {(T, T): 1 - m, (F, F): m, (T, F): 0.5, (F, T): 0.5})])
        assert math.isclose(enumeration_ask('Gc', {}, net)[T], q + m - 2 * m * q)
        assert round(enumeration_ask('Gc', {}, net)[T], 2) == {0.1: 0.14, 0.5: 0.5, 0.8: 0.77}[q]  # as in the community answer
    # the equilibrium q is the fixed point of q -> q + m - 2 m q
    assert math.isclose(0.5 + m - 2 * m * 0.5, 0.5)


def test_ch14_ex10():
    # 14-Probabilistic-Reasoning/ex_10
    q = {'Cold': 0.6, 'Flu': 0.2, 'Malaria': 0.1}
    prior = {'Cold': 0.3, 'Flu': 0.1, 'Malaria': 0.01}
    causes = list(q)
    noisy_or = {vs: 1 - math.prod(q[c] for c, v in zip(causes, vs) if v)
                for vs in itertools.product((T, F), repeat=3)}
    compact = BayesNet([(c, '', prior[c]) for c in causes] + [('Fever', 'Cold Flu Malaria', noisy_or)])
    deterministic = BayesNet([(c, '', prior[c]) for c in causes] +
                             [('E' + c, c, {T: 1 - q[c], F: 0.0}) for c in causes] +
                             [('Fever', 'ECold EFlu EMalaria',
                               {vs: float(any(vs)) for vs in itertools.product((T, F), repeat=3)})])
    variables = causes + ['Fever']
    for X in variables:
        others = [v for v in variables if v != X]
        for r in range(len(others) + 1):
            for observed in itertools.combinations(others, r):
                for values in itertools.product((T, F), repeat=r):
                    e = dict(zip(observed, values))
                    if joint(compact, e) == 0:
                        continue
                    assert same(enumeration_ask(X, e, compact), enumeration_ask(X, e, deterministic), (T, F))
    # as in the community answer: inhibitor roots I_C and deterministic E_C = C & ~I_C
    inhibited = BayesNet([(c, '', prior[c]) for c in causes] + [('I' + c, '', q[c]) for c in causes] +
                         [('E' + c, c + ' I' + c, {(T, T): 0.0, (T, F): 1.0, (F, T): 0.0, (F, F): 0.0})
                          for c in causes] +
                         [('Fever', 'ECold EFlu EMalaria',
                           {vs: float(any(vs)) for vs in itertools.product((T, F), repeat=3)})])
    for values in itertools.product((T, F), repeat=3):
        e = dict(zip(causes, values))
        assert math.isclose(enumeration_ask('Fever', e, inhibited)[T], enumeration_ask('Fever', e, compact)[T])
    assert math.isclose(enumeration_ask('Fever', {'Cold': T, 'Flu': T, 'Malaria': F}, inhibited)[T], 0.88)


def test_ch14_ex11():
    # 14-Probabilistic-Reasoning/ex_11
    rng = random.Random(11)
    mu1, s1, a, b, s2 = 1.0, 2.0, 0.5, -1.0, 1.0
    samples = []
    for _ in range(20000):
        x1 = rng.gauss(mu1, s1)
        samples.append((x1, rng.gauss(a * x1 + b, s2)))
    empirical = np.cov(np.array(samples).T)
    analytic = np.array([[s1 ** 2, a * s1 ** 2], [a * s1 ** 2, a * a * s1 ** 2 + s2 ** 2]])
    assert np.allclose(empirical, analytic, atol=0.15)
    assert np.array_equal(analytic, [[4, 2], [2, 2]])  # as in the community answer


def test_ch14_ex13():
    # 14-Probabilistic-Reasoning/ex_13
    x, y = 0.95, 0.4  # P(correct reading) with a working and with a faulty gauge
    net = BayesNet([('High', '', 0.05), ('FaultyGauge', 'High', {T: 0.3, F: 0.01}),
                    ('GaugeHigh', 'High FaultyGauge', {(T, F): x, (T, T): y, (F, F): 1 - x, (F, T): 1 - y}),
                    ('FaultyAlarm', '', 0.02),
                    ('Alarm', 'GaugeHigh FaultyAlarm', {(T, F): 1.0, (T, T): 0.0, (F, F): 0.0, (F, T): 0.0})])
    e = {'Alarm': T, 'FaultyGauge': F, 'FaultyAlarm': F}
    posterior = enumeration_ask('High', e, net)
    assert same(posterior, elimination_ask('High', e, net), (T, F))
    # with alarm and gauge working, the alarm says the gauge reads high
    expected = 0.05 * 0.7 * x / (0.05 * 0.7 * x + 0.95 * 0.99 * (1 - x))
    assert math.isclose(posterior[T], expected)
    # as in the community answer: y does not appear in the posterior
    other = BayesNet([('High', '', 0.05), ('FaultyGauge', 'High', {T: 0.3, F: 0.01}),
                      ('GaugeHigh', 'High FaultyGauge', {(T, F): x, (T, T): 0.9, (F, F): 1 - x, (F, T): 0.1}),
                      ('FaultyAlarm', '', 0.02),
                      ('Alarm', 'GaugeHigh FaultyAlarm', {(T, F): 1.0, (T, T): 0.0, (F, F): 0.0, (F, T): 0.0})])
    assert math.isclose(enumeration_ask('High', e, other)[T], expected)


def measurement_cpt(e, f_true):
    """P(M | N) for N in 1..3 and M in 0..4: out of focus every star is missed; otherwise
    the count is right with probability 1 - e and off by one with probability e/2 each."""
    cpt = {}
    for n in (1, 2, 3):
        if f_true:
            dist = {m: float(m == 0) for m in range(5)}
        else:
            dist = {m: {0: 1 - e, -1: e / 2, 1: e / 2}.get(m - n, 0.0) for m in range(5)}
        cpt[n] = dist
    return cpt


def telescope(e=0.1, f=0.05):
    m_cpt = {(n, fv): measurement_cpt(e, fv)[n] for n in (1, 2, 3) for fv in (T, F)}
    return DiscreteBayesNet([('N', '', [1, 2, 3], {(): [1 / 3] * 3}),
                             ('F1', '', [T, F], {(): [f, 1 - f]}), ('F2', '', [T, F], {(): [f, 1 - f]}),
                             ('M1', 'N F1', range(5), m_cpt), ('M2', 'N F2', range(5), m_cpt)])


def test_ch14_ex14():
    # 14-Probabilistic-Reasoning/ex_14
    for fv in (T, F):
        for n, dist in measurement_cpt(0.1, fv).items():
            assert math.isclose(sum(dist.values()), 1)
    net = telescope()
    likelihood = {n: sum(joint(net, {'N': n, 'F1': f1, 'F2': f2, 'M1': 1, 'M2': 3})
                         for f1 in (T, F) for f2 in (T, F)) for n in (1, 2, 3)}
    assert likelihood[1] == likelihood[3] == 0 and likelihood[2] > 0
    # as in the community answer: the table of P(M1 | N), with e/2 for each direction of error
    e, f = 0.1, 0.05
    table = {1: [f + e / 2 * (1 - f), (1 - e) * (1 - f), e / 2 * (1 - f), 0, 0],
             2: [f, e / 2 * (1 - f), (1 - e) * (1 - f), e / 2 * (1 - f), 0],
             3: [f, 0, e / 2 * (1 - f), (1 - e) * (1 - f), e / 2 * (1 - f)]}
    for n, row in table.items():
        for m, value in enumerate(row):
            assert math.isclose(sum(joint(net, {'N': n, 'F1': f1, 'M1': m}) for f1 in (T, F)) * 3, value,
                                abs_tol=1e-12)

    # as in the community answer: the numbers of stars compatible with M1 = 1 and M2 = 3
    def possible(n, m):
        return abs(m - n) <= 1 or (m == 0 if n <= 3 else m <= n - 3)
    assert [n for n in range(11) if possible(n, 1) and possible(n, 3)] == [2, 4, 6, 7, 8, 9, 10]


def test_ch14_ex15():
    # 14-Probabilistic-Reasoning/ex_15
    net = telescope()
    e = {'M1': 2, 'M2': 2}
    posterior = enumeration_ask('N', e, net)
    assert same(posterior, elimination_ask('N', e, net), (1, 2, 3))
    assert max((1, 2, 3), key=lambda n: posterior[n]) == 2
    # as in the community answer: <(e/2)^2, (1 - e)^2, (e/2)^2> normalized, with e = 0.1
    assert math.isclose(posterior[2], 0.81 / (0.81 + 2 * 0.0025))
    assert [round(posterior[n], 4) for n in (1, 2, 3)] == [0.0031, 0.9939, 0.0031]


def politics():
    return BayesNet([('B', '', 0.9), ('M', '', 0.1),
                     ('I', 'B M', {(T, T): 0.9, (T, F): 0.5, (F, T): 0.5, (F, F): 0.1}),
                     ('G', 'B I M', {(T, T, T): 0.9, (T, T, F): 0.8, (T, F, T): 0.0, (T, F, F): 0.0,
                                     (F, T, T): 0.2, (F, T, F): 0.1, (F, F, T): 0.0, (F, F, F): 0.0}),
                     ('J', 'G', {T: 0.9, F: 0.0})])


def check_politics(event, cpt_product):
    net = politics()
    assert math.isclose(joint(net, event), cpt_product)
    e = {'B': T, 'I': T, 'M': T}
    jail = enumeration_ask('J', e, net)
    assert same(jail, elimination_ask('J', e, net), (T, F))
    assert math.isclose(jail[T], 0.9 * 0.9)


def test_ch14_ex16():
    # 14-Probabilistic-Reasoning/ex_16
    check_politics({'B': T, 'I': T, 'M': F, 'G': T, 'J': T}, 0.9 * 0.9 * 0.5 * 0.8 * 0.9)
    # as in the community answer
    net = politics()
    assert math.isclose(joint(net, {'B': T, 'I': T, 'M': F, 'G': T, 'J': T}), 0.2916)
    assert math.isclose(enumeration_ask('J', {'B': T, 'I': T, 'M': T}, net)[T], 0.81)
    # (a)(ii) holds, (a)(i) does not, and G is independent of B and M given not I
    for g, i in [(T, T), (F, T), (F, F)]:  # g with not i has probability 0
        assert math.isclose(enumeration_ask('J', {'G': g}, net)[T], enumeration_ask('J', {'G': g, 'I': i}, net)[T])
    assert not math.isclose(joint(net, {'B': T, 'I': T, 'M': T}), 0.9 * enumeration_ask('I', {}, net)[T] * 0.1)
    for b, m in itertools.product((T, F), repeat=2):
        assert enumeration_ask('G', {'B': b, 'I': F, 'M': m}, net)[T] == 0


def test_ch14_ex17():
    # 14-Probabilistic-Reasoning/ex_17
    check_politics({'B': T, 'I': T, 'M': T, 'G': F, 'J': T}, 0.9 * 0.1 * 0.9 * 0.1 * 0.0)
    # as in the community answer: 0 and 0.81, and G independent of B and M given ~I
    net = politics()
    assert joint(net, {'B': T, 'I': T, 'M': T, 'G': F, 'J': T}) == 0
    assert math.isclose(enumeration_ask('J', {'B': T, 'I': T, 'M': T}, net)[T], 0.81)
    assert all(enumeration_ask('G', {'B': b, 'I': F, 'M': m}, net)[T] == 0 for b in (T, F) for m in (T, F))


def chain(n):
    return BayesNet([('X1', '', 0.4)] + [('X%d' % i, 'X%d' % (i - 1), {T: 0.7, F: 0.2})
                                         for i in range(2, n + 1)])


def count_calls(net, ask, X, e):
    calls = [0]
    for node in net.nodes:
        original = node.p

        def counted(value, event, original=original):
            calls[0] += 1
            return original(value, event)

        node.p = counted
    ask(X, e, net)
    return calls[0]


def test_ch14_ex18():
    # 14-Probabilistic-Reasoning/ex_18
    e = {'JohnCalls': T, 'MaryCalls': T}
    assert same(elimination_ask('Burglary', e, burglary), enumeration_ask('Burglary', e, burglary), (T, F))
    sizes = range(4, 10)
    enumeration = [count_calls(chain(n), enumeration_ask, 'X1', {'X%d' % n: T}) for n in sizes]
    elimination = [count_calls(chain(n), elimination_ask, 'X1', {'X%d' % n: T}) for n in sizes]
    assert all(b >= 1.9 * a for a, b in zip(enumeration, enumeration[1:]))
    steps = [b - a for a, b in zip(elimination, elimination[1:])]
    assert len(set(steps)) == 1
    # as in the community answer: CPT lookups, and P(B | j, m)
    assert round(elimination_ask('Burglary', e, burglary)[T], 3) == 0.284
    assert (count_calls(burglary, enumeration_ask, 'Burglary', e),
            count_calls(burglary, elimination_ask, 'Burglary', e)) == (30, 16)
    assert enumeration == [3 * 2 ** (n - 1) - 2 for n in sizes] == [22, 46, 94, 190, 382, 766]
    assert elimination == [4 * n - 4 for n in sizes]


def sat_network(n, clauses):
    """Roots X_i with prior 1/2, a deterministic OR node per clause, an AND node for all."""
    specs = [('X%d' % i, '', 0.5) for i in range(n)]
    for k, clause in enumerate(clauses):
        parents = ['X%d' % abs(l) for l in clause]
        specs.append(('C%d' % k, ' '.join(parents),
                      {vs: float(any(v == (l > 0) for v, l in zip(vs, clause)))
                       for vs in itertools.product((T, F), repeat=3)}))
    specs.append(('All', ' '.join('C%d' % k for k in range(len(clauses))),
                  {vs: float(all(vs)) for vs in itertools.product((T, F), repeat=len(clauses))}))
    return BayesNet(specs)


def test_ch14_ex19():
    # 14-Probabilistic-Reasoning/ex_19
    rng = random.Random(19)
    n = 4
    for _ in range(10):
        # a literal is +i or -i for X_i, so the clauses use X_1..X_3 and X_0 stays free
        clauses = [[v if rng.random() < 0.5 else -v for v in rng.sample(range(1, n), 3)]
                   for _ in range(rng.randint(2, 4))]
        net = sat_network(n, clauses)
        p = joint(net, {'All': T})
        models = sum(all(any(vals[abs(l)] == (l > 0) for l in c) for c in clauses)
                     for vals in itertools.product((T, F), repeat=n))
        assert math.isclose(p * 2 ** n, models)
        sentence = ' & '.join('(%s)' % ' | '.join(('X%d' if l > 0 else '~X%d') % abs(l) for l in c)
                              for c in clauses)
        assert (p > 0) == bool(dpll_satisfiable(expr(sentence)))
    # as in the community answer: (X1 | X2 | ~X3) & (~X1 | X2 | X3) has 12 models over X0..X3
    assert math.isclose(joint(sat_network(4, [[1, 2, -3], [-1, 2, 3]]), {'All': T}), 12 / 16)


def alias_table(p):
    n = len(p)
    scaled = [x * n for x in p]
    small, large = [i for i, x in enumerate(scaled) if x < 1], [i for i, x in enumerate(scaled) if x >= 1]
    prob, alias = [1.0] * n, list(range(n))
    while small and large:
        s, l = small.pop(), large.pop()
        prob[s], alias[s] = scaled[s], l
        scaled[l] -= 1 - scaled[s]
        (small if scaled[l] < 1 else large).append(l)
    return prob, alias


def test_ch14_ex20():
    # 14-Probabilistic-Reasoning/ex_20
    p = [0.1, 0.4, 0.2, 0.3]
    rng = random.Random(20)
    cdf = list(itertools.accumulate(p))
    prob, alias = alias_table(p)
    n = 40000
    by_cdf, by_alias = [0] * 4, [0] * 4
    for _ in range(n):
        u = rng.random()
        by_cdf[next(i for i, c in enumerate(cdf) if u < c or i == 3)] += 1
        i = rng.randrange(4)
        by_alias[i if rng.random() < prob[i] else alias[i]] += 1
    for counts in (by_cdf, by_alias):
        assert all(abs(c / n - q) < 0.01 for c, q in zip(counts, p))
    # as in the community answer
    assert all(math.isclose(a, b) for a, b in zip(prob, [0.4, 1.0, 0.8, 0.4])) and alias == [3, 1, 3, 1]


def test_ch14_ex21():
    # 14-Probabilistic-Reasoning/ex_21
    e = {'Sprinkler': T, 'WetGrass': T}
    states = list(itertools.product((T, F), repeat=2))  # (Cloudy, Rain)

    def conditional(var, state):
        """P(var = True | its Markov blanket), from the network's CPTs."""
        weights = {}
        for v in (T, F):
            event = dict(e, Cloudy=state[0], Rain=state[1])
            event[var] = v
            node = sprinkler.variable_node(var)
            weights[v] = node.p(v, event) * math.prod(c.p(event[c.variable], event) for c in node.children)
        return weights[T] / (weights[T] + weights[F])

    Q = np.zeros((4, 4))
    for i, (c, r) in enumerate(states):
        pc, pr = conditional('Cloudy', (c, r)), conditional('Rain', (c, r))
        for value in (T, F):
            Q[i, states.index((value, r))] += 0.5 * (pc if value else 1 - pc)
            Q[i, states.index((c, value))] += 0.5 * (pr if value else 1 - pr)
    assert np.allclose(Q.sum(axis=1), 1)
    stationary = np.linalg.matrix_power(Q, 200)[0]
    rain = sum(stationary[i] for i, (c, r) in enumerate(states) if r)
    assert math.isclose(rain, enumeration_ask('Rain', e, sprinkler)[T])
    # as in the community answer
    assert np.allclose(Q, [[0.6296, 0.0926, 0.2778, 0], [0.4074, 0.1164, 0, 0.4762],
                           [0.2222, 0, 0.3856, 0.3922], [0, 0.0238, 0.1078, 0.8683]], atol=1e-4)
    assert np.allclose(stationary, [0.1424, 0.0324, 0.1780, 0.6472], atol=1e-4)
    assert round(rain, 4) == 0.3204


def test_ch14_ex24():
    # 14-Probabilistic-Reasoning/ex_24
    def outcome(diff):
        win = 1 / (1 + math.exp(-diff))
        draw = 0.3
        return [(1 - draw) * win, draw, (1 - draw) * (1 - win)]

    qualities = range(4)
    match_cpt = {(a, b): outcome(a - b) for a in qualities for b in qualities}
    net = DiscreteBayesNet([(t, '', qualities, {(): [0.25] * 4}) for t in 'ABC'] +
                           [('AB', 'A B', ['win', 'draw', 'loss'], match_cpt),
                            ('AC', 'A C', ['win', 'draw', 'loss'], match_cpt),
                            ('BC', 'B C', ['win', 'draw', 'loss'], match_cpt)])
    e = {'AB': 'win', 'AC': 'draw'}
    exact = enumeration_ask('BC', e, net)
    assert math.isclose(sum(exact[v] for v in ('win', 'draw', 'loss')), 1)
    random.seed(24)
    approx = gibbs_ask('BC', e, net, N=3000)
    assert all(abs(approx[v] - exact[v]) < 0.05 for v in ('win', 'draw', 'loss'))
    # as in the community answer: its table of P(win | d), with P(loss | d) = P(win | -d)
    win = {-3: 0.05, -2: 0.1, -1: 0.2, 0: 0.35, 1: 0.5, 2: 0.7, 3: 0.85}
    match_cpt = {(a, b): [win[a - b], 1 - win[a - b] - win[b - a], win[b - a]] for a in qualities for b in qualities}
    net = DiscreteBayesNet([(t, '', qualities, {(): [0.25] * 4}) for t in 'ABC'] +
                           [(m, ' '.join(m), ['win', 'draw', 'loss'], match_cpt) for m in ('AB', 'AC', 'BC')])
    exact = enumeration_ask('BC', e, net)
    assert [round(exact[v], 3) for v in ('win', 'draw', 'loss')] == [0.290, 0.251, 0.460]
    means = [sum(q * enumeration_ask(t, e, net)[q] for q in qualities) for t in 'ABC']
    assert [round(m, 2) for m in means] == [1.94, 1.02, 1.61]


def test_ch14_ex9():
    # 14-Probabilistic-Reasoning/ex_9
    starts = {(i, g, s): 0 for i in (T, F) for g in (T, F) for s in (T, F)}
    starts[T, T, T], starts[T, T, F] = 0.99, 0.10
    net = BayesNet([('IcyWeather', '', 0.05), ('Gas', '', 0.95),
                    ('Battery', 'IcyWeather', {T: 0.80, F: 0.95}),
                    ('StarterMotor', 'IcyWeather', {T: 0.90, F: 0.98}),
                    ('Radio', 'Battery', {T: 0.95, F: 0}), ('Ignition', 'Battery', {T: 0.97, F: 0}),
                    ('Starts', 'Ignition Gas StarterMotor', starts), ('Moves', 'Starts', {T: 0.90, F: 0})])
    assert len(net.variables) == 8 and 2 ** 8 - 1 == 255  # as in the community answer
    assert sum(2 ** len(net.variable_node(v).parents) for v in net.variables) == 20  # as in the community answer
    # Starts is a noisy-AND with r = 0.99, q_Ignition = q_Gas = 0 and q_StarterMotor = 0.1 / 0.99
    r, q = 0.99, {'Ignition': 0, 'Gas': 0, 'StarterMotor': 0.1 / 0.99}
    node = net.variable_node('Starts')
    for values in itertools.product((T, F), repeat=3):
        noisy_and = r * math.prod(q[p] for p, v in zip(node.parents, values) if not v)
        assert math.isclose(node.p(T, dict(zip(node.parents, values))), noisy_and, abs_tol=1e-12)
