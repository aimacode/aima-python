"""Tests for the exercises of chapter 13 (Quantifying Uncertainty)."""
import contextlib
import io
import itertools
import math
import random
from fractions import Fraction

from aima.agents import Explorer, WumpusEnvironment
from aima.logic import OneCNFWumpusAgent
from aima.learning import DataSet
from aima.logic import associate, tt_entails, tt_true
from aima.probabilistic_learning import NaiveBayesLearner
from aima.probability import (BayesNet, ProbabilisticWumpusAgent, JointProbDist, ProbDist, enumerate_all, enumerate_joint,
                              enumerate_joint_ask, enumeration_ask)
from aima.utils import expr

T, F = True, False


def dentist():
    P = JointProbDist(['Toothache', 'Cavity', 'Catch'])
    P[T, T, T], P[T, T, F], P[F, T, T], P[F, T, F] = 0.108, 0.012, 0.072, 0.008
    P[T, F, T], P[T, F, F], P[F, F, T], P[F, F, F] = 0.016, 0.064, 0.144, 0.576
    return P


def table_sum(P, condition):
    return sum(p for values, p in P.prob.items() if condition(dict(zip(P.variables, values))))


def check_dentist_queries(P, queries):
    for X, evidence in queries:
        result = enumerate_joint_ask(X, evidence, P)
        total = table_sum(P, lambda w: all(w[v] == x for v, x in evidence.items()))
        for value in (T, F):
            direct = table_sum(P, lambda w: w[X] == value and all(w[v] == x for v, x in evidence.items()))
            assert math.isclose(result[value], direct / total)
    # disjunctive evidence toothache or catch, by summing over the cases where it holds
    cases = [{'Toothache': t, 'Catch': c} for t, c in [(T, T), (T, F), (F, T)]]
    unnormalised = {v: sum(enumerate_joint([], {**e, 'Cavity': v}, P) for e in cases) for v in (T, F)}
    direct = {v: table_sum(P, lambda w: w['Cavity'] == v and (w['Toothache'] or w['Catch'])) for v in (T, F)}
    for v in (T, F):
        assert math.isclose(unnormalised[v] / sum(unnormalised.values()), direct[v] / sum(direct.values()))
    assert math.isclose(direct[T] / sum(direct.values()), 0.4615, abs_tol=1e-4)


def test_ch13_ex3():
    # 13-Quantifying-Uncertainity/ex_3
    def joint(f):
        P = JointProbDist(['A', 'B', 'C'])
        for a, b, c in itertools.product((T, F), repeat=3):
            P[a, b, c] = f(a, b, c)
        return P

    def p(P, X, e):
        return enumerate_joint_ask(X, e, P)[T]

    rng = random.Random(3)
    for _ in range(20):
        weights = [rng.random() for _ in range(8)]
        P = joint(lambda a, b, c: weights[4 * a + 2 * b + c] / sum(weights))
        # P(a|b,c) P(b|c) = P(b|a,c) P(a|c), hence statement 1
        assert math.isclose(p(P, 'A', {'B': T, 'C': T}) * p(P, 'B', {'C': T}),
                            p(P, 'B', {'A': T, 'C': T}) * p(P, 'A', {'C': T}))
    # as in the community answer: a and b mutually exclusive, P(a) = 0.3, P(b) = 0.5, c always true
    P = joint(lambda a, b, c: {(T, F): 0.3, (F, T): 0.5, (F, F): 0.2, (T, T): 0.0}[a, b] if c else 0.0)
    assert p(P, 'A', {'B': T, 'C': T}) == p(P, 'B', {'A': T, 'C': T}) == 0
    assert math.isclose(p(P, 'A', {'C': T}), 0.3) and math.isclose(p(P, 'B', {'C': T}), 0.5)
    # statement 2: A independent of (B, C), but B = C
    P = joint(lambda a, b, c: 0.25 if b == c else 0.0)
    # as in the community answer
    assert math.isclose(p(P, 'A', {'B': T, 'C': T}), 0.5)
    assert math.isclose(p(P, 'B', {'C': T}), 1) and math.isclose(enumerate_joint_ask('B', {}, P)[T], 0.5)
    assert math.isclose(p(P, 'A', {'B': T, 'C': T}), enumerate_joint_ask('A', {}, P)[T])
    assert not math.isclose(p(P, 'B', {'C': T}), enumerate_joint_ask('B', {}, P)[T])
    # statement 3: A = B xor C with B and C independent
    P = joint(lambda a, b, c: 0.25 if a == (b != c) else 0.0)
    assert math.isclose(p(P, 'A', {'B': T}), enumerate_joint_ask('A', {}, P)[T])
    assert not math.isclose(p(P, 'A', {'B': T, 'C': T}), p(P, 'A', {'C': T}))
    # as in the community answer
    assert math.isclose(p(P, 'A', {'B': T}), 0.5) and math.isclose(p(P, 'A', {'C': T}), 0.5)
    assert p(P, 'A', {'B': T, 'C': T}) == 0


def test_ch13_ex8():
    # 13-Quantifying-Uncertainity/ex_8
    P = dentist()
    check_dentist_queries(P, [('Toothache', {}), ('Cavity', {}), ('Toothache', {'Cavity': T})])
    assert math.isclose(enumerate_joint_ask('Toothache', {}, P)[T], 0.2)
    # as in the community answer
    assert math.isclose(enumerate_joint_ask('Cavity', {}, P)[T], 0.2)
    assert math.isclose(enumerate_joint_ask('Toothache', {'Cavity': T}, P)[T], 0.6)
    assert math.isclose(table_sum(P, lambda w: w['Cavity'] and (w['Toothache'] or w['Catch'])), 0.192)
    assert math.isclose(table_sum(P, lambda w: not w['Cavity'] and (w['Toothache'] or w['Catch'])), 0.224)


def test_ch13_ex9():
    # 13-Quantifying-Uncertainity/ex_9
    P = dentist()
    check_dentist_queries(P, [('Toothache', {}), ('Catch', {}), ('Cavity', {'Catch': T})])
    assert math.isclose(enumerate_joint_ask('Catch', {}, P)[T], 0.34)
    # as in the community answer
    assert math.isclose(enumerate_joint_ask('Toothache', {}, P)[T], 0.2)
    assert round(enumerate_joint_ask('Cavity', {'Catch': T}, P)[T], 4) == 0.5294


def bayes(prior, hit, false_alarm):
    return prior * hit / (prior * hit + (1 - prior) * false_alarm)


def test_ch13_ex16():
    # 13-Quantifying-Uncertainity/ex_16
    net = BayesNet([('Virus', '', 0.01), ('A', 'Virus', {T: 0.95, F: 0.10}),
                    ('B', 'Virus', {T: 0.90, F: 0.05})])
    after_a = enumeration_ask('Virus', {'A': T}, net)[T]
    after_b = enumeration_ask('Virus', {'B': T}, net)[T]
    assert math.isclose(after_a, bayes(0.01, 0.95, 0.10))
    assert math.isclose(after_b, bayes(0.01, 0.90, 0.05))
    assert after_b > after_a
    assert (round(after_a, 4), round(after_b, 4)) == (0.0876, 0.1538)  # as in the community answer


def disease(prior):
    net = BayesNet([('Disease', '', prior), ('Positive', 'Disease', {T: 0.99, F: 0.01})])
    posterior = enumeration_ask('Disease', {'Positive': T}, net)[T]
    assert math.isclose(posterior, bayes(prior, 0.99, 0.01))
    return posterior


def test_ch13_ex18():
    # 13-Quantifying-Uncertainity/ex_18
    assert disease(1 / 10000) < 0.01
    assert round(disease(1 / 10000), 4) == 0.0098  # as in the community answer


def test_ch13_ex19():
    # 13-Quantifying-Uncertainity/ex_19
    assert disease(1 / 100000) < disease(1 / 10000)
    assert round(disease(1 / 100000), 5) == 0.00099  # as in the community answer


def test_ch13_ex22():
    # 13-Quantifying-Uncertainity/ex_22
    for n in (2, 5, 10):
        for k in (1, 3, 6):
            net = BayesNet([('Fake', '', 1 / n)] + [('H%d' % i, 'Fake', {T: 1.0, F: 0.5}) for i in range(k)])
            heads = {'H%d' % i: T for i in range(k)}
            expected = (1 / n) / (1 / n + (n - 1) / n * 0.5 ** k)
            assert math.isclose(enumeration_ask('Fake', heads, net)[T], expected)
            # the procedure errs when a normal coin shows k heads
            error = enumerate_all(net.variables, {**heads, 'Fake': F}, net)
            assert math.isclose(error, (n - 1) / n * 0.5 ** k)
            # as in the community answer: 2^k / (2^k + n - 1)
            assert math.isclose(enumeration_ask('Fake', heads, net)[T], 2 ** k / (2 ** k + n - 1))
            if (n, k) == (10, 6):
                assert round(error, 3) == 0.014
    assert math.isclose(2 / (2 + 10 - 1), 2 / 11)


def test_ch13_ex23():
    # 13-Quantifying-Uncertainity/ex_23
    p_s_m, p_m, p_s_not_m = 0.7, 1 / 50000, 0.01
    P = ProbDist('M')
    P[T], P[F] = p_s_m * p_m, p_s_not_m * (1 - p_m)
    ratio = P[T] / P[F]
    assert math.isclose(P[T], 0.000014) and math.isclose(P[F], 0.0099998)  # as in the community answer
    P.normalize()
    assert math.isclose(P[T] + P[F], 1) and math.isclose(P[T] / P[F], ratio)
    assert round(P[T], 4) == 0.0014


def test_ch13_ex26():
    # 13-Quantifying-Uncertainity/ex_26
    for prior, expected in [(0.1, bayes(0.1, 0.75, 0.25)), (0.5, 0.75)]:
        net = BayesNet([('Blue', '', prior), ('LooksBlue', 'Blue', {T: 0.75, F: 0.25})])
        assert math.isclose(enumeration_ask('Blue', {'LooksBlue': T}, net)[T], expected)
    assert bayes(0.1, 0.75, 0.25) < 0.5  # with 9 green taxis in 10, green is still more likely
    assert math.isclose(bayes(0.1, 0.75, 0.25), 0.25)  # as in the community answer


def test_ch13_ex27():
    # 13-Quantifying-Uncertainity/ex_27
    likelihood = {'E1': {T: 0.8, F: 0.3}, 'E2': {T: 0.4, F: 0.9}, 'E3': {T: 0.6, F: 0.5}}
    net = BayesNet([('Cause', '', 0.3)] + [(e, 'Cause', cpt) for e, cpt in likelihood.items()])
    evidence = {'E1': T, 'E3': F}  # E2 unobserved
    unnormalised = {c: (0.3 if c else 0.7) *
                    math.prod(cpt[c] if evidence[e] else 1 - cpt[c] for e, cpt in likelihood.items() if e in evidence)
                    for c in (T, F)}
    assert math.isclose(enumeration_ask('Cause', evidence, net)[T], unnormalised[T] / sum(unnormalised.values()))
    # as in the community answer
    assert math.isclose(unnormalised[T], 0.096) and math.isclose(unnormalised[F], 0.105)
    assert round(enumeration_ask('Cause', evidence, net)[T], 3) == 0.478


def test_ch13_ex28():
    # 13-Quantifying-Uncertainity/ex_28
    vocabulary = ['ball', 'goal', 'team', 'vote', 'party', 'law']
    documents = [('ball goal team', 'sport'), ('goal team', 'sport'), ('ball team', 'sport'),
                 ('vote party', 'politics'), ('party law', 'politics'), ('vote law party', 'politics')]
    examples = [[int(w in text.split()) for w in vocabulary] + [label] for text, label in documents]
    # the add-one smoothing of the community answer: with the maximum-likelihood estimates,
    # "ball goal" (without "team", which occurs in every sport document) has probability 0
    learner = NaiveBayesLearner(DataSet(examples=examples, attr_names=vocabulary + ['Category']),
                                continuous=False, smoothing=1)
    assert learner([1, 1, 0, 0, 0, 0]) == 'sport'  # "ball goal", as in the community answer
    assert learner([0, 0, 0, 1, 0, 1]) == 'politics'  # "vote law"


FRONTIER = [(1, 3), (2, 2), (3, 1)]


def pit_posteriors(weight):
    """P(pit) of each frontier square given breezes in [1,2] and [2,1]; weight(n) is the
    prior weight of the placements that put n pits on the frontier."""
    consistent = [pits for pits in itertools.product((T, F), repeat=3)
                  if (pits[0] or pits[1]) and (pits[1] or pits[2])]
    z = sum(weight(sum(p)) for p in consistent)
    return [sum(weight(sum(p)) for p in consistent if p[i]) / z for i in range(3)]


def test_ch13_ex29():
    # 13-Quantifying-Uncertainity/ex_29
    independent = pit_posteriors(lambda n: 0.2 ** n * 0.8 ** (3 - n))
    assert [round(p, 2) for p in independent] == [0.31, 0.86, 0.31]
    # exactly 3 pits among the 15 squares other than [1,1]; [1,2] and [2,1] are free,
    # so the remaining pits fall among the 10 squares that are neither visited nor on the frontier
    exact = pit_posteriors(lambda n: math.comb(10, 3 - n))
    assert math.isclose(exact[0], exact[2])
    assert not math.isclose(exact[0], independent[0]) and not math.isclose(exact[1], independent[1])
    # the squares are no longer independent a priori: P(p13, p31) != P(p13) P(p31)
    both, one = math.comb(13, 1) / math.comb(15, 3), math.comb(14, 2) / math.comb(15, 3)
    assert math.isclose(one, 0.2) and not math.isclose(both, one * one)
    # as in the community answer: 21/76 and 66/76, and 13/455 for two given squares
    assert math.isclose(exact[0], 21 / 76) and math.isclose(exact[1], 66 / 76)
    assert math.isclose(both, 13 / 455) and math.comb(15, 3) == 455


def test_ch13_ex30():
    # 13-Quantifying-Uncertainity/ex_30
    P = JointProbDist(['P13', 'P22', 'P31', 'B12', 'B21'])
    for pits in itertools.product((T, F), repeat=3):
        breezes = (pits[0] or pits[1], pits[1] or pits[2])
        for b in itertools.product((T, F), repeat=2):
            P[pits + b] = math.prod(0.01 if p else 0.99 for p in pits) if b == breezes else 0.0
    evidence = {'B12': T, 'B21': T}
    expected = pit_posteriors(lambda n: 0.01 ** n * 0.99 ** (3 - n))
    for var, value in zip(['P13', 'P22', 'P31'], expected):
        assert math.isclose(enumerate_joint_ask(var, evidence, P)[T], value)
    assert expected[1] > 0.99 and expected[0] < 0.02
    assert (round(expected[0], 4), round(expected[1], 4)) == (0.0197, 0.9902)  # as in the community answer


def neighbours(square):
    x, y = square
    return [(a, b) for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)) if 1 <= a <= 4 and 1 <= b <= 4]


def danger_by_enumeration(observations, candidates):
    """P(pit or wumpus) of each candidate square, from the full joint distribution of the
    pits of the frontier (Section 13.6) and by counting the wumpus squares."""
    frontier = sorted({n for s in observations for n in neighbours(s) if n not in observations})
    names = ['P%d%d' % s for s in frontier]
    P = JointProbDist(names)
    for pits in itertools.product((T, F), repeat=len(frontier)):
        holes = {s for s, p in zip(frontier, pits) if p}
        agrees = all(b == any(n in holes for n in neighbours(s)) for s, (b, _) in observations.items())
        P[pits] = math.prod(0.2 if p else 0.8 for p in pits) if agrees else 0.0
    wumpus = [w for w in itertools.product(range(1, 5), repeat=2) if w != (1, 1) and w not in observations and
              all(st == (w in neighbours(s)) for s, (_, st) in observations.items())]
    result = {}
    for square in candidates:
        p_pit = enumerate_joint_ask('P%d%d' % square, {}, P)[T] if square in frontier else 0.2
        result[square] = 1 - (1 - p_pit) * (1 - (square in wumpus) / len(wumpus))
    return result


def test_ch13_ex31():
    # 13-Quantifying-Uncertainity/ex_31
    risks = 0
    for seed in range(30):
        random.seed(seed)
        env = WumpusEnvironment(lambda percept: None)
        agent = ProbabilisticWumpusAgent(4)
        explorer = next(a for a in env.agents if isinstance(a, Explorer))
        explorer.program = agent.program
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(200):
                if env.is_done():
                    break
                taken = len(agent.risks)
                env.step()
                if len(agent.risks) > taken:  # no unvisited square was provably safe
                    risks += 1
                    target, candidates = agent.risks[-1]
                    assert not any(agent.safe(s) for s in agent.squares() if s not in agent.visited)
                    danger = danger_by_enumeration(agent.observations, candidates)
                    assert math.isclose(danger[target], min(danger.values()))
    assert risks > 10
    # as in the community answer: risks, deaths and total score of the probabilistic agent
    # and of the same agent taking the first risky square
    outcomes = []
    for make in (ProbabilisticWumpusAgent, lambda n: OneCNFWumpusAgent(n, extra_symbols=True)):
        taken = dead = score = 0
        for seed in range(30):
            random.seed(seed)
            env = WumpusEnvironment(lambda percept: None)
            agent = make(4)
            explorer = next(a for a in env.agents if isinstance(a, Explorer))
            explorer.program = agent.program
            with contextlib.redirect_stdout(io.StringIO()):
                for _ in range(200):
                    if env.is_done():
                        break
                    env.step()
            taken, dead, score = taken + len(agent.risks), dead + (not explorer.alive), score + explorer.performance
        outcomes.append((taken, dead, score))
    assert risks == 41 and outcomes == [(41, 17, -9479), (40, 18, -11441)]


def test_ch13_ex11():
    # 13-Quantifying-Uncertainity/ex_11
    symbols = ('bar', 'bell', 'lemon', 'cherry')

    def payout(w):
        if w[0] == w[1] == w[2]:
            return {'bar': 20, 'bell': 15, 'lemon': 5, 'cherry': 3}[w[0]]
        if w[0] == w[1] == 'cherry':
            return 2
        return 1 if w[0] == 'cherry' else 0

    outcomes = list(itertools.product(symbols, repeat=3))
    payback = Fraction(sum(payout(w) for w in outcomes), len(outcomes))
    assert payback == Fraction(61, 64)  # as in the community answer
    assert Fraction(sum(payout(w) > 0 for w in outcomes), 64) == Fraction(19, 64)  # as in the community answer
    assert Fraction(sum(payout(w) > 1 for w in outcomes), 64) == Fraction(7, 64)  # as in the community answer
    # Wald's identity: the coins decrease by at most 1 per play, so the player goes broke exactly at 0
    assert 10 / (1 - payback) == Fraction(640, 3)  # as in the community answer


def test_ch13_ex13():
    # 13-Quantifying-Uncertainity/ex_13
    eps, delta = 0.001, 0.01

    def p_correct(n):
        return (1 - eps) ** (n + 1) + (n + 1) * eps * (1 - eps) ** n

    n = 1
    while p_correct(n + 1) >= 1 - delta:
        n += 1
    assert n == 147  # as in the community answer
    assert round(p_correct(147), 6) == 0.990125 and round(p_correct(148), 6) == 0.989998  # as in the community answer


def de_finetti_payoffs(p_a_or_b, stake=10):
    """Payoffs to Agent 1, who believes P(a) = 0.4, P(b) = 0.3 and P(a or b) = p_a_or_b, when Agent 2 bets
    on a and on b, and on not (a or b), at the odds that Agent 1 considers fair (Figure 13.2)."""
    payoffs = {}
    for a, b in itertools.product((T, F), repeat=2):
        total = 0
        for holds, p in [(a, 0.4), (b, 0.3)]:  # Agent 2 on the proposition, stake * p against stake * (1 - p)
            total += -stake * (1 - p) if holds else stake * p
        total += stake * (1 - p_a_or_b) if a or b else -stake * p_a_or_b  # Agent 2 on not (a or b)
        payoffs[a, b] = round(total, 9)
    return payoffs


def test_ch13_ex4():
    # 13-Quantifying-Uncertainity/ex_4
    # as in the community answer: P(a & b) = 0.2, the two tables of payoffs, and zero expectation
    assert math.isclose(0.4 + 0.3 - 0.5, 0.2)
    assert de_finetti_payoffs(0.5) == {(T, T): -8, (T, F): 2, (F, T): 2, (F, F): 2}
    assert de_finetti_payoffs(0.7) == {(T, T): -10, (T, F): 0, (F, T): 0, (F, F): 0}
    for p_or, joint in [(0.5, {(T, T): 0.2, (T, F): 0.2, (F, T): 0.1, (F, F): 0.5}),
                        (0.7, {(T, T): 0.0, (T, F): 0.4, (F, T): 0.3, (F, F): 0.3})]:
        P = JointProbDist(['A', 'B'])
        for k, v in joint.items():
            P[k] = v
        assert math.isclose(enumerate_joint_ask('A', {}, P)[T], 0.4)
        assert math.isclose(enumerate_joint_ask('B', {}, P)[T], 0.3)
        assert math.isclose(1 - P[F, F], p_or)
        payoffs = de_finetti_payoffs(p_or)
        assert math.isclose(sum(joint[k] * payoffs[k] for k in joint), 0, abs_tol=1e-9)


def test_ch13_ex5():
    # 13-Quantifying-Uncertainity/ex_5
    # as in the community answer: atomic events exclude each other, cover everything, and their
    # disjunction over the models of a proposition is equivalent to it
    symbols = [expr('X1'), expr('X2'), expr('X3')]
    atoms = [associate('&', [s if v else ~s for s, v in zip(symbols, values)])
             for values in itertools.product((T, F), repeat=3)]
    for a, b in itertools.combinations(atoms, 2):
        assert tt_entails(a & b, expr('A & ~A'))
    assert tt_true(associate('|', atoms))
    for phi in [expr('X1 ==> (X2 | ~X3)'), expr('(X1 <=> X2) & X3'), expr('X1 | X2 | X3')]:
        dnf = associate('|', [a for a in atoms if tt_entails(a, phi)])
        assert tt_true(dnf | '<=>' | phi)


def test_ch13_ex7():
    # 13-Quantifying-Uncertainity/ex_7
    # as in the community answer: hands, royal flushes and fours of a kind
    hands = math.comb(52, 5)
    assert hands == 2598960
    assert hands // 4 == 649740 and hands % 4 == 0
    ranks = range(13)
    fours = sum(1 for r in ranks for kicker in range(52) if kicker // 4 != r)
    assert fours == 624 and hands // fours == 4165 and hands % fours == 0


def test_ch13_ex10():
    # 13-Quantifying-Uncertainity/ex_10
    # as in the community answer: E, needing 3 points against 5, wins with probability 99/128
    def p_win(a, b):
        if a == 0:
            return Fraction(1)
        if b == 0:
            return Fraction(0)
        return (p_win(a - 1, b) + p_win(a, b - 1)) / 2

    assert p_win(3, 5) == Fraction(99, 128)
    for a, b in itertools.product(range(1, 7), repeat=2):
        n = a + b - 1
        assert p_win(a, b) == Fraction(sum(math.comb(n, k) for k in range(a, n + 1)), 2 ** n)


def test_ch13_ex12():
    # 13-Quantifying-Uncertainity/ex_12
    # as in the community answer: payback 63/64, a payout with probability 19/64 (7/64 a net gain),
    # mean 512 plays (Wald) and median 15 plays from 8 coins
    payout = {}
    for reels in itertools.product(['BAR', 'BELL', 'LEMON', 'CHERRY'], repeat=3):
        if reels[0] == reels[1] == reels[2]:
            win = {'BAR': 21, 'BELL': 16, 'LEMON': 5, 'CHERRY': 3}[reels[0]]
        elif reels[0] == reels[1] == 'CHERRY':
            win = 2
        elif reels[0] == 'CHERRY':
            win = 1
        else:
            win = 0
        payout[win] = payout.get(win, 0) + Fraction(1, 64)
    dist = ProbDist('Payout', payout)
    assert sum(w * p for w, p in payout.items()) == Fraction(63, 64)
    assert 1 - dist[0] == Fraction(19, 64)
    assert sum(p for w, p in payout.items() if w > 1) == Fraction(7, 64)
    assert 8 / (1 - Fraction(63, 64)) == 512
    coins, broke, t = {8: 1.0}, 0.0, 0
    while broke < 0.5:
        t, nxt = t + 1, {}
        for c, p in coins.items():
            for w, q in payout.items():
                if c - 1 + w == 0:
                    broke += p * q
                else:
                    nxt[c - 1 + w] = nxt.get(c - 1 + w, 0) + p * q
        coins = nxt
    assert t == 15 and math.isclose(broke, 0.514, abs_tol=5e-4)


def test_ch13_ex14():
    # 13-Quantifying-Uncertainity/ex_14
    # as in the community answer: with eps = 0.002 and delta = 0.01 the largest n is 73
    eps, delta = 0.002, 0.01
    correct = lambda n: (1 - eps) ** (n + 1) + (n + 1) * eps * (1 - eps) ** n
    n = 0
    while correct(n + 1) >= 1 - delta:
        n += 1
    assert n == 73
    assert math.isclose(correct(73), 0.99018, abs_tol=1e-5) and math.isclose(correct(74), 0.98992, abs_tol=1e-5)


def test_ch13_ex17():
    # 13-Quantifying-Uncertainity/ex_17
    # as in the community answer: with x equal to 0.9 or 0.1, P(H2) = 0.5 but P(H2 | H1) = 0.82
    net = BayesNet([('Bias', '', 0.5), ('H1', 'Bias', {T: 0.9, F: 0.1}), ('H2', 'Bias', {T: 0.9, F: 0.1})])
    assert math.isclose(enumeration_ask('H2', {}, net)[T], 0.5)
    assert math.isclose(enumeration_ask('H2', {'H1': T}, net)[T], 0.82)
    for bias in (T, F):
        p = 0.9 if bias else 0.1
        assert math.isclose(enumeration_ask('H2', {'H1': T, 'Bias': bias}, net)[T], p)


def test_ch13_ex25():
    # 13-Quantifying-Uncertainity/ex_25
    # as in the community answer: X and Y are independent given Z iff ag = ce and bh = df
    def joint(entries):
        P = JointProbDist(['X', 'Y', 'Z'])
        for (x, y, z), v in zip([(T, T, T), (T, T, F), (T, F, T), (T, F, F),
                                 (F, T, T), (F, T, F), (F, F, T), (F, F, F)], entries):
            P[x, y, z] = v
        return P

    def cond_indep(P):
        return all(math.isclose(enumerate_joint_ask('X', {'Y': y, 'Z': z}, P)[T],
                                enumerate_joint_ask('X', {'Z': z}, P)[T]) for y in (T, F) for z in (T, F))

    rng = random.Random(25)
    for _ in range(50):
        pz, px, py = rng.random(), [rng.random(), rng.random()], [rng.random(), rng.random()]
        ent = []
        for x, y, z in [(T, T, T), (T, T, F), (T, F, T), (T, F, F), (F, T, T), (F, T, F), (F, F, T), (F, F, F)]:
            i = 0 if z else 1
            ent.append((pz if z else 1 - pz) * (px[i] if x else 1 - px[i]) * (py[i] if y else 1 - py[i]))
        a, b, c, d, e, f, g, h = ent
        assert cond_indep(joint(ent))
        assert math.isclose(a * g, c * e, abs_tol=1e-12) and math.isclose(b * h, d * f, abs_tol=1e-12)
        noisy = [v + rng.random() for v in ent]
        total = sum(noisy)
        noisy = [v / total for v in noisy]
        a, b, c, d, e, f, g, h = noisy
        both = math.isclose(a * g, c * e) and math.isclose(b * h, d * f)
        assert cond_indep(joint(noisy)) == both
