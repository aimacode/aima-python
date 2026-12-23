"""Tests for the exercises new in the 4th edition, chapter 20 (Learning Probabilistic
Models)."""
import itertools
import math
import random
from fractions import Fraction

from aima.learning import DataSet
from aima.probabilistic_learning import CountingProbDist, NaiveBayesLearner
from aima.probability import BayesNet, enumeration_ask

T, F = True, False


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol


def naive_bayes_posterior(examples, x, smoothing=0, values=(1, -1)):
    """P(Y = values[0] | x) of the naive Bayes model counted on examples (features first,
    class last), as NaiveBayesDiscrete counts it."""
    prior = CountingProbDist(default=smoothing)
    dists = {}
    for v in values:
        prior.smooth_for(v)
        for i in range(len(x)):
            dists[v, i] = CountingProbDist(default=smoothing)
            for f in values:
                dists[v, i].smooth_for(f)
    for e in examples:
        prior.add(e[-1])
        for i, f in enumerate(e[:-1]):
            dists[e[-1], i].add(f)
    score = {v: prior[v] * math.prod(dists[v, i][f] for i, f in enumerate(x)) for v in values}
    return score[values[0]] / sum(score.values())


# ex_1 ________________________________________________________________________

def test_ch4e20_ex1():
    # 4e/20/MISC.A
    rng = random.Random(1)
    K = 2

    def example():
        y = 1 if rng.random() < 0.7 else -1
        return [y if rng.random() < 0.65 else -y for _ in range(K)] + [y]

    def doubled(e):
        return e[:K] * 2 + [e[-1]]

    def accuracy(train, test, double):
        if double:
            train, test = [doubled(e) for e in train], [doubled(e) for e in test]
        n = len(train[0]) - 1
        h = NaiveBayesLearner(DataSet(examples=train, values=[[1, -1]] * (n + 1)),
                              continuous=False, smoothing=1)
        return sum(h(e[:-1]) == e[-1] for e in test)

    verdicts = {'i': False, 'ii': False, 'iv': False, 'v': False, 'vi': True}
    for _ in range(200):
        train, test = [example() for _ in range(12)], [example() for _ in range(30)]
        original, twice = accuracy(train, test, False), accuracy(train, test, True)
        verdicts['i'] |= original > twice
        verdicts['ii'] |= twice > original
        for e in train:
            p = naive_bayes_posterior(train, e[:K], 1)
            q = naive_bayes_posterior([doubled(d) for d in train], e[:K] * 2, 1)
            verdicts['iv'] |= abs(p - 0.5) > abs(q - 0.5) + 1e-9
            verdicts['v'] |= abs(q - 0.5) > abs(p - 0.5) + 1e-9
            verdicts['vi'] &= close(p, q)
    # (i), (v) true and (vi) false, as in the authors' answer; (iii) is false since (i)
    # is true. But (ii) and (iv) are true as well, while the authors' answer says false:
    # doubling the features doubles their log-likelihood ratio and not the log prior
    # odds, so when the prior and the features disagree the doubled features can turn a
    # wrong prediction of the prior into a right one, and the posterior of the original
    # features, nearer to the prior, can be the more extreme
    assert verdicts == {'i': True, 'ii': True, 'iv': True, 'v': True, 'vi': False}


# ex_2 ________________________________________________________________________

def test_ch4e20_ex2():
    # 4e/20/MISC.F
    F1 = [0, 0, 1, 0, 1, 1, 1, 1]
    Y = [0, 0, 0, 1, 1, 0, 0, 1]
    # the estimate of CountingProbDist on the examples with Y = 0 is their frequency
    dist = CountingProbDist([f for f, y in zip(F1, Y) if y == 0])
    assert close(dist[1], sum(f == 1 and y == 0 for f, y in zip(F1, Y)) / Y.count(0))
    assert close(dist[0] + dist[1], 1)


# ex_3 ________________________________________________________________________

def test_ch4e20_ex3():
    # 4e/20/NBSP
    hours, words, senders = list(range(1, 25)), ['yes', 'no'], ['K', 'S', 'U']
    examples = [[3, 'yes', 'S', 'spam'], [14, 'no', 'K', 'ham'], [15, 'no', 'K', 'ham']]
    # (a) the free parameters: 1 for the class, (24 - 1) * 2, (2 - 1) * 2 and (3 - 1) * 2
    assert 1 + (len(hours) - 1) * 2 + (len(words) - 1) * 2 + (len(senders) - 1) * 2 == 53
    # (b) the maximum-likelihood estimates, as in the authors' answer
    prior = CountingProbDist([e[-1] for e in examples])
    assert close(prior['spam'], 1 / 3)

    def given(c, i):
        return CountingProbDist([e[i] for e in examples if e[-1] == c])

    assert close(given('spam', 0)[3], 1) and close(given('ham', 0)[14], 1 / 2)
    assert close(given('ham', 0)[15], 1 / 2) and close(given('spam', 1)['yes'], 1)
    assert close(given('spam', 2)['S'], 1) and close(given('ham', 2)['K'], 1)
    # (c) both classes give (H = 3, W = no, E = U) the likelihood 0
    x = [3, 'no', 'U']
    assert all(prior[c] * math.prod(given(c, i)[v] for i, v in enumerate(x)) == 0
               for c in ('spam', 'ham'))


# ex_4 ________________________________________________________________________

STOP = [('g', 'r', 'w')] * 3 + [('r', 'g', 'w')] * 3 + [('r', 'r', 'b')]


def test_ch4e20_ex4():
    # 4e/20/STOP
    def frequency(event, given=lambda d: True):
        chosen = [d for d in STOP if given(d)]
        return Fraction(sum(event(d) for d in chosen), len(chosen))

    pw = frequency(lambda d: d[2] == 'w')
    s1 = {w: frequency(lambda d: d[0] == 'r', lambda d, w=w: d[2] == w) for w in 'wb'}
    s2 = {w: frequency(lambda d: d[1] == 'r', lambda d, w=w: d[2] == w) for w in 'wb'}
    # (a) the counts are those of the naive Bayes learner
    dataset = DataSet(examples=[list(d) for d in STOP], values=[['g', 'r']] * 2 + [['w', 'b']])
    h = NaiveBayesLearner(dataset, continuous=False)
    assert h(['g', 'r']) == 'w'
    # (b) the posterior of the naive Bayes net, by enumeration, is Bayes' rule on the counts
    net = BayesNet([('W', '', float(pw)), ('S1', 'W', {T: float(s1['w']), F: float(s1['b'])}),
                    ('S2', 'W', {T: float(s2['w']), F: float(s2['b'])})])
    broken = enumeration_ask('W', {'S1': T, 'S2': T}, net)[F]
    bayes = (1 - pw) * s1['b'] * s2['b'] / ((1 - pw) * s1['b'] * s2['b'] + pw * s1['w'] * s2['w'])
    assert close(broken, float(bayes))
    # (c) the full model gives the frequency among the days with both lights red, which
    # differs from the naive Bayes posterior: the lights are not independent given W
    full = frequency(lambda d: d[2] == 'b', lambda d: d[:2] == ('r', 'r'))
    assert not close(float(full), broken)


# ex_6 ________________________________________________________________________

def test_ch4e20_ex6():
    # 4e/20/BOWS
    spam = {'note': 1 / 6, 'to': 1 / 8, 'self': 1 / 4, 'become': 1 / 4, 'perfect': 1 / 8}
    ham = {'note': 1 / 8, 'to': 1 / 3, 'self': 1 / 4, 'become': 1 / 12, 'perfect': 1 / 12}

    def label(prior, email):
        s = prior * math.prod(spam[w] for w in email)
        h = (1 - prior) * math.prod(ham[w] for w in email)
        return 'spam' if s > h else 'ham'

    # (a) the threshold, by bisection, is where the two scores are equal
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        if label(middle, ['perfect', 'note']) == 'spam':
            high = middle
        else:
            low = middle
    assert close(high * spam['perfect'] * spam['note'],
                 (1 - high) * ham['perfect'] * ham['note'], 1e-12)
    # (b) the word estimates of CountingProbDist are the word frequencies in each class
    training = [('dear sir i write to you in hope of recovering my gold watch', 'spam'),
                ('hey lunch at 12', 'ham'), ('fine watch it tomorrow night', 'ham')]
    words = {c: CountingProbDist([w for text, d in training if d == c for w in text.split()])
             for c in ('spam', 'ham')}
    for c in ('spam', 'ham'):
        tokens = [w for text, d in training if d == c for w in text.split()]
        assert all(close(words[c][w], tokens.count(w) / len(tokens)) for w in set(tokens))
    assert words['ham']['gauntlet'] == 0
    classes = CountingProbDist([c for text, c in training])
    assert close(classes['ham'] + classes['spam'], 1)


# ex_8 ________________________________________________________________________

def hierarchical(p1, p2, q0, q1, r):
    def x(p):
        return {T: p, F: 1 - p}  # P(X = 1 | Y)

    return BayesNet([('Z', '', r), ('Y1', 'Z', {T: q1, F: q0}), ('Y2', 'Z', {T: q1, F: q0}),
                     ('X11', 'Y1', x(p1)), ('X21', 'Y1', x(p2)),
                     ('X12', 'Y2', x(p1)), ('X22', 'Y2', x(p2))])


def test_ch4e20_ex8():
    # 4e/20/HNBM
    rows = {'X11': [0, 1, 1, 0, 1, 0, 1, 1, 1, 0], 'X21': [0, 0, 0, 1, 1, 1, 0, 1, 0, 0],
            'X12': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0], 'X22': [0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            'Y1': [0, 0, 0, 0, 1, 1, 1, 1, 1, 0], 'Y2': [0, 0, 0, 1, 1, 1, 1, 1, 0, 0],
            'Z': [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]}
    samples = [dict(zip(rows, column)) for column in zip(*rows.values())]

    def likelihood(p1, p2, q0, q1, r):
        net = hierarchical(p1, p2, q0, q1, r)
        return sum(math.log(max(net.variable_node(v).p(bool(s[v]), {k: bool(x) for k, x
                                                                    in s.items()}), 1e-300))
                   for s in samples for v in rows)

    # (a) the counts maximize the likelihood: no move on a grid around them does better
    def count(match):
        return Fraction(sum(match(s) for s in samples), len(samples))

    p1 = Fraction(sum(s['X11'] == s['Y1'] for s in samples)
                  + sum(s['X12'] == s['Y2'] for s in samples), 2 * len(samples))
    p2 = Fraction(sum(s['X21'] == s['Y1'] for s in samples)
                  + sum(s['X22'] == s['Y2'] for s in samples), 2 * len(samples))
    r = count(lambda s: s['Z'] == 1)
    q0 = Fraction(sum(s['Y1'] + s['Y2'] for s in samples if s['Z'] == 0),
                  2 * sum(s['Z'] == 0 for s in samples))
    q1 = Fraction(sum(s['Y1'] + s['Y2'] for s in samples if s['Z'] == 1),
                  2 * sum(s['Z'] == 1 for s in samples))
    best = [float(v) for v in (p1, p2, q0, q1, r)]
    top = likelihood(*best)
    for i, step in itertools.product(range(5), (-0.02, 0.02)):
        moved = list(best)
        moved[i] = min(max(moved[i] + step, 1e-6), 1 - 1e-6)
        assert likelihood(*moved) <= top + 1e-9
    # (b) the posterior of Y2 depends on p1 and p2 through the evidence on X^2
    e = {'X12': T, 'X22': T, 'Y1': T}
    posteriors = {round(enumeration_ask('Y2', e, hierarchical(a, b, 0.3, 0.9, 0.4))[T], 9)
                  for a, b in ((0.6, 0.8), (0.6, 0.9), (0.7, 0.7))}
    assert len(posteriors) == 3


# ex_11 _______________________________________________________________________

def test_ch4e20_ex11():
    # 4e/20/NBLP
    rng = random.Random(11)
    for _ in range(20):
        n = {k: rng.randint(0, 9) for k in itertools.product((0, 1), repeat=3)}  # (x1, x2, y)

        def log_likelihood(lam, p1, p2):
            total = 0
            for (x1, x2, y), c in n.items():
                py = lam if y == 0 else 1 - lam
                total += c * (math.log(py) + math.log(p1 if x1 == y else 1 - p1)
                              + math.log(p2 if x2 == y else 1 - p2))
            return total

        # the counting estimates of M2, where each feature has its own parameter
        total = sum(n.values())
        lam = sum(c for (x1, x2, y), c in n.items() if y == 0) / total
        p1 = sum(c for (x1, x2, y), c in n.items() if x1 == y) / total
        p2 = sum(c for (x1, x2, y), c in n.items() if x2 == y) / total
        if not (0 < lam < 1 and 0 < p1 < 1 and 0 < p2 < 1):
            continue
        top = log_likelihood(lam, p1, p2)
        grid = [k / 200 for k in range(1, 200)]
        # they maximize the likelihood of M2, one parameter at a time
        assert all(max(log_likelihood(q, p1, p2), log_likelihood(lam, q, p2),
                       log_likelihood(lam, p1, q)) <= top + 1e-9 for q in grid)
        # (c) and its likelihood is at least that of M1, the case p1 = p2, at every p
        assert all(log_likelihood(lam, q, q) <= top + 1e-9 for q in grid)

    # (b) the class of largest joint probability is the sign of the log odds of naive Bayes
    def classify(lam, p, x1, x2):
        def joint(y):
            return (lam if y == 0 else 1 - lam) * (p if x1 == y else 1 - p) * \
                (p if x2 == y else 1 - p)
        return max((0, 1), key=joint)

    def log_odds(lam, p, x1, x2):
        """log P(Y = 0 | x1, x2) - log P(Y = 1 | x1, x2)."""
        return math.log(lam / (1 - lam)) + sum(math.log(p / (1 - p)) * (1 if x == 0 else -1)
                                               for x in (x1, x2))

    for lam, p in ((Fraction(3, 4), Fraction(5, 8)), (Fraction(3, 5), Fraction(3, 7))):
        for x1, x2 in itertools.product((0, 1), repeat=2):
            assert classify(lam, p, x1, x2) == (0 if log_odds(lam, p, x1, x2) >= 0 else 1)
