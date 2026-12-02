"""Tests for the exercises of chapter 20 (Learning Probabilistic Models)."""
import functools
import itertools
import math
import random

import numpy as np
from scipy.integrate import quad

from aima.learning import DataSet, LinearLearner, WeightedLearner, ada_boost, naive_bayes_em, restaurant
from aima.probabilistic_learning import CountingProbDist, NaiveBayesLearner
from aima.probability import ProbDist

LIME = [0.0, 0.25, 0.5, 0.75, 1.0]
PRIOR = [0.1, 0.2, 0.4, 0.2, 0.1]


def bayesian_learning(data):
    """Posterior over h1..h5 and the predicted probability of lime after each candy."""
    posterior, history = ProbDist('H', dict(enumerate(PRIOR))), []
    for candy in data:
        posterior = ProbDist('H', {h: posterior[h] * (LIME[h] if candy == 'lime' else 1 - LIME[h])
                                   for h in range(5)})
        history.append((posterior, sum(posterior[h] * LIME[h] for h in range(5))))
    return history


def candies(h, n, rng):
    return ['lime' if rng.random() < LIME[h] else 'cherry' for _ in range(n)]


def test_ch20_ex1():
    # 20-Learning-Probabilistic-Models/ex_1
    rng = random.Random(1)
    for h in range(5):
        posterior, predict_lime = bayesian_learning(candies(h, 100, rng))[-1]
        assert posterior[h] > 0.99 and math.isclose(sum(posterior[k] for k in range(5)), 1)
        assert abs(predict_lime - LIME[h]) < 0.01
    # as in the community answer: the all-cherry data of h1 give deterministic curves
    history = bayesian_learning(['cherry'] * 20)
    table = {1: ([0.2, 0.3, 0.4, 0.1, 0.0], 0.35),
             2: ([0.3077, 0.3462, 0.3077, 0.0385, 0.0], 0.2692),
             3: ([0.4211, 0.3553, 0.2105, 0.0132, 0.0], 0.2039),
             5: ([0.6244, 0.2963, 0.0780, 0.0012, 0.0], 0.1140),
             10: ([0.8956, 0.1009, 0.0035, 0.0, 0.0], 0.0270),
             20: ([0.9937, 0.0063, 0.0, 0.0, 0.0], 0.0016)}
    for n, (expected, lime) in table.items():
        posterior, predict_lime = history[n - 1]
        assert all(abs(posterior[k] - expected[k]) < 1e-4 for k in range(5)) and abs(predict_lime - lime) < 1e-4
        assert math.isclose(posterior[0], 0.1 / (0.1 + 0.2 * 0.75 ** n + 0.4 * 0.5 ** n + 0.2 * 0.25 ** n))


def test_ch20_ex2():
    # 20-Learning-Probabilistic-Models/ex_2
    rng = random.Random(2)
    for h in range(5):
        data = candies(h, 1000, rng)
        posterior, bayes = bayesian_learning(data)[-1]
        h_map = max(range(5), key=lambda k: posterior[k])
        likelihood = [math.prod(LIME[k] if d == 'lime' else 1 - LIME[k] for d in data) for k in range(5)]
        h_ml = max(range(5), key=lambda k: likelihood[k])
        assert h_map == h_ml == h
        assert abs(LIME[h_map] - bayes) < 0.01 and LIME[h_ml] == LIME[h_map]
    # as in the community answer: on the all-cherry data h_ML = h1 from the first candy, while
    # h_MAP is h3, h2 and then h1, predicting lime with probability 0.5, 0.25, 0, 0
    data = ['cherry'] * 4
    h_map = [max(range(5), key=lambda k: posterior[k]) for posterior, _ in bayesian_learning(data)]
    h_ml = [max(range(5), key=lambda k: (1 - LIME[k]) ** n) for n in range(1, 5)]  # likelihood of n cherries
    assert h_map == [2, 1, 0, 0] and [LIME[h] for h in h_map] == [0.5, 0.25, 0.0, 0.0]
    assert h_ml == [0, 0, 0, 0]


def test_ch20_ex5():
    # 20-Learning-Probabilistic-Models/ex_5
    random.seed(5)

    def accuracy(predict):
        return np.mean([predict(e) == e[restaurant.target] for e in restaurant.examples])

    plain = accuracy(NaiveBayesLearner(restaurant, continuous=False))
    boosted = accuracy(ada_boost(restaurant, WeightedLearner(lambda d: NaiveBayesLearner(d, continuous=False)), 5))
    assert 0 <= boosted <= 1 and boosted >= plain
    # as in the community answer: plain naive Bayes gets 10 of 12 (it misses x4 and x12) and,
    # with the maximum-likelihood estimates, 7 of 12 in leave-one-out, 3 of them ties at
    # probability 0 that go to Yes, the first class; with K = 5 boosting fits all 12 training
    # examples
    learner = NaiveBayesLearner(restaurant, continuous=False)
    assert [i + 1 for i, e in enumerate(restaurant.examples) if learner(e) != e[restaurant.target]] == [4, 12]
    assert math.isclose(plain, 10 / 12)
    held_out, ties = 0, []
    for i, e in enumerate(restaurant.examples):
        others = restaurant.examples[:i] + restaurant.examples[i + 1:]
        rest = DataSet(examples=others, attr_names=restaurant.attr_names, target=restaurant.target,
                       values=restaurant.values)
        held_out += NaiveBayesLearner(rest, continuous=False)(e) == e[restaurant.target]
        # some value of e is never seen with either class among the other 11 examples
        if all(any(all(o[a] != e[a] for o in others if o[restaurant.target] == c) for a in restaurant.inputs)
               for c in ('Yes', 'No')):
            ties.append(i + 1)
    assert held_out == 7 and ties == [1, 3, 5, 6] and restaurant.values[restaurant.target][0] == 'Yes'
    random.seed(5)
    weighted = WeightedLearner(lambda d: NaiveBayesLearner(d, continuous=False))
    assert accuracy(ada_boost(restaurant, weighted, 5)) == 1


def test_ch20_ex6():
    # 20-Learning-Probabilistic-Models/ex_6
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 1, 60)
    y = 2.0 + 3.0 * x + rng.normal(0, 0.1, 60)
    random.seed(6)
    predict = LinearLearner(DataSet(examples=[[a, b] for a, b in zip(x, y)], attr_names=['x', 'y']),
                            learning_rate=0.5, epochs=3000)
    X = np.column_stack([np.ones(60), x])
    theta = np.linalg.solve(X.T @ X, X.T @ y)  # maximum likelihood = least squares
    for point in (0.0, 0.5, 1.0):
        assert abs(predict([point, 0]) - (theta[0] + theta[1] * point)) < 1e-3
    sigma2 = np.mean((X @ theta - y) ** 2)
    assert abs(math.sqrt(sigma2) - 0.1) < 0.03
    # as in the community answer: the closed forms of theta_1 and theta_2
    n = len(x)
    theta1 = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x ** 2) - np.sum(x) ** 2)
    assert math.isclose(theta1, theta[1]) and math.isclose((np.sum(y) - theta1 * np.sum(x)) / n, theta[0])


def test_ch20_ex10():
    # 20-Learning-Probabilistic-Models/ex_10
    examples = [[a, b, a ^ b] for a in (0, 1) for b in (0, 1)]
    dataset = DataSet(examples=[list(e) for e in examples], attr_names=['X1', 'X2', 'Y'])
    predict = NaiveBayesLearner(dataset, continuous=False)
    # the counts the learner uses: every attribute value is seen once per class
    prior = CountingProbDist([0, 1])
    conditionals = {(y, i): CountingProbDist([0, 1]) for y in (0, 1) for i in (0, 1)}
    for e in examples:
        prior.add(e[2])
        for i in (0, 1):
            conditionals[e[2], i].add(e[i])
    for e in examples:
        scores = {y: prior[y] * conditionals[y, 0][e[0]] * conditionals[y, 1][e[1]] for y in (0, 1)}
        assert math.isclose(scores[1] / (scores[0] + scores[1]), 0.5)
        assert predict(e) in (0, 1)
    assert math.isclose(sum(e[2] for e in examples) / len(examples), 0.5)  # the ML estimate p / (p + n)
    # as in the community answer: pi = alpha_i = beta_i = 1/2 (maximum likelihood counts), the
    # posterior is 1/2 on every example and the learner breaks the tie with the first class, 0
    positives = [e for e in examples if e[2]]
    negatives = [e for e in examples if not e[2]]
    for i in (0, 1):
        assert sum(e[i] for e in positives) / len(positives) == 0.5  # alpha_i = p_i+ / p
        assert sum(e[i] for e in negatives) / len(negatives) == 0.5  # beta_i = p_i- / n
    assert [predict(e) for e in examples] == [0, 0, 0, 0]


CANDY_COUNTS = {(1, 1, 1): 273, (1, 1, 0): 93, (1, 0, 1): 104, (1, 0, 0): 90,
                (0, 1, 1): 79, (0, 1, 0): 100, (0, 0, 1): 94, (0, 0, 0): 167}  # cherry, red, holes


def candy_data():
    return [list(k) for k, n in CANDY_COUNTS.items() for _ in range(n)]


def log_likelihood(X, result):
    X = np.asarray(X, dtype=float)
    theta, w = result['probabilities'], result['weights']
    p = sum(w[i] * np.prod(theta[i] ** X * (1 - theta[i]) ** (1 - X), axis=1) for i in range(len(w)))
    return np.sum(np.log(p))


def test_ch20_ex11():
    # 20-Learning-Probabilistic-Models/ex_11
    X = candy_data()
    values = []
    for iterations in range(1, 8):
        np.random.seed(11)
        values.append(log_likelihood(X, naive_bayes_em(X, 2, epsilon=0, max_iterations=iterations)))
    assert all(b >= a - 1e-9 for a, b in zip(values, values[1:]))
    # started with every parameter equal, the two bags stay identical
    result = naive_bayes_em(X, 2, max_iterations=20, probabilities=np.full((2, 3), 0.5))
    assert np.allclose(result['probabilities'][0], result['probabilities'][1])
    assert np.allclose(result['probabilities'][0], np.mean(X, axis=0))
    # as in the community answer
    # c. the bags stay identical, the prior stays where it started, log likelihood -2063.16
    result = naive_bayes_em(X, 2, max_iterations=20, weights=[0.6, 0.4], probabilities=np.full((2, 3), 0.3))
    assert np.allclose(result['weights'], [0.6, 0.4])
    assert np.allclose(result['probabilities'], [[0.56, 0.545, 0.55]] * 2)
    assert abs(log_likelihood(X, result) - -2063.16) < 0.01
    # b. the first iteration from the starting point of Equation (20.10), as in the chapter
    start = {'weights': [0.6, 0.4], 'probabilities': [[0.6] * 3, [0.4] * 3]}
    result = naive_bayes_em(X, 2, epsilon=0, max_iterations=1, **start)
    assert abs(result['weights'][0] - 0.6124) < 1e-4
    assert np.allclose(result['probabilities'], [[0.6684, 0.6483, 0.6558], [0.3887, 0.3817, 0.3827]], atol=1e-4)
    responsibilities = sorted({round(r, 4) for r in result['responsibilities'][:, 0]})
    assert responsibilities == [0.3077, 0.5, 0.6923, 0.8351]
    result = naive_bayes_em(X, 2, epsilon=0, max_iterations=1000, **start)
    assert abs(log_likelihood(X, result) - -1979.36) < 0.01
    # a. with flavor and wrapper only, different starts reach different parameters with the
    # log likelihood of the empirical distribution, -1344.5451
    X2 = np.array(X)[:, :2]
    counts = [sum(1 for x in X2 if tuple(x) == c) for c in itertools.product((0, 1), repeat=2)]
    empirical = sum(n * math.log(n / len(X2)) for n in counts)
    assert abs(empirical - -1344.5451) < 1e-4
    results = []
    for seed in (1, 3):
        np.random.seed(seed)
        results.append(naive_bayes_em(X2, 2, epsilon=1e-12, max_iterations=5000))
        assert abs(log_likelihood(X2, results[-1]) - empirical) < 1e-6
    assert np.abs(results[0]['probabilities'] - results[1]['probabilities']).max() > 0.01


def test_ch20_ex3():
    # 20-Learning-Probabilistic-Models/ex_3
    prior = ProbDist('H', {0: 0.1, 0.25: 0.2, 0.5: 0.4, 0.75: 0.2, 1: 0.1})  # hypotheses by lime fraction
    c_a, l_a, c_b, l_b = 2, 1, 1, 4

    def value(n):
        """Expected utility to Ann of the optimal stopping policy for a bag of n candies."""
        @functools.lru_cache(maxsize=None)
        def v(cherries, limes):
            left = n - cherries - limes
            if left == 0:
                return 0.0
            post = ProbDist('H', {t: prior[t] * t ** limes * (1 - t) ** cherries for t in prior.values})
            p_lime = sum(post[t] * t for t in post.values)
            sell = left * (c_b + (l_b - c_b) * p_lime)
            unwrap = 0.0
            if p_lime > 0:
                unwrap += p_lime * (l_a + v(cherries, limes + 1))
            if p_lime < 1:
                unwrap += (1 - p_lime) * (c_a + v(cherries + 1, limes))
            return max(sell, unwrap)
        return v(0, 0)

    for n in (10, 16):
        assert math.isclose(value(n), 2.5 * n)  # as in the community answer: sell unopened
    for n in (17, 20, 40):
        assert abs(value(n) - (2.6 * n - 1.63)) < 0.01  # as in the community answer: unwrap until the first lime
    assert round(value(20), 2) == 50.37  # as in the community answer


def test_ch20_ex8():
    # 20-Learning-Probabilistic-Models/ex_8
    for a, b in [(1, 1), (2, 3), (0.5, 0.7), (4.5, 2), (7, 7)]:
        B = quad(lambda t: t ** (a - 1) * (1 - t) ** (b - 1), 0, 1, limit=200)[0]
        assert math.isclose(B, math.gamma(a) * math.gamma(b) / math.gamma(a + b), rel_tol=1e-6)  # part (a)
        mean = quad(lambda t: t ** a * (1 - t) ** (b - 1), 0, 1, limit=200)[0] / B
        assert math.isclose(mean, a / (a + b), rel_tol=1e-6)  # part (b)
    for a, b in [(2, 3), (4.5, 2), (7, 7)]:  # part (c): interior mode (a - 1) / (a + b - 2)
        grid = np.linspace(1e-6, 1 - 1e-6, 100001)
        density = grid ** (a - 1) * (1 - grid) ** (b - 1)
        assert abs(grid[density.argmax()] - (a - 1) / (a + b - 2)) < 1e-4  # as in the community answer
    eps = 1e-3  # part (d)
    assert math.isclose(math.gamma(2 * eps) / math.gamma(eps) ** 2, eps / 2, rel_tol=0.01)  # as in the community answer
    assert (1 + eps) / (1 + 2 * eps) > 0.99  # posterior mean after one head
