import random

import pytest

from aima.learning import DataSet
from aima.probabilistic_learning import *

random.seed("aima-python")


def test_naive_bayes():
    iris = DataSet(name='iris')
    # discrete
    nbd = NaiveBayesLearner(iris, continuous=False)
    assert nbd([5, 3, 1, 0.1]) == 'setosa'
    assert nbd([6, 3, 4, 1.1]) == 'versicolor'
    assert nbd([7.7, 3, 6, 2]) == 'virginica'
    # continuous
    nbc = NaiveBayesLearner(iris, continuous=True)
    assert nbc([5, 3, 1, 0.1]) == 'setosa'
    assert nbc([6, 5, 3, 1.5]) == 'versicolor'
    assert nbc([7, 3, 6.5, 2]) == 'virginica'
    # simple
    data1 = 'a' * 50 + 'b' * 30 + 'c' * 15
    dist1 = CountingProbDist(data1)
    data2 = 'a' * 30 + 'b' * 45 + 'c' * 20
    dist2 = CountingProbDist(data2)
    data3 = 'a' * 20 + 'b' * 20 + 'c' * 35
    dist3 = CountingProbDist(data3)
    dist = {('First', 0.5): dist1, ('Second', 0.3): dist2, ('Third', 0.2): dist3}
    nbs = NaiveBayesLearner(dist, simple=True)
    assert nbs('aab') == 'First'
    assert nbs(['b', 'b']) == 'Second'
    assert nbs('ccbcc') == 'Third'


def test_naive_bayes_continuous():
    # class A: 18 examples at -1 and 1 (mean 0); class B: 2 examples at 1 and 3 (mean 2)
    data = DataSet(examples=[[-1, 'A'], [1, 'A']] * 9 + [[1, 'B'], [3, 'B']], attrs=[0, 1], target=1, inputs=[0])
    means, deviations = data.find_means_and_deviations()
    assert means['A'][0] == 0 and means['B'][0] == 2
    nb = NaiveBayesContinuous(data)
    assert nb([-0.5]) == 'A' and nb([3.5]) == 'B'
    # at 1.2 the density of B is the larger one (0.60 against 0.49), but A is 9 times more
    # frequent: the prior decides for A
    assert gaussian(2, deviations['B'][0], 1.2) > gaussian(0, deviations['A'][0], 1.2)
    assert nb([1.2]) == 'A'


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_counting_prob_dist_empty_and_smoothed():
    p = CountingProbDist(default=1)
    assert p['a'] == 1  # an unseen value gets the smoothing count
    p.add('b')
    assert p['a'] == pytest.approx(1 / 3) and p['b'] == pytest.approx(2 / 3)
    q = CountingProbDist(['x'])
    assert q['x'] == 1 and q['y'] == 0


def test_naive_bayes_single_example_and_single_class():
    one = DataSet(examples=[[1, 0, 'yes']], attr_names=['a', 'b', 'c'])
    assert NaiveBayesLearner(one, continuous=False)([1, 0]) == 'yes'
    same = DataSet(examples=[[1, 'yes'], [0, 'yes']], attr_names=['a', 'c'])
    assert NaiveBayesLearner(same, continuous=False)([0]) == 'yes'


def test_naive_bayes_simple_with_zero_probability():
    dist = {('A', 0.5): CountingProbDist('aab'), ('B', 0.5): CountingProbDist('bbc')}
    predict = NaiveBayesLearner(dist, simple=True)
    assert predict('c') == 'B' and predict('a') == 'A'


def test_counting_prob_dist_without_observations():
    # nothing observed and no smoothing: probability 0 (it raised ZeroDivisionError)
    assert CountingProbDist()['x'] == 0


def test_naive_bayes_with_an_unknown_value():
    # a value never seen in training has probability 0 in both classes (there is no
    # smoothing for it), so both classes score 0 and max keeps the first class of values
    data = DataSet(examples=[['r', 'y'], ['r', 'y'], ['s', 'n']], attr_names=['x', 'c'])
    assert NaiveBayesLearner(data, continuous=False)(['zzz']) == data.values[1][0]
    assert NaiveBayesLearner(data, continuous=False)(['s']) == 'n'
    assert NaiveBayesLearner(data, continuous=False)(['r']) == 'y'


def test_naive_bayes_discrete_maximum_likelihood_and_smoothing():
    # [Section 20.2.2] the estimates are the observed frequencies: X2 = r never occurs with
    # class y, so P(r | y) = 0 and (a, r) is classified n, although n has 10 examples of 40
    # and P(a | n) = P(r | n) = 0.1; add-one smoothing gives P(r | y) = 1/32, and y wins with
    # 31/42 * 31/32 * 1/32 = 0.0223 against 11/42 * 2/12 * 2/12 = 0.0073
    data = DataSet(examples=[['a', 'p', 'y']] * 30 + [['a', 'r', 'n']] + [['b', 'p', 'n']] * 9,
                   attr_names=['x1', 'x2', 'c'])
    assert NaiveBayesLearner(data, continuous=False)(['a', 'r']) == 'n'
    assert NaiveBayesLearner(data, continuous=False, smoothing=1)(['a', 'r']) == 'y'
    assert NaiveBayesLearner(data, continuous=False)(['a', 'p']) == 'y'


def test_gaussian_naive_bayes_with_one_example_and_one_attribute():
    # one example: its class, whose deviation cannot be estimated (this raised StatisticsError)
    assert NaiveBayesLearner(DataSet(examples=[[1.0, 'y']], attr_names=['x', 'c']))([1.0]) == 'y'
    data = DataSet(examples=[[1.0, 'a'], [1.2, 'a'], [5.0, 'b'], [5.4, 'b']], attr_names=['x', 'c'])
    predict = NaiveBayesLearner(data)
    assert predict([1.1]) == 'a' and predict([5.1]) == 'b'
