"""Tests for the exercises of chapter 18 (Learning from Examples)."""
import itertools
import math
import random
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from aima.learning import (SVC, BackPropagationLearner, DataSet, DecisionFork, DecisionLeaf,
                           DecisionListLearner, DecisionTreeLearner, NeuralNetLearner, PluralityLearner,
                           cross_validation, information_content, leave_one_out, network, restaurant,
                           T, waiting_decision_tree)
from aima.utils import sigmoid


def leaves(tree, examples):
    """Leaves of the tree reached by some example."""
    if isinstance(tree, DecisionLeaf):
        return 1
    return sum(leaves(sub, [e for e in examples if e[tree.attr] == v])
               for v, sub in tree.branches.items() if any(e[tree.attr] == v for e in examples))


def depth(tree):
    return 0 if isinstance(tree, DecisionLeaf) else 1 + max(depth(t) for t in tree.branches.values())


def gain(examples, attr, target=-1):
    def entropy(exs):
        return information_content([sum(e[target] == v for e in exs) for v in {e[target] for e in examples}])
    split = [[e for e in examples if e[attr] == v] for v in {e[attr] for e in examples}]
    return entropy(examples) - sum(len(s) / len(examples) * entropy(s) for s in split)


def test_ch18_ex8():
    # 18-Learning-From-Examples/ex_8
    examples = [[1, 0, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [1, 1, 1, 1], [1, 1, 0, 1]]
    tree = DecisionTreeLearner(DataSet(examples=examples, attr_names=['A1', 'A2', 'A3', 'y']))
    assert all(tree(e) == e[-1] for e in examples)
    gains = [gain(examples, a) for a in range(3)]
    assert tree.attr == int(np.argmax(gains)) == 1  # A2
    # as in the community answer: the gains at the root and at the node A2 = 1, and y = A1 and A2
    assert [round(g, 3) for g in gains] == [0.171, 0.420, 0.020]
    below = [e for e in examples if e[1] == 1]
    assert [round(gain(below, a), 3) for a in (0, 2)] == [0.918, 0.252]
    assert repr(tree) == "DecisionFork(1, 'A2', {0: 0, 1: DecisionFork(0, 'A1', {1: 1, 0: 0})})"


def minimal_leaves(examples, attrs, target=-1):
    if len({e[target] for e in examples}) <= 1:
        return 1
    options = [sum(minimal_leaves([e for e in examples if e[a] == v], [b for b in attrs if b != a], target)
                   for v in {e[a] for e in examples})
               for a in attrs if len({e[a] for e in examples}) > 1]
    return min(options) if options else 1


def test_ch18_ex9():
    # 18-Learning-From-Examples/ex_9
    examples = [[0, 1, 0, 0, 1], [0, 0, 1, 0, 0], [1, 0, 0, 1, 0], [1, 0, 1, 1, 1], [0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0], [1, 1, 1, 1, 0], [1, 0, 0, 0, 1], [1, 1, 1, 0, 0]]
    random.seed(0)
    tree = DecisionTreeLearner(DataSet(examples=[list(e) for e in examples],
                                       attr_names=['A1', 'A2', 'A3', 'A4', 'y']))
    assert all(tree(e) == e[-1] for e in examples)
    assert leaves(tree, examples) > minimal_leaves(examples, [0, 1, 2, 3])
    # as in the community answer: y = A1 xor A2, with A3 agreeing with y on 6 of the 8 examples
    examples = [[0, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 0, 0, 1],
                [0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]]
    assert [round(gain(examples, a), 4) for a in range(3)] == [0, 0, 0.1887]
    tree = DecisionTreeLearner(DataSet(examples=[list(e) for e in examples], attr_names=['A1', 'A2', 'A3', 'y']))
    assert tree.attr == 2 and all(tree.branches[v].attr == 0 for v in (0, 1))
    assert all(tree(e) == e[-1] for e in examples)
    assert (leaves(tree, examples), depth(tree)) == (6, 3)
    assert minimal_leaves(examples, [0, 1, 2]) == 4  # test A1, then A2


def test_ch18_ex10():
    # 18-Learning-From-Examples/ex_10
    examples = [list(bits) + [sum(bits) % 2] for bits in itertools.product((0, 1), repeat=3)]
    tree = DecisionTreeLearner(DataSet(examples=examples, attr_names=['A', 'B', 'C', 'y']))
    assert all(tree(e) == e[-1] for e in examples)
    assert depth(tree) == 3 and leaves(tree, examples) == 8

    def forks(t):
        return [] if isinstance(t, DecisionLeaf) else [t] + [f for s in t.branches.values() for f in forks(s)]

    # as in the community answer: 7 tests in the tree, 5 once the equal subtrees are merged into a graph
    assert len(forks(tree)) == 7 and len({repr(f) for f in forks(tree)}) == 5


def chi2_deviation(exs, attr, target=-1):
    """The total deviation Delta of a split from the class proportions of its parent."""
    classes = sorted({e[target] for e in exs})
    total = {c: sum(e[target] == c for e in exs) for c in classes}
    d = 0.0
    for v in {e[attr] for e in exs}:
        part = [e for e in exs if e[attr] == v]
        for c in classes:
            expected = total[c] * len(part) / len(exs)
            if expected:
                d += (sum(e[target] == c for e in part) - expected) ** 2 / expected
    return d


def chi2_tree(examples, attrs, top_down, critical=3.841, target=-1):
    """Decision tree learning with chi-squared pruning, either refusing a split whose
    deviation is not significant (top down) or growing the full tree and then cutting
    the insignificant splits whose children are all leaves (bottom up)."""
    classes = sorted({e[target] for e in examples})

    def deviation(exs, attr):
        return chi2_deviation(exs, attr, target)

    def majority(exs):
        return DecisionLeaf(max(classes, key=lambda c: sum(e[target] == c for e in exs)))

    def grow(exs, attrs):
        if len({e[target] for e in exs}) == 1 or not attrs:
            return majority(exs)
        a = max(attrs, key=lambda x: gain(exs, x, target))
        if top_down and deviation(exs, a) < critical:
            return majority(exs)
        fork = DecisionFork(a, default_child=majority(exs))
        for v in {e[a] for e in exs}:
            fork.add(v, grow([e for e in exs if e[a] == v], [b for b in attrs if b != a]))
        if not top_down and all(isinstance(t, DecisionLeaf) for t in fork.branches.values()) \
                and deviation(exs, a) < critical:
            return majority(exs)
        return fork

    return grow(examples, attrs)


def test_ch18_ex11():
    # 18-Learning-From-Examples/ex_11
    examples = [[a, b, a ^ b] for a in (0, 1) for b in (0, 1)] * 10
    assert gain(examples, 0) == gain(examples, 1) == 0
    assert isinstance(chi2_tree(examples, [0, 1], top_down=True), DecisionLeaf)
    bottom_up = chi2_tree(examples, [0, 1], top_down=False)
    assert depth(bottom_up) == 2 and all(bottom_up(e) == e[-1] for e in examples)
    # as in the community answer: Delta = 0 at the root, Delta = 20 at each node below it
    assert chi2_deviation(examples, 0) == chi2_deviation(examples, 1) == 0
    assert all(chi2_deviation([e for e in examples if e[0] == a], 1) == 20 for a in (0, 1))


def classify_with_missing(tree, example, examples):
    """Class weights for an example whose missing values are None: at a test on a
    missing attribute, follow every branch weighted by the frequency of its value
    among the training examples reaching that node."""
    if isinstance(tree, DecisionLeaf):
        return {tree.result: 1.0}
    value = example[tree.attr]
    if value is not None:
        return classify_with_missing(tree.branches[value], example, [e for e in examples if e[tree.attr] == value])
    weights = {}
    for v, sub in tree.branches.items():
        reaching = [e for e in examples if e[tree.attr] == v]
        if reaching:
            for c, w in classify_with_missing(sub, example, reaching).items():
                weights[c] = weights.get(c, 0) + w * len(reaching) / len(examples)
    return weights


def test_ch18_ex12():
    # 18-Learning-From-Examples/ex_12
    random.seed(12)
    tree = DecisionTreeLearner(restaurant)
    examples = restaurant.examples
    for e in examples:
        assert classify_with_missing(tree, e, examples) == {tree(e): 1.0}
    rng = random.Random(12)
    for e in examples:
        damaged = list(e)
        for i in rng.sample(restaurant.inputs, 3):
            damaged[i] = None
        weights = classify_with_missing(tree, damaged, examples)
        assert math.isclose(sum(weights.values()), 1)
    # as in the community answer: with the tree of figure 18.6, X1 with Patrons missing is Yes
    # with weight 10/12 (the Some branch, and the Full branch through Hungry and French)
    figure_18_6 = T('Patrons', {'None': 'No', 'Some': 'Yes',
                                'Full': T('Hungry', {'No': 'No',
                                                     'Yes': T('Type', {'French': 'Yes', 'Italian': 'No',
                                                                       'Thai': T('Fri/Sat', {'No': 'No',
                                                                                             'Yes': 'Yes'}),
                                                                       'Burger': 'Yes'})})})
    assert all(figure_18_6(e) == e[-1] for e in examples)
    x1 = list(examples[0])
    x1[4] = None
    weights = classify_with_missing(figure_18_6, x1, examples)
    assert math.isclose(weights['Yes'], 5 / 6) and math.isclose(weights['No'], 1 / 6)
    # five attributes tie at the Full node; with Type there, French leads X1 to No, as X5
    full = [e for e in examples if e[4] == 'Full']
    assert [a for a in restaurant.inputs if math.isclose(gain(full, a), gain(full, 3))] == [3, 5, 7, 8, 9]
    # as in the community answer: the gain of Patrons with the value of X1 missing
    damaged = [list(e) for e in examples]
    damaged[0][4] = None
    assert math.isclose(gain(examples, 4), 0.5409, abs_tol=1e-4)
    assert math.isclose(weighted_gain(damaged, 4), 0.3989, abs_tol=1e-4)


def weighted_gain(examples, attr, target=-1):
    """Information gain where an example missing the value of attr counts in every
    branch, weighted by the frequency of that value among the examples that have it."""
    known = [e for e in examples if e[attr] is not None]
    values = sorted({e[attr] for e in known})
    classes = sorted({e[target] for e in examples})
    parts = {v: dict.fromkeys(classes, 0.0) for v in values}
    for e in examples:
        for v in values:
            parts[v][e[target]] += (e[attr] == v) if e[attr] is not None else \
                sum(k[attr] == v for k in known) / len(known)
    before = information_content([sum(e[target] == c for e in examples) for c in classes])
    return before - sum(sum(p.values()) / len(examples) * information_content(list(p.values()))
                        for p in parts.values())


def id3(examples, attrs, criterion, target=-1):
    if len({e[target] for e in examples}) == 1 or not attrs:
        return DecisionLeaf(examples[0][target])
    a = max(attrs, key=lambda x: criterion(examples, x))
    fork = DecisionFork(a)
    for v in {e[a] for e in examples}:
        fork.add(v, id3([e for e in examples if e[a] == v], [b for b in attrs if b != a], criterion, target))
    return fork


def gain_ratio(examples, attr):
    intrinsic = information_content([sum(e[attr] == v for e in examples) for v in {e[attr] for e in examples}])
    return gain(examples, attr) / intrinsic if intrinsic else 0.0


def test_ch18_ex13():
    # 18-Learning-From-Examples/ex_13
    examples = [[i] + e for i, e in enumerate(restaurant.examples)]  # attribute 0 is a unique ID
    attrs = [0] + [i + 1 for i in restaurant.inputs]
    assert id3(examples, attrs, gain).attr == 0
    assert id3(examples, attrs, gain_ratio).attr != 0
    # as in the community answer: the ID has gain 1 but ratio 1/log2(12); Patrons wins on the ratio,
    # and the ID comes back below it, in the Full branch
    assert math.isclose(gain_ratio(examples, 0), 1 / math.log2(12))
    assert math.isclose(gain_ratio(examples, 5), 0.3707, abs_tol=1e-4)
    tree = id3(examples, attrs, gain_ratio)
    assert tree.attr == 5 and tree.branches['Full'].attr == 0


def test_ch18_ex14():
    # 18-Learning-From-Examples/ex_14
    examples = [[i, 1] for i in range(100)] + [[i, 0] for i in range(100, 200)]
    dataset = DataSet(examples=examples, attr_names=['x', 'y'])
    train_error, validation_error = leave_one_out(PluralityLearner, dataset)
    # leaving out one example makes the other class the majority every time
    assert validation_error == 1.0
    # as in the community answer: on each training set of 199 examples the majority is right 100 times
    assert math.isclose(train_error, 99 / 199)


def test_ch18_ex16():
    # 18-Learning-From-Examples/ex_16
    examples = [[1, 0, 0, 0, 1], [1, 0, 1, 1, 1], [0, 1, 0, 0, 1], [0, 1, 1, 0, 0],
                [1, 1, 0, 1, 1], [0, 1, 0, 1, 0], [0, 0, 1, 1, 1], [0, 0, 1, 0, 0]]
    predict = DecisionListLearner(DataSet(examples=examples, attr_names=['A1', 'A2', 'A3', 'A4', 'y']))
    assert all(predict(e) == e[-1] for e in examples)
    # as in the community answer: the list built with the tie-breaking rules of the exercise
    # (DecisionListLearner takes the first consistent test, not the one covering the most examples)
    assert exercise_decision_list(examples) == [(((0, 1),), 1), (((2, 1), (3, 0)), 0), (((1, 0),), 1),
                                                (((3, 0),), 1), (((0, 0),), 0)]


def exercise_decision_list(examples, target=-1):
    """Smallest consistent test first; among those, the one covering most examples;
    then the lower attribute indices (and values)."""
    attrs = range(len(examples[0]) - 1)
    rules, rest = [], list(examples)
    while rest:
        for size in range(1, len(attrs) + 1):
            candidates = []
            for test_attrs in itertools.combinations(attrs, size):
                for test_values in itertools.product((0, 1), repeat=size):
                    test = tuple(zip(test_attrs, test_values))
                    matched = [e for e in rest if all(e[a] == v for a, v in test)]
                    if matched and len({e[target] for e in matched}) == 1:
                        candidates.append((-len(matched), test_attrs, test_values, test, matched))
            if candidates:
                *_, test, matched = min(candidates, key=lambda c: c[:3])
                break
        rules.append((test, matched[0][target]))
        rest = [e for e in rest if e not in matched]
    return rules


def perceptron(X, y, epochs=1000, w=None, rate=1.0, strict=False):
    """The perceptron learning rule with a hard threshold (output 1 when w.x >= 0, or when
    w.x > 0 if strict); X already has a bias column. A Fraction rate makes the arithmetic
    exact. Returns the weights and the training accuracy after each epoch."""
    dtype = object if isinstance(rate, Fraction) else float
    X, y = np.asarray(X, dtype=dtype), np.asarray(y, dtype=int)
    w = np.zeros(X.shape[1], dtype=dtype) if w is None else np.array(w, dtype=dtype)
    history = []
    for _ in range(epochs):
        for x, t in zip(X, y):
            w = w + rate * int(t - (x @ w > 0 if strict else x @ w >= 0)) * x
        history.append(np.mean(((X @ w > 0) if strict else (X @ w >= 0)) == y))
        if history[-1] == 1:
            break
    return w, history


def test_ch18_ex21():
    # 18-Learning-From-Examples/ex_21
    rng = np.random.default_rng(21)
    points = rng.uniform(-3, 3, size=(200, 2))
    x1, x2 = points[:, 0], points[:, 1]
    keep = np.abs((x1 - 1) ** 2 + (x2 + 0.5) ** 2 - 2.25) > 0.3  # leave a margin around the circle
    circle = ((x1 - 1) ** 2 + (x2 + 0.5) ** 2 < 2.25)[keep]
    X = np.column_stack([np.ones(keep.sum()), x1[keep], x2[keep], x1[keep] ** 2, x2[keep] ** 2])
    assert perceptron(X, circle, epochs=5000)[1][-1] == 1
    # as in the community answer: a = 1, b = -0.5, r = 1.5 give w = (a^2 + b^2 - r^2, -2a, -2b, 1, 1)
    assert np.all((X @ np.array([-1, -2, 1, 1, 1]) < 0) == circle)
    keep = np.abs(0.5 * (x1 - 0.5) ** 2 + 2 * (x2 - 0.2) ** 2 + 0.8 * x1 * x2 - 2) > 0.3
    ellipse = (0.5 * (x1 - 0.5) ** 2 + 2 * (x2 - 0.2) ** 2 + 0.8 * x1 * x2 < 2)[keep]
    X = np.column_stack([np.ones(keep.sum()), x1[keep], x2[keep], x1[keep] ** 2, x2[keep] ** 2,
                         x1[keep] * x2[keep]])
    assert perceptron(X, ellipse, epochs=5000)[1][-1] == 1
    # as in the community answer: the expanded ellipse, with the x1 x2 weight 0.8
    assert np.all((X @ np.array([-1.795, -0.5, -0.8, 0.5, 2, 0.8]) < 0) == ellipse)


def test_ch18_ex22():
    # 18-Learning-From-Examples/ex_22
    inputs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    y = np.array([-1.0, 1.0, 1.0, -1.0])  # XOR with +1 / -1
    features = np.column_stack([inputs[:, 0], inputs[:, 0] * inputs[:, 1]]).astype(float)
    svm = SVC().fit(features, y)
    assert np.all(svm.predict(features) == y)
    margin = 1 / np.linalg.norm(svm.w)
    distances = np.abs(features @ svm.w + svm.b) / np.linalg.norm(svm.w)
    assert math.isclose(margin, distances[svm.sv_idx].min(), rel_tol=1e-3) and math.isclose(margin, 1, rel_tol=1e-3)
    # as in the community answer: the separator is x1 x2 = 0, all four points are support vectors
    assert np.allclose(svm.w, [0, -1], atol=1e-3) and abs(svm.b) < 1e-3 and len(svm.sv_idx) == 4


def test_ch18_ex23():
    # 18-Learning-From-Examples/ex_23
    rng = np.random.default_rng(23)
    table = {}
    for K in (5, 10, 20):
        for eps in (0.1, 0.2, 0.4):
            exact = sum(math.comb(K, k) * eps ** k * (1 - eps) ** (K - k) for k in range(K + 1) if 2 * k > K)
            if K % 2 == 0:  # a tie is broken by a fair coin
                exact += 0.5 * math.comb(K, K // 2) * eps ** (K // 2) * (1 - eps) ** (K // 2)
            wrong = rng.random((40000, K)) < eps
            counts = wrong.sum(axis=1)
            simulated = np.mean((2 * counts > K) | ((2 * counts == K) & (rng.random(40000) < 0.5)))
            assert abs(simulated - exact) < 0.01
            assert exact < eps
            table[K, eps] = round(exact, 6)
    # as in the community answer (for even K a tie is broken by a fair coin)
    assert table == {(5, 0.1): 0.00856, (5, 0.2): 0.05792, (5, 0.4): 0.31744,
                     (10, 0.1): 0.000891, (10, 0.2): 0.019581, (10, 0.4): 0.266568,
                     (20, 0.1): 4e-06, (20, 0.2): 0.001579, (20, 0.4): 0.186092}


def forward(net, inputs):
    """NEURAL-NETWORK-OUTPUT on the network data structure of aima.learning."""
    for v, node in zip(inputs, net[0]):
        node.value = v
    for layer in net[1:]:
        for node in layer:
            node.value = node.activation(sum(w * n.value for w, n in zip(node.weights, node.inputs)))
    return [node.value for node in net[-1]]


def test_ch18_ex24():
    # 18-Learning-From-Examples/ex_24
    step = lambda x: float(x >= 0)
    # the third input is a constant 1, and the third hidden unit passes it on as a bias
    net = network(3, [3], 1, activation=step)
    net[1][0].weights = [1, 1, -0.5]  # OR
    net[1][1].weights = [1, 1, -1.5]  # AND
    net[1][2].weights = [0, 0, 1]  # always 1
    net[2][0].weights = [1, -2, -0.5]  # OR and not AND
    for a, b in itertools.product((0, 1), repeat=2):
        assert forward(net, [a, b, 1]) == [float(a ^ b)]
        # as in the community answer: the hidden units compute OR and AND
        assert [node.value for node in net[1][:2]] == [float(a | b), float(a & b)]
    random.seed(24)
    xor = DataSet(examples=[[a, b, 1, a ^ b] for a, b in itertools.product((0, 1), repeat=2)],
                  attr_names=['a', 'b', 'bias', 'y'])
    predict = NeuralNetLearner(xor, [4], learning_rate=0.5, epochs=3000)
    assert all(predict(e[:3]) == e[3] for e in xor.examples)


def test_ch18_ex25():
    # 18-Learning-From-Examples/ex_25
    X = [[1] + list(bits) for bits in itertools.product((0, 1), repeat=4)]
    y = [sum(bits) % 2 for bits in itertools.product((0, 1), repeat=4)]
    w, history = perceptron(X, y, epochs=500, w=[0.1] * 5)
    assert len(history) == 500 and max(history) < 1
    # as in the community answer: from the second epoch on, 12 of the 16 examples change the weights,
    # which come back to the same vector at the end of every epoch, right on half of the examples
    assert np.allclose(w, [0.1, -0.9, 0.1, 0.1, 0.1]) and set(history) == {0.5}


EX27 = """1 1 1 1 1 1 1 0 0 0 0 0 0 0
0 0 0 1 1 0 0 1 1 0 1 0 1 1
1 1 1 0 1 0 0 1 1 0 0 0 1 1
0 1 0 0 1 0 0 1 0 1 1 1 0 1
0 0 1 1 0 1 1 0 1 1 0 0 1 0
0 0 0 1 0 1 0 1 1 0 1 1 1 0
1 1 1 1 1 1 0 1 0 0 0 0 0 0"""


def linearly_separable(X, y):
    """Is there w with (2y - 1) w.x >= 1 for every example? (a linear program)"""
    X, s = np.asarray(X, dtype=float), 2 * np.asarray(y) - 1
    result = linprog(np.zeros(X.shape[1]), A_ub=-(s[:, None] * X), b_ub=-np.ones(len(y)),
                     bounds=[(None, None)] * X.shape[1])
    return result.status == 0


def test_ch18_ex27():
    # 18-Learning-From-Examples/ex_27
    rows = [list(map(int, line.split())) for line in EX27.splitlines()]
    examples = [list(col) for col in zip(*rows)]
    tree = DecisionTreeLearner(DataSet(examples=[list(e) for e in examples],
                                       attr_names=['I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'T']))
    assert all(tree(e) == e[-1] for e in examples)
    X = [[1] + e[:-1] for e in examples]
    y = [e[-1] for e in examples]
    w, history = perceptron(X, y, epochs=2000)
    assert (history[-1] == 1) == linearly_separable(X, y)
    # as in the community answer: output 1 when w.x > 0, zero initial weights; the epoch after
    # the last one listed here is error-free (4 epochs with either rate)
    w, history = perceptron(X, y, strict=True)
    assert list(w) == [0, 2, 0, 1, -1, -2, 1] and len(history) == 3
    # from zero weights the rate only scales them, so rate 1/10 gives the same epochs and
    # one tenth of the weights (rate 0.1 in floats leaves w.x near 1e-17 instead of 0)
    w, history = perceptron(X, y, rate=Fraction(1, 10), strict=True)
    assert list(w) == [0, Fraction(1, 5), 0, Fraction(1, 10), Fraction(-1, 10), Fraction(-1, 5),
                       Fraction(1, 10)] and len(history) == 3
    # the tree of the answer (under I1 = 0, I3 and I5 tie, and the learner breaks ties at random),
    # and the information gains at the root
    assert tree.attr == 0 and tree.branches[0].attr in (2, 4)
    assert repr(tree.branches[1]) == "DecisionFork(2, 'I3', {1: 1, 0: DecisionFork(5, 'I6', {0: 0, 1: 1})})"
    assert [round(gain(examples, a), 3) for a in range(6)] == [0.408, 0.015, 0.061, 0.015, 0.015, 0.015]


def test_ch18_ex29():
    # 18-Learning-From-Examples/ex_29
    rng = np.random.default_rng(29)
    c = 0.7
    net = network(3, [4, 5], 2, activation=lambda x: c * x)
    matrices = []
    for layer in net[1:]:
        W = rng.normal(size=(len(layer), len(layer[0].inputs)))
        for node, row in zip(layer, W):
            node.weights = list(row)
        matrices.append(W)
    collapsed = c ** 3 * matrices[2] @ matrices[1] @ matrices[0]
    for _ in range(5):
        x = rng.normal(size=3)
        assert np.allclose(forward(net, list(x)), collapsed @ x)
    # as in the community answer: n = 10 inputs and outputs, h = 2 hidden units
    net = network(10, [2], 10, activation=lambda x: x)
    assert sum(len(node.weights) for layer in net for node in layer) == 40
    W1, W2 = rng.normal(size=(2, 10)), rng.normal(size=(10, 2))
    assert (W2 @ W1).size == 100 and np.linalg.matrix_rank(W2 @ W1) == 2


def test_ch18_ex30():
    # 18-Learning-From-Examples/ex_30
    rng = np.random.default_rng(30)
    net = network(3, [4], 2)
    W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(2, 4))
    for node, row in zip(net[1], W1):
        node.weights = list(row)
    for node, row in zip(net[2], W2):
        node.weights = list(row)
    s = np.vectorize(sigmoid)
    for _ in range(5):
        x = rng.normal(size=3)
        assert np.allclose(forward(net, list(x)), s(W2 @ s(W1 @ x)))
    # as in the community answer
    net = network(2, [2], 1)
    net[1][0].weights, net[1][1].weights, net[2][0].weights = [1, 1], [1, -1], [1, -1]
    assert math.isclose(forward(net, [1, 1])[0], 0.5941, abs_tol=1e-4)
    assert forward(net, [1, 0]) == [0.5]


def test_ch18_ex31():
    # 18-Learning-From-Examples/ex_31
    random.seed(31)
    examples = [[1, 1]] * 80 + [[1, 0]] * 20
    dataset = DataSet(examples=[list(e) for e in examples], attr_names=['x', 'y'])
    net = BackPropagationLearner(dataset, network(1, [], 2), learning_rate=0.05, epochs=60)
    outputs = forward(net, [1])
    assert abs(outputs[1] - 0.8) < 0.05  # the mean of the targets minimises the squared error
    # as in the community answer: E(o) = 80 (1 - o)^2 + 20 o^2 has its minimum at o = 0.8
    grid = np.linspace(0, 1, 1001)
    assert math.isclose(grid[np.argmin(80 * (1 - grid) ** 2 + 20 * grid ** 2)], 0.8)
    assert abs(outputs[0] - 0.2) < 0.05


def test_ch18_ex32():
    # 18-Learning-From-Examples/ex_32
    values = {i: sorted({e[i] for e in restaurant.examples}) for i in range(len(restaurant.attr_names))}
    numeric = [[values[i].index(v) for i, v in enumerate(e)] for e in restaurant.examples]
    dataset = DataSet(examples=numeric, attr_names=restaurant.attr_names, target='Wait')
    random.seed(32)

    def learner(data, size):
        return NeuralNetLearner(data, [size], learning_rate=0.15, epochs=40)

    errors = {size: cross_validation(learner, dataset, size, k=4)[1] for size in (1, 2, 4)}
    best = min(errors, key=errors.get)
    assert all(errors[best] <= e for e in errors.values())
    assert all(0 <= e <= 1 for e in errors.values())
    # as in the community answer: 100 examples labelled by the tree of Figure 18.2 (values in sorted
    # order, since DataSet.values comes from a set), one input per attribute value, 5-fold
    vals = [sorted({e[i] for e in restaurant.examples}) for i in range(len(restaurant.attr_names))]
    random.seed(32)
    raw = []
    for _ in range(100):
        e = [random.choice(v) for v in vals[:-1]] + [None]
        e[-1] = waiting_decision_tree(e)
        raw.append(e)
    examples = [[int(v == u) for i, v in enumerate(e[:-1]) for u in vals[i]] + [vals[-1].index(e[-1])]
                for e in raw]
    dataset = DataSet(examples=examples, attr_names=['x%d' % i for i in range(26)] + ['Wait'], target='Wait')
    random.seed(33)

    def learner(data, size):
        return NeuralNetLearner(data, [size], learning_rate=0.15, epochs=30)

    errors = {size: cross_validation(learner, dataset, size, k=5)[1] for size in (1, 2, 3, 4)}
    assert sum(e[-1] for e in examples) == 48
    assert np.allclose([errors[s] for s in (1, 2, 3, 4)], [0.56, 0.11, 0.08, 0.12])
    assert min(errors, key=errors.get) == 3


def test_ch18_ex33():
    # 18-Learning-From-Examples/ex_33
    points = [[1, 0, 0], [1, 1, 0], [1, 0, 1]]  # three non-collinear points, with the bias
    for labels in itertools.product((0, 1), repeat=3):
        assert perceptron(points, labels)[1][-1] == 1
    square = [[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
    xor = [0, 1, 1, 0]
    assert max(perceptron(square, xor, epochs=500)[1]) < 1 and not linearly_separable(square, xor)
    # as in the community answer: 4 non-coplanar points in space are always separable, while the
    # bipyramid with the apexes positive and the middle triangle negative is not
    tetrahedron = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]]
    assert all(linearly_separable(tetrahedron, labels) for labels in itertools.product((0, 1), repeat=4))
    bipyramid = [[1, 0, 0, 1], [1, 0, 0, -1], [1, 1, 0, 0], [1, -1, 1, 0], [1, -1, -1, 0]]
    assert not linearly_separable(bipyramid, [1, 1, 0, 0, 0])
    # and a point inside the triangle of the other three, labelled differently from them
    assert not linearly_separable([[1, 0, 0], [1, 3, 0], [1, 0, 3], [1, 1, 1]], [0, 0, 0, 1])


def test_ch18_ex15():
    # 18-Learning-From-Examples/ex_15
    def examples_to_contradiction(n):
        """Smallest m with P(contradiction among m random examples) >= 1/2, tracking the
        distribution of the number of distinct inputs seen without contradiction."""
        size, dist, m = 2 ** n, {0: 1.0}, 0
        while 1 - sum(dist.values()) < 0.5:
            new = {}
            for k, p in dist.items():
                new[k + 1] = new.get(k + 1, 0) + p * (size - k) / size
                new[k] = new.get(k, 0) + p * k / size / 2
            dist, m = new, m + 1
        return m

    table = {4: (8, 6.7), 6: (14, 13.3), 8: (28, 26.6), 10: (54, 53.3),
             12: (108, 106.6), 16: (427, 426.3), 20: (1706, 1705.1)}
    for n, (exact, approx) in table.items():
        assert examples_to_contradiction(n) == exact  # as in the community answer
        assert round(math.sqrt(2 ** (n + 2) * math.log(2)), 1) == approx  # as in the community answer


def tree_leaves(node):
    return 1 if isinstance(node, DecisionLeaf) else sum(tree_leaves(b) for b in node.branches.values())


def test_ch18_ex5():
    # 18-Learning-From-Examples/ex_5
    examples = [[a, b, c, int(a and b or (not a) and c)] for a, b, c in itertools.product((0, 1), repeat=3)] * 4
    data = DataSet(examples=examples, attr_names=['A', 'B', 'C', 'F'], target='F')
    tree = DecisionTreeLearner(data)
    assert data.attr_names[tree.attr] in ('B', 'C')  # as in the community answer: A has gain 0
    assert tree_leaves(tree) == 6  # as in the community answer, against 4 for the tree rooted at A
    assert all(tree(e) == e[3] for e in examples)


def test_ch18_ex6():
    # 18-Learning-From-Examples/ex_6
    for p, n in [(3, 1), (1, 4), (2, 2), (7, 3)]:
        grid = np.linspace(0, 1, 10001)
        abs_err = p * (1 - grid) + n * grid
        sq_err = p * (1 - grid) ** 2 + n * grid ** 2
        assert math.isclose(abs_err.min(), min(p, n))  # as in the community answer
        assert abs(grid[sq_err.argmin()] - p / (p + n)) < 1e-4  # as in the community answer
        assert math.isclose(sq_err.min(), p * n / (p + n), rel_tol=1e-6)  # as in the community answer


def test_ch18_ex17():
    # 18-Learning-From-Examples/ex_17
    examples = [[a, b, int(a or b)] for a, b in itertools.product((0, 1), repeat=2)]
    tree = DecisionTreeLearner(DataSet(examples=examples, attr_names=['A', 'B', 'F'], target='F'))
    assert tree_leaves(tree) == 3  # as in the community answer
    decision_list = [(lambda x: not x[0] and not x[1], 0), (lambda x: True, 1)]
    first_match = lambda x: next(out for test, out in decision_list if test(x))
    assert len(decision_list) == 2 and all(first_match(e) == e[2] for e in examples)  # as in the community answer


def test_ch18_ex19():
    # 18-Learning-From-Examples/ex_19
    ys = np.array([7, 6, 8, 4, 7, 11, 100])
    grid = np.linspace(0, 120, 120001)
    l1 = np.abs(ys[None, :] - grid[:, None]).sum(axis=1)
    assert np.median(ys) == 7 and grid[l1.argmin()] == 7 and l1.min() == 102  # as in the community answer
    assert ys.sum() == 143 and round(ys.mean(), 2) == 20.43  # as in the community answer


def test_ch18_ex20():
    # 18-Learning-From-Examples/ex_20
    ys = np.array([4, 2, 8, 4, 9, 11, 100])
    grid = np.linspace(0, 120, 120001)
    l1 = np.abs(ys[None, :] - grid[:, None]).sum(axis=1)
    assert np.median(ys) == 8 and grid[l1.argmin()] == 8 and l1.min() == 110  # as in the community answer
    assert ys.sum() == 138 and round(ys.mean(), 2) == 19.71  # as in the community answer


def test_ch18_ex26():
    # 18-Learning-From-Examples/ex_26
    def threshold_functions(n):
        inputs = [[1] + list(x) for x in itertools.product((0, 1), repeat=n)]
        return sum(linearly_separable(inputs, list(f)) for f in itertools.product((0, 1), repeat=2 ** n))

    assert [threshold_functions(n) for n in (1, 2, 3)] == [4, 14, 104]  # as in the community answer


def test_ch18_ex28():
    # 18-Learning-From-Examples/ex_28
    rng = np.random.default_rng(28)
    for _ in range(20):
        w, x = rng.normal(size=4), np.concatenate([[1.0], rng.normal(size=3)])
        p = lambda w: sigmoid(w @ x)
        h = 1e-6
        for i in range(4):
            e = np.eye(4)[i] * h
            d_log_p = (np.log(p(w + e)) - np.log(p(w - e))) / (2 * h)
            d_log_1mp = (np.log(1 - p(w + e)) - np.log(1 - p(w - e))) / (2 * h)
            assert math.isclose(d_log_p, (1 - p(w)) * x[i], rel_tol=1e-5, abs_tol=1e-8)  # as in the community answer
            assert math.isclose(d_log_1mp, -p(w) * x[i], rel_tol=1e-5, abs_tol=1e-8)  # as in the community answer
