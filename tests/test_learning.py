import pytest

from aima.learning import *

random.seed("aima-python")


def test_exclude():
    iris = DataSet(name='iris', exclude=[3])
    assert iris.inputs == [0, 1, 2]


def test_parse_csv():
    iris = open_data('iris.csv').read()
    assert parse_csv(iris)[0] == [5.1, 3.5, 1.4, 0.2, 'setosa']


def test_weighted_mode():
    assert weighted_mode('abbaa', [1, 2, 3, 1, 2]) == 'b'


def test_weighted_replicate():
    assert weighted_replicate('ABC', [1, 2, 1], 4) == ['A', 'B', 'B', 'C']


def test_means_and_deviation():
    iris = DataSet(name='iris')
    means, deviations = iris.find_means_and_deviations()
    assert round(means['setosa'][0], 3) == 5.006
    assert round(means['versicolor'][0], 3) == 5.936
    assert round(means['virginica'][0], 3) == 6.588
    assert round(deviations['setosa'][0], 3) == 0.352
    assert round(deviations['versicolor'][0], 3) == 0.516
    assert round(deviations['virginica'][0], 3) == 0.636


def test_means_and_deviations_by_attribute():
    # the inputs are not 0..n-1: means and deviations are indexed by attribute
    data = DataSet(examples=[['A', 1, 10], ['A', 3, 30], ['B', 5, 50], ['B', 9, 90]],
                   attrs=[0, 1, 2], target=0, inputs=[1, 2])
    means, deviations = data.find_means_and_deviations()
    assert means['A'][1] == 2 and means['A'][2] == 20
    assert means['B'][1] == 7 and means['B'][2] == 70
    assert deviations['B'][2] == pytest.approx(10 * deviations['B'][1])


def test_split_values_by_classes():
    # only the target is removed, not the values equal to a class name
    data = DataSet(examples=[[0, 1, 1], [1, 0, 0]], attrs=[0, 1, 2], target=2)
    buckets = data.split_values_by_classes()
    assert buckets[1] == [[0, 1]] and buckets[0] == [[1, 0]]


def test_plurality_learner():
    zoo = DataSet(name='zoo')
    pl = PluralityLearner(zoo)
    assert pl([1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 4, 1, 0, 1]) == 'mammal'


def test_k_nearest_neighbors():
    iris = DataSet(name='iris')
    knn = NearestNeighborLearner(iris, k=3)
    assert knn([5, 3, 1, 0.1]) == 'setosa'
    assert knn([6, 5, 3, 1.5]) == 'versicolor'
    assert knn([7.5, 4, 6, 2]) == 'virginica'


def test_decision_tree_learner():
    iris = DataSet(name='iris')
    dtl = DecisionTreeLearner(iris)
    assert dtl([5, 3, 1, 0.1]) == 'setosa'
    assert dtl([6, 5, 3, 1.5]) == 'versicolor'
    assert dtl([7.5, 4, 6, 2]) == 'virginica'


def test_decision_tree_display(capsys):
    # a fork displays each of its branches, leaves included
    tree = DecisionTreeLearner(DataSet(examples=[[0, 'no'], [1, 'yes']], attr_names=['a', 'c']))
    tree.display()
    assert capsys.readouterr().out.split('\n') == ['Test a', ' a = 0 ==> RESULT = no', ' a = 1 ==> RESULT = yes', '']


def test_svc():
    iris = DataSet(name='iris')
    classes = ['setosa', 'versicolor', 'virginica']
    iris.classes_to_numbers(classes)
    n_samples, n_features = len(iris.examples), iris.target
    X, y = (np.array([x[:n_features] for x in iris.examples]),
            np.array([x[n_features] for x in iris.examples]))
    svm = MultiClassLearner(SVC()).fit(X, y)
    assert svm.predict([[5.0, 3.1, 0.9, 0.1]]) == 0
    assert svm.predict([[5.1, 3.5, 1.0, 0.0]]) == 0
    assert svm.predict([[4.9, 3.3, 1.1, 0.1]]) == 0
    assert svm.predict([[6.0, 3.0, 4.0, 1.1]]) == 1
    assert svm.predict([[6.1, 2.2, 3.5, 1.0]]) == 1
    assert svm.predict([[5.9, 2.5, 3.3, 1.1]]) == 1
    assert svm.predict([[7.5, 4.1, 6.2, 2.3]]) == 2
    assert svm.predict([[7.3, 4.0, 6.1, 2.4]]) == 2
    assert svm.predict([[7.0, 3.3, 6.1, 2.5]]) == 2


def test_information_content():
    assert information_content([]) == 0
    assert information_content([4]) == 0
    assert information_content([5, 4, 0, 2, 5, 0]) > 1.9
    assert information_content([5, 4, 0, 2, 5, 0]) < 2
    assert information_content([1.5, 2.5]) > 0.9
    assert information_content([1.5, 2.5]) < 1.0


def test_random_forest():
    iris = DataSet(name='iris')
    rf = RandomForest(iris)
    tests = [([5.0, 3.0, 1.0, 0.1], 'setosa'),
             ([5.1, 3.3, 1.1, 0.1], 'setosa'),
             ([6.0, 5.0, 3.0, 1.0], 'versicolor'),
             ([6.1, 2.2, 3.5, 1.0], 'versicolor'),
             ([7.5, 4.1, 6.2, 2.3], 'virginica'),
             ([7.3, 3.7, 6.1, 2.5], 'virginica')]
    assert grade_learner(rf, tests) >= 1 / 3


def test_random_forest_keeps_the_domains(monkeypatch):
    # the value 2 is rare, so some bootstrap samples miss it
    data = DataSet(examples=[[0, 'n']] * 10 + [[1, 'p']] * 9 + [[2, 'p']], attr_names=['a', 'c'])
    learned = []

    def learner(dataset):
        learned.append((dataset, DecisionTreeLearner(dataset)))
        return learned[-1][1]

    monkeypatch.setattr('aima.learning.DecisionTreeLearner', learner)
    random.seed(3)
    RandomForest(data, n=20)
    assert any(all(e[0] != 2 for e in sample.examples) for sample, _ in learned)
    assert all(set(tree.branches) == {0, 1, 2} for _, tree in learned)


def test_random_forest_does_not_print(capsys):
    iris = DataSet(name='iris')
    RandomForest(iris)([5.0, 3.0, 1.0, 0.1])
    assert capsys.readouterr().out == ''


def test_neural_network_learner():
    iris = DataSet(name='iris')
    classes = ['setosa', 'versicolor', 'virginica']
    iris.classes_to_numbers(classes)
    nnl = NeuralNetLearner(iris, [5], 0.15, 75)
    tests = [([5.0, 3.1, 0.9, 0.1], 0),
             ([5.1, 3.5, 1.0, 0.0], 0),
             ([4.9, 3.3, 1.1, 0.1], 0),
             ([6.0, 3.0, 4.0, 1.1], 1),
             ([6.1, 2.2, 3.5, 1.0], 1),
             ([5.9, 2.5, 3.3, 1.1], 1),
             ([7.5, 4.1, 6.2, 2.3], 2),
             ([7.3, 4.0, 6.1, 2.4], 2),
             ([7.0, 3.3, 6.1, 2.5], 2)]
    assert grade_learner(nnl, tests) >= 1 / 3
    assert err_ratio(nnl, iris) < 0.21


def test_linear_learner():
    iris = DataSet(name="iris")
    iris.classes_to_numbers()
    # both linear learners should train and produce a numeric prediction without shape errors
    assert isinstance(float(LinearLearner(iris)(iris.examples[0][:-1])), float)
    assert isinstance(float(LogisticLinearLearner(iris)(iris.examples[0][:-1])), float)
    # the old misspelled name is kept as an alias
    assert LogisticLinearLeaner is LogisticLinearLearner


def test_perceptron():
    iris = DataSet(name='iris')
    iris.classes_to_numbers()
    pl = PerceptronLearner(iris)
    tests = [([5, 3, 1, 0.1], 0),
             ([5, 3.5, 1, 0], 0),
             ([6, 3, 4, 1.1], 1),
             ([6, 2, 3.5, 1], 1),
             ([7.5, 4, 6, 2], 2),
             ([7, 3, 6, 2.5], 2)]
    assert grade_learner(pl, tests) > 1 / 2
    assert err_ratio(pl, iris) < 0.4


def test_random_weights():
    min_value = -0.5
    max_value = 0.5
    num_weights = 10
    test_weights = random_weights(min_value, max_value, num_weights)
    assert len(test_weights) == num_weights
    for weight in test_weights:
        assert min_value <= weight <= max_value


def test_ada_boost():
    iris = DataSet(name='iris')
    iris.classes_to_numbers()
    wl = WeightedLearner(PerceptronLearner)
    ab = ada_boost(iris, wl, 5)
    tests = [([5, 3, 1, 0.1], 0),
             ([5, 3.5, 1, 0], 0),
             ([6, 3, 4, 1.1], 1),
             ([6, 2, 3.5, 1], 1),
             ([7.5, 4, 6, 2], 2),
             ([7, 3, 6, 2.5], 2)]
    assert grade_learner(ab, tests) > 2 / 3
    assert err_ratio(ab, iris) < 0.25


def test_gaussian_mixture_em():
    np.random.seed(42)
    # two well-separated 2-D Gaussian blobs around (0, 0) and (10, 10)
    blob1 = np.random.randn(100, 2) + [0, 0]
    blob2 = np.random.randn(100, 2) + [10, 10]
    data = np.vstack([blob1, blob2])

    model = gaussian_mixture_em(data, k=2)

    # the two recovered means should match the two true cluster centers (in some order)
    means = sorted(model['means'].tolist())
    assert np.allclose(means[0], [0, 0], atol=0.5)
    assert np.allclose(means[1], [10, 10], atol=0.5)
    # the mixture weights are roughly balanced and sum to 1
    assert np.isclose(model['weights'].sum(), 1)
    assert np.allclose(model['weights'], 0.5, atol=0.1)
    # every point is assigned (with highest responsibility) to its own cluster
    labels = model['responsibilities'].argmax(axis=1)
    assert labels[0] != labels[-1]
    assert len(set(labels[:100])) == 1 and len(set(labels[100:])) == 1


def test_naive_bayes_em():
    np.random.seed(42)
    # the 'two bags of candy' example (Section 20.3.2): bag 1 mostly has cherry
    # flavour, red wrapper and a hole (each feature true with prob 0.8), bag 2 is
    # the opposite (each feature true with prob 0.3); the bag is hidden
    bag1 = (np.random.rand(1000, 3) < 0.8).astype(int)
    bag2 = (np.random.rand(1000, 3) < 0.3).astype(int)
    candies = np.vstack([bag1, bag2])

    model = naive_bayes_em(candies, k=2)

    # recover the two bags (sorted by how 'cherry/red/holed' they are to undo the
    # arbitrary labelling of the hidden classes)
    components = sorted(model['probabilities'].tolist(), key=lambda p: sum(p))
    assert np.allclose(components[0], [0.3, 0.3, 0.3], atol=0.1)  # bag 2
    assert np.allclose(components[1], [0.8, 0.8, 0.8], atol=0.1)  # bag 1
    # the two bags were mixed in equal proportions and the priors sum to 1
    assert np.isclose(model['weights'].sum(), 1)
    assert np.allclose(model['weights'], 0.5, atol=0.1)


def test_decision_list_learner():
    restaurant = DataSet(name="restaurant")
    dll = DecisionListLearner(restaurant)
    # the learned decision list is consistent with the (discrete) training data
    assert err_ratio(dll, restaurant) == 0
    assert all(dll(example) == example[restaurant.target] for example in restaurant.examples)
    # each rule is a (conjunctive test, outcome) pair, ending in the empty catch-all
    assert all(isinstance(test, tuple) for test, _ in dll.decision_list)
    assert dll.decision_list[-1][0] == ()


def test_cross_validation():
    random.seed("aima-python")
    iris = DataSet(name="iris")

    # adapt k-NN to the (dataset, size) interface cross_validation expects,
    # cross-validating over the neighbourhood size
    def knn(dataset, size):
        return NearestNeighborLearner(dataset, k=size or 1)

    err_train, err_val = cross_validation(knn, iris, size=3, k=5)
    # both are error ratios in [0, 1]; on iris k-NN generalizes well, so the
    # validation error stays well below chance (~0.67 for 3 classes). Loose
    # bounds are used on purpose -- the exact value depends on the shuffle.
    assert 0.0 <= err_train <= 1.0
    assert 0.0 <= err_val < 0.5
    assert err_val >= err_train  # validation error should not beat training error


def test_restaurant_dataset():
    # [Figure 18.3] 12 examples, 6 positive, over 10 attributes
    restaurant = RestaurantDataSet()
    assert len(restaurant.examples) == 12 and len(restaurant.inputs) == 10
    assert restaurant.attr_names[restaurant.target] == 'Wait'
    assert sum(e[restaurant.target] == 'Yes' for e in restaurant.examples) == 6
    # the learned tree tests Patrons first [Figure 18.6] and fits every example
    tree = DecisionTreeLearner(restaurant)
    assert tree.attr_name == 'Patrons' and err_ratio(tree, restaurant) == 0


def lookup_learner(dataset, size):
    """Memorize the majority target of each combination of the first size inputs."""
    table = defaultdict(list)
    for e in dataset.examples:
        table[tuple(e[:size])].append(e[dataset.target])
    default = mode(e[dataset.target] for e in dataset.examples)
    return lambda e: mode(table[tuple(e[:size])]) if tuple(e[:size]) in table else default


def test_cross_validation_wrapper():
    # the target is the XOR of the first two inputs: one input is not enough, two are
    random.seed("aima-python")
    examples = [list(bits) + [bits[0] ^ bits[1]] for bits in itertools.product((0, 1), repeat=5)] * 3
    xor = DataSet(examples=examples, attrs=list(range(6)), target=5, inputs=list(range(5)))
    assert cross_validation(lookup_learner, xor, 1, k=5)[1] > 0.3
    assert cross_validation(lookup_learner, xor, 2, k=5) == (0, 0)
    assert cross_validation(lookup_learner, xor, 2, k=5, trials=3) == (0, 0)
    h = cross_validation_wrapper(lookup_learner, xor, k=5)
    assert err_ratio(h, xor) == 0


def test_learning_curve():
    random.seed("aima-python")
    data = DataSet(examples=[[a, b, a] for a in (0, 1) for b in range(5)] * 4, attrs=[0, 1, 2], target=2,
                   inputs=[0, 1])
    curve = learning_curve(DecisionTreeLearner, data, trials=5, sizes=[1, 20])
    assert [size for size, _ in curve] == [1, 20]
    # one example says nothing about the other value; twenty are enough to learn the target
    assert curve[0][1] < 0.75 and curve[1][1] == 1
    assert data.examples == [[a, b, a] for a in (0, 1) for b in range(5)] * 4  # left as it was
    # the baseline does not improve with more data
    assert learning_curve(PluralityLearner, data, trials=5, sizes=[20])[0][1] < 0.75


def test_ensemble_learner():
    def constant(value):
        return lambda dataset: (lambda example: value)

    assert EnsembleLearner([constant('yes'), constant('no'), constant('yes')])(None)([0]) == 'yes'
    # the majority of three learners corrects the plurality baseline on iris
    iris = DataSet(name='iris')
    vote = EnsembleLearner([DecisionTreeLearner, NearestNeighborLearner, PluralityLearner])(iris)
    assert err_ratio(vote, iris) < 0.1


def test_weighted_majority():
    def constant(value):
        return lambda example: value

    predictors = [constant('a'), constant('b'), constant('b')]
    assert weighted_majority(predictors, [1, 0.6, 0.6])([0]) == 'b'
    assert weighted_majority(predictors, [2, 0.6, 0.6])([0]) == 'a'


def test_svr():
    # every training point lies within the epsilon-tube, the flattest line in it
    # being 1.95 x + 1.1, touching the tube at both ends
    X = np.linspace(0, 4, 9).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    svr = SVR(C=100, epsilon=0.1).fit(X, y)
    assert np.all(np.abs(svr.predict(X) - y) <= 0.1 + 1e-4)
    assert svr.w[0] == pytest.approx(1.95, abs=1e-4) and svr.b == pytest.approx(1.1, abs=1e-4)
    # with an RBF kernel it fits a sine within the tube as well
    svr = SVR(kernel=rbf_kernel, C=100, epsilon=0.1).fit(X, np.sin(X[:, 0]))
    assert np.all(np.abs(svr.predict(X) - np.sin(X[:, 0])) <= 0.1 + 1e-4)


def test_back_propagation_learner():
    # [Figure 18.23] learn OR with one hidden layer, one output unit per class
    random.seed("aima-python")
    data = DataSet(examples=[[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]], attrs=[0, 1, 2], target=2, inputs=[0, 1])
    net = BackPropagationLearner(data, network(2, [3], 2), learning_rate=0.5, epochs=1000)

    def forward(x):
        for v, n in zip(x, net[0]):
            n.value = v
        for layer in net[1:]:
            for node in layer:
                node.value = node.activation(dot_product([n.value for n in node.inputs], node.weights))
        return [n.value for n in net[-1]]

    for example in data.examples:
        out = forward(example[:2])
        assert find_max_node(net[-1]) == example[2]
        assert abs(out[example[2]] - 1) < 0.5 and out[1 - example[2]] < 0.5


if __name__ == "__main__":
    pytest.main()


def test_back_propagation_learner_unknown_activation():
    data = DataSet(examples=[[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1]], attrs=[0, 1, 2], target=2, inputs=[0, 1])
    with pytest.raises(ValueError):
        BackPropagationLearner(data, network(2, [3], 2, activation=abs), learning_rate=0.5, epochs=1,
                               activation=abs)


def test_multi_class_learner_unknown_decision_function():
    X, y = np.array([[0.0], [1.0]]), np.array([0, 1])
    with pytest.raises(ValueError):
        MultiClassLearner(SVC(), decision_function='xyz').fit(X, y)


# Edge cases

def test_learners_on_a_single_example():
    single = DataSet(examples=[[1, 2, 'yes']], attr_names=['a', 'b', 'c'])
    assert PluralityLearner(single)([5, 5]) == 'yes'
    assert DecisionTreeLearner(single)([5, 5]) == 'yes'
    assert NearestNeighborLearner(single)([5, 5]) == 'yes'
    assert DecisionListLearner(single)([1, 2]) == 'yes'


def test_decision_tree_without_attributes_returns_plurality():
    data = DataSet(examples=[['x'], ['x'], ['y']], attr_names=['c'])
    assert DecisionTreeLearner(data)([]) == 'x'


def test_decision_tree_ties_and_unknown_values():
    # x = 0 leaves a and b tied, with no attribute left: the plurality is one of
    # them (chosen at random), never c
    data = DataSet(examples=[[0, 'a'], [0, 'b'], [1, 'c']], attr_names=['x', 'c'])
    tree = DecisionTreeLearner(data)
    assert tree([0]) in ('a', 'b') and tree([1]) == 'c'
    # an unseen value falls back to the plurality of the examples at the fork
    tree = DecisionTreeLearner(DataSet(examples=[[0, 'a'], [2, 'a'], [1, 'b']], attr_names=['x', 'c']))
    assert tree([7]) == 'a'


def test_information_content_extremes():
    assert information_content([5, 0]) == 0
    assert information_content([1, 1]) == 1
    assert information_content([3]) == 0


def test_err_ratio_on_empty_examples():
    data = DataSet(examples=[[1, 'yes']], attr_names=['a', 'c'])
    assert err_ratio(PluralityLearner(data), data, examples=[]) == 0.0


def test_weighted_replicate_with_zero_weight():
    assert weighted_replicate('ab', [1, 0], 4) == ['a'] * 4


def test_decision_list_contradictory_examples():
    data = DataSet(examples=[[1, 'yes'], [1, 'no']], attr_names=['a', 'c'])
    # no test selects examples of a single outcome: DECISION-LIST-LEARNING fails
    assert DecisionListLearner(data) is None


def test_data_set_without_examples_and_with_one():
    empty = DataSet(examples=[], attr_names=['a', 'c'])
    assert empty.attrs == [0, 1] and empty.inputs == [0] and empty.target == 1
    one = DataSet(examples=[[1, 'y']], attr_names=['a', 'c'])
    assert one.values == [[1], ['y']] and one.inputs == [0]
    # the values of each attribute in order of first occurrence, whatever the hash seed
    data = DataSet(examples=[['b', 'yes'], ['a', 'no'], ['c', 'yes'], ['a', 'yes']], attr_names=['a', 'c'])
    assert data.values == [['b', 'a', 'c'], ['yes', 'no']]


def test_learners_without_examples():
    # no example at all: there is no class to predict (DecisionTreeLearner raised IndexError)
    empty = DataSet(examples=[], attr_names=['a', 'c'], values=[[0, 1], ['n', 'y']])
    assert DecisionTreeLearner(empty)([1]) is None
    # DECISION-LIST-LEARNING returns the trivial list, whose outcome is None
    learner = DecisionListLearner(empty)
    assert learner.decision_list == [((), None)] and learner([1]) is None


def test_model_selection_with_one_example_and_ties():
    sizes = []

    def learner(dataset, size):
        sizes.append(size)
        return PluralityLearner(dataset)

    # every size has the same errors: the training error converges at size 2, and the
    # tie of validation errors goes to the smallest size
    one = DataSet(examples=[[1, 'y']], attr_names=['a', 'c'])
    assert cross_validation_wrapper(learner, one)([1]) == 'y'
    assert sizes[-1] == 1
    data = DataSet(examples=[[1, 'y'], [2, 'y'], [3, 'n']], attr_names=['a', 'c'])
    assert cross_validation_wrapper(learner, data, k=3)([1]) == 'y' and sizes[-1] == 1


def test_ada_boost_with_one_example_and_a_perfect_hypothesis():
    one = DataSet(examples=[[1, 'y']], attr_names=['a', 'c'])
    assert ada_boost(one, WeightedLearner(PluralityLearner), 1)([1]) == 'y'
    # a tree classifies the data perfectly: the error 0 is clipped to eps = 1 / 2N and K
    # hypotheses are still made, all of them right
    data = DataSet(examples=[[0, 'a'], [2, 'b']], attr_names=['x', 'c'])
    predict = ada_boost(data, WeightedLearner(DecisionTreeLearner), 3)
    assert predict([0]) == 'a' and predict([2]) == 'b'


def test_current_best_and_version_space_learning_without_a_consistent_hypothesis():
    from aima.knowledge import current_best_learning, version_space_learning, minimal_consistent_det
    contradictory = [{'A': '1', 'GOAL': True}, {'A': '1', 'GOAL': False}]
    assert current_best_learning(contradictory, [{'A': '1'}]) == 'FAIL'
    assert version_space_learning(contradictory) == []
    # no example: no attribute to build a hypothesis on, and the empty determination
    assert version_space_learning([]) == []
    assert minimal_consistent_det([], {'A', 'B'}) == set()


def test_foil_with_no_positive_example():
    from aima.knowledge import FOILContainer
    kb = FOILContainer([expr('Father(Tom, Ann)')])
    # nothing to cover: the empty set of clauses
    assert kb.foil([[], [{expr('x'): expr('Ann'), expr('y'): expr('Tom')}]], expr('Parent(x, y)')) == []


def test_linear_and_logistic_regression_with_one_example_and_no_epochs():
    one = DataSet(examples=[[2.0, 3.0]], attr_names=['x', 'y'])
    # with no epoch the weights stay at their random start
    random.seed(0)
    w = random_weights(min_value=-0.5, max_value=0.5, num_weights=2)
    random.seed(0)
    assert LinearLearner(one, epochs=0)([2.0]) == pytest.approx(w[0] + 2 * w[1])
    random.seed(0)
    assert LogisticLinearLearner(one, epochs=0)([2.0]) == pytest.approx(sigmoid(w[0] + 2 * w[1]))
    # a single example is fitted exactly
    assert LinearLearner(one, learning_rate=0.1, epochs=500)([2.0]) == pytest.approx(3.0)
    positive = DataSet(examples=[[1.0, 1]], attr_names=['x', 'y'])
    assert LogisticLinearLearner(positive, learning_rate=1, epochs=500)([1.0]) > 0.9


def test_perceptron_and_back_propagation_with_one_example_and_no_epochs():
    one = DataSet(examples=[[1.0, 1]], attr_names=['x', 'y'])
    # one class, one output unit: the prediction is its index, 0
    for epochs in (0, 10):
        assert PerceptronLearner(one, epochs=epochs)([1.0]) == 0
        assert NeuralNetLearner(one, [2], epochs=epochs)([1.0]) == 0


def test_nearest_neighbors_with_one_example_and_ties():
    one = DataSet(examples=[[1, 'y']], attr_names=['a', 'c'])
    assert NearestNeighborLearner(one, k=1)([5]) == 'y'
    # 1 is as far from 0 as from 2: the first example in the data wins
    tie = DataSet(examples=[[0, 'a'], [2, 'b']], attr_names=['x', 'c'])
    assert NearestNeighborLearner(tie, k=1)([1]) == 'a'
    assert NearestNeighborLearner(tie, k=2)([1]) == 'a'


def test_support_vector_machines_with_one_example_and_inside_the_tube():
    # one example: no support vector, and the prediction is its value
    assert SVC().fit(np.array([[1.0, 2.0]]), np.array([1.0])).predict(np.array([[0.0, 0.0]])) == [1.0]
    assert SVR().fit(np.array([[1.0]]), np.array([2.0])).predict(np.array([[1.0]])) == pytest.approx([2.0])
    # every example already within the epsilon-tube of a constant: no support vector
    svr = SVR(epsilon=1).fit(np.array([[1.0], [2.0]]), np.array([0.5, 0.6]))
    assert svr.predict(np.array([[1.0], [2.0]])) == pytest.approx([0.55, 0.55])


def test_ensembles_with_one_member_and_ties():
    one = DataSet(examples=[[1, 'y']], attr_names=['a', 'c'])
    assert EnsembleLearner([PluralityLearner])(one)([1]) == 'y'
    assert RandomForest(one, n=1)([1]) == 'y' and RandomForest(one, n=3)([1]) == 'y'
    # one vote each: the first value seen wins
    assert EnsembleLearner([lambda d: (lambda e: 'a'), lambda d: (lambda e: 'b')])(one)([1]) == 'a'
    assert weighted_majority([lambda e: 'a', lambda e: 'b'], [1, 1])([0]) == 'a'
    assert weighted_majority([lambda e: 'a'], [1])([0]) == 'a'


def test_weighted_replicate_without_selections_and_with_one_element():
    assert weighted_replicate('ab', [1, 1], 0) == []
    assert weighted_replicate('a', [1], 3) == ['a', 'a', 'a']


def test_em_with_one_point_and_no_iterations():
    np.random.seed(0)
    # one point: the mixture is that point (the initial covariance was NaN)
    fit = gaussian_mixture_em([[1.0, 2.0]], 1)
    assert np.allclose(fit['weights'], [1.0]) and np.allclose(fit['means'], [[1.0, 2.0]])
    # no iteration: the initial uniform weights and means at data points
    fit = gaussian_mixture_em([[1.0], [2.0], [3.0]], 2, max_iterations=0)
    assert np.allclose(fit['weights'], [0.5, 0.5]) and {m[0] for m in fit['means']} <= {1.0, 2.0, 3.0}
    fit = naive_bayes_em([[1, 0, 1]], 1)
    assert np.allclose(fit['weights'], [1.0]) and np.allclose(fit['probabilities'], [[1, 0, 1]], atol=1e-6)
    fit = naive_bayes_em([[1, 0], [0, 1]], 2, max_iterations=0)
    assert np.allclose(fit['weights'], [0.5, 0.5])
    assert np.all((0.25 <= fit['probabilities']) & (fit['probabilities'] <= 0.75))
    # given initial parameters: without iterations, they are returned as they are
    fit = naive_bayes_em([[1, 0], [0, 1]], 2, max_iterations=0, weights=[0.6, 0.4],
                         probabilities=[[0.7, 0.2], [0.1, 0.9]])
    assert np.allclose(fit['weights'], [0.6, 0.4]) and np.allclose(fit['probabilities'], [[0.7, 0.2], [0.1, 0.9]])
    with pytest.raises(ValueError):
        naive_bayes_em([[1, 0], [0, 1]], 2, weights=[1.0])
