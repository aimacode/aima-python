import pytest
from keras.datasets import imdb

from aima.deep_learning import *
from aima.learning import DataSet, grade_learner, err_ratio
from aima.utils import conv1D, conv2D

random.seed("aima-python")

iris_tests = [([5.0, 3.1, 0.9, 0.1], 0),
              ([5.1, 3.5, 1.0, 0.0], 0),
              ([4.9, 3.3, 1.1, 0.1], 0),
              ([6.0, 3.0, 4.0, 1.1], 1),
              ([6.1, 2.2, 3.5, 1.0], 1),
              ([5.9, 2.5, 3.3, 1.1], 1),
              ([7.5, 4.1, 6.2, 2.3], 2),
              ([7.3, 4.0, 6.1, 2.4], 2),
              ([7.0, 3.3, 6.1, 2.5], 2)]


def test_neural_net():
    iris = DataSet(name='iris')
    classes = ['setosa', 'versicolor', 'virginica']
    iris.classes_to_numbers(classes)
    n_samples, n_features = len(iris.examples), iris.target

    X, y = (np.array([x[:n_features] for x in iris.examples]),
            np.array([x[n_features] for x in iris.examples]))

    nnl_gd = NeuralNetworkLearner(iris, [4], l_rate=0.15, epochs=100, optimizer=stochastic_gradient_descent).fit(X, y)
    assert grade_learner(nnl_gd, iris_tests) > 0.7
    assert err_ratio(nnl_gd, iris) < 0.15

    nnl_adam = NeuralNetworkLearner(iris, [4], l_rate=0.001, epochs=200, optimizer=adam).fit(X, y)
    assert grade_learner(nnl_adam, iris_tests) > 0.7
    assert err_ratio(nnl_adam, iris) < 0.15


def test_perceptron():
    iris = DataSet(name='iris')
    classes = ['setosa', 'versicolor', 'virginica']
    iris.classes_to_numbers(classes)
    n_samples, n_features = len(iris.examples), iris.target

    X, y = (np.array([x[:n_features] for x in iris.examples]),
            np.array([x[n_features] for x in iris.examples]))

    pl_gd = PerceptronLearner(iris, l_rate=0.01, epochs=100, optimizer=stochastic_gradient_descent).fit(X, y)
    assert grade_learner(pl_gd, iris_tests) == 1
    assert err_ratio(pl_gd, iris) < 0.2

    pl_adam = PerceptronLearner(iris, l_rate=0.01, epochs=100, optimizer=adam).fit(X, y)
    assert grade_learner(pl_adam, iris_tests) == 1
    assert err_ratio(pl_adam, iris) < 0.2


def test_conv_layer_1d():
    layer = ConvLayer1D(size=2, kernel_size=3)
    # the default kernel is a narrow gaussian, peaked at its centre
    assert np.argmax(layer.nodes[0].weights) == 1
    # with kernel [1, 0, -1], not flipped (eq. 21.8), each output is x[i - 1] - x[i + 1]
    # (zero padding at the ends)
    for node in layer.nodes:
        node.weights = [1, 0, -1]
    out = layer.forward([[1, 2, 3, 4, 5], [0, 0, 1, 0, 0]])
    assert list(out[0]) == [-2, -2, -2, -2, 4] and list(out[1]) == [0, -1, 0, 1, 0]
    assert list(layer.nodes[1].value) == [0, -1, 0, 1, 0]


def test_max_pooling_layer_1d():
    layer = MaxPoolingLayer1D(size=2, kernel_size=3)
    assert layer.forward([[1, 3, 2, 5, 4], [0, -1, -2, -3, -4]]) == [[3, 5, 5], [0, -1, -2]]


def test_batch_normalization_layer():
    layer = BatchNormalizationLayer(3)
    # by default the inputs are normalized to mean 0 and (sample) standard deviation 1
    out = layer.forward([1, 2, 3])
    assert np.allclose(out, [[-1 / np.sqrt(1.001)], [0], [1 / np.sqrt(1.001)]])
    # then scaled by gamma and shifted by beta
    layer.weights = [2, 5]
    assert np.allclose(layer.forward([1, 2, 3]), [[5 - 2 / np.sqrt(1.001)], [5], [5 + 2 / np.sqrt(1.001)]])


def test_rnn():
    data = imdb.load_data(num_words=5000)

    train, val, test = keras_dataset_loader(data)
    train = (train[0][:1000], train[1][:1000])
    val = (val[0][:200], val[1][:200])

    rnn = SimpleRNNLearner(train, val)
    score = rnn.evaluate(test[0][:200], test[1][:200], verbose=False)
    assert score[1] >= 0.2


def test_autoencoder():
    iris = DataSet(name='iris')
    classes = ['setosa', 'versicolor', 'virginica']
    iris.classes_to_numbers(classes)
    inputs = np.asarray(iris.examples)

    al = AutoencoderLearner(inputs, 100)
    print(inputs[0])
    print(al.predict(inputs[:1]))


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_activations_at_zero_and_single_softmax():
    assert ReLU()(0) == 0 and ReLU().derivative(0) == 0
    assert LeakyReLU()(0) == 0 and Sigmoid()(0) == 0.5
    assert np.allclose(SoftMax()(np.array([3.0])), [1.0])
    assert np.allclose(SoftMax()(np.array([1.0, 1.0])), [0.5, 0.5])
    assert Linear()(4) == 4


def test_max_pooling_with_unit_kernel_is_identity():
    layer = MaxPoolingLayer1D(size=1, kernel_size=1)
    assert layer.forward([[3, 1, 2]]) == [[3, 1, 2]]


def test_dense_layer_with_zero_weights():
    layer = DenseLayer(in_size=2, out_size=3, activation=Sigmoid)
    for node in layer.nodes:
        node.weights = [0, 0]
    assert layer.forward([5, -5]) == [0.5, 0.5, 0.5]


def test_convolution_pooling_and_normalization_of_a_constant_input():
    layer = ConvLayer1D(size=1, kernel_size=3)
    # an averaging kernel keeps the constant inside, a kernel summing to 0 gives 0 there
    layer.nodes[0].weights = [1 / 3] * 3
    assert np.allclose(layer.forward([[2, 2, 2, 2, 2]])[0][1:-1], 2)
    layer.nodes[0].weights = [1, 0, -1]
    assert list(layer.forward([[2, 2, 2, 2, 2]])[0][1:-1]) == [0, 0, 0]
    assert MaxPoolingLayer1D(size=1, kernel_size=2).forward([[2, 2, 2]]) == [[2, 2]]
    # no deviation from the mean: every input is normalized to beta
    assert BatchNormalizationLayer(3).forward([4, 4, 4]) == [[0], [0], [0]]


def test_convolution_with_a_kernel_longer_than_the_input():
    # eq. 21.8 with zero padding: as many outputs as inputs, the kernel centred on each
    layer = ConvLayer1D(size=1, kernel_size=5)
    layer.nodes[0].weights = [1, 1, 1, 1, 1]
    assert list(layer.forward([[1, 2, 3]])[0]) == [6, 6, 6]
    layer.nodes[0].weights = [1, 2, 3, 4, 5]
    assert list(layer.forward([[1, 2, 3]])[0]) == [26, 20, 14]


def test_convolution_with_an_asymmetric_kernel():
    # z_i = sum_j k_j x_{j+i-(l+1)/2} (eq. 21.8): the kernel is not flipped
    assert list(conv1D([1, 2, 3, 4], [1, 0, -1])) == [-2, -2, -2, 3]
    # an even kernel covers one more element to the right of x_i than to the left
    assert list(conv1D([1, 2, 3, 4], [1, -1])) == [-1, -1, -1, 4]
    assert conv2D([[1, 2], [3, 4]], [[1, -1]]).tolist() == [[-1, 2], [-1, 4]]
    assert conv2D([[1, 2], [3, 4]], [[1], [-1]]).tolist() == [[-2, -2], [3, 4]]


def weights_of(net):
    return [np.array(node.weights, dtype=float).tolist() for layer in net for node in layer.nodes]


def test_optimizers_without_epochs_and_with_one_example():
    one = DataSet(examples=[[1.0, 0.5, 0]], attr_names=['a', 'b', 'c'])
    for optimizer in (stochastic_gradient_descent, adam):
        random.seed(1)
        learner = NeuralNetworkLearner(one, [2], epochs=0, optimizer=optimizer)
        before = weights_of(learner.raw_net)
        assert weights_of(learner.fit(None, None).learned_net) == before
        # a single example of class 0 is learned
        random.seed(1)
        learner = NeuralNetworkLearner(one, [2], epochs=200, batch_size=1, optimizer=optimizer, l_rate=0.1)
        assert learner.fit(None, None).predict([1.0, 0.5]) == 0


def test_dense_network_without_examples():
    # nothing to learn from: the weights stay as they were initialized
    empty = DataSet(examples=[], attr_names=['a', 'b', 'c'], values=[[0], [0], [0, 1]])
    random.seed(2)
    learner = NeuralNetworkLearner(empty, [2], epochs=5)
    before = weights_of(learner.raw_net)
    assert weights_of(learner.fit(None, None).learned_net) == before
    assert learner.predict([1.0, 0.5]) in (0, 1)


def test_rnn_without_examples_and_with_one():
    zeros = np.zeros((1, 500), dtype=int)
    model = SimpleRNNLearner((zeros, np.array([1])), (zeros, np.array([1])), epochs=1)
    p = model.predict(zeros, verbose=0)
    assert p.shape == (1, 1) and 0 < p[0, 0] < 1
    none = np.zeros((0, 500), dtype=int)
    assert SimpleRNNLearner((none, np.zeros(0)), (none, np.zeros(0)), epochs=1).predict(zeros, verbose=0).shape == (1, 1)


def test_autoencoder_with_one_example_and_without_epochs():
    x = np.array([[1.0, 2.0, 3.0]])
    assert AutoencoderLearner(x, 2, epochs=0).predict(x, verbose=0).shape == (1, 3)
    # a single example is reproduced
    assert np.allclose(AutoencoderLearner(x, 2, epochs=300).predict(x, verbose=0), x, atol=0.05)
