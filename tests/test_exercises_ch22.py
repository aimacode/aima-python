"""Tests for the exercises of chapter 22 (Natural Language Processing)."""
import math
import random
from collections import Counter

import numpy as np

from aima.learning import DataSet
from aima.probabilistic_learning import NaiveBayesLearner
from aima.text import NgramCharModel, NgramWordModel, UnigramWordModel, viterbi_segment, words
from aima.utils import open_data


def corpus(name):
    return words(open_data('EN-text/%s.txt' % name).read())


def perplexity(model, sequence, n):
    """Perplexity of the training sequence under its own n-gram model."""
    if n == 1:
        logp = sum(math.log(model[w]) for w in sequence)
        return math.exp(-logp / len(sequence))
    logp = sum(math.log(model.cond_prob[tuple(sequence[i:i + n - 1])][sequence[i + n - 1]])
               for i in range(len(sequence) - n + 1))
    return math.exp(-logp / (len(sequence) - n + 1))


def test_ch22_ex1():
    # 22-Natural-Language-Processing/ex_1
    text = corpus('flatland')
    models = {1: UnigramWordModel(text), 2: NgramWordModel(2, text), 3: NgramWordModel(3, text)}
    for n, model in models.items():
        assert sum(model.dictionary.values()) == len(text) - n + 1 == model.n_obs
    assert len(models[1].dictionary) == len(set(text))
    random.seed(22)
    vocabulary = set(text)
    for n, model in models.items():
        generated = model.samples(30).split()
        assert len(generated) == 30 and set(generated) <= vocabulary
    perplexities = [perplexity(models[n], text, n) for n in (1, 2, 3)]
    assert perplexities[0] > perplexities[1] > perplexities[2] >= 1


def test_ch22_ex2():
    # 22-Natural-Language-Processing/ex_2
    text = corpus('flatland') + corpus('pride') + corpus('sense')
    P = UnigramWordModel(text)
    url = 'thelongestlistofthelongeststuffatthelongestdomainnameatlonglast'
    segmented, probability = viterbi_segment(url, P)
    assert ''.join(segmented) == url and probability > 0
    assert all(w in P.dictionary for w in segmented)
    assert segmented[:4] == ['the', 'longest', 'list', 'of']
    # as in the community answer, with the five novels and essays of EN-text
    P = UnigramWordModel(sum((corpus(name) for name in ('flatland', 'pride', 'sense', 'federalist', 'zola')), []))
    expected = {url: 'the longest list of the longest stuff at the longest domain name at long last',
                'itisatruthuniversallyacknowledged': 'it is a truth universally acknowledged',
                'wheninthecourseofhumanevents': 'when in the course of human events',
                'choosespain': 'choose spain'}
    for text, words_ in expected.items():
        assert ' '.join(viterbi_segment(text, P)[0]) == words_


def test_ch22_ex3():
    # 22-Natural-Language-Processing/ex_3
    counts = sorted(Counter(corpus('pride')).values(), reverse=True)
    assert sum(counts) >= 20000
    assert all(a >= b for a, b in zip(counts, counts[1:]))
    ranks = np.arange(1, len(counts) + 1)
    f = np.array(counts, dtype=float)
    # least squares on the log-log graph: log f = log alpha - log rank
    alpha = math.exp(np.mean(np.log(f) + np.log(ranks)))

    def error(a):
        return np.sum((np.log(f) - np.log(a / ranks)) ** 2)

    for other in (alpha * 0.5, alpha * 0.9, alpha * 1.1, alpha * 2):
        assert error(alpha) < error(other)


def letter_model(texts):
    model = NgramCharModel(2, texts, default=1)
    return model


def log_score(model, text):
    total = 0.0
    for word in text:
        w = ' ' + word
        for a, b in zip(w, w[1:]):
            dist = model.cond_prob.get((a,))
            total += math.log(dist[b] if dist and dist[b] > 0 else 1e-6)
    return total


def test_ch22_ex4():
    # 22-Natural-Language-Processing/ex_4
    authors = {'austen': corpus('pride'), 'abbott': corpus('flatland')}
    held_out = {a: t[-3000:] for a, t in authors.items()}
    models = {a: letter_model(t[:15000]) for a, t in authors.items()}
    for author, text in held_out.items():
        chunks = [text[i:i + 300] for i in range(0, 3000, 300)]
        correct = sum(max(models, key=lambda m: log_score(models[m], chunk)) == author for chunk in chunks)
        assert correct >= 8


def test_ch22_ex5():
    # 22-Natural-Language-Processing/ex_5
    spam_words = ['free', 'money', 'win', 'offer', 'click', 'cash']
    ham_words = ['meeting', 'report', 'lunch', 'project', 'tomorrow', 'notes']
    rng = random.Random(5)

    def message(vocabulary, other):
        return set(rng.sample(vocabulary, 3) + rng.sample(other, 1))

    data = [(message(spam_words, ham_words), 'spam') for _ in range(30)] + \
           [(message(ham_words, spam_words), 'ham') for _ in range(20)]
    features = spam_words + ham_words

    def encode(msg):
        return [int(w in msg) for w in features]

    train, test = data[::2], data[1::2]
    predict = NaiveBayesLearner(DataSet(examples=[encode(m) + [label] for m, label in train],
                                        attr_names=features + ['label']), continuous=False)
    accuracy = np.mean([predict(encode(m)) == label for m, label in test])
    majority = max(Counter(l for _, l in train).items(), key=lambda kv: kv[1])[0]
    baseline = np.mean([label == majority for _, label in test])
    assert accuracy > baseline
