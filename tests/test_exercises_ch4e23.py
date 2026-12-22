"""Tests for the exercises new in the 4th edition, chapter 23 (Natural Language
Processing)."""
from aima.probabilistic_learning import CountingProbDist


def close(x, y, tol=1e-12):
    return abs(x - y) <= tol


# ex_1 ________________________________________________________________________

def test_ch4e23_ex1():
    # 4e/23/LPCS
    corpus = 'the cat sat on the mat and the dog sat on the log'.split()
    vocabulary = set(corpus) | {'bird', 'tree'}
    N, d = len(corpus), len(vocabulary)
    for alpha in (0, 1, 2, 5):
        dist = CountingProbDist(default=alpha)
        for w in vocabulary:
            dist.smooth_for(w)
        for w in corpus:
            dist.add(w)
        # CountingProbDist with default alpha gives (x_w + alpha) / (N + alpha d)
        for w in vocabulary:
            assert close(dist[w], (corpus.count(w) + alpha) / (N + alpha * d))
    # a larger alpha moves every estimate towards the uniform 1 / d
    for w in vocabulary:
        estimates = [(corpus.count(w) + a) / (N + a * d) for a in (0, 1, 2, 5, 100)]
        gaps = [abs(e - 1 / d) for e in estimates]
        assert all(x >= y for x, y in zip(gaps, gaps[1:]))
