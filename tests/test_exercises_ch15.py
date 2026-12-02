"""Tests for the exercises of chapter 15 (Probabilistic Reasoning over Time)."""
import itertools
import math
import random

import numpy as np

from aima.probability import (DynamicBayesNet, HiddenMarkovModel, KalmanFilter, backward,
                              elimination_ask, enumerate_all, enumeration_ask, forward,
                              forward_backward, hmm_mixture, hmm_sample, make_factor,
                              pointwise_product, sum_out, viterbi)
from aima.probability import maze_hmm as vacuum_maze_hmm

T, F = True, False
UMBRELLA = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])


# Matrix form of an HMM with any number of states and evidence symbols:
# A[i, j] = P(X_t+1 = j | X_t = i), B[i, o] = P(E_t = o | X_t = i).

def filtering(A, B, prior, observations):
    f = np.asarray(prior, dtype=float)
    out = []
    for o in observations:
        f = B[:, o] * (f @ A)
        f = f / f.sum()
        out.append(f)
    return out


def smoothing(A, B, prior, observations):
    forward_messages = [np.asarray(prior, dtype=float)] + filtering(A, B, prior, observations)
    b, smoothed = np.ones(len(prior)), []
    for t in range(len(observations), 0, -1):
        s = forward_messages[t] * b
        smoothed.insert(0, s / s.sum())
        b = A @ (B[:, observations[t - 1]] * b)
    return smoothed


def viterbi_path(A, B, prior, observations):
    with np.errstate(divide='ignore'):
        logA, logB = np.log(A), np.log(B)
        m = np.log(np.asarray(prior, dtype=float) @ A) + logB[:, observations[0]]
    pointers = []
    for o in observations[1:]:
        scores = m[:, None] + logA
        pointers.append(scores.argmax(axis=0))
        m = scores.max(axis=0) + logB[:, o]
    path = [int(m.argmax())]
    for p in reversed(pointers):
        path.insert(0, int(p[path[0]]))
    return path


def path_probability(A, B, prior, observations, path):
    p = (np.asarray(prior) @ A)[path[0]] * B[path[0], observations[0]]
    for (i, j), o in zip(zip(path, path[1:]), observations[1:]):
        p *= A[i, j] * B[j, o]
    return p


def test_ch15_ex2():
    # 15-Probabilistic-Reasoning-Over-Time/ex_2
    f, values = [0.5, 0.5], []
    for _ in range(30):
        f = forward(UMBRELLA, f, T)
        values.append(f[0])
    assert all(b > a for a, b in zip(values[:10], values[1:11]))
    assert all(b >= a for a, b in zip(values, values[1:]))
    # the fixed point p = 0.9 q / (0.9 q + 0.2 (1 - q)) with q = 0.7 p + 0.3 (1 - p)
    p = 0.5
    for _ in range(200):
        q = 0.3 + 0.4 * p
        p = 0.9 * q / (0.9 * q + 0.2 * (1 - q))
    assert math.isclose(values[-1], p, rel_tol=1e-9)
    # prediction from P(R2 | u1, u2) drifts to 1/2
    f = forward(UMBRELLA, forward(UMBRELLA, [0.5, 0.5], T), T)
    for _ in range(40):
        f = [f[0] * 0.7 + f[1] * 0.3, f[0] * 0.3 + f[1] * 0.7]
    assert math.isclose(f[0], 0.5, abs_tol=1e-9)
    # as in the community answer: the filtered values, the fixed point and the forecasts
    assert [round(v, 3) for v in values[:3]] == [0.818, 0.883, 0.895]
    assert round(p, 4) == 0.8967 and math.isclose(p, (-0.05 + math.sqrt(0.3049)) / 0.56)
    f, forecast = forward(UMBRELLA, forward(UMBRELLA, [0.5, 0.5], T), T), []
    assert round(f[0], 4) == 0.8834
    for _ in range(20):
        f = [f[0] * 0.7 + f[1] * 0.3, f[0] * 0.3 + f[1] * 0.7]
        forecast.append(f[0])
    assert [round(forecast[k - 1], 4) for k in range(1, 9)] == [0.6533, 0.5613, 0.5245, 0.5098, 0.5039, 0.5016,
                                                                 0.5006, 0.5003]
    assert all(math.isclose(forecast[k - 1], 0.5 + 0.38336 * 0.4 ** k, abs_tol=1e-5) for k in range(1, 21))


def divide_and_conquer_smoothing(hmm, evidence):
    """Smoothed estimates for slices 1..t keeping only O(log t) messages: compute the
    forward message at the start and the backward message at the end of each half."""

    def smooth(f, b, ev):
        if len(ev) == 1:
            f1 = forward(hmm, f, ev[0])
            s = [x * y for x, y in zip(f1, b)]
            return [[x / sum(s) for x in s]]
        h = len(ev) // 2
        f_mid = f
        for e in ev[:h]:
            f_mid = forward(hmm, f_mid, e)
        b_mid = b
        for e in reversed(ev[h:]):
            b_mid = backward(hmm, b_mid, e)
        return smooth(f, b_mid, ev[:h]) + smooth(f_mid, b, ev[h:])

    return smooth(hmm.prior, [1.0, 1.0], evidence)


def test_ch15_ex3():
    # 15-Probabilistic-Reasoning-Over-Time/ex_3
    rng = random.Random(3)
    asymmetric = HiddenMarkovModel([[0.9, 0.1], [0.4, 0.6]], [[0.8, 0.3], [0.2, 0.7]], [0.3, 0.7])
    for hmm in (UMBRELLA, asymmetric):
        for _ in range(10):
            evidence = [rng.random() < 0.5 for _ in range(rng.randint(1, 9))]
            assert np.allclose(divide_and_conquer_smoothing(hmm, evidence), forward_backward(hmm, evidence))


def test_ch15_ex4():
    # 15-Probabilistic-Reasoning-Over-Time/ex_4
    # states S, A, B, C, D: from S the chain goes to A (0.4), staying there, or to B (0.6),
    # which then splits evenly between C and D; the sensor tells nothing
    A = np.array([[0, 0.4, 0.6, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0.5, 0.5], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]])
    B = np.ones((5, 1))
    prior, observations = [1, 0, 0, 0, 0], [0, 0]
    flawed = [int(s.argmax()) for s in smoothing(A, B, prior, observations)]
    assert flawed == [2, 1]  # B then A
    smoothed = smoothing(A, B, prior, observations)  # as in the community answer
    assert np.allclose(smoothed[0], [0, 0.4, 0.6, 0, 0]) and np.allclose(smoothed[1], [0, 0.4, 0, 0.3, 0.3])
    assert path_probability(A, B, prior, observations, flawed) == 0
    best = viterbi_path(A, B, prior, observations)
    assert best == [1, 1] and math.isclose(path_probability(A, B, prior, observations, best), 0.4)


def test_ch15_ex5():
    # 15-Probabilistic-Reasoning-Over-Time/ex_5
    dbn = DynamicBayesNet(prior=[('Rain', '', 0.5)], transition=[('Rain', 'Rain_prev', {T: 0.7, F: 0.3})],
                          sensors=[('Umbrella', 'Rain', {T: 0.9, F: 0.2})])
    A, B = np.array([[0.7, 0.3], [0.3, 0.7]]), np.array([[0.1, 0.9], [0.8, 0.2]])  # columns: no umbrella, umbrella
    for evidence in ([T], [T, T, F], [F, T, F, T]):
        f = np.array([0.5, 0.5])
        for e in evidence:
            f = B[:, int(e)] * (f @ A)  # unnormalised forward message
        net = dbn.unroll(len(evidence))
        likelihood = enumerate_all(net.variables, {'Umbrella_%d' % t: e for t, e in enumerate(evidence, 1)}, net)
        assert math.isclose(f.sum(), likelihood)
    # as in the community answer: L(u1) = 0.55, L(u1, u2) = 0.3515
    likelihoods = []
    for evidence in ([T], [T, T]):
        f = np.array([0.5, 0.5])
        for e in evidence:
            f = B[:, int(e)] * (f @ A)
        likelihoods.append(f.sum())
    assert np.allclose(likelihoods, [0.55, 0.3515])


# A small maze: '#' walls, robots on '.' cells; the sensor reports the four wall bits.
MAZE = ["#######",
        "#.....#",
        "#.#.#.#",
        "#.....#",
        "#######"]


def maze_hmm(epsilon):
    cells = [(r, c) for r, row in enumerate(MAZE) for c, ch in enumerate(row) if ch == '.']
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    n = len(cells)
    A = np.zeros((n, n))
    for i, (r, c) in enumerate(cells):
        nbrs = [cells.index((r + dr, c + dc)) for dr, dc in moves if MAZE[r + dr][c + dc] == '.']
        for j in nbrs:
            A[i, j] = 1 / len(nbrs)
    walls = [tuple(MAZE[r + dr][c + dc] == '#' for dr, dc in moves) for r, c in cells]
    symbols = list(itertools.product((T, F), repeat=4))
    B = np.array([[epsilon ** sum(a != b for a, b in zip(w, s)) * (1 - epsilon) ** sum(a == b for a, b in zip(w, s))
                   for s in symbols] for w in walls])
    return cells, A, B, [symbols.index(w) for w in walls]


def test_ch15_ex6():
    # 15-Probabilistic-Reasoning-Over-Time/ex_6
    cells, A, B, true_symbol = maze_hmm(0.0)
    path = [cells.index((1, 1)), cells.index((1, 2)), cells.index((1, 3)), cells.index((2, 3))]
    observations = [true_symbol[i] for i in path]
    prior = np.full(len(cells), 1 / len(cells))
    exact = filtering(A, B, prior, observations)[-1]
    assert np.count_nonzero(exact) == 1  # perfect sensing singles out one location
    for epsilon in (0.01, 0.001):
        _, A, B, _ = maze_hmm(epsilon)
        noisy = filtering(A, B, prior, observations)[-1]
        assert noisy.argmax() == exact.argmax()
    # as in the community answer: P((2, 3) | e) for epsilon = 0.2, 0.1, 0.01, 0.001
    noisy = [filtering(*maze_hmm(epsilon)[1:3], prior, observations)[-1][cells.index((2, 3))]
             for epsilon in (0.2, 0.1, 0.01, 0.001)]
    assert np.allclose(noisy, [0.7207, 0.8569, 0.9851, 0.9985], atol=1e-4)


# A maze for exercises 7-9, of the kind of Figure 15.7.
ROOM = ["##################",
        "#....#.....##....#",
        "#.##...#.#....#..#",
        "#..#.#...#.##...##",
        "#....#.#......#..#",
        "##################"]


def location(state):
    """The square of a state of maze_hmm, with or without a heading or a mixture index."""
    while not isinstance(state[0], int) or isinstance(state[1], tuple):
        state = state[1] if isinstance(state[0], int) else state[0]
    return state


def path_error(path, true):
    """Mean Manhattan distance between the squares of two state sequences."""
    return np.mean([abs(location(a)[0] - location(b)[0]) + abs(location(a)[1] - location(b)[1])
                    for a, b in zip(path, true)])


def localisation_errors(model, true, evidence):
    """Errors of the most likely square of the filtered distribution, step by step."""
    f, errors = model.prior, []
    for x, e in zip(true, evidence):
        f = forward(model, f, e)
        errors.append(path_error([model.states[int(np.argmax(f))]], [x]))
    return errors


def viterbi_error(model, true, evidence):
    """Error of the most likely path."""
    return path_error(viterbi(model, evidence)[0], true)


def excess_localisation_error(bias, seeds, epsilon=0.2, steps=30, error=None):
    """Mean localisation error (or other error(model, true, evidence)) of the fixed HMM
    (uniform prior, random walk) minus that of the true model, for a robot that starts in
    the northwest quadrant and moves southeast with the given bias."""
    error = error or (lambda model, true, evidence: np.mean(localisation_errors(model, true, evidence)))
    fixed = vacuum_maze_hmm(ROOM, epsilon)
    robot = vacuum_maze_hmm(ROOM, epsilon, 'southeast', bias)
    northwest = [1.0 if r <= 2 and c <= 8 else 0.0 for r, c in robot.states]
    true_model = HiddenMarkovModel(robot.transition_model, robot.sensor_model,
                                   [p / sum(northwest) for p in northwest], robot.states)
    excess = []
    for seed in seeds:
        true, evidence = hmm_sample(robot, steps, random.Random(seed), prior=northwest)
        excess.append(error(fixed, true, evidence) - error(true_model, true, evidence))
    return np.mean(excess)


def test_ch15_ex7(seeds=range(150)):
    # 15-Probabilistic-Reasoning-Over-Time/ex_7
    assert excess_localisation_error(0.9, seeds) > excess_localisation_error(0.0, seeds)
    # as in the community answer: the excess error for biases 0, 0.5, 0.9 and epsilon 0.2, 0.05
    assert np.allclose([excess_localisation_error(b, seeds) for b in (0.0, 0.5, 0.9)],
                       [1.3227, 1.2307, 2.0118], atol=1e-3)
    assert np.allclose([excess_localisation_error(b, seeds, epsilon=0.05) for b in (0.0, 0.5, 0.9)],
                       [0.3184, 0.3260, 0.3420], atol=1e-3)
    # and the excess error of the Viterbi path on the same runs
    assert np.allclose([excess_localisation_error(b, seeds, error=viterbi_error) for b in (0.0, 0.5, 0.9)],
                       [0.6876, 0.6836, 0.8987], atol=1e-3)
    assert np.allclose([excess_localisation_error(b, seeds, epsilon=0.05, error=viterbi_error)
                        for b in (0.0, 0.5, 0.9)], [0.0027, 0.0178, 0.0124], atol=1e-3)


def test_ch15_ex8(seeds=range(20)):
    # 15-Probabilistic-Reasoning-Over-Time/ex_8
    bump, random_walk = vacuum_maze_hmm(ROOM, 0.2, 'bump'), vacuum_maze_hmm(ROOM, 0.2)
    with_heading, without = [], []
    for seed in seeds:
        true, evidence = hmm_sample(bump, 30, random.Random(seed))
        with_heading.append(path_error(viterbi(bump, evidence)[0], true))
        without.append(path_error(viterbi(random_walk, evidence)[0], true))
    assert np.mean(with_heading) < 0.5 * np.mean(without)
    # as in the community answer
    assert math.isclose(np.mean(with_heading), 0.03) and math.isclose(np.mean(without), 2.0367, abs_tol=1e-3)
    own = []  # a random-walk robot tracked with its own model
    for seed in seeds:
        true, evidence = hmm_sample(random_walk, 30, random.Random(seed))
        own.append(path_error(viterbi(random_walk, evidence)[0], true))
    assert math.isclose(np.mean(own), 0.67)


def test_ch15_ex9(seeds=range(20)):
    # 15-Probabilistic-Reasoning-Over-Time/ex_9
    policies = [vacuum_maze_hmm(ROOM, 0.2), vacuum_maze_hmm(ROOM, 0.2, 'southeast', 0.9), vacuum_maze_hmm(ROOM, 0.2, 'bump')]
    observer = hmm_mixture(policies)
    known, guessed = [], []
    for k, robot in enumerate(policies):
        identified = 0
        for seed in seeds:
            true, evidence = hmm_sample(robot, 40, random.Random(seed))
            # the filtered distribution of the mixture, summed over each policy, is its posterior
            f = observer.prior
            for e in evidence:
                f = forward(observer, f, e)
            posterior = [sum(p for p, s in zip(f, observer.states) if s[0] == j) for j in range(3)]
            best = int(np.argmax(posterior))
            identified += best == k
            known.append(path_error(viterbi(robot, evidence)[0], true))
            guessed.append(path_error(viterbi(policies[best], evidence)[0], true))
        assert identified >= 0.8 * len(seeds)
        assert identified == [19, 20, 20][k]  # as in the community answer
    # tracking with the policy the observer picks costs little more than knowing it
    assert np.mean(guessed) <= np.mean(known) + 0.5
    # as in the community answer
    assert math.isclose(np.mean(known), 0.3075) and math.isclose(np.mean(guessed), 0.3192, abs_tol=1e-4)


def grid_heading_hmm(n, m, keep):
    """States (x, y, heading); the robot keeps its heading with probability `keep`,
    otherwise (or at a wall) it picks a new one at random; the sensor reports the true
    cell w.p. .1, each of the 8 around it w.p. .05, each of the 16 around those w.p. .025,
    and nothing w.p. .1 (readings off the grid are also 'nothing')."""
    headings = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    states = [(x, y, h) for x in range(n) for y in range(m) for h in range(4)]
    index = {s: i for i, s in enumerate(states)}
    A = np.zeros((len(states), len(states)))
    for (x, y, h) in states:
        def inside(d):
            return 0 <= x + headings[d][0] < n and 0 <= y + headings[d][1] < m
        options = [d for d in range(4) if inside(d)]
        weights = {d: (1 - keep) / len(options) for d in options}
        if inside(h):
            weights[h] += keep
        else:
            weights = {d: 1 / len(options) for d in options}
        for d, w in weights.items():
            A[index[(x, y, h)], index[(x + headings[d][0], y + headings[d][1], d)]] += w
    cells = [(x, y) for x in range(n) for y in range(m)]
    B = np.zeros((len(states), len(cells) + 1))
    for (x, y, h) in states:
        for k, (cx, cy) in enumerate(cells):
            ring = max(abs(cx - x), abs(cy - y))
            B[index[(x, y, h)], k] = {0: 0.1, 1: 0.05, 2: 0.025}.get(ring, 0.0)
        B[index[(x, y, h)], -1] = 1 - B[index[(x, y, h)], :-1].sum()
    return states, A, B, headings, cells


def track(n, m, keep, steps, seed):
    states, A, B, headings, cells = grid_heading_hmm(n, m, keep)
    rng = np.random.default_rng(seed)
    prior = np.full(len(states), 1 / len(states))
    state = rng.choice(len(states))
    true, observations = [], []
    for _ in range(steps):
        state = rng.choice(len(states), p=A[state])
        true.append(states[state][:2])
        observations.append(rng.choice(B.shape[1], p=B[state]))
    errors, guesses = [], []
    for f, (x, y) in zip(filtering(A, B, prior, observations), true):
        guesses.append(abs((n - 1) / 2 - x) + abs((m - 1) / 2 - y))
        location = np.zeros((n, m))
        for p, (sx, sy, _) in zip(f, states):
            location[sx, sy] += p
        mx, my = np.unravel_index(location.argmax(), location.shape)
        errors.append(abs(mx - x) + abs(my - y))
    return np.mean(errors[5:]), np.mean(guesses[5:])


def mean_tracking(n, m, keep, steps, seeds=range(10)):
    """The mean tracking error over several runs, and that of always guessing the centre."""
    return np.mean([track(n, m, keep, steps, seed) for seed in seeds], axis=0)


def test_ch15_ex10():
    # 15-Probabilistic-Reasoning-Over-Time/ex_10
    error, guess = mean_tracking(6, 6, 0.8, 40)
    assert error <= 2.5 and error < 0.75 * guess


def test_ch15_ex11():
    # 15-Probabilistic-Reasoning-Over-Time/ex_11
    error, guess = mean_tracking(6, 6, 0.7, 40)
    assert error <= 2.5 and error < 0.75 * guess
    assert math.isclose(error, 1.8) and math.isclose(guess, 3.2457, abs_tol=1e-4)  # as in the community answer


def test_ch15_ex14():
    # 15-Probabilistic-Reasoning-Over-Time/ex_14
    for sx, sz in [(1.0, 1.0), (0.5, 2.0), (2.0, 0.1)]:
        kf = KalmanFilter([[1.0]], [[1.0]], [[sx]], [[sz]])
        mean, cov = np.array([0.0]), np.array([[10.0]])
        for z in range(200):
            mean, cov = kf.filter(mean, cov, z)
        fixed = (-sx + math.sqrt(sx * sx + 4 * sx * sz)) / 2
        assert math.isclose(cov[0, 0], fixed, rel_tol=1e-9)
    # as in the community answer: sigma_t^2 from sigma_0^2 = 1 at t = 1, 2, 3, 5, 10, and the limit
    table = {(1, 1): [0.667, 0.625, 0.619, 0.618, 0.618, 0.618], (4, 1): [0.833, 0.829, 0.828, 0.828, 0.828, 0.828],
             (1, 4): [1.333, 1.474, 1.528, 1.557, 1.562, 1.562], (0.01, 1): [0.502, 0.339, 0.259, 0.181, 0.120, 0.095],
             (1, 0.01): [0.00995, 0.00990, 0.00990, 0.00990, 0.00990, 0.00990]}
    for (sx, sz), row in table.items():
        kf = KalmanFilter([[1.0]], [[1.0]], [[sx]], [[sz]])
        mean, cov, out = np.array([0.0]), np.array([[1.0]]), []
        for z in range(10):
            mean, cov = kf.filter(mean, cov, 0.0)
            out.append(cov[0, 0])
        fixed = (-sx + math.sqrt(sx * sx + 4 * sx * sz)) / 2
        digits = 5 if sz < 0.1 else 3
        assert [round(v, digits) for v in [out[0], out[1], out[2], out[4], out[9], fixed]] == row


def sleep_models(prior, stay, change):
    dbn = DynamicBayesNet(prior=[('Sleep', '', prior)],
                          transition=[('Sleep', 'Sleep_prev', {T: stay, F: change})],
                          sensors=[('Red', 'Sleep', {T: 0.2, F: 0.7}), ('Class', 'Sleep', {T: 0.1, F: 0.3})])
    # the HMM with one observation of four symbols (red, class) and states (enough, not enough)
    A = np.array([[stay, 1 - stay], [change, 1 - change]])
    symbols = list(itertools.product((T, F), repeat=2))
    B = np.array([[(pr if r else 1 - pr) * (pc if c else 1 - pc) for r, c in symbols]
                  for pr, pc in [(0.2, 0.1), (0.7, 0.3)]])
    return dbn, A, B, symbols


def check_sleep(prior, stay, change):
    dbn, A, B, symbols = sleep_models(prior, stay, change)
    rng = random.Random(15)
    for _ in range(5):
        evidence = [{'Red': rng.random() < 0.5, 'Class': rng.random() < 0.5} for _ in range(rng.randint(1, 4))]
        observations = [symbols.index((e['Red'], e['Class'])) for e in evidence]
        hmm = filtering(A, B, [prior, 1 - prior], observations)[-1]
        assert math.isclose(dbn.filter(evidence, 'Sleep')[T], hmm[0])


def test_ch15_ex15():
    # 15-Probabilistic-Reasoning-Over-Time/ex_15
    check_sleep(0.7, 0.8, 0.3)
    # as in the community answer: symbols (red, class) = TT, TF, FT, FF
    _, A, B, _ = sleep_models(0.7, 0.8, 0.3)
    assert np.allclose(A, [[0.8, 0.2], [0.3, 0.7]])
    assert np.allclose(B, [[0.02, 0.18, 0.08, 0.72], [0.21, 0.49, 0.09, 0.21]])


def test_ch15_ex16():
    # 15-Probabilistic-Reasoning-Over-Time/ex_16
    check_sleep(0.6, 0.8, 0.2)
    _, A, B, _ = sleep_models(0.6, 0.8, 0.2)  # as in the community answer
    assert np.allclose(A, [[0.8, 0.2], [0.2, 0.8]])
    assert np.allclose(B, [[0.02, 0.18, 0.08, 0.72], [0.21, 0.49, 0.09, 0.21]])


def test_ch15_ex17():
    # 15-Probabilistic-Reasoning-Over-Time/ex_17
    dbn, A, B, symbols = sleep_models(0.7, 0.8, 0.3)
    evidence = [{'Red': F, 'Class': F}, {'Red': T, 'Class': F}, {'Red': T, 'Class': T}]
    observations = [symbols.index((e['Red'], e['Class'])) for e in evidence]
    expected_filtered = filtering(A, B, [0.7, 0.3], observations)
    for t in range(1, 4):
        by_enumeration = dbn.filter(evidence[:t], 'Sleep', infer=enumeration_ask)[T]
        by_elimination = dbn.filter(evidence[:t], 'Sleep', infer=elimination_ask)[T]
        assert math.isclose(by_enumeration, by_elimination)
        assert math.isclose(by_enumeration, expected_filtered[t - 1][0])
    net = dbn.unroll(3)
    e = {'%s_%d' % (v, t): x for t, obs in enumerate(evidence, 1) for v, x in obs.items()}
    smoothed = smoothing(A, B, [0.7, 0.3], observations)
    for t in range(1, 4):
        assert math.isclose(enumeration_ask('Sleep_%d' % t, e, net)[T], smoothed[t - 1][0])
    # as in the community answer
    assert np.allclose([f[0] for f in expected_filtered], [0.8643, 0.5010, 0.1045], atol=1e-4)
    assert np.allclose([s[0] for s in smoothed], [0.7277, 0.2757, 0.1045], atol=1e-4)


def test_ch15_ex18():
    # 15-Probabilistic-Reasoning-Over-Time/ex_18
    dbn, A, B, symbols = sleep_models(0.7, 0.8, 0.3)
    every_day = {'Red': T, 'Class': T}
    values = [dbn.filter([every_day] * t, 'Sleep')[T] for t in range(1, 9)]
    assert all(b <= a for a, b in zip(values, values[1:]))
    # fixed point of p -> 0.02 q / (0.02 q + 0.21 (1 - q)) with q = 0.3 + 0.5 p
    p = 0.5
    for _ in range(200):
        q = 0.3 + 0.5 * p
        p = 0.02 * q / (0.02 * q + 0.21 * (1 - q))
    long_run = filtering(A, B, [0.7, 0.3], [symbols.index((T, T))] * 60)[-1][0]
    assert math.isclose(long_run, p) and abs(values[-1] - p) < 1e-3
    # as in the community answer: the filtered values from P(es_0) = 0.7, and the fixed point
    assert [round(v, 4) for v in values[:4]] == [0.1503, 0.0541, 0.0442, 0.0433]
    assert round(p, 4) == 0.0432
    assert math.isclose(p, (0.143 - math.sqrt(0.018169)) / 0.19)


def eliminate(X, e, net, order):
    factors = [make_factor(v, e, net) for v in net.variables]
    largest = max(len(f.variables) for f in factors)
    for var in order:
        factors = sum_out(var, factors, net)
        largest = max(largest, max(len(f.variables) for f in factors))
    return pointwise_product(factors, net).normalize(), largest


def test_ch15_ex20():
    # 15-Probabilistic-Reasoning-Over-Time/ex_20
    dbn = DynamicBayesNet(prior=[('Rain', '', 0.5)], transition=[('Rain', 'Rain_prev', {T: 0.7, F: 0.3})],
                          sensors=[('Umbrella', 'Rain', {T: 0.9, F: 0.2})])
    net = dbn.unroll(3)
    e = {'Umbrella_1': T, 'Umbrella_2': T, 'Umbrella_3': T}
    forward_order, backward_order = ['Rain_0', 'Rain_1', 'Rain_2'], ['Rain_2', 'Rain_1', 'Rain_0']
    p1, size1 = eliminate('Rain_3', e, net, forward_order)
    p2, size2 = eliminate('Rain_3', e, net, backward_order)
    assert math.isclose(p1[T], p2[T]) and math.isclose(p1[T], enumeration_ask('Rain_3', e, net)[T])
    assert size1 == size2
    # as in the community answer: P(r3 | u1, u2, u3) = 0.8945, factors of at most 2 variables
    assert math.isclose(p1[T], 0.8945, abs_tol=1e-4) and size1 == 2
