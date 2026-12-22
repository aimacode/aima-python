"""Tests for the exercises new in the 4th edition, chapter 14 (Probabilistic Reasoning over
Time)."""
import itertools
import math
import random

import numpy as np

from aima.probability import (BayesNet, DynamicBayesNet, HiddenMarkovModel, KalmanFilter,
                              d_separated, elimination_ask, enumeration_ask, forward,
                              forward_likelihood, kalman_filter)

T, F = True, False


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol


def boolean_cpt(rng, parents):
    if not parents:
        return rng.uniform(0.1, 0.9)
    if len(parents) == 1:
        return {T: rng.uniform(0.1, 0.9), F: rng.uniform(0.1, 0.9)}
    return {k: rng.uniform(0.1, 0.9) for k in itertools.product([T, F], repeat=len(parents))}


def evidence_of(observations):
    return {'%s_%d' % (var, t): v for t, obs in enumerate(observations, 1)
            for var, v in obs.items()}


# ex_1 ________________________________________________________________________

def test_ch4e14_ex1():
    # 4e/14/OBJT
    p, q = 0.6, 0.3
    chain = HiddenMarkovModel([[p, 1 - p, 0], [0, q, 1 - q], [0, 0, 1]],
                              {None: [1, 1, 1]}, prior=[1, 0, 0])
    # the distribution at time n, by forward steps with no evidence
    belief, beliefs = [1.0, 0.0, 0.0], [[1.0, 0.0, 0.0]]
    for n in range(1, 8):
        belief = forward(chain, belief, None)
        beliefs.append(list(belief))
    assert all(close(sum(b), 1) for b in beliefs)
    # they are the powers of the transition matrix
    M = np.array(chain.transition_model)
    for n, b in enumerate(beliefs):
        assert np.allclose(np.linalg.matrix_power(M, n)[0], b)
    # the first passages: make the target absorbing, and the probability of first reaching
    # it at time n is the increase of the probability of being there
    for target in (1, 2):
        absorbing = M.copy()
        absorbing[target] = np.eye(3)[target]
        if target == 2:
            absorbing[1] = M[1]
        reached = [np.linalg.matrix_power(absorbing, n)[0][target] for n in range(30)]
        first = [b - a for a, b in zip(reached, reached[1:])]
        assert all(f >= 0 for f in first) and close(sum(first), 1, 1e-6)
    # the state is A only at the start, so A is left at most once and never re-entered
    assert all(b[0] >= c[0] for b, c in zip(beliefs, beliefs[1:]))
    assert all(b[2] <= c[2] for b, c in zip(beliefs, beliefs[1:]))


# ex_2 ________________________________________________________________________

def test_ch4e14_ex2():
    # 4e/14/STAD
    chain = HiddenMarkovModel([[0.25, 0.75, 0], [0.75, 0, 0.25], [0, 0.5, 0.5]],
                              {None: [1, 1, 1]})
    belief = [1.0, 0.0, 0.0]
    for _ in range(200):
        belief = forward(chain, belief, None)
    # as in the authors' answer
    assert np.allclose(belief, [0.4, 0.4, 0.2])
    assert np.allclose(np.dot(belief, chain.transition_model), belief)


# ex_3 ________________________________________________________________________

def umbrella():
    return DynamicBayesNet(prior=[('R', '', 0.5)], transition=[('R', 'R_prev', {T: 0.7, F: 0.3})],
                           sensors=[('U', 'R', {T: 0.9, F: 0.2})])


def test_ch4e14_ex3():
    # 4e/14/LIKL
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    dbn = umbrella()
    for ev in ([True], [True, True], [True, False, True], [False, False, True, True]):
        # the unnormalized forward message gives P(e_1:t), as enumeration on the unrolled net
        net = dbn.unroll(len(ev))
        e = evidence_of([{'U': u} for u in ev])
        likelihood = 1.0
        for t in range(1, len(ev) + 1):
            prefix = {k: v for k, v in e.items() if int(k.split('_')[1]) < t}
            likelihood *= enumeration_ask('U_%d' % t, prefix, net)[ev[t - 1]]
        assert close(forward_likelihood(hmm, ev), likelihood)
        # and its normalization is the filtering message of forward
        message = np.asarray(hmm.prior)
        for u in ev:
            message = np.asarray(hmm.sensor_dist(u)) * (message @ np.asarray(hmm.transition_model))
        belief = hmm.prior
        for u in ev:
            belief = forward(hmm, belief, u)
        assert np.allclose(message / message.sum(), belief)


# ex_5 ________________________________________________________________________

def pair_filter(observations, prior, transition, sensor, previous=None):
    """Filtering over the pairs (X, Z), each step a forward step of an HMM whose transition
    (built from the CPTs, and given the previous evidence) and sensor are the arguments."""
    pairs = list(itertools.product([T, F], repeat=2))
    belief = prior
    for e in observations:
        hmm = HiddenMarkovModel([[transition(a, b, previous) for b in pairs] for a in pairs],
                                {e: [sensor(e, b) for b in pairs]})
        belief = forward(hmm, belief, e)
        previous = e
    return dict(zip(pairs, belief))


def test_ch4e14_ex5():
    # 4e/14/ELPS
    rng = random.Random(5)
    observations = [T, F, F, T]
    # (i) X_t depends on X_t-1 and Z_t-1, Z_t on nothing, E_t on X_t and Z_t
    px, pz, pe = boolean_cpt(rng, 'XZ'), boolean_cpt(rng, ''), boolean_cpt(rng, 'XZ')
    first = DynamicBayesNet(prior=[('X', '', 0.5), ('Z', '', pz)],
                            transition=[('X', 'X_prev Z_prev', px), ('Z', '', pz)],
                            sensors=[('E', 'X Z', pe)])

    def bern(p, v):
        return p if v else 1 - p

    def transition_i(a, b, previous):
        return bern(px[a], b[0]) * bern(pz, b[1])

    # (ii) Z_t depends on E_t-1, X_t on X_t-1 and Z_t, E_t on X_t and Z_t
    qz, qx, qe = boolean_cpt(rng, 'E'), boolean_cpt(rng, 'XZ'), boolean_cpt(rng, 'XZ')
    qz0 = rng.uniform(0.1, 0.9)
    second = DynamicBayesNet(prior=[('Z', '', qz0), ('X', 'Z', boolean_cpt(rng, 'Z')),
                                    ('E', 'X Z', qe)],
                             transition=[('Z', 'E_prev', qz), ('X', 'X_prev Z', qx)],
                             sensors=[('E', 'X Z', qe)])

    def transition_ii(a, b, previous):
        return bern(qz[previous], b[1]) * bern(qx[a[0], b[1]], b[0])

    for dbn, transition, sensor_cpt, e0 in ((first, transition_i, pe, None),
                                            (second, transition_ii, qe, T)):
        net = dbn.unroll(len(observations))
        e = evidence_of([{'E': v} for v in observations])
        if e0 is not None:
            e['E_0'] = e0
        # the prior belief over the pair at slice 0, by enumeration
        given0 = {'E_0': e0} if e0 is not None else {}
        prior = [enumeration_ask('X_0', {**given0, 'Z_0': b}, dbn.unroll(0))[a]
                 * enumeration_ask('Z_0', given0, dbn.unroll(0))[b]
                 for a, b in itertools.product([T, F], repeat=2)]
        steps = len(observations)
        belief = pair_filter(observations, prior, transition,
                             lambda v, b: bern(sensor_cpt[b], v), previous=e0)
        # the filtered beliefs over the pair agree with enumeration on the unrolled net
        for (a, b), p in belief.items():
            exact = (enumeration_ask('X_%d' % steps, {**e, 'Z_%d' % steps: b}, net)[a]
                     * enumeration_ask('Z_%d' % steps, e, net)[b])
            assert close(p, exact)
        assert close(sum(belief.values()), 1)


# ex_6 ________________________________________________________________________

def test_ch4e14_ex6():
    # 4e/14/TRFC
    rng = random.Random(6)
    px, ps, pg = boolean_cpt(rng, 'X'), boolean_cpt(rng, 'XY'), boolean_cpt(rng, 'X')
    dbn = DynamicBayesNet(prior=[('X', '', 0.5)], transition=[('X', 'X_prev', px)],
                          sensors=[('S', 'X_prev X', ps), ('G', 'X', pg)])

    def bern(p, v):
        return p if v else 1 - p

    observations = [dict(S=T, G=F), dict(S=F, G=F), dict(S=T, G=T)]
    # (a) the forward update of the authors' answer, normalized, agrees with enumeration
    belief = {T: 0.5, F: 0.5}
    for t, obs in enumerate(observations, 1):
        update = {x: sum(bern(ps[y, x], obs['S']) * bern(pg[x], obs['G']) * bern(px[y], x)
                         * belief[y] for y in (T, F)) for x in (T, F)}
        belief = {x: v / sum(update.values()) for x, v in update.items()}
        exact = enumeration_ask('X_%d' % t, evidence_of(observations[:t]), dbn.unroll(t))
        assert close(belief[T], exact[T])
    # (b) the Viterbi update of the authors' answer gives the most likely sequence
    steps = len(observations)
    m = {x: 0.5 for x in (T, F)}
    back = []
    for obs in observations:
        best = {x: max((T, F), key=lambda y: bern(ps[y, x], obs['S']) * bern(px[y], x) * m[y])
                for x in (T, F)}
        m = {x: bern(ps[best[x], x], obs['S']) * bern(pg[x], obs['G']) * bern(px[best[x]], x)
             * m[best[x]] for x in (T, F)}
        back.append(best)
    path = [max((T, F), key=lambda x: m[x])]
    for best in reversed(back[1:]):
        path.insert(0, best[path[0]])
    net = dbn.unroll(steps)
    e = evidence_of(observations)

    def joint(xs):
        world = {**e, **{'X_%d' % t: x for t, x in enumerate(xs)}}
        return math.prod(n.p(world[n.variable], world) for n in net.nodes)

    brute = max(itertools.product([T, F], repeat=steps + 1), key=joint)
    assert tuple(path) == brute[1:]


# ex_12 _______________________________________________________________________

def policy_net(steps, rng):
    """The net of the figure over slices 1..steps, with two policies and two states."""
    specs = [('Pi', '', rng.uniform(0.2, 0.8)), ('S_1', '', rng.uniform(0.2, 0.8))]
    pa = boolean_cpt(rng, 'PS')
    ps = boolean_cpt(rng, 'SA')
    for t in range(1, steps + 1):
        if t > 1:
            specs.append(('S_%d' % t, 'S_%d A_%d' % (t - 1, t - 1), ps))
        specs.append(('A_%d' % t, 'Pi S_%d' % t, pa))
    return BayesNet(specs), pa, ps


def test_ch4e14_ex12():
    # 4e/14/PFDP
    rng = random.Random(12)
    net, pa, ps = policy_net(5, rng)
    # (a) the three sets of the authors' answer make S_4 independent of S_2, S_3 alone not
    actions = ['A_1', 'A_2', 'A_3']
    for given in (['S_3'] + actions, ['Pi', 'S_3'], ['Pi', 'S_3'] + actions):
        assert d_separated(net, 'S_4', 'S_2', given)
    assert not d_separated(net, 'S_4', 'S_2', ['S_3'])

    def bern(p, v):
        return p if v else 1 - p

    a = [T, F, F, T, T]

    def exact(t):
        """P(Pi, S_t | a_1:t) by enumeration."""
        e = {'A_%d' % i: a[i - 1] for i in range(1, t + 1)}
        sub = BayesNet([(n.variable, ' '.join(n.parents), n.cpt) for n in net.nodes
                        if int(n.variable.split('_')[1] if '_' in n.variable else 0) <= t])
        return {(p, s): enumeration_ask('Pi', {**e, 'S_%d' % t: s}, sub)[p]
                * enumeration_ask('S_%d' % t, e, sub)[s] for p in (T, F) for s in (T, F)}

    # (b) the recursion of the authors' answer
    message = {(p, s): exact(1)[p, s] for p in (T, F) for s in (T, F)}
    for t in range(2, 6):
        update = {(p, s): sum(message[p, y] * bern(pa[p, s], a[t - 1]) * bern(ps[y, a[t - 2]], s)
                              for y in (T, F)) for p in (T, F) for s in (T, F)}
        message = {k: v / sum(update.values()) for k, v in update.items()}
        target = exact(t)
        assert all(close(message[k], target[k]) for k in message)
    # (c) the adapted particle filter of the authors' answer comes close to it
    sampler = random.Random(120)
    prior_pi, prior_s = net.variable_node('Pi').cpt[()], net.variable_node('S_1').cpt[()]
    N = 20000
    particles = [(sampler.random() < prior_pi, sampler.random() < prior_s) for _ in range(N)]
    weights = [bern(pa[p, s], a[0]) for p, s in particles]
    particles = sampler.choices(particles, weights, k=N)
    for t in range(2, 6):
        particles = [(p, sampler.random() < ps[s, a[t - 2]]) for p, s in particles]
        weights = [bern(pa[p, s], a[t - 1]) for p, s in particles]
        particles = sampler.choices(particles, weights, k=N)
    estimate = sum(p for p, s in particles) / N
    assert abs(estimate - (message[T, T] + message[T, F])) < 0.02


# ex_13 _______________________________________________________________________

def test_ch4e14_ex13():
    # 4e/14/BATT
    # a linear-Gaussian version of the battery: the state is (Battery, 1), the battery
    # drains at the rate r, and the meter reads it with standard deviation 0.1
    r, drift, noise = 0.01, 0.005, 0.1
    kf = KalmanFilter([[1, -r], [0, 1]], [[1, 0]], [[drift ** 2, 0], [0, 0]], [[noise ** 2]])
    rng = np.random.default_rng(13)
    level, levels, readings = 1.0, [], []
    for _ in range(60):
        level = max(level - r + rng.normal(0, drift), 0)
        levels.append(level)
        readings.append(level + rng.normal(0, noise))
    estimates = kalman_filter(kf, [0.9, 1], [[0.05, 0], [0, 0]], readings)
    filtered = [mean[0] for mean, cov in estimates]
    # the filter tracks the level better than the meter alone (about half its error, a
    # little more on 1 seed in 100, hence the margin), and its variance shrinks
    assert np.mean(np.abs(np.subtract(filtered, levels))[10:]) \
        < np.mean(np.abs(np.subtract(readings, levels))[10:]) * 3 / 4
    assert estimates[-1][1][0, 0] < estimates[0][1][0, 0]


# ex_16 _______________________________________________________________________

def test_ch4e14_ex16():
    # 4e/14/DRGT
    # the CPTs read from the state diagrams
    drought = {T: 0.9, F: 0.1}
    rain = {(T, T): 0.2, (T, F): 0.1, (F, T): 0.4, (F, F): 0.2}  # P(+r_t | d_t, r_t-1)
    dbn = DynamicBayesNet(prior=[('D', '', 0.5), ('R', '', 0.5)],
                          transition=[('D', 'D_prev', drought), ('R', 'D R_prev', rain)],
                          sensors=[])
    rains = [T, F, F, T]
    t = len(rains)
    e = {'R_%d' % i: v for i, v in enumerate(rains, 1)}
    # the two prediction steps, from the filtered drought, agree with enumeration
    pd = enumeration_ask('D_%d' % t, e, dbn.unroll(t))
    net = dbn.unroll(t + 1)
    p_next = {d: sum(enumeration_ask('D_%d' % (t + 1), {'D_%d' % t: y}, net)[d] * pd[y]
                     for y in (T, F)) for d in (T, F)}
    assert close(p_next[T], enumeration_ask('D_%d' % (t + 1), e, net)[T])
    r_next = sum(p_next[d] * enumeration_ask('R_%d' % (t + 1),
                                             {'D_%d' % (t + 1): d, 'R_%d' % t: rains[-1]}, net)[T]
                 for d in (T, F))
    assert close(r_next, enumeration_ask('R_%d' % (t + 1), e, net)[T])
    assert close(r_next, elimination_ask('R_%d' % (t + 1), e, net)[T])
