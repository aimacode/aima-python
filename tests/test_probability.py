import pytest

from aima.probability import *
from aima.utils import rounder

random.seed("aima-python")


def tests():
    cpt = burglary.variable_node('Alarm')
    event = {'Burglary': True, 'Earthquake': True}
    assert cpt.p(True, event) == 0.95
    event = {'Burglary': False, 'Earthquake': True}
    assert cpt.p(False, event) == 0.71
    # enumeration_ask('Earthquake', {}, burglary)

    s = {'A': True, 'B': False, 'C': True, 'D': False}
    assert consistent_with(s, {})
    assert consistent_with(s, s)
    assert not consistent_with(s, {'A': False})
    assert not consistent_with(s, {'D': True})

    random.seed(21)
    p = rejection_sampling('Earthquake', {}, burglary, 1000)
    assert (p[True], p[False]) == (0.001, 0.999)

    random.seed(71)
    p = likelihood_weighting('Earthquake', {}, burglary, 1000)
    assert (p[True], p[False]) == (0.002, 0.998)


def test_probdist_basic():
    P = ProbDist('Flip')
    P['H'], P['T'] = 0.25, 0.75
    assert P['H'] == 0.25
    assert P['T'] == 0.75
    assert P['X'] == 0.00

    P = ProbDist('BiasedDie')
    P['1'], P['2'], P['3'], P['4'], P['5'], P['6'] = 10, 15, 25, 30, 40, 80
    P.normalize()
    assert P['2'] == 0.075
    assert P['4'] == 0.15
    assert P['6'] == 0.4


def test_probdist_frequency():
    P = ProbDist('X', {'lo': 125, 'med': 375, 'hi': 500})
    assert (P['lo'], P['med'], P['hi']) == (0.125, 0.375, 0.5)

    P = ProbDist('Pascal-5', {'x1': 1, 'x2': 5, 'x3': 10, 'x4': 10, 'x5': 5, 'x6': 1})
    assert (P['x1'], P['x2'], P['x3'], P['x4'], P['x5'], P['x6']) == (
        0.03125, 0.15625, 0.3125, 0.3125, 0.15625, 0.03125)


def test_probdist_normalize():
    P = ProbDist('Flip')
    P['H'], P['T'] = 35, 65
    P = P.normalize()
    assert (P.prob['H'], P.prob['T']) == (0.350, 0.650)

    P = ProbDist('BiasedDie')
    P['1'], P['2'], P['3'], P['4'], P['5'], P['6'] = 10, 15, 25, 30, 40, 80
    P = P.normalize()
    assert (P.prob['1'], P.prob['2'], P.prob['3'], P.prob['4'], P.prob['5'], P.prob['6']) == (
        0.05, 0.075, 0.125, 0.15, 0.2, 0.4)


def test_jointprob():
    P = JointProbDist(['X', 'Y'])
    P[1, 1] = 0.25
    assert P[1, 1] == 0.25
    P[dict(X=0, Y=1)] = 0.5
    assert P[dict(X=0, Y=1)] == 0.5


def test_event_values():
    assert event_values({'A': 10, 'B': 9, 'C': 8}, ['C', 'A']) == (8, 10)
    assert event_values((1, 2), ['C', 'A']) == (1, 2)


def test_enumerate_joint():
    P = JointProbDist(['X', 'Y'])
    P[0, 0] = 0.25
    P[0, 1] = 0.5
    P[1, 1] = P[2, 1] = 0.125
    assert enumerate_joint(['Y'], dict(X=0), P) == 0.75
    assert enumerate_joint(['X'], dict(Y=2), P) == 0
    assert enumerate_joint(['X'], dict(Y=1), P) == 0.75

    Q = JointProbDist(['W', 'X', 'Y', 'Z'])
    Q[0, 1, 1, 0] = 0.12
    Q[1, 0, 1, 1] = 0.4
    Q[0, 0, 1, 1] = 0.5
    Q[0, 0, 1, 0] = 0.05
    Q[0, 0, 0, 0] = 0.675
    Q[1, 1, 1, 0] = 0.3
    assert enumerate_joint(['W'], dict(X=0, Y=0, Z=1), Q) == 0
    assert enumerate_joint(['W'], dict(X=0, Y=0, Z=0), Q) == 0.675
    assert enumerate_joint(['W'], dict(X=0, Y=1, Z=1), Q) == 0.9
    assert enumerate_joint(['Y'], dict(W=1, X=0, Z=1), Q) == 0.4
    assert enumerate_joint(['Z'], dict(W=0, X=0, Y=0), Q) == 0.675
    assert enumerate_joint(['Z'], dict(W=1, X=1, Y=1), Q) == 0.3


def test_enumerate_joint_ask():
    P = JointProbDist(['X', 'Y'])
    P[0, 0] = 0.25
    P[0, 1] = 0.5
    P[1, 1] = P[2, 1] = 0.125
    assert enumerate_joint_ask(
        'X', dict(Y=1), P).show_approx() == '0: 0.667, 1: 0.167, 2: 0.167'


def test_is_independent():
    P = JointProbDist(['X', 'Y'])
    P[0, 0] = P[0, 1] = P[1, 1] = P[1, 0] = 0.25
    assert enumerate_joint_ask(
        'X', dict(Y=1), P).show_approx() == '0: 0.5, 1: 0.5'
    assert is_independent(['X', 'Y'], P)


def test_is_independent_with_a_tolerance():
    # Weather is independent of Cavity [Section 12.4]: each entry of the joint is a
    # product such as 0.2 * 0.6, which the conditional distributions match only up
    # to rounding
    weather = {'sunny': 0.6, 'rain': 0.1, 'cloudy': 0.29, 'snow': 0.01}
    P = JointProbDist(['Cavity', 'Weather'])
    for cavity, p in [(T, 0.2), (F, 0.8)]:
        for w, q in weather.items():
            P[cavity, w] = p * q
    assert is_independent(['Cavity', 'Weather'], P)
    P[T, 'sunny'], P[T, 'rain'] = 0.2 * 0.6 + 0.01, 0.2 * 0.1 - 0.01
    assert not is_independent(['Cavity', 'Weather'], P)


def test_markov_blanket():
    # [Figure 13.2] the alarm screens the burglary from the calls
    assert markov_blanket(burglary, 'Alarm') == {'Burglary', 'Earthquake', 'JohnCalls', 'MaryCalls'}
    assert markov_blanket(burglary, 'Burglary') == {'Earthquake', 'Alarm'}
    assert markov_blanket(burglary, 'JohnCalls') == {'Alarm'}
    # [Figure 13.15a] Rain is in the blanket of Sprinkler as the other parent of WetGrass
    assert markov_blanket(sprinkler, 'Sprinkler') == {'Cloudy', 'Rain', 'WetGrass'}


def test_d_separated():
    # [Figure 13.2] the causes of the alarm are independent until it, or a call it
    # makes, is observed
    assert d_separated(burglary, 'Burglary', 'Earthquake')
    assert not d_separated(burglary, 'Burglary', 'Earthquake', 'Alarm')
    assert not d_separated(burglary, 'Burglary', 'Earthquake', ['MaryCalls'])
    assert not d_separated(burglary, 'JohnCalls', 'MaryCalls')
    assert d_separated(burglary, 'JohnCalls', 'MaryCalls', 'Alarm')
    assert d_separated(burglary, ['Burglary', 'Earthquake'], ['JohnCalls', 'MaryCalls'], 'Alarm')
    # [Figure 13.15a] Sprinkler and Rain have the common cause Cloudy and the common
    # effect WetGrass
    assert not d_separated(sprinkler, 'Sprinkler', 'Rain')
    assert d_separated(sprinkler, 'Sprinkler', 'Rain', 'Cloudy')
    assert not d_separated(sprinkler, 'Sprinkler', 'Rain', ['Cloudy', 'WetGrass'])
    assert d_separated(sprinkler, 'Cloudy', 'WetGrass', ['Sprinkler', 'Rain'])


def test_d_separation_implies_independence():
    # whenever X and Y are d-separated by Z, P(X | y, z) = P(X | z) for all the values
    # of positive probability
    for bn in (burglary, sprinkler):
        for X, Y in itertools.combinations(bn.variables, 2):
            others = [v for v in bn.variables if v not in (X, Y)]
            for r in range(len(others) + 1):
                for Z in itertools.combinations(others, r):
                    if not d_separated(bn, X, Y, Z):
                        continue
                    for values in itertools.product([T, F], repeat=r + 1):
                        z = dict(zip(Z, values[1:]))
                        if enumerate_all(bn.variables, extend(z, Y, values[0]), bn) == 0:
                            continue  # impossible evidence, e.g., wet grass with no sprinkler and no rain
                        given_z = enumeration_ask(X, z, bn)
                        given_yz = enumeration_ask(X, extend(z, Y, values[0]), bn)
                        assert given_yz[T] == pytest.approx(given_z[T])


def test_gaussian_probability():
    param = {'sigma': 0.5, 'b': 1, 'a': {'h': 0.5}}
    event = {'h': 0.6}
    assert gaussian_probability(param, event, 1) == 0.6664492057835993


def test_logistic_probability():
    param = {'mu': 0.5, 'sigma': 0.1}
    event = {'h': 0.6}
    assert logistic_probability(param, event, True) == 0.16857376940725355
    assert logistic_probability(param, event, False) == 0.8314262305927465


def test_bayesnode_p():
    bn = BayesNode('X', 'Burglary', {T: 0.2, F: 0.625})
    assert bn.p(True, {'Burglary': True, 'Earthquake': False}) == 0.2
    assert bn.p(False, {'Burglary': False, 'Earthquake': True}) == 0.375
    assert BayesNode('W', '', 0.75).p(False, {'Random': True}) == 0.25


def test_bayesnode_sample():
    X = BayesNode('X', 'Burglary', {T: 0.2, F: 0.625})
    assert X.sample({'Burglary': False, 'Earthquake': True}) in [True, False]
    Z = BayesNode('Z', 'P Q', {(True, True): 0.2, (True, False): 0.3,
                               (False, True): 0.5, (False, False): 0.7})
    assert Z.sample({'P': True, 'Q': False}) in [True, False]


def test_enumeration_ask():
    assert enumeration_ask(
        'Burglary', dict(JohnCalls=T, MaryCalls=T),
        burglary).show_approx() == 'False: 0.716, True: 0.284'
    assert enumeration_ask(
        'Burglary', dict(JohnCalls=T, MaryCalls=F),
        burglary).show_approx() == 'False: 0.995, True: 0.00513'
    assert enumeration_ask(
        'Burglary', dict(JohnCalls=F, MaryCalls=T),
        burglary).show_approx() == 'False: 0.993, True: 0.00688'
    assert enumeration_ask(
        'Burglary', dict(JohnCalls=T),
        burglary).show_approx() == 'False: 0.984, True: 0.0163'
    assert enumeration_ask(
        'Burglary', dict(MaryCalls=T),
        burglary).show_approx() == 'False: 0.944, True: 0.0561'


def test_elimination_ask():
    assert elimination_ask(
        'Burglary', dict(JohnCalls=T, MaryCalls=T),
        burglary).show_approx() == 'False: 0.716, True: 0.284'
    assert elimination_ask(
        'Burglary', dict(JohnCalls=T, MaryCalls=F),
        burglary).show_approx() == 'False: 0.995, True: 0.00513'
    assert elimination_ask(
        'Burglary', dict(JohnCalls=F, MaryCalls=T),
        burglary).show_approx() == 'False: 0.993, True: 0.00688'
    assert elimination_ask(
        'Burglary', dict(JohnCalls=T),
        burglary).show_approx() == 'False: 0.984, True: 0.0163'
    assert elimination_ask(
        'Burglary', dict(MaryCalls=T),
        burglary).show_approx() == 'False: 0.944, True: 0.0561'


def test_elimination_ask_with_an_order_and_a_trace():
    # [Section 13.3.2] the default order sums out Alarm, which makes f(B, E), and
    # then Earthquake, which makes f(B)
    trace = []
    assert elimination_ask('Burglary', dict(JohnCalls=T, MaryCalls=T), burglary,
                           trace=trace).show_approx() == 'False: 0.716, True: 0.284'
    assert trace == [('Alarm', {'Burglary', 'Earthquake'}), ('Earthquake', {'Burglary'})]
    # summing out Earthquake first makes f(A, B) instead, with the same answer
    trace = []
    assert elimination_ask('Burglary', dict(JohnCalls=T, MaryCalls=T), burglary,
                           order=['Earthquake', 'Alarm'],
                           trace=trace).show_approx() == 'False: 0.716, True: 0.284'
    assert trace == [('Earthquake', {'Alarm', 'Burglary'}), ('Alarm', {'Burglary'})]
    # with no evidence the calls are hidden too: summed out first they leave
    # factors of Alarm alone, and every order gives the prior
    for order in itertools.permutations(['Earthquake', 'Alarm', 'JohnCalls', 'MaryCalls']):
        trace = []
        assert elimination_ask('Burglary', {}, burglary, order=list(order),
                               trace=trace)[T] == pytest.approx(0.001)
        assert [var for var, _ in trace] == list(order)
    trace = []
    elimination_ask('Burglary', {}, burglary, order=['JohnCalls', 'MaryCalls', 'Alarm', 'Earthquake'],
                    trace=trace)
    assert [scope for _, scope in trace] == [{'Alarm'}, {'Alarm'}, {'Burglary', 'Earthquake'}, {'Burglary'}]
    with pytest.raises(ValueError):
        elimination_ask('Burglary', dict(JohnCalls=T), burglary, order=['Alarm'])


def test_prior_sample():
    random.seed(42)
    all_obs = [prior_sample(burglary) for x in range(1000)]
    john_calls_true = [observation for observation in all_obs if observation['JohnCalls']]
    mary_calls_true = [observation for observation in all_obs if observation['MaryCalls']]
    burglary_and_john = [observation for observation in john_calls_true if observation['Burglary']]
    burglary_and_mary = [observation for observation in mary_calls_true if observation['Burglary']]
    assert len(john_calls_true) / 1000 == 46 / 1000
    assert len(mary_calls_true) / 1000 == 13 / 1000
    assert len(burglary_and_john) / len(john_calls_true) == 1 / 46
    assert len(burglary_and_mary) / len(mary_calls_true) == 1 / 13


def test_prior_sample2():
    random.seed(128)
    all_obs = [prior_sample(sprinkler) for x in range(1000)]
    rain_true = [observation for observation in all_obs if observation['Rain']]
    sprinkler_true = [observation for observation in all_obs if observation['Sprinkler']]
    rain_and_cloudy = [observation for observation in rain_true if observation['Cloudy']]
    sprinkler_and_cloudy = [observation for observation in sprinkler_true if observation['Cloudy']]
    assert len(rain_true) / 1000 == 0.476
    assert len(sprinkler_true) / 1000 == 0.291
    assert len(rain_and_cloudy) / len(rain_true) == 376 / 476
    assert len(sprinkler_and_cloudy) / len(sprinkler_true) == 39 / 291


def test_rejection_sampling():
    random.seed(47)
    assert rejection_sampling(
        'Burglary', dict(JohnCalls=T, MaryCalls=T),
        burglary, 10000).show_approx() == 'False: 0.7, True: 0.3'
    assert rejection_sampling(
        'Burglary', dict(JohnCalls=T, MaryCalls=F),
        burglary, 10000).show_approx() == 'False: 1, True: 0'
    assert rejection_sampling(
        'Burglary', dict(JohnCalls=F, MaryCalls=T),
        burglary, 10000).show_approx() == 'False: 0.987, True: 0.0128'
    assert rejection_sampling(
        'Burglary', dict(JohnCalls=T),
        burglary, 10000).show_approx() == 'False: 0.982, True: 0.0183'
    assert rejection_sampling(
        'Burglary', dict(MaryCalls=T),
        burglary, 10000).show_approx() == 'False: 0.965, True: 0.0348'


def test_rejection_sampling2():
    random.seed(42)
    assert rejection_sampling(
        'Cloudy', dict(Rain=T, Sprinkler=T),
        sprinkler, 10000).show_approx() == 'False: 0.56, True: 0.44'
    assert rejection_sampling(
        'Cloudy', dict(Rain=T, Sprinkler=F),
        sprinkler, 10000).show_approx() == 'False: 0.119, True: 0.881'
    assert rejection_sampling(
        'Cloudy', dict(Rain=F, Sprinkler=T),
        sprinkler, 10000).show_approx() == 'False: 0.951, True: 0.049'
    assert rejection_sampling(
        'Cloudy', dict(Rain=T),
        sprinkler, 10000).show_approx() == 'False: 0.205, True: 0.795'
    assert rejection_sampling(
        'Cloudy', dict(Sprinkler=T),
        sprinkler, 10000).show_approx() == 'False: 0.835, True: 0.165'


def test_likelihood_weighting():
    random.seed(1017)
    assert likelihood_weighting(
        'Burglary', dict(JohnCalls=T, MaryCalls=T),
        burglary, 10000).show_approx() == 'False: 0.702, True: 0.298'
    assert likelihood_weighting(
        'Burglary', dict(JohnCalls=T, MaryCalls=F),
        burglary, 10000).show_approx() == 'False: 0.993, True: 0.00656'
    assert likelihood_weighting(
        'Burglary', dict(JohnCalls=F, MaryCalls=T),
        burglary, 10000).show_approx() == 'False: 0.996, True: 0.00363'
    assert likelihood_weighting(
        'Burglary', dict(JohnCalls=F, MaryCalls=F),
        burglary, 10000).show_approx() == 'False: 1, True: 0.000126'
    assert likelihood_weighting(
        'Burglary', dict(JohnCalls=T),
        burglary, 10000).show_approx() == 'False: 0.979, True: 0.0205'
    assert likelihood_weighting(
        'Burglary', dict(MaryCalls=T),
        burglary, 10000).show_approx() == 'False: 0.94, True: 0.0601'


def test_likelihood_weighting2():
    random.seed(42)
    assert likelihood_weighting(
        'Cloudy', dict(Rain=T, Sprinkler=T),
        sprinkler, 10000).show_approx() == 'False: 0.559, True: 0.441'
    assert likelihood_weighting(
        'Cloudy', dict(Rain=T, Sprinkler=F),
        sprinkler, 10000).show_approx() == 'False: 0.12, True: 0.88'
    assert likelihood_weighting(
        'Cloudy', dict(Rain=F, Sprinkler=T),
        sprinkler, 10000).show_approx() == 'False: 0.951, True: 0.0486'
    assert likelihood_weighting(
        'Cloudy', dict(Rain=T),
        sprinkler, 10000).show_approx() == 'False: 0.198, True: 0.802'
    assert likelihood_weighting(
        'Cloudy', dict(Sprinkler=T),
        sprinkler, 10000).show_approx() == 'False: 0.833, True: 0.167'


def test_forward_backward():
    umbrella_transition = [[0.7, 0.3], [0.3, 0.7]]
    umbrella_sensor = [[0.9, 0.2], [0.1, 0.8]]
    umbrellaHMM = HiddenMarkovModel(umbrella_transition, umbrella_sensor)

    umbrella_evidence = [T, T, F, T, T]
    assert rounder(forward_backward(umbrellaHMM, umbrella_evidence)) == [
        [0.8673, 0.1327], [0.8204, 0.1796], [0.3075, 0.6925], [0.8204, 0.1796], [0.8673, 0.1327]]

    umbrella_evidence = [T, F, T, F, T]
    assert rounder(forward_backward(umbrellaHMM, umbrella_evidence)) == [
        [0.7177, 0.2823], [0.2324, 0.7676], [0.6072, 0.3928], [0.2324, 0.7676], [0.7177, 0.2823]]

    # a sequence that is not a palindrome: the smoothed estimates come in time order
    # (checked against enumeration of the joint distribution)
    assert [round(p[0], 4) for p in forward_backward(umbrellaHMM, [T, T, F])] == [0.8619, 0.7992, 0.1907]


def test_forward_likelihood():
    # [Figure 14.2] the umbrella world, with the prior <0.5, 0.5> of Rain_0
    umbrellaHMM = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    assert forward_likelihood(umbrellaHMM, []) == pytest.approx(1)
    assert forward_likelihood(umbrellaHMM, [T]) == pytest.approx(0.55)
    # the unnormalized message after day 1 is <0.45, 0.1>, its prediction
    # <0.345, 0.205>, and the umbrella of day 2 weights it to <0.3105, 0.041>
    assert forward_likelihood(umbrellaHMM, [T, T]) == pytest.approx(0.3515)
    # the likelihoods of all the evidence sequences of a given length sum to 1, and
    # each is the sum over the hidden sequences of the joint probability
    for t in range(1, 5):
        sequences = list(itertools.product([T, F], repeat=t))
        assert sum(forward_likelihood(umbrellaHMM, ev) for ev in sequences) == pytest.approx(1)
    ev = [T, T, F, T]
    joint = 0
    for x in itertools.product([0, 1], repeat=len(ev) + 1):
        p = umbrellaHMM.prior[x[0]]
        for i, e in enumerate(ev):
            p *= umbrellaHMM.transition_model[x[i]][x[i + 1]] * umbrellaHMM.sensor_dist(e)[x[i + 1]]
        joint += p
    assert forward_likelihood(umbrellaHMM, ev) == pytest.approx(joint)


def test_viterbi():
    umbrella_transition = [[0.7, 0.3], [0.3, 0.7]]
    umbrella_sensor = [[0.9, 0.2], [0.1, 0.8]]
    umbrellaHMM = HiddenMarkovModel(umbrella_transition, umbrella_sensor)

    umbrella_evidence = [T, T, F, T, T]
    assert viterbi(umbrellaHMM, umbrella_evidence)[0] == [T, T, F, T, T]
    assert rounder(viterbi(umbrellaHMM, umbrella_evidence)[1]) == [0.8182, 0.5155, 0.1237, 0.0334, 0.0210]

    umbrella_evidence = [T, F, T, F, T]
    assert viterbi(umbrellaHMM, umbrella_evidence)[0] == [T, F, F, F, T]
    assert rounder(viterbi(umbrellaHMM, umbrella_evidence)[1]) == [0.8182, 0.1964, 0.0275, 0.0154, 0.0042]


def test_fixed_lag_smoothing():
    umbrella_evidence = [T, F, T, F, T]
    e_t = F
    t = 4
    umbrella_transition = [[0.7, 0.3], [0.3, 0.7]]
    umbrella_sensor = [[0.9, 0.2], [0.1, 0.8]]
    umbrellaHMM = HiddenMarkovModel(umbrella_transition, umbrella_sensor)

    d = 2
    assert rounder(fixed_lag_smoothing(e_t, umbrellaHMM, d, umbrella_evidence, t)) == [0.2259, 0.7741]
    d = 5
    assert fixed_lag_smoothing(e_t, umbrellaHMM, d, umbrella_evidence, t) is None

    umbrella_evidence = [T, T, F, T, T]
    # t = 4
    e_t = T

    d = 1
    assert rounder(fixed_lag_smoothing(e_t, umbrellaHMM, d, umbrella_evidence, t)) == [0.2839, 0.7161]


def test_particle_filtering():
    N = 10
    umbrella_evidence = T
    umbrella_transition = [[0.7, 0.3], [0.3, 0.7]]
    umbrella_sensor = [[0.9, 0.2], [0.1, 0.8]]
    umbrellaHMM = HiddenMarkovModel(umbrella_transition, umbrella_sensor)
    s = particle_filtering(umbrella_evidence, N, umbrellaHMM)
    assert len(s) == N
    assert all(state in 'AB' for state in s)
    # XXX 'A' and 'B' are really arbitrary names, but I'm letting it stand for now


def test_kalman_filter():
    # one-dimensional random walk (Section 15.4 example): x_{t+1} = x_t + noise,
    # z_t = x_t + noise. With prior N(0, 1), transition variance 2 and sensor
    # variance 1, a single observation z = 2.5 has the closed-form posterior
    # mean ((cov0 + Sigma_x) * z + Sigma_z * mean0) / (cov0 + Sigma_x + Sigma_z)
    # and variance (cov0 + Sigma_x) * Sigma_z / (cov0 + Sigma_x + Sigma_z)
    kf = KalmanFilter(transition_model=[[1]], sensor_model=[[1]],
                      transition_noise=[[2]], sensor_noise=[[1]])
    (mean, cov), = kalman_filter(kf, mean0=[0], cov0=[[1]], observations=[2.5])
    assert np.isclose(mean[0], 1.875)
    assert np.isclose(cov[0, 0], 0.75)
    # conditioning on the observation never increases the predicted uncertainty
    assert cov[0, 0] < 1 + 2

    # two-dimensional constant-velocity model: the state is [position, velocity]
    # and only the position is observed; from a sequence of steadily increasing
    # position measurements the filter should infer a positive velocity
    kf = KalmanFilter(transition_model=[[1, 1], [0, 1]], sensor_model=[[1, 0]],
                      transition_noise=[[0.01, 0], [0, 0.01]], sensor_noise=[[1]])
    estimates = kalman_filter(kf, mean0=[0, 0], cov0=[[1, 0], [0, 1]],
                              observations=[1, 2, 3, 4, 5])
    assert len(estimates) == 5
    final_mean, final_cov = estimates[-1]
    assert final_mean[1] > 0  # inferred velocity is positive
    assert final_cov.shape == (2, 2)


def test_kalman_filter_steady_state():
    # [Section 15.4] for the 1-D random walk with unit transition and sensor
    # variance the filtered variance converges to the fixed point of
    # s = (s + 1) / (s + 2), i.e. s^2 + s - 1 = 0, so s = (sqrt(5) - 1) / 2
    kf = KalmanFilter(transition_model=[[1]], sensor_model=[[1]],
                      transition_noise=[[1]], sensor_noise=[[1]])
    estimates = kalman_filter(kf, mean0=[0], cov0=[[1]], observations=[0.0] * 60)
    steady_state = (5 ** 0.5 - 1) / 2
    assert estimates[-1][1][0, 0] == pytest.approx(steady_state, abs=1e-6)


def test_baum_welch():
    def sequence_log_likelihood(hmm, obs):
        """Log probability of the observation sequence under hmm (scaled forward pass)."""
        A = np.array(hmm.transition_model)
        sensor = np.array(hmm.sensor_model)
        B = np.array([sensor[0] if e else sensor[1] for e in obs])
        alpha = np.array(hmm.prior) * B[0]
        ll = np.log(alpha.sum())
        alpha = alpha / alpha.sum()
        for t in range(1, len(obs)):
            alpha = B[t] * (alpha @ A)
            ll += np.log(alpha.sum())
            alpha = alpha / alpha.sum()
        return ll

    umbrella_transition = [[0.7, 0.3], [0.3, 0.7]]
    umbrella_sensor = [[0.9, 0.2], [0.1, 0.8]]
    umbrellaHMM = HiddenMarkovModel(umbrella_transition, umbrella_sensor)
    observations = [T, T, F, T, T, F, F, F, T, F, T, T]

    # Baum-Welch (EM) must never decrease the data log likelihood
    log_likelihoods = [sequence_log_likelihood(baum_welch(umbrellaHMM, observations, iterations=k), observations)
                       for k in (1, 2, 5, 10, 20)]
    assert all(later >= earlier - 1e-9 for earlier, later in zip(log_likelihoods, log_likelihoods[1:]))
    assert log_likelihoods[-1] >= sequence_log_likelihood(umbrellaHMM, observations) - 1e-9

    # the learned parameters are still valid probability distributions
    learned = baum_welch(umbrellaHMM, observations, iterations=20)
    assert np.allclose(np.sum(learned.transition_model, axis=1), 1)
    assert np.isclose(sum(learned.prior), 1)
    assert np.allclose(np.sum(learned.sensor_model, axis=0), 1)


def test_dynamic_bayes_net():
    # the umbrella world as a DBN: hidden Rain with a 0.7 self-transition, observed
    # through Umbrella with sensor probabilities 0.9 / 0.2
    umbrella_dbn = DynamicBayesNet(prior=[('Rain', '', 0.5)],
                                   transition=[('Rain', 'Rain_prev', {T: 0.7, F: 0.3})],
                                   sensors=[('Umbrella', 'Rain', {T: 0.9, F: 0.2})])

    # unrolling spans slices 0..steps with evidence variables at slices 1..steps
    assert umbrella_dbn.unroll(2).variables == ['Rain_0', 'Rain_1', 'Umbrella_1', 'Rain_2', 'Umbrella_2']

    # filtering by exact inference matches the canonical umbrella values, which in
    # turn agree with the HMM forward algorithm
    assert umbrella_dbn.filter([{'Umbrella': True}], 'Rain')[True] == pytest.approx(0.8182, abs=1e-4)
    assert umbrella_dbn.filter([{'Umbrella': True}, {'Umbrella': True}], 'Rain')[True] == pytest.approx(0.8834,
                                                                                                        abs=1e-4)

    umbrellaHMM = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    hmm_belief = forward(umbrellaHMM, umbrellaHMM.prior, True)
    assert umbrella_dbn.filter([{'Umbrella': True}], 'Rain')[True] == pytest.approx(hmm_belief[0])

    # over the book's umbrella evidence sequence [T, T, F, T, T], exact DBN
    # filtering agrees step for step with the HMM forward algorithm
    sequence = [T, T, F, T, T]
    fv = umbrellaHMM.prior
    for e in sequence:
        fv = forward(umbrellaHMM, fv, e)
    dbn_belief = umbrella_dbn.filter([{'Umbrella': e} for e in sequence], 'Rain')
    assert dbn_belief[True] == pytest.approx(fv[0])
    assert dbn_belief[True] == pytest.approx(0.8673, abs=1e-4)


def test_mcl_map_ray_cast_wide_map():
    # columns beyond the number of rows are still inside the map
    m = MCLmap([[0, 0, 0, 0]])
    assert m.ray_cast(1, (0, 0, 0)) == 4  # east
    assert m.ray_cast(3, (0, 3, 0)) == 4  # west
    assert m.ray_cast(0, (0, 2, 0)) == 1  # north


def test_monte_carlo_localization():
    # TODO: Add tests for random motion/inaccurate sensors
    random.seed('aima-python')
    m = MCLmap([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0],
                [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0],
                [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
                [0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0]])

    def P_motion_sample(kin_state, v, w):
        """Sample from possible kinematic states.
        Returns from a single element distribution (no uncertainty in motion)"""
        pos = kin_state[:2]
        orient = kin_state[2]

        # for simplicity the robot first rotates and then moves
        orient = (orient + w) % 4
        for _ in range(orient):
            v = (v[1], -v[0])
        pos = vector_add(pos, v)
        return pos + (orient,)

    def P_sensor(x, y):
        """Conditional probability for sensor reading"""
        # Need not be exact probability. Can use a scaled value.
        if x == y:
            return 0.8
        elif abs(x - y) <= 2:
            return 0.05
        else:
            return 0

    from aima.utils import print_table
    a = {'v': (0, 0), 'w': 0}
    z = (2, 4, 1, 6)
    S = monte_carlo_localization(a, z, 1000, P_motion_sample, P_sensor, m)
    grid = [[0] * 17 for _ in range(11)]
    for x, y, _ in S:
        if 0 <= x < 11 and 0 <= y < 17:
            grid[x][y] += 1
    print("GRID:")
    print_table(grid)

    a = {'v': (0, 1), 'w': 0}
    z = (2, 3, 5, 7)
    S = monte_carlo_localization(a, z, 1000, P_motion_sample, P_sensor, m, S)
    grid = [[0] * 17 for _ in range(11)]
    for x, y, _ in S:
        if 0 <= x < 11 and 0 <= y < 17:
            grid[x][y] += 1
    print("GRID:")
    print_table(grid)

    assert grid[6][7] > 700


def test_continuous_mcl():
    import math
    from aima.probability import ContinuousMCLmap

    # a 10 x 10 arena with a central 4x4..6x6 square obstacle (Fig 25.10 style)
    m = ContinuousMCLmap(10, 10, obstacles=[(4, 4, 6, 6)])

    # ray casting returns continuous distances, not grid steps
    assert m.ray_cast(0, (2.0, 2.0, 0.0)) == 8.0  # +x -> right wall
    assert m.ray_cast(1, (2.0, 2.0, 0.0)) == 8.0  # +y -> top wall
    assert m.ray_cast(2, (2.0, 2.0, 0.0)) == 2.0  # -x -> left wall
    assert m.ray_cast(3, (2.0, 2.0, 0.0)) == 2.0  # -y -> bottom wall
    assert m.ray_cast(0, (1.0, 5.0, 0.0)) == 3.0  # +x -> obstacle left edge at x=4
    assert m.in_free_space(2, 2) and not m.in_free_space(5, 5)

    # sample() always lands in free space
    random.seed('aima-python')
    for _ in range(100):
        x, y, _ = m.sample()
        assert m.in_free_space(x, y)

    # the particle filter localizes the robot on the continuous map
    true = (2.0, 2.0, 0.0)
    z = [m.ray_cast(s, true) for s in range(len(m.sensors))]

    def P_motion_sample(kin_state, v, w):
        """Near-static motion with small Gaussian jitter to keep diversity."""
        x, y, h = kin_state
        return (x + random.gauss(0, 0.1), y + random.gauss(0, 0.1),
                (h + random.gauss(0, 0.05)) % (2 * math.pi))

    def P_sensor(observed, expected):
        """Gaussian range-sensor likelihood (need not be normalized)."""
        if expected == math.inf:
            return 1e-6
        return math.exp(-((observed - expected) ** 2) / (2 * 0.5 ** 2)) + 1e-6

    random.seed('aima-python')
    a = {'v': 0, 'w': 0}
    N, S = 2000, None
    for _ in range(6):
        S = monte_carlo_localization(a, z, N, P_motion_sample, P_sensor, m, S)

    assert len(S) == N
    near = sum(1 for x, y, _ in S if math.hypot(x - 2, y - 2) < 1.5)
    assert near > N / 2  # most particles concentrate around the true pose


def test_gibbs_ask():
    # exact posterior P(Cloudy | Rain=True) = 0.8; seed + tolerance keep this
    # Monte Carlo test deterministic and independent of execution order
    random.seed('aima-python')
    p = gibbs_ask('Cloudy', dict(Rain=True), sprinkler, 2000)[True]
    assert abs(p - 0.8) < 0.05


# The following should probably go in .ipynb:

"""
# We can build up a probability distribution like this (p. 469):
>>> P = ProbDist()
>>> P['sunny'] = 0.7
>>> P['rain'] = 0.2
>>> P['cloudy'] = 0.08
>>> P['snow'] = 0.02

# and query it like this:  (Never mind this ELLIPSIS option
#                           added to make the doctest portable.)
>>> P['rain']               #doctest:+ELLIPSIS
0.2...

# A Joint Probability Distribution is dealt with like this [Figure 13.3]:
>>> P = JointProbDist(['Toothache', 'Cavity', 'Catch'])
>>> T, F = True, False
>>> P[T, T, T] = 0.108; P[T, T, F] = 0.012; P[F, T, T] = 0.072; P[F, T, F] = 0.008
>>> P[T, F, T] = 0.016; P[T, F, F] = 0.064; P[F, F, T] = 0.144; P[F, F, F] = 0.576

>>> P[T, T, T]
0.108

# Ask for P(Cavity|Toothache=T)
>>> PC = enumerate_joint_ask('Cavity', {'Toothache': T}, P)
>>> PC.show_approx()
'False: 0.4, True: 0.6'

>>> 0.6-epsilon < PC[T] < 0.6+epsilon
True

>>> 0.4-epsilon < PC[F] < 0.4+epsilon
True
"""


def test_discrete_bayes_net_inference():
    # a small multi-valued net; both exact-inference engines must agree with the
    # hand-computed posterior  P(Rain | Traffic=high)
    net = DiscreteBayesNet([
        ('Rain', '', ['none', 'light', 'heavy'], {(): [0.6, 0.3, 0.1]}),
        ('Traffic', 'Rain', ['low', 'high'],
         {('none',): [0.9, 0.1], ('light',): [0.6, 0.4], ('heavy',): [0.2, 0.8]}),
    ])
    expected = {'none': 0.06 / 0.26, 'light': 0.12 / 0.26, 'heavy': 0.08 / 0.26}
    for ask in (enumeration_ask, elimination_ask):
        q = ask('Rain', {'Traffic': 'high'}, net)
        for value, p in expected.items():
            assert abs(q[value] - p) < 1e-9


def test_read_bif():
    bif = """
    network n { }
    variable A { type discrete [ 2 ] { yes, no }; }
    variable B { type discrete [ 3 ] { lo, mid, hi }; }
    probability ( A ) { table 0.3, 0.7; }
    probability ( B | A ) {
      (yes) 0.2, 0.3, 0.5;
      (no)  0.1, 0.1, 0.8;
    }
    """
    net = read_bif(bif)
    assert set(net.variables) == {'A', 'B'}
    assert net.variable_values('B') == ['lo', 'mid', 'hi']
    assert net.variable_node('B').parents == ['A']
    assert net.variable_node('A').p('yes', {}) == 0.3
    assert net.variable_node('B').p('hi', {'A': 'no'}) == 0.8


def test_insurance_bayes_net():
    # the car-insurance ("Insurance") network loads from aima-data and supports
    # exact inference (AIMA 4e §16 case study, issue #1285)
    net = insurance()
    assert len(net.variables) == 27
    assert net.variable_values('Age') == ['Adolescent', 'Adult', 'Senior']
    age = elimination_ask('Age', {}, net)
    assert (round(age['Adolescent'], 3), round(age['Adult'], 3), round(age['Senior'], 3)) == (0.2, 0.6, 0.2)


if __name__ == '__main__':
    pytest.main()


def test_DTAgentProgram():
    # [Figure 13.1] the agent updates its belief state with its last action and the
    # percept, then takes the action of maximum expected utility

    class Umbrella:
        def __init__(self):
            self.history = []
            self.p_rain = 0.5

        def observe(self, action, percept):
            self.history.append((action, percept))
            self.p_rain = 0.9 if percept == 'cloudy' else 0.1

        def actions(self):
            return ['take', 'leave']

        def expected_outcome_utility(self, action):
            return 0.8 if action == 'take' else self.p_rain * 0 + (1 - self.p_rain) * 1

    belief = Umbrella()
    program = DTAgentProgram(belief)
    assert program('cloudy') == 'take'
    assert program('sunny') == 'leave'
    assert belief.history == [(None, 'cloudy'), ('take', 'sunny')]


def test_bayes_net():
    net = BayesNet([('Rain', '', 0.2), ('Sprinkler', 'Rain', {T: 0.01, F: 0.4}),
                    ('WetGrass', 'Sprinkler Rain', {(T, T): 0.99, (T, F): 0.9, (F, T): 0.8, (F, F): 0.0})])
    assert net.variables == ['Rain', 'Sprinkler', 'WetGrass']
    assert [n.variable for n in net.variable_node('Rain').children] == ['Sprinkler', 'WetGrass']
    assert net.variable_values('Rain') == [True, False]
    with pytest.raises(Exception):
        net.variable_node('Cloudy')
    with pytest.raises(AssertionError):
        net.add(('Mud', 'Cloudy', {T: 0.5, F: 0.1}))  # parents must come first
    # P(Rain | WetGrass) = 0.16038 / 0.44838 by hand
    assert enumeration_ask('Rain', {'WetGrass': T}, net)[T] == pytest.approx(0.16038 / 0.44838)


def test_continuous_bayes_node():
    # [Section 13.2.3] Cost depends linearly on Harvest, with an intercept set by Subsidy;
    # Buys depends on Cost through a soft threshold around mu
    cost = ContinuousBayesNode('Cost', 'Subsidy', 'Harvest',
                               {True: {'a': {'Harvest': -0.5}, 'b': 5, 'sigma': 1},
                                False: {'a': {'Harvest': -0.5}, 'b': 10, 'sigma': 1}}, 'c')
    assert cost.parents == ['Subsidy', 'Harvest']
    # the density peaks at the mean -0.5 * 2 + 5 = 4 and is 1 / sqrt(2 pi) there
    assert cost.continuous_p(4, {'Harvest': 2}, {'Subsidy': True}) == pytest.approx(1 / math.sqrt(2 * math.pi))
    assert cost.continuous_p(4, {'Harvest': 2}, {'Subsidy': False}) < 1e-5
    grid = [c / 100 for c in range(-200, 1200)]
    assert sum(cost.continuous_p(c, {'Harvest': 2}, {'Subsidy': True}) for c in grid) / 100 == pytest.approx(1, abs=1e-3)
    buys = ContinuousBayesNode('Buys', '', 'Cost', {(): {'mu': 6, 'sigma': 1}}, 'd')
    assert buys.continuous_p(True, {'Cost': 6}, {}) == pytest.approx(0.5)
    assert buys.continuous_p(True, {'Cost': 3}, {}) > 0.9 > 0.1 > buys.continuous_p(True, {'Cost': 9}, {})
    assert buys.continuous_p(True, {'Cost': 7}, {}) + buys.continuous_p(False, {'Cost': 7}, {}) == pytest.approx(1)


class OilNetwork(DecisionNetwork):
    """Drill (+10 with oil, -10 without) or pass (0); P(oil) = 0.5, and a survey reports
    oil with probability `hit` if there is oil and `false_alarm` if there is none."""

    def __init__(self, hit=0.9, false_alarm=0.2):
        super().__init__('Drill', enumeration_ask, ['drill', 'pass'],
                         lambda action, state: (10 if state['Oil'] else -10) if action == 'drill' else 0, ['Oil'],
                         [('Oil', '', 0.5), ('Survey', 'Oil', {T: hit, F: false_alarm})])


def test_decision_network():
    net = OilNetwork()
    # without evidence both actions are worth 0, and max keeps the first
    assert net.get_expected_utility('drill') == pytest.approx(0) and net.get_expected_utility('pass') == 0
    assert net.best_action() == 'drill'
    # P(oil | survey) = 0.45 / 0.55 and P(oil | no survey) = 0.05 / 0.45
    assert net.get_expected_utility('drill', {'Survey': T}) == pytest.approx(10 * 0.35 / 0.55)
    assert net.get_expected_utility('drill', {'Survey': F}) == pytest.approx(-10 * 0.35 / 0.45)
    assert net.best_action({'Survey': T}) == 'drill' and net.best_action({'Survey': F}) == 'pass'
    assert net.meu({'Survey': F}) == 0
    with pytest.raises(NotImplementedError):
        DecisionNetwork('Drill', None).get_utility('drill', {'Oil': T})


def test_decision_network_with_an_action_that_affects_a_chance_node():
    # [Section 16.5.2] the action is set as evidence, and the posterior of the parents of the
    # utility node depends on it: P(recover) = 0.3 * 0.8 + 0.7 * 0.95 = 0.905 if treated
    # (at a cost of 10) and 0.3 * 0.3 + 0.7 * 0.99 = 0.783 if not
    def recover_cpt(treat_ill, treat_well, wait_ill, wait_well):
        return {('treat', T): [treat_ill, 1 - treat_ill], ('treat', F): [treat_well, 1 - treat_well],
                ('wait', T): [wait_ill, 1 - wait_ill], ('wait', F): [wait_well, 1 - wait_well]}

    for infer in (enumeration_ask, elimination_ask):
        net = DecisionNetwork('Treat', infer, ['treat', 'wait'],
                              lambda action, state: 100 * state['Recover'] - (10 if action == 'treat' else 0),
                              ['Recover'],
                              [('Ill', '', 0.3), ('Recover', 'Treat Ill', [T, F], recover_cpt(0.8, 0.95, 0.3, 0.99))])
        assert net.variable_values('Treat') == ['treat', 'wait'] and net.variable_values('Ill') == [T, F]
        assert net.get_expected_utility('treat') == pytest.approx(80.5)
        assert net.get_expected_utility('wait') == pytest.approx(78.3)
        assert net.best_action() == 'treat' and net.meu() == pytest.approx(80.5)
        # once the patient is known to be well, treating is not worth its cost
        assert net.get_expected_utility('treat', {'Ill': F}) == pytest.approx(85)
        assert net.best_action({'Ill': F}) == 'wait'


def test_information_gathering_agent():
    # [Figure 16.9] knowing whether there is oil is worth 0.5 * 10 + 0.5 * 0 - 0 = 5, the
    # survey 0.55 * 10 * 0.35 / 0.55 + 0.45 * 0 - 0 = 3.5

    class Prospector(InformationGatheringAgent):
        costs = {'Oil': 4, 'Survey': 2}

        def integrate_percept(self, percept):
            return percept

        def cost(self, var):
            return self.costs[var.variable]

        def request(self, variable):
            return 'ask ' + variable.variable

    agent = Prospector(OilNetwork(), enumeration_ask)
    assert agent.vpi(agent.variables[0]) == pytest.approx(5)
    assert agent.vpi(agent.variables[1]) == pytest.approx(3.5)
    assert agent.vpi_cost_ratio(agent.variables) == pytest.approx([1.25, 1.75])
    # the observation of best value/cost ratio is requested while it is worth its cost
    assert agent.execute({}) == 'ask Survey'
    Prospector.costs = {'Oil': 8, 'Survey': 6}
    assert agent.execute({}) == 'drill'
    # after the survey, the oil is still worth knowing; once it is known, nothing is
    Prospector.costs = {'Oil': 1, 'Survey': 1}
    assert agent.execute({'Survey': F}) == 'ask Oil'
    assert agent.execute({'Oil': T}) == 'drill' and agent.vpi(agent.variables[0]) == 0
    assert agent.vpi(agent.variables[1]) == pytest.approx(0)


def test_hmm_smoothing_and_viterbi_on_asymmetric_model():
    # transition_model[i][j] = P(X_t+1 = j | X_t = i) with rows that differ, so a
    # transposed transition model gives different numbers
    import itertools
    T, O, prior = [[0.9, 0.1], [0.3, 0.7]], [[0.8, 0.25], [0.2, 0.75]], [0.6, 0.4]
    hmm = HiddenMarkovModel(T, O, prior)
    ev = [True, False, False, True]

    def joint(xs):
        p = prior[xs[0]]
        for a, b in zip(xs, xs[1:]):
            p *= T[a][b]
        for e, x in zip(ev, xs[1:]):
            p *= O[0 if e else 1][x]
        return p

    paths = list(itertools.product([0, 1], repeat=len(ev) + 1))
    z = sum(joint(x) for x in paths)
    smoothed = [[sum(joint(x) for x in paths if x[k] == s) / z for s in (0, 1)] for k in range(len(ev) + 1)]
    assert np.allclose(forward_backward(hmm, ev), smoothed[1:])
    assert np.allclose(fixed_lag_smoothing(ev[-1], hmm, 2, ev, 4), smoothed[2])
    best = max(paths, key=joint)
    assert viterbi(hmm, ev)[0] == [s == 0 for s in best[1:]]
    ev = [True, False, False, False, True]
    paths = list(itertools.product([0, 1], repeat=len(ev) + 1))
    best = max(paths, key=joint)
    assert viterbi(hmm, ev)[0] == [s == 0 for s in best[1:]]


# Edge cases

def test_prob_dist_single_value_and_unnormalized():
    P = ProbDist('X', {'only': 3})
    assert P['only'] == 1 and P['missing'] == 0
    with pytest.raises(ValueError, match='sum to 0'):
        ProbDist('Y', {'a': 0, 'b': 0})


def test_enumerate_joint_ask_with_certain_evidence():
    P = JointProbDist(['X', 'Y'])
    P[T, T], P[T, F], P[F, T], P[F, F] = 0.5, 0.0, 0.0, 0.5
    assert enumerate_joint_ask('X', dict(Y=T), P)[T] == 1


def test_exact_inference_with_zero_and_one_probabilities():
    net = BayesNet([('A', '', 1.0), ('B', 'A', {T: 0.0, F: 1.0})])
    for ask in (enumeration_ask, elimination_ask):
        assert ask('B', {}, net)[T] == 0
        assert ask('A', {'B': F}, net)[T] == 1


def test_single_variable_network():
    net = BayesNet([('A', '', 0.3)])
    assert math_isclose(enumeration_ask('A', {}, net)[T], 0.3)
    assert math_isclose(elimination_ask('A', {}, net)[T], 0.3)
    random.seed(1)
    assert 0.2 < rejection_sampling('A', {}, net, 2000)[T] < 0.4
    assert 0.2 < likelihood_weighting('A', {}, net, 2000)[T] < 0.4


def math_isclose(a, b):
    return abs(a - b) < 1e-12


def test_forward_backward_on_empty_and_single_evidence():
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    # sv holds the estimates for the steps 1..t, so no evidence gives no estimate
    assert forward_backward(hmm, []) == []
    smoothed = forward_backward(hmm, [T])
    assert len(smoothed) == 1 and np.allclose(smoothed[0], forward(hmm, [0.5, 0.5], T))
    path, probabilities = viterbi(hmm, [T])
    assert path == [T] and len(probabilities) == 1


def test_fixed_lag_smoothing_without_enough_evidence():
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    assert fixed_lag_smoothing(T, hmm, 2, [T, T], 2) is None


def test_hmm_with_many_states_and_symbols():
    # three states and a dict sensor model: viterbi agrees with enumerating the paths
    import itertools
    T3 = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]]
    O3 = {'a': [0.7, 0.2, 0.1], 'b': [0.2, 0.5, 0.3], 'c': [0.1, 0.3, 0.6]}
    hmm = HiddenMarkovModel(T3, O3, states=['x', 'y', 'z'])
    assert hmm.prior == [1 / 3] * 3
    ev = ['a', 'c', 'b', 'c']

    def joint(path):
        p, previous = None, None
        for s, e in zip(path, ev):
            step = sum(hmm.prior[i] * T3[i][s] for i in range(3)) if previous is None else T3[previous][s]
            p = (p or 1.0) * step * O3[e][s]
            previous = s
        return p

    best = max(itertools.product(range(3), repeat=len(ev)), key=joint)
    path, probabilities = viterbi(hmm, ev)
    assert path == [hmm.states[i] for i in best]
    p_e1 = sum(sum(hmm.prior[i] * T3[i][j] for i in range(3)) * O3['a'][j] for j in range(3))
    assert np.isclose(probabilities[-1] * p_e1, joint(best))
    smoothed = forward_backward(hmm, ev)
    assert len(smoothed) == 4 and all(np.isclose(sum(s), 1) for s in smoothed)


def test_hmm_sample_and_mixture():
    hmm = HiddenMarkovModel([[0, 1], [1, 0]], {'x': [1, 0], 'y': [0, 1]}, prior=[1, 0], states=['A', 'B'])
    states, evidence = hmm_sample(hmm, 4, random.Random(0))
    assert states == ['B', 'A', 'B', 'A'] and evidence == ['y', 'x', 'y', 'x']
    other = HiddenMarkovModel([[1.0]], {'z': [1.0]}, states=['C'])
    mix = hmm_mixture([hmm, other], [0.25, 0.75])
    assert mix.states == [(0, 'A'), (0, 'B'), (1, 'C')]
    assert np.allclose(mix.prior, [0.25, 0, 0.75])
    assert np.allclose(mix.transition_model, [[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    assert list(mix.sensor_dist('z')) == [0, 0, 1]
    # the filtered mass of each block is the posterior of its model
    f = forward(mix, mix.prior, 'y')
    assert np.isclose(f[1], 1)


def test_maze_hmm():
    maze = ["#####", "#...#", "#.#.#", "#####"]
    walk = maze_hmm(maze, 0.1)
    assert walk.states == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3)]
    assert np.allclose(np.sum(walk.transition_model, axis=1), 1)
    assert np.isclose(walk.transition_model[1][0], 0.5)  # (1, 2) has two neighbours
    # (2, 1) has walls south, west and east: that reading is right on all four bits there
    assert np.isclose(walk.sensor_dist((False, True, True, True))[3], 0.9 ** 4)
    assert np.allclose(sum(walk.sensor_model.values()), 1)
    southeast = maze_hmm(maze, 0.1, 'southeast', 1.0)
    assert np.isclose(southeast.transition_model[0][1] + southeast.transition_model[0][3], 1)
    assert np.isclose(southeast.transition_model[1][2], 1)  # only east is south or east of (1, 2)
    bump = maze_hmm(maze, 0.1, 'bump')
    i = bump.states.index(((1, 2), 'E'))
    assert bump.transition_model[i][bump.states.index(((1, 3), 'E'))] == 1
    i = bump.states.index(((1, 3), 'E'))  # blocked: west or south at random
    assert np.isclose(bump.transition_model[i][bump.states.index(((2, 3), 'S'))], 0.5)


def test_probabilistic_wumpus_agent_danger():
    # breezes in [1,2] and [2,1]: the pit probabilities of Section 13.6, 0.31 and 0.86
    agent = ProbabilisticWumpusAgent(4)
    from aima.logic import breeze, stench, wumpus
    agent.belief = {pit(1, 1): False, wumpus(1, 1): False, breeze(1, 1): False, stench(1, 1): False}
    for s in [(1, 2), (2, 1)]:
        agent.belief.update({pit(*s): False, wumpus(*s): False, breeze(*s): True, stench(*s): False})
    danger = agent.danger()
    assert round(danger[1, 3], 2) == 0.31 and round(danger[2, 2], 2) == 0.86
    assert agent.choose_risk([(2, 2), (3, 1)]) == (3, 1)


def test_monte_carlo_localization_without_samples_with_one_and_when_lost():
    m = MCLmap([[0, 0, 0], [0, 1, 0]])
    a = {'v': (0, 0), 'w': 0}

    def stay(kin_state, v, w):
        return kin_state

    def exact(x, y):
        return 1.0 if x == y else 0.0

    assert monte_carlo_localization(a, (1,), 0, stay, exact, m) == []
    # a single sample that agrees with the reading is kept
    s = (0, 0, 0)
    assert monte_carlo_localization(a, (m.ray_cast(0, s),), 1, stay, exact, m, [s]) == [s]
    # no sample agrees, every weight is 0: the samples are drawn again from the free cells
    random.seed(3)
    S = monte_carlo_localization(a, (99,), 5, stay, exact, m, [s] * 5)
    assert len(S) == 5 and all(p[:2] in m.empty and p[2] in range(4) for p in S)


def test_inference_with_evidence_on_the_query_variable():
    # e fixes X, so e extended with any other value of X is contradictory: all the
    # probability goes to the observed value
    P = JointProbDist(['X', 'Y'])
    P[0, 0] = 0.25
    P[0, 1] = 0.5
    P[1, 1] = P[2, 1] = 0.125
    assert enumerate_joint_ask('X', dict(X=1, Y=1), P).prob == {0: 0, 1: 1, 2: 0}
    e = dict(Burglary=T, JohnCalls=T)
    for ask in (enumeration_ask, elimination_ask):
        assert ask('Burglary', e, burglary).prob == {T: 1, F: 0}
    random.seed(5)
    for ask in (rejection_sampling, likelihood_weighting):
        assert ask('Burglary', dict(Burglary=F), burglary, 200).prob == {T: 0, F: 1}
    assert gibbs_ask('Burglary', e, burglary, 50).prob == {T: 1, F: 0}
    # with every variable observed there is nothing to sample, and the state is counted as it is
    everything = dict(Burglary=T, Earthquake=F, Alarm=T, JohnCalls=T, MaryCalls=F)
    assert gibbs_ask('Burglary', everything, burglary, 10).prob == {T: 1, F: 0}


def test_enumerate_joint_ask_on_a_single_variable():
    P = JointProbDist(['X'])
    P[(0,)], P[(1,)] = 0.3, 0.7
    assert enumerate_joint_ask('X', {}, P).prob == {0: 0.3, 1: 0.7}


def test_sampling_with_certain_and_impossible_events():
    net = BayesNet([('A', '', 1.0), ('B', 'A', {T: 0.0, F: 1.0})])
    random.seed(3)
    assert all(prior_sample(net) == {'A': T, 'B': F} for _ in range(50))
    assert prior_sample(BayesNet([('A', '', 0.3)])).keys() == {'A'}
    # every sample is inconsistent with B = True, which has probability 0: there is
    # nothing to normalize, and the failure says so
    with pytest.raises(ValueError, match='inconsistent with the evidence'):
        rejection_sampling('A', {'B': T}, net, 50)
    with pytest.raises(ValueError, match='weight 0'):
        likelihood_weighting('A', {'B': T}, net, 50)
    # Gibbs sampling leaves a random initial state of probability 0, and then B is
    # always False
    random.seed(4)
    assert gibbs_ask('B', {}, net, 200)[F] > 0.95
    random.seed(6)
    assert 0.2 < gibbs_ask('A', {}, BayesNet([('A', '', 0.3)]), 1000)[T] < 0.4


def test_bayes_net_without_nodes():
    net = BayesNet()
    assert net.variables == [] and prior_sample(net) == {}


def test_continuous_bayes_node_without_parents_and_with_an_unknown_parent_value():
    node = ContinuousBayesNode('X', '', '', {(): {'a': {}, 'b': 2, 'sigma': 1}}, 'c')
    assert node.continuous_p(2, {}, {}) == pytest.approx(1 / math.sqrt(2 * math.pi))
    cost = ContinuousBayesNode('Cost', 'Subsidy', 'Harvest', {True: {'a': {'Harvest': -0.5}, 'b': 5, 'sigma': 1}}, 'c')
    with pytest.raises(KeyError):
        cost.continuous_p(4, {'Harvest': 2}, {'Subsidy': False})


def test_read_bif_on_empty_input_an_undeclared_variable_and_one_variable():
    assert read_bif('').variables == []
    with pytest.raises(ValueError):
        read_bif('probability ( A ) { table 0.3, 0.7; }')
    net = read_bif('variable A { type discrete [ 2 ] { yes, no }; } probability ( A ) { table 0.3, 0.7; }')
    assert net.variables == ['A'] and enumeration_ask('A', {}, net).prob == pytest.approx({'yes': 0.3, 'no': 0.7})


def test_hmm_algorithms_with_a_certain_sensor_and_ties():
    # the umbrella is seen exactly when it rains: smoothing is certain
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[1.0, 0.0], [0.0, 1.0]])
    assert forward_backward(hmm, [T, F, T]) == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    assert viterbi(hmm, [T, F])[0] == [T, F]
    # every path is as likely as any other: np.argmax keeps the first state
    uniform = HiddenMarkovModel([[0.5, 0.5], [0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]])
    assert viterbi(uniform, [T, T, F])[0] == [T, T, T]
    assert viterbi(uniform, []) == ([], [])


def test_fixed_lag_smoothing_with_no_lag():
    # with d = 0 the smoothed estimate of X_t is the filtered one
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    ev = [T, T, F]
    f = hmm.prior
    for e in ev:
        f = forward(hmm, f, e)
    assert np.allclose(fixed_lag_smoothing(ev[-1], hmm, 0, ev, 3), f)


def test_particle_filtering_with_one_particle_and_impossible_evidence():
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    random.seed(8)
    assert particle_filtering(T, 1, hmm) in (['A'], ['B'])
    # no state can produce the evidence: the propagated particles are kept (this used
    # to raise ZeroDivisionError)
    never = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.0, 0.0], [1.0, 1.0]])
    particles = particle_filtering(T, 20, never)
    assert len(particles) == 20 and set(particles) <= {'A', 'B'}


def test_kalman_filter_without_observations_and_with_a_perfect_sensor():
    kf = KalmanFilter(1, 1, 1, 1)
    assert kalman_filter(kf, mean0=[0], cov0=[[1]], observations=[]) == []
    # a sensor without noise: the estimate is the observation, with no variance left
    perfect = KalmanFilter(1, 1, 1, 0)
    (mean, cov), = kalman_filter(perfect, mean0=[0], cov0=[[1]], observations=[2.5])
    assert np.allclose(mean, [2.5]) and np.allclose(cov, [[0]])


def test_dynamic_bayes_net_unrolled_zero_steps_and_with_one_variable():
    dbn = DynamicBayesNet(prior=[('Rain', '', 0.5)], transition=[('Rain', 'Rain_prev', {T: 0.7, F: 0.3})],
                          sensors=[('Umbrella', 'Rain', {T: 0.9, F: 0.2})])
    assert dbn.unroll(0).variables == ['Rain_0']
    assert dbn.filter([], 'Rain')[T] == pytest.approx(0.5)
    # a single state variable and no sensor: filtering is prediction
    alone = DynamicBayesNet(prior=[('Rain', '', 1.0)], transition=[('Rain', 'Rain_prev', {T: 0.7, F: 0.3})],
                            sensors=[])
    assert alone.unroll(1).variables == ['Rain_0', 'Rain_1']
    assert alone.filter([{}], 'Rain')[T] == pytest.approx(0.7)


def test_baum_welch_without_observations_with_one_and_without_iterations():
    hmm = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    for learned in (baum_welch(hmm, [], iterations=3), baum_welch(hmm, [T, F], iterations=0)):
        assert learned.transition_model == [[0.7, 0.3], [0.3, 0.7]]
        assert learned.sensor_model == [[0.9, 0.2], [0.1, 0.8]] and learned.prior == [0.5, 0.5]
    # one observation: no transition to count, so the transition model is kept (it was NaN)
    learned = baum_welch(hmm, [T], iterations=3)
    assert learned.transition_model == [[0.7, 0.3], [0.3, 0.7]]
    assert learned.sensor_model == [[1.0, 1.0], [0.0, 0.0]]


def test_DTAgentProgram_with_one_action_and_ties():
    class Belief:
        def __init__(self, utilities):
            self.utilities = utilities

        def observe(self, action, percept):
            pass

        def actions(self):
            return list(self.utilities)

        def expected_outcome_utility(self, action):
            return self.utilities[action]

    assert DTAgentProgram(Belief({'wait': -1}))('rain') == 'wait'
    # two actions of the same expected utility: max keeps the first
    assert DTAgentProgram(Belief({'take': 1, 'leave': 1}))('rain') == 'take'


def test_decision_network_with_one_outcome_and_ties():
    net = OilNetwork()
    # a certain outcome: the expected utility is its utility
    assert net.get_expected_utility('drill', {'Oil': F}) == -10
    # drilling without information is worth 0, as much as passing: the first action is kept
    assert net.get_expected_utility('drill', {}) == pytest.approx(0) == net.get_expected_utility('pass', {})
    assert net.best_action({}) == 'drill'


def test_information_gathering_agent_without_variables_and_with_ties():
    class Prospector(InformationGatheringAgent):
        def integrate_percept(self, percept):
            return percept

        def cost(self, var):
            return 1

        def request(self, variable):
            return 'ask ' + variable.variable

    # nothing to observe: the best action
    empty = DecisionNetwork('Drill', enumeration_ask, ['drill', 'pass'], lambda action, state: 0)
    assert Prospector(empty, enumeration_ask).execute({}) == 'drill'
    # a perfect survey is worth as much as the oil itself: the first is requested
    agent = Prospector(OilNetwork(hit=1, false_alarm=0), enumeration_ask)
    assert agent.vpi_cost_ratio(agent.variables) == [5, 5]
    assert agent.execute({}) == 'ask Oil'

