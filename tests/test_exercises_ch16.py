"""Tests for the exercises of chapter 16 (Making Simple Decisions)."""
import itertools
import math
import random

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from aima.making_simple_decisions import DecisionNetwork
from aima.probability import BayesNet, enumerate_all, enumeration_ask

T, F = True, False


def candy(p_straw, p_round_straw, p_red_straw, p_round_anch, p_red_anch):
    net = BayesNet([('Strawberry', '', p_straw), ('Round', 'Strawberry', {T: p_round_straw, F: p_round_anch}),
                    ('Red', 'Strawberry', {T: p_red_straw, F: p_red_anch})])
    red = enumeration_ask('Red', {}, net)[T]
    assert math.isclose(red, p_straw * p_red_straw + (1 - p_straw) * p_red_anch)
    s = p_straw * p_round_straw * p_red_straw
    a = (1 - p_straw) * p_round_anch * p_red_anch
    assert math.isclose(enumeration_ask('Strawberry', {'Round': T, 'Red': T}, net)[T], s / (s + a))
    return net


def test_ch16_ex6():
    # 16-Making-Simple-Decisions/ex_6
    net = candy(0.75, 0.7, 0.7, 0.1, 0.1)
    # as in the community answer
    assert math.isclose(enumeration_ask('Red', {}, net)[T], 0.55)
    assert math.isclose(enumeration_ask('Red', {'Round': T}, net)[T], 0.37 / 0.55)
    assert math.isclose(enumeration_ask('Strawberry', {'Round': T, 'Red': T}, net)[T], 0.3675 / 0.37)
    assert round(0.3675 / 0.37, 3) == 0.993
    # the wrapped candies are worth, on average, what the unopened box is worth
    straw_red, straw_brown = (enumeration_ask('Strawberry', {'Red': r}, net)[T] for r in (T, F))
    assert math.isclose(straw_red, 0.525 / 0.55) and math.isclose(straw_brown, 0.5)
    assert math.isclose(0.55 * straw_red + 0.45 * straw_brown, 0.75)


def test_ch16_ex7():
    # 16-Making-Simple-Decisions/ex_7
    candy(0.7, 0.8, 0.8, 0.1, 0.1)
    # as in the community answer
    net = BayesNet([('Strawberry', '', 0.7), ('Round', 'Strawberry', {T: 0.8, F: 0.1}),
                    ('Red', 'Strawberry', {T: 0.8, F: 0.1})])
    red = enumeration_ask('Red', {}, net)[T]
    assert math.isclose(red, 0.59)
    assert math.isclose(enumeration_ask('Strawberry', {'Round': T, 'Red': T}, net)[T], 0.448 / 0.451)
    assert round(0.448 / 0.451, 4) == 0.9933
    # a wrapped candy has the same expected value as the unopened box, for any s and a
    s_value, a_value = 3.0, -1.0
    straw_red = enumeration_ask('Strawberry', {'Red': T}, net)[T]
    straw_brown = enumeration_ask('Strawberry', {'Red': F}, net)[T]
    assert math.isclose(straw_red, 0.56 / 0.59) and math.isclose(straw_brown, 0.14 / 0.41)
    wrapped = (red * (straw_red * s_value + (1 - straw_red) * a_value)
               + (1 - red) * (straw_brown * s_value + (1 - straw_brown) * a_value))
    assert math.isclose(wrapped, 0.7 * s_value + 0.3 * a_value)


class ChanceDecisionNetwork(DecisionNetwork):
    """A decision network whose chance nodes do not depend on the action: the
    expected utility of an action sums the utility over the worlds of the chance
    variables, weighted by their posterior given the evidence."""

    def __init__(self, actions, specs, utility):
        super().__init__(None, enumeration_ask)
        for spec in specs:
            self.add(spec)
        self.actions, self.utility = actions, utility

    def worlds(self, evidence):
        hidden = [v for v in self.variables if v not in evidence]
        for values in itertools.product((T, F), repeat=len(hidden)):
            world = dict(evidence, **dict(zip(hidden, values)))
            yield world, enumerate_all(self.variables, world, self)

    def get_utility(self, action, state):
        return self.utility(action, state)

    def get_expected_utility(self, action, evidence):
        worlds = list(self.worlds(evidence))
        z = sum(p for _, p in worlds)
        return sum(p * self.get_utility(action, w) for w, p in worlds) / z

    def best_action(self, evidence=None):
        return max(self.actions, key=lambda a: self.get_expected_utility(a, evidence or {}))

    def meu(self, evidence):
        return max(self.get_expected_utility(a, evidence) for a in self.actions)

    def vpi(self, observed, evidence=None):
        """Value of observing the variables in `observed` (a set) given the evidence."""
        evidence = evidence or {}
        if not observed:
            return 0.0
        total, value = 0.0, 0.0
        for values in itertools.product((T, F), repeat=len(observed)):
            e = dict(evidence, **dict(zip(sorted(observed), values)))
            p = enumerate_all(self.variables, e, self)
            if p > 0:
                total += p
                value += p * self.meu(e)
        return value / total - self.meu(evidence)


def textbook():
    """Buy the book or not; M (mastery) and P (pass) depend on B, so the decision is
    entered as evidence on a root node B."""
    net = BayesNet([('B', '', 0.5), ('M', 'B', {T: 0.9, F: 0.7}),
                    ('P', 'B M', {(T, T): 0.9, (T, F): 0.5, (F, T): 0.8, (F, F): 0.3})])

    def eu(buy):
        passing = enumeration_ask('P', {'B': buy}, net)[T]
        return 2000 * passing - (100 if buy else 0)

    return net, eu


def test_ch16_ex20():
    # 16-Making-Simple-Decisions/ex_20
    net = ChanceDecisionNetwork(['drill', 'pass'], [('Oil', '', 0.4), ('Survey', 'Oil', {T: 0.9, F: 0.2})],
                                lambda a, w: (30 if w['Oil'] else -20) if a == 'drill' else 0)
    eus = {a: net.get_expected_utility(a, {}) for a in net.actions}
    assert net.best_action() == max(eus, key=eus.get)
    for var in net.variables:
        assert net.vpi({var}) >= -1e-12
    # as in the community answer
    assert math.isclose(eus['drill'], 0, abs_tol=1e-12) and eus['pass'] == 0
    assert math.isclose(net.vpi({'Survey'}), 8.4) and math.isclose(net.vpi({'Oil'}), 12)
    assert net.best_action({'Survey': T}) == 'drill' and net.best_action({'Survey': F}) == 'pass'
    assert math.isclose(enumeration_ask('Oil', {'Survey': T}, net)[T], 0.75)


def test_ch16_ex21():
    # 16-Making-Simple-Decisions/ex_21
    net, eu = textbook()
    buy = -100 + 2000 * (0.9 * 0.9 + 0.1 * 0.5)
    no_buy = 2000 * (0.7 * 0.8 + 0.3 * 0.3)
    assert math.isclose(eu(True), buy) and math.isclose(eu(False), no_buy)
    assert max((True, False), key=eu) is True
    # as in the community answer
    assert math.isclose(eu(True), 1620) and math.isclose(eu(False), 1300)
    assert math.isclose(enumeration_ask('P', {'B': T}, net)[T], 0.86)
    assert math.isclose(enumeration_ask('P', {'B': F}, net)[T], 0.65)


def airport(noise_weight=1.0, noise_scale=1.0):
    sites = ['North', 'East', 'West']
    cost = {'North': 20, 'East': 70, 'West': 60}
    noise = {'North': 40, 'East': 10, 'West': 25}
    deaths = {'North': 5, 'East': 8, 'West': 6}

    def outcome(site, w):
        """The outcome nodes: frugality, quietness and safety of the site."""
        return (-(cost[site] + (30 if w['Construction'] else 0) + (20 if w['Litigation'] else 0)),
                -noise_scale * noise[site] * (2 if w['AirTraffic'] else 1),
                -deaths[site] * (2 if w['AirTraffic'] else 1))

    def outcome_utility(site, w):
        frugality, quietness, safety = outcome(site, w)
        return frugality + noise_weight * quietness + safety

    specs = [('AirTraffic', '', 0.6), ('Litigation', '', 0.3), ('Construction', '', 0.2)]
    return ChanceDecisionNetwork(sites, specs, outcome_utility), outcome, specs, sites


# The model of the community answer of exercise 16.22: AirTraffic in {100, 200, 300}
# thousand flights, P(Litigation = major) = 0.3, P(Construction = difficult) = 0.2,
# P(Deaths = 150 | site, traffic) = r[site] * traffic / 100, Noise = n[site] * traffic / 100
# (thousand residents), U = -(Cost + 10 Deaths + 10 Noise) in millions of dollars.
ANSWER_SITES = ['S1', 'S2', 'S3']


def airport_answer(traffic=None, p_litigation=0.3, p_construction=0.2, noise_weight=10, noise_scale=1.0,
                   p_deaths=None):
    """Return the action-utility table U(site, traffic, litigation, construction), with the
    Deaths node summed out, and the joint distribution of the three chance nodes."""
    traffic = traffic or {100: 0.3, 200: 0.5, 300: 0.2}
    base, litigation, construction = ({'S1': 1800, 'S2': 2300, 'S3': 2600}, {'S1': 600, 'S2': 300, 'S3': 100},
                                      {'S1': 200, 'S2': 300, 'S3': 1000})
    r, n = {'S1': 0.04, 'S2': 0.05, 'S3': 0.06}, {'S1': 30, 'S2': 8, 'S3': 1}
    p_deaths = p_deaths or {}

    def utility(site, t, lit, con):
        deaths = 150 * p_deaths.get((site, t), r[site] * t / 100)
        noise = noise_scale * n[site] * t / 100
        return -(base[site] + litigation[site] * lit + construction[site] * con + 10 * deaths + noise_weight * noise)

    worlds = [((t, lit, con), pt * (p_litigation if lit else 1 - p_litigation)
               * (p_construction if con else 1 - p_construction))
              for t, pt in traffic.items() for lit in (T, F) for con in (T, F)]
    return utility, worlds


def answer_eu(utility, worlds, site, given=lambda w: True):
    weighted = [(w, p) for w, p in worlds if given(w)]
    return sum(p * utility(site, *w) for w, p in weighted) / sum(p for _, p in weighted)


def answer_meu(utility, worlds, given=lambda w: True):
    return max(answer_eu(utility, worlds, s, given) for s in ANSWER_SITES)


def answer_vpi(utility, worlds, index):
    """VPI of the chance node at position index (0 traffic, 1 litigation, 2 construction)."""
    value = 0.0
    for x in {w[index] for w, _ in worlds}:
        px = sum(p for w, p in worlds if w[index] == x)
        value += px * answer_meu(utility, worlds, lambda w: w[index] == x)
    return value - answer_meu(utility, worlds)


def test_ch16_ex18():
    # 16-Making-Simple-Decisions/ex_18
    net, outcome, specs, sites = airport()
    # action-utility table: U(site, AirTraffic, Litigation, Construction) tabulated once
    table = {(site,) + values: net.get_utility(site, dict(zip(['AirTraffic', 'Litigation', 'Construction'], values)))
             for site in sites for values in itertools.product((T, F), repeat=3)}
    action_utility = ChanceDecisionNetwork(sites, specs, lambda a, w: table[(a, w['AirTraffic'], w['Litigation'],
                                                                             w['Construction'])])
    assert action_utility.best_action() == net.best_action()
    for site in sites:
        assert math.isclose(action_utility.get_expected_utility(site, {}), net.get_expected_utility(site, {}))
    # as in the community answer
    for kwargs, eus, vpis in [({}, [-2704, -2744.5, -3020], [37, 50.85, 0]),
                              ({'noise_scale': 0.5}, [-2419, -2668.5, -3010.5], [0, 0, 0]),
                              ({'noise_weight': 30}, [-3844, -3048.5, -3058], [46, 39.15, 104.4])]:
        utility, worlds = airport_answer(**kwargs)
        for site, eu in zip(ANSWER_SITES, eus):
            assert math.isclose(answer_eu(utility, worlds, site), eu)
        for index, vpi in enumerate(vpis):
            assert math.isclose(answer_vpi(utility, worlds, index), vpi, abs_tol=1e-9)
    utility, worlds = airport_answer()
    assert math.isclose(utility('S1', 300, T, T), -3680)
    assert math.isclose(answer_eu(utility, worlds, 'S1', lambda w: w[0] == 300), -3100)
    assert math.isclose(answer_eu(utility, worlds, 'S2', lambda w: w[0] == 300), -2915)
    # the traffic coefficients a = 15 r + 0.1 n of the table
    for site, a in zip(ANSWER_SITES, [3.6, 1.55, 1.0]):
        assert math.isclose(utility(site, 200, F, F) - utility(site, 100, F, F), -100 * a)


def test_ch16_ex19():
    # 16-Making-Simple-Decisions/ex_19
    net, _, specs, sites = airport()
    base = net.meu({})
    changes = {}
    for k, (var, parents, p) in enumerate(specs):
        perturbed = list(specs)
        perturbed[k] = (var, parents, p + 0.01)
        other = ChanceDecisionNetwork(sites, perturbed, net.utility)
        changes[var] = abs(other.meu({}) - base)
    # for the best site (North) heavy air traffic costs 40 in noise and 5 in safety,
    # more than construction (30) or litigation (20)
    assert net.best_action() == 'North'
    assert max(changes, key=changes.get) == 'AirTraffic'
    assert math.isclose(changes['AirTraffic'], 0.45)
    # as in the community answer: derivatives of MEU = EU(S1) w.r.t. the CPT entries
    utility, worlds = airport_answer()
    meu, h = answer_meu(utility, worlds), 1e-6

    def slope(**kwargs):
        return (answer_meu(*airport_answer(**kwargs)) - meu) / h

    assert math.isclose(meu, -2704)
    assert math.isclose(slope(p_litigation=0.3 + h), -600, rel_tol=1e-5)
    assert math.isclose(slope(p_construction=0.2 + h), -200, rel_tol=1e-5)
    assert math.isclose(slope(traffic={100: 0.3 - h, 200: 0.5, 300: 0.2 + h}), -720, rel_tol=1e-5)
    assert math.isclose(slope(traffic={100: 0.3 - h, 200: 0.5 + h, 300: 0.2}), -360, rel_tol=1e-5)
    assert math.isclose(slope(traffic={100: 0.3, 200: 0.5 - h, 300: 0.2 + h}), -360, rel_tol=1e-5)
    for t, d in [(100, -450), (200, -750), (300, -300)]:
        assert math.isclose(slope(p_deaths={('S1', t): 0.04 * t / 100 + h}), d, rel_tol=1e-5)
        assert math.isclose(slope(p_deaths={('S2', t): 0.05 * t / 100 + h}), 0, abs_tol=1e-6)

    def best(**kwargs):
        utility, worlds = airport_answer(**kwargs)
        return max(ANSWER_SITES, key=lambda s: answer_eu(utility, worlds, s))

    # how far each entry must move before S2 becomes the best site
    assert best(p_litigation=0.434) == 'S1' and best(p_litigation=0.436) == 'S2'
    assert best(p_deaths={('S1', 200): 0.134}) == 'S1' and best(p_deaths={('S1', 200): 0.135}) == 'S2'
    assert best(traffic={100: 0.202, 200: 0.5, 300: 0.298}) == 'S1'
    assert best(traffic={100: 0.2, 200: 0.5, 300: 0.3}) == 'S2'
    assert all(best(p_construction=pc) == 'S1' for pc in (0, 0.5, 1))


def test_ch16_ex22():
    # 16-Making-Simple-Decisions/ex_22
    net, _, _, _ = airport()
    quieter, _, _, _ = airport(noise_scale=0.5)
    noisier, _, _, _ = airport(noise_weight=3.0)
    assert net.best_action() == 'North'
    assert quieter.best_action() == 'North'
    assert noisier.best_action() == 'East'
    for var in net.variables:
        assert net.vpi({var}) >= -1e-12


def test_ch16_ex23():
    # 16-Making-Simple-Decisions/ex_23
    car = BayesNet([('Good', '', 0.7), ('Pass', 'Good', {T: 0.8, F: 0.35})])
    p_pass = 0.7 * 0.8 + 0.3 * 0.35
    good_pass = enumeration_ask('Good', {'Pass': T}, car)[T]
    good_fail = enumeration_ask('Good', {'Pass': F}, car)[T]
    assert math.isclose(good_pass, 0.7 * 0.8 / p_pass)
    assert math.isclose(good_fail, 0.7 * 0.2 / (1 - p_pass))

    def gain(p_good):  # buying: worth 2000 in good shape, 2000 - 700 otherwise, for 1500
        return max(p_good * 500 + (1 - p_good) * -200, 0)

    net = ChanceDecisionNetwork(['buy', 'skip'], [('Good', '', 0.7), ('Pass', 'Good', {T: 0.8, F: 0.35})],
                                lambda a, w: (500 if w['Good'] else -200) if a == 'buy' else 0)
    assert math.isclose(net.meu({}), gain(0.7)) and math.isclose(gain(0.7), 290)
    vpi = p_pass * gain(good_pass) + (1 - p_pass) * gain(good_fail) - gain(0.7)
    assert math.isclose(net.vpi({'Pass'}), vpi, abs_tol=1e-9)
    # as in the community answer
    assert math.isclose(p_pass, 0.665)
    assert round(good_pass, 4) == 0.8421 and round(good_fail, 4) == 0.4179
    assert math.isclose(net.get_expected_utility('buy', {'Pass': T}), 259 / 0.665)
    assert math.isclose(net.get_expected_utility('buy', {'Pass': F}), 31 / 0.335)
    assert round(259 / 0.665, 2) == 389.47 and round(31 / 0.335, 2) == 92.54
    assert net.best_action({'Pass': T}) == net.best_action({'Pass': F}) == 'buy'
    assert math.isclose(net.vpi({'Pass'}), 0, abs_tol=1e-9)


def test_ch16_ex24():
    # 16-Making-Simple-Decisions/ex_24
    rng = random.Random(24)
    for _ in range(10):
        specs = [('X', '', rng.random()), ('Y', 'X', {T: rng.random(), F: rng.random()}),
                 ('Z', '', rng.random())]
        table = {(a,) + v: rng.uniform(-10, 10) for a in 'ab' for v in itertools.product((T, F), repeat=3)}
        net = ChanceDecisionNetwork(['a', 'b'], specs, lambda a, w: table[(a, w['X'], w['Y'], w['Z'])])
        for observed in [{'X'}, {'Y'}, {'X', 'Z'}, {'X', 'Y', 'Z'}]:
            assert net.vpi(observed) >= -1e-9
        # observing X then Y is worth what observing Y then X is worth
        x_then_y = net.vpi({'X'}) + sum(enumerate_all(net.variables, {'X': x}, net) * net.vpi({'Y'}, {'X': x})
                                        for x in (T, F))
        y_then_x = net.vpi({'Y'}) + sum(enumerate_all(net.variables, {'Y': y}, net) * net.vpi({'X'}, {'Y': y})
                                        for y in (T, F))
        assert math.isclose(x_then_y, y_then_x, abs_tol=1e-9) and math.isclose(x_then_y, net.vpi({'X', 'Y'}), abs_tol=1e-9)
    # not submodular: the utility depends on X xor Y, so X alone is worth nothing
    xor = ChanceDecisionNetwork(['a', 'b'], [('X', '', 0.5), ('Y', '', 0.5)],
                                lambda a, w: 1 if (a == 'a') == (w['X'] != w['Y']) else 0)
    assert math.isclose(xor.vpi({'X'}) - xor.vpi(set()), 0)
    assert xor.vpi({'X', 'Y'}) - xor.vpi({'Y'}) > 0
    # as in the community answer
    assert math.isclose(xor.meu({}), 0.5) and math.isclose(xor.meu({'X': T}), 0.5)
    assert math.isclose(xor.vpi({'X'}), 0, abs_tol=1e-12) and math.isclose(xor.vpi({'Y'}), 0, abs_tol=1e-12)
    assert math.isclose(xor.vpi({'X', 'Y'}), 0.5)


def expected_max_normal(k):
    """Expected maximum of k independent standard normal variables."""
    return quad(lambda x: x * k * norm.pdf(x) * norm.cdf(x) ** (k - 1), -12, 12)[0]


def test_ch16_ex2():
    # 16-Making-Simple-Decisions/ex_2
    e4, e10 = expected_max_normal(4), expected_max_normal(10)
    assert round(e4, 2) == 1.03 and round(e10, 2) == 1.54  # as in the community answer
    assert round(e10 - e4, 2) == 0.51  # as in the community answer


def test_ch16_ex3():
    # 16-Making-Simple-Decisions/ex_3
    e5, e11 = expected_max_normal(5), expected_max_normal(11)
    assert round(e5, 2) == 1.16 and round(e11, 2) == 1.59  # as in the community answer
    assert round(e11 - e5, 2) == 0.42  # as in the community answer


def test_ch16_ex4():
    # 16-Making-Simple-Decisions/ex_4
    a, b = 3.0, 1.0
    eu = sum(2 ** -n * (a * math.log2(2 ** n) + b) for n in range(1, 200))
    assert math.isclose(eu, 2 * a + b) and math.isclose(eu, a * math.log2(4) + b)  # as in the community answer

    def max_price(k, terms=200):
        gain = lambda c: sum(2 ** -n * math.log2(k - c + 2 ** n) for n in range(1, terms)) - math.log2(k)
        return brentq(gain, 0, k + 1.999)

    table = {1: 2.82, 10: 4.97, 100: 7.79, 1000: 10.95, 10000: 14.24, 10 ** 6: 20.87, 10 ** 9: 30.84}
    for k, price in table.items():
        assert round(max_price(k), 2) == price  # as in the community answer


def test_ch16_ex1():
    # 16-Making-Simple-Decisions/ex_1
    p = sum(math.comb(20, k) for k in range(6)) / 2 ** 20  # at most 5 of 20 calibrated quartile intervals hit
    assert round(p, 2) == 0.02  # as in the community answer
    assert round(math.sqrt(20 * 0.5 * 0.5), 1) == 2.2  # as in the community answer


def test_ch16_ex10():
    # 16-Making-Simple-Decisions/ex_10
    emv = 10 / 50 + 1_000_000 / 2_000_000 - 1
    assert math.isclose(emv, -0.3)  # as in the community answer
    # EU(buy) = (1/50) 10 U1 + U_M / 2e6 > U1  <=>  U_M > 1.6e6 U1 (with U1 = U(S_k+1) = 1)
    eu_buy = lambda u_million: 10 / 50 + u_million / 2_000_000
    assert math.isclose(eu_buy(1_600_000), 1)  # as in the community answer
    assert eu_buy(1_600_001) > 1 > eu_buy(1_000_000)


def exponential_utility_lottery(R, sure, p, prize):
    """(U(sure), EU([p, prize; 1-p, 0]), certainty equivalent) for U(x) = -exp(-x/R)."""
    U = lambda x: -math.exp(-x / R)
    eu = p * U(prize) + (1 - p) * U(0)
    return U(sure), eu, -R * math.log(-eu)


def indifference_R():
    """R at which 100 for sure ~ [0.5, 500; 0.5, 0] with U(x) = -exp(-x/R)."""
    U = lambda x, R: -math.exp(-x / R)
    return brentq(lambda R: U(100, R) - 0.5 * U(500, R) - 0.5 * U(0, R), 10, 10000)


def test_ch16_ex14():
    # 16-Making-Simple-Decisions/ex_14
    sure, lottery, ce = exponential_utility_lottery(500, 500, 0.6, 5000)
    assert round(sure, 4) == -0.3679 and round(lottery, 4) == -0.4000  # as in the community answer
    assert sure > lottery and round(ce) == 458  # as in the community answer
    R = indifference_R()
    assert round(R, 2) == 152.38 and round(math.exp(-100 / R), 4) == 0.5188  # as in the community answer


def test_ch16_ex15():
    # 16-Making-Simple-Decisions/ex_15
    sure, lottery, ce = exponential_utility_lottery(400, 400, 0.6, 5000)
    assert round(sure, 4) == -0.3679 and round(lottery, 4) == -0.4000  # as in the community answer
    assert sure > lottery and round(ce) == 367  # as in the community answer
    assert round(indifference_R()) == 152  # as in the community answer


def test_ch16_ex16():
    # 16-Making-Simple-Decisions/ex_16
    game1 = [(0.5, 100), (0.5, 0)]
    game2 = [(0.25, 100), (0.5, 50), (0.25, 0)]
    mean = lambda g: sum(p * x for p, x in g)
    var = lambda g: sum(p * (x - mean(g)) ** 2 for p, x in g)
    assert mean(game1) == mean(game2) == 50  # as in the community answer
    assert var(game1) == 2500 and var(game2) == 1250  # as in the community answer
    eu = lambda g, U: sum(p * U(x) for p, x in g)
    for U in (math.sqrt, lambda x: math.log(1 + x)):  # risk averse: game 2 preferred
        assert eu(game2, U) > eu(game1, U)
    assert eu(game2, lambda x: x * x) < eu(game1, lambda x: x * x)  # risk seeking: game 1 preferred


def test_ch16_ex17():
    # 16-Making-Simple-Decisions/ex_17
    g = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}
    V = lambda x: 4 * x[0] + g[x[1], x[2]]
    outcomes = list(itertools.product((0, 1), repeat=3))
    assert sorted(outcomes, key=V) == [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0),
                                       (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]  # as in the community answer

    def preferentially_independent(pair):
        """Is the order of outcomes differing only on `pair` the same for every value of the third?"""
        (i, j), k = pair, 3 - sum(pair)

        def order(z):
            def outcome(a, b):
                x = [0, 0, 0]
                x[i], x[j], x[k] = a, b, z
                return tuple(x)
            return sorted(itertools.product((0, 1), repeat=2), key=lambda ab: V(outcome(*ab)))
        return order(0) == order(1)

    assert preferentially_independent((0, 1)) and preferentially_independent((1, 2))  # as in the community answer
    assert not preferentially_independent((0, 2))  # as in the community answer


def test_ch16_ex11():
    # 16-Making-Simple-Decisions/ex_11
    M2 = 10000
    U = lambda x, R: (1 - math.exp(-x / R)) / (1 - math.exp(-M2 / R))
    R = brentq(lambda R: U(3000, R) - 0.5, 100, 1e6)  # certainty equivalent 3000 for [0.5, 10000; 0.5, 0]
    assert round(R, -1) == 5550  # as in the community answer
    table = {500: 0.10, 1000: 0.20, 2000: 0.36, 3000: 0.50, 5000: 0.71, 7500: 0.89}
    for m, p in table.items():
        assert round(U(m, R), 2) == p  # as in the community answer
