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


def test_ch16_ex21():
    # 16-Making-Simple-Decisions/ex_21
    net, eu = textbook()
    buy = -100 + 2000 * (0.9 * 0.9 + 0.1 * 0.5)
    no_buy = 2000 * (0.7 * 0.8 + 0.3 * 0.3)
    assert math.isclose(eu(True), buy) and math.isclose(eu(False), no_buy)
    assert max((True, False), key=eu) is True
    # as in the community answer
    assert math.isclose(eu(True), 1620) and math.isclose(eu(False), 1300)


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
