"""Tests for the exercises new in the 4th edition, chapter 16 (Making Simple Decisions)."""
import itertools
import math
import random
from fractions import Fraction

from aima.probability import (DecisionNetwork, InformationGatheringAgent, d_separated,
                              enumeration_ask)

T, F = True, False


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol


class Agent(InformationGatheringAgent):
    """An information-gathering agent for the tests: only vpi is used."""

    def __init__(self, decnet, evidence=None):
        super().__init__(decnet, enumeration_ask, evidence)

    def integrate_percept(self, percept):
        return {**self.observation, **percept}

    def request(self, variable):
        return variable.variable

    def cost(self, var):
        return 1


def vpi(decnet, name, evidence=None):
    return Agent(decnet, evidence).vpi(decnet.variable_node(name))


# ex_5 ________________________________________________________________________

def test_ch4e16_ex5():
    # 4e/16/188-VALE
    payoff = {(T, T): -100, (T, F): 10, (F, T): 0, (F, F): 0}
    cookie = DecisionNetwork('Eat', enumeration_ask, actions=[T, F],
                             utility=lambda a, s: payoff[a, s['R']], utility_parents=['R'],
                             node_specs=[('R', '', 0.1), ('S', 'R', {T: 0.7, F: 0.2})])
    # (a), (b) the expectimax tree: the chance nodes average the leaves with P(R)
    for a in (T, F):
        assert close(cookie.get_expected_utility(a),
                     sum(enumeration_ask('R', {}, cookie)[r] * payoff[a, r] for r in (T, F)))
    assert cookie.meu() == max(cookie.get_expected_utility(a) for a in (T, F))
    # (c)-(e) the posterior by Bayes' rule, and the VPI from the MEU after each reading
    for s in (T, F):
        p = enumeration_ask('R', {'S': s}, cookie)[T]
        assert close(p, cookie.variable_node('S').p(s, {'R': T}) * 0.1
                     / sum(cookie.variable_node('S').p(s, {'R': r}) * (0.1 if r else 0.9)
                           for r in (T, F)))
    value = sum(enumeration_ask('S', {}, cookie)[s] * cookie.meu({'S': s}) for s in (T, F)) \
        - cookie.meu()
    assert close(vpi(cookie, 'S'), value) and value >= 0
    # observing R itself is worth at least as much as smelling
    assert vpi(cookie, 'R') >= vpi(cookie, 'S')


# ex_6 ________________________________________________________________________

def expected_cost(order, p, c):
    """The expected cost of digging the sites in order until the treasure is found."""
    total, left = 0, 1
    for j in order:
        total += left * c[j]
        left -= p[j]
    return total


def test_ch4e16_ex6():
    # 4e/16/HUNT
    rng = random.Random(6)
    for _ in range(30):
        n = 5
        weights = [rng.random() for _ in range(n)]
        p = [w / sum(weights) for w in weights]
        c = [rng.uniform(1, 10) for _ in range(n)]
        best = min(expected_cost(order, p, c) for order in itertools.permutations(range(n)))
        # the order of the treasure-hunt algorithm, by P(E_j) / C(E_j), is optimal
        ratio = sorted(range(n), key=lambda j: -p[j] / c[j])
        assert close(expected_cost(ratio, p, c), best)


# ex_7 ________________________________________________________________________

def test_ch4e16_ex7():
    # 4e/16/188-DSEP
    rng = random.Random(7)

    def cpt(parents):
        if not parents:
            return rng.uniform(0.1, 0.9)
        return {k if len(k) > 1 else k[0]: rng.uniform(0.1, 0.9)
                for k in itertools.product([T, F], repeat=len(parents))}

    table = {k: rng.uniform(-10, 10) for k in itertools.product([T, F], repeat=3)}
    decnet = DecisionNetwork('Act', enumeration_ask, actions=[T, F],
                             utility=lambda a, s: table[a, s['B'], s['C']],
                             utility_parents=['B', 'C'],
                             node_specs=[('A', '', cpt('')), ('B', 'A', cpt('A')),
                                         ('C', 'A', cpt('A')), ('D', '', cpt('')),
                                         ('E', 'A D', cpt('AD'))])
    parents = ['B', 'C']
    # the nodes d-separated from the parents of U have VPI 0
    for X, given in (('D', {}), ('E', {'A': T}), ('A', {'B': T, 'C': F})):
        assert d_separated(decnet, X, [p for p in parents if p not in given], list(given))
        assert close(vpi(decnet, X, given), 0)
    # (b) with a constant utility every VPI is 0
    flat = DecisionNetwork('Act', enumeration_ask, actions=[T, F], utility=lambda a, s: 0,
                           utility_parents=['B', 'C'],
                           node_specs=[(n.variable, ' '.join(n.parents), n.cpt)
                                       for n in decnet.nodes])
    assert all(close(vpi(flat, X), 0) for X in 'ABCDE')


# ex_9 ________________________________________________________________________

def monty(n, k):
    """By enumeration over the door of the car (my first choice is door 0, and Monty opens
    k goat doors among the others, uniformly), the expected utilities of keeping and of
    switching to a uniformly chosen closed door, with car 1000 and goat 10."""
    keep = switch = Fraction(0)
    for car in range(n):
        goats = [d for d in range(1, n) if d != car]
        opened = list(itertools.combinations(goats, k))
        for doors in opened:
            weight = Fraction(1, n) / len(opened)
            closed = [d for d in range(1, n) if d not in doors]
            keep += weight * (1000 if car == 0 else 10)
            switch += weight * sum(Fraction(1000 if d == car else 10, len(closed))
                                   for d in closed)
    return keep, switch


def second_doors(n, d):
    """The expected utility of opening d more doors and keeping the best one seen."""
    total = Fraction(0)
    for car in range(n):
        total += Fraction(1, n) * (1000 if car <= d else 10)
    return total


def test_ch4e16_ex9():
    # 4e/16/188-MONT
    n, k = 6, 2
    no_offer = sum(Fraction(1000 if car == 0 else 10, n) for car in range(n))
    keep, switch = monty(n, k)
    # (b) keeping is worth what it was worth without the offer, and switching more
    assert keep == no_offer and switch > keep
    # (c) the value of the information is that of the best action after it
    assert max(keep, switch) - no_offer > 0
    # (d), (e) each door opened adds the same value, so its total grows linearly in d
    gains = [second_doors(n, d) - second_doors(n, d - 1) for d in range(1, n)]
    assert len(set(gains)) == 1
    # and the largest d worth its price d^3 is the one where the cube passes the value
    worth = [d for d in range(n) if d * gains[0] >= d ** 3]
    assert all(d * gains[0] < d ** 3 for d in range(max(worth) + 1, n))
    assert math.isclose(float(gains[0]), float(second_doors(n, 1) - no_offer))
