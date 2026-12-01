"""Tests for the exercises of chapter 12 (Knowledge Representation)."""
import itertools
import re

from aima.logic import FolKB, fol_bc_ask, subst
from aima.search import romania_map
from aima.utils import expr


def full_subst(theta, x):
    y = subst(theta, x)
    while y != x:
        x, y = y, subst(theta, y)
    return y


def test_ch12_ex16():
    # 12-Knowledge-Representation/ex_16
    roads = [(a, b) for a in romania_map.nodes() for b in romania_map.get(a)]
    # Path(x, y, p, n): p is a path of at most n roads from x to y (n in successor notation)
    kb = FolKB([expr('Road(%s, %s)' % r) for r in roads] +
               [expr('Path(x, x, Cons(x, Nil), n)'),
                expr('(Road(x, y) & Path(y, z, p, n)) ==> Path(x, z, Cons(x, p), S(n))')])
    bound = expr('S(S(S(Zero)))')
    theta = next(fol_bc_ask(kb, expr('Path')(expr('Arad'), expr('Bucharest'), expr('p'), bound)))
    path, cities = full_subst(theta, expr('p')), []
    while path != expr('Nil'):
        cities.append(str(path.args[0]))
        path = path.args[1]
    assert cities[0] == 'Arad' and cities[-1] == 'Bucharest'
    assert all(b in romania_map.get(a) for a, b in zip(cities, cities[1:]))
    # 0.02 gallons per mile from a 20-gallon tank
    assert 0.02 * sum(romania_map.get(a, b) for a, b in zip(cities, cities[1:])) <= 20
    # as in the community answer: the roads out of Arad, a path the query returns, and a 1000-mile range
    assert romania_map.get('Arad') == {'Zerind': 75, 'Sibiu': 140, 'Timisoara': 118}
    query = expr('Path')(expr('Arad'), expr('Bucharest'), expr('Cons(Arad, Cons(Sibiu, Cons(Fagaras, '
                                                                'Cons(Bucharest, Nil))))'), bound)
    assert next(fol_bc_ask(kb, query), None) is not None
    assert 20 / 0.02 == 1000 >= 140 + 80 + 97 + 101


HANDS = ['AA', 'AK', 'KK']


def deals():
    return [d for d in itertools.product(HANDS, repeat=3)
            if sum(h.count('A') for h in d) <= 4 and sum(h.count('K') for h in d) <= 4]


def knows(player, deal, worlds):
    """A player knows their own hand if every world they cannot tell apart agrees on it."""
    same_view = [w for w in worlds if all(w[i] == deal[i] for i in range(3) if i != player)]
    return len({w[player] for w in same_view}) == 1


def announce_dont_know(player, worlds):
    return [w for w in worlds if not knows(player, w, worlds)]


def carlos_after(turns, deal):
    """Run the 'I don't know' announcements, then say what Carlos (player 2) knows."""
    worlds = deals()
    for player in turns:
        assert not knows(player, deal, worlds)  # the announcement is truthful
        worlds = announce_dont_know(player, worlds)
    return knows(2, deal, worlds), {w[2] for w in worlds if w[:2] == deal[:2]}


def test_ch12_ex22():
    # 12-Knowledge-Representation/ex_22
    alice, bob, carlos = 0, 1, 2
    # Game 1: Alice and Bob do not know; Carlos sees A-A and K-K
    known, hands = carlos_after([alice, bob], ('AA', 'KK', 'AK'))
    assert known and hands == {'AK'}
    for wrong in ('AA', 'KK'):
        worlds = deals()
        deal = ('AA', 'KK', wrong)
        assert knows(alice, deal, worlds) or knows(bob, deal, announce_dont_know(alice, worlds))
    # Game 2: Carlos, Alice and Bob do not know; Alice K-K, Bob A-K
    for deal in [d for d in deals() if d[:2] == ('KK', 'AK')]:
        worlds, truthful = deals(), True
        for player in (carlos, alice, bob):
            truthful = truthful and not knows(player, deal, worlds)
            worlds = announce_dont_know(player, worlds)
        assert truthful == (deal[2] == 'AK')  # only A-K is consistent with the announcements
        if truthful:
            assert knows(carlos, deal, worlds)
    # Game 3: Alice, Carlos, Bob and Alice again do not know; Alice and Bob hold A-K
    for deal in [d for d in deals() if d[:2] == ('AK', 'AK')]:
        worlds, truthful = deals(), True
        for player in (alice, carlos, bob, alice):
            truthful = truthful and not knows(player, deal, worlds)
            worlds = announce_dont_know(player, worlds)
        assert truthful == (deal[2] == 'AK')
        if truthful:
            assert knows(carlos, deal, worlds)
    # as in the community answer: 19 deals, and in every order of play someone knows
    # his hand at the latest on the 5th turn
    assert len(deals()) == 19
    longest = 0
    for order in itertools.permutations(range(3)):
        for deal in deals():
            worlds, turn = deals(), 0
            while not knows(order[turn % 3], deal, worlds):
                worlds = announce_dont_know(order[turn % 3], worlds)
                turn += 1
            longest = max(longest, turn + 1)
    assert longest == 5


TOKEN = re.compile(r'\s*(with|and|,|=|>|<|\$?[\d.]+\s*(?:GHz|GB)?|[A-Za-z]+)')


def parse_description(text):
    """Description -> Category [Connector Modifier]*, Modifier -> Attribute [Op Value]."""
    tokens = [t.strip() for t in TOKEN.findall(text) if t.strip()]
    category, rest, modifiers = tokens[0], tokens[1:], []
    while rest:
        connector, attribute, rest = rest[0], rest[1], rest[2:]
        assert connector in ('with', 'and', ',')
        if rest and rest[0] in ('=', '>', '<'):
            value = float(re.sub(r'[^\d.]', '', rest[1]))
            modifiers.append((attribute, rest[0], value))
            rest = rest[2:]
        else:
            modifiers.append((attribute, None, None))
    return category, modifiers


def matches(product, modifiers):
    ops = {'=': lambda a, b: a == b, '>': lambda a, b: a > b, '<': lambda a, b: a < b}
    return all(attribute in product and (op is None or ops[op](product[attribute], value))
               for attribute, op, value in modifiers)


def test_ch12_ex29():
    # 12-Knowledge-Representation/ex_29
    category, modifiers = parse_description('computer with CPU > 2.5 GHz and price < $500')
    assert category == 'computer'
    assert modifiers == [('CPU', '>', 2.5), ('price', '<', 500.0)]
    offers = [{'CPU': 3.0, 'price': 450}, {'CPU': 2.0, 'price': 300}, {'CPU': 3.2, 'price': 700}]
    assert [o for o in offers if matches(o, modifiers)] == [offers[0]]
    # as in the community answer: only the first computer, and a modifier may be a bare attribute
    assert parse_description('computer with CPU') == ('computer', [('CPU', None, None)])
