"""Tests for the exercises of chapter 23 (Natural Language for Communication)."""
import functools
import itertools
import math
import random
from collections import Counter

import numpy as np

from aima.nlp import (E0, CYK_parse, Chart, Grammar, Lexicon, ProbGrammar, ProbLexicon, ProbRules, Rules,
                      to_cnf_grammar)
from aima.probability import HiddenMarkovModel, viterbi
from aima.text import NgramWordModel, words
from aima.utils import open_data


def inside_probability(rules, start, sentence):
    """Probability that `start` generates the word list, for any PCFG given as
    {lhs: [(rhs tuple, probability)]}; symbols with no rules are words, and an empty
    right-hand side is allowed."""
    n = len(sentence)
    nullable = set()
    while True:
        new = {lhs for lhs, alts in rules.items() for rhs, _ in alts if all(s in nullable for s in rhs)}
        if new <= nullable:
            break
        nullable |= new

    @functools.lru_cache(maxsize=None)
    def inside(symbol, i, j):
        if symbol not in rules:
            return 1.0 if j == i + 1 and sentence[i] == symbol else 0.0
        return sum(p * sequence(rhs, i, j) for rhs, p in rules[symbol])

    @functools.lru_cache(maxsize=None)
    def sequence(rhs, i, j):
        if not rhs:
            return 1.0 if i == j else 0.0
        total = 0.0
        for k in range(i, j + 1):
            if k == i and rhs[0] not in nullable:
                continue
            if k == j and not all(s in nullable for s in rhs[1:]):
                continue
            first = inside(rhs[0], i, k)
            if first:
                total += first * sequence(rhs[1:], k, j)
        return total

    return inside(start, 0, n)


def pcfg(text):
    """Parse lines 'p: LHS -> a b c' into {lhs: [(rhs, p)]}."""
    rules = {}
    for line in text.strip().splitlines():
        p, rule = line.split(':')
        lhs, rhs = rule.split('->')
        rules.setdefault(lhs.strip(), []).append((tuple(rhs.split()), float(p)))
    return rules


def test_ch23_ex2():
    # 23-Natural-Language-For-Communication/ex_2
    prior, A = {'A': 0.6, 'B': 0.4}, {'A': {'A': 0.7, 'B': 0.3}, 'B': {'A': 0.2, 'B': 0.8}}
    O = {'A': {'x': 0.9, 'y': 0.1}, 'B': {'x': 0.3, 'y': 0.7}}
    # S -> N_s with the prior; N_s -> w N_t emits w and moves to t; N_s -> w emits the last word
    rules = {'S': [(('N_' + s,), prior[s]) for s in 'AB']}
    for s in 'AB':
        rules['N_' + s] = [((w, 'N_' + t), O[s][w] * A[s][t]) for w in 'xy' for t in 'AB'] + \
                          [((w,), O[s][w]) for w in 'xy']
    for length in range(1, 5):
        for sentence in itertools.product('xy', repeat=length):
            f = np.array([prior['A'] * O['A'][sentence[0]], prior['B'] * O['B'][sentence[0]]])
            for w in sentence[1:]:
                f = np.array([sum(f[i] * A[s][t] for i, s in enumerate('AB')) * O[t][w] for t in 'AB'])
            assert math.isclose(inside_probability(rules, 'S', sentence), f.sum())


VP_PCFG = """
0.1: VP -> Verb
0.2: VP -> Copula Adjective
0.5: VP -> Verb the Noun
0.2: VP -> VP Adverb
0.5: Verb -> is
0.5: Verb -> shoots
0.8: Copula -> is
0.2: Copula -> seems
0.5: Adjective -> unwell
0.5: Adjective -> well
0.5: Adverb -> well
0.5: Adverb -> badly
0.6: Noun -> duck
0.4: Noun -> well
"""


def chart_grammar(rules):
    """The same grammar for the chart parser: words in rules become categories."""
    lexicon, syntax = {}, {}
    for lhs, alts in rules.items():
        for rhs, _ in alts:
            if len(rhs) == 1 and rhs[0] not in rules:
                lexicon.setdefault(lhs, []).append(rhs[0])
            else:
                new = []
                for s in rhs:
                    if s not in rules:
                        lexicon.setdefault('W_' + s, [s])
                        s = 'W_' + s
                    new.append(s)
                syntax.setdefault(lhs, []).append(new)
    return Grammar('test', syntax, lexicon)


def test_ch23_ex3():
    # 23-Natural-Language-For-Communication/ex_3
    rules = pcfg(VP_PCFG)
    chart = Chart(chart_grammar(rules))
    for phrase in ['shoots the duck well well well', 'seems the well well', 'shoots the unwell well badly',
                   'is well', 'is well well', 'seems unwell badly']:
        p = inside_probability(rules, 'VP', phrase.split())
        assert (p > 0) == bool(chart.parses(phrase, 'VP'))
    assert inside_probability(rules, 'VP', 'shoots the duck well well well'.split()) > 0
    assert inside_probability(rules, 'VP', 'seems the well well'.split()) == 0
    assert inside_probability(rules, 'VP', 'shoots the unwell well badly'.split()) == 0
    is_well = 0.2 * 0.8 * 0.5 + 0.2 * (0.1 * 0.5) * 0.5  # Copula Adjective, or Verb Adverb
    assert math.isclose(inside_probability(rules, 'VP', 'is well well'.split()), 0.2 * is_well * 0.5)


NP_PCFG = """
0.6: NP -> Det AdjString Noun
0.4: NP -> Det NounNounCompound
0.5: AdjString -> Adj AdjString
0.5: AdjString ->
1.0: NounNounCompound -> Noun Noun
0.8: Det -> the
0.2: Det -> a
0.5: Adj -> small
0.5: Adj -> green
0.6: Noun -> village
0.4: Noun -> green
"""


def test_ch23_ex4():
    # 23-Natural-Language-For-Communication/ex_4
    rules = pcfg(NP_PCFG)
    chart = Chart(chart_grammar(rules))
    for phrase, possible in [('a small green village', True), ('a green green green', True),
                             ('a small village green', False), ('the green green', True)]:
        assert (inside_probability(rules, 'NP', phrase.split()) > 0) == possible
        assert bool(chart.parses(phrase, 'NP')) == possible
    adjective_noun = 0.6 * 0.8 * (0.5 * 0.5 * 0.5) * 0.4
    compound = 0.4 * 0.8 * 1.0 * 0.4 * 0.4
    assert math.isclose(inside_probability(rules, 'NP', 'the green green'.split()), adjective_noun + compound)
    # AdjString can repeat, so arbitrarily long NPs have nonzero probability
    assert inside_probability(rules, 'NP', ['the'] + ['small'] * 8 + ['village']) > 0


def all_strings(max_length):
    for n in range(1, max_length + 1):
        yield from (''.join(s) for s in itertools.product('ab', repeat=n))


def test_ch23_ex6():
    # 23-Natural-Language-For-Communication/ex_6
    lexicon = Lexicon(A='a', B='b')
    anbn = Chart(Grammar('anbn', Rules(S='A S B | A B'), lexicon))
    palindromes = Chart(Grammar('pal', Rules(S='A S A | B S B | A A | B B'), lexicon))
    for s in all_strings(8):
        n = len(s) // 2
        assert bool(anbn.parses(list(s))) == (s == 'a' * n + 'b' * n and len(s) % 2 == 0)
        assert bool(palindromes.parses(list(s))) == (len(s) % 2 == 0 and s == s[::-1])


def parse_yield(edge):
    out = []
    for part in edge[3]:
        out.extend([part[1]] if isinstance(part, tuple) else parse_yield(part))
    return out


EX7_LEXICON = Lexicon(Pronoun='someone', Verb='walked', Adv='slowly', Prep='to', Article='the', Noun='supermarket')


def test_ch23_ex7():
    # 23-Natural-Language-For-Communication/ex_7
    grammars = {
        'A': Rules(S='NP VP', NP='Pronoun | Article Noun | Noun', VP='VP PP | VP Adv Adv | Verb', PP='Prep NP'),
        'B': Rules(S='NP VP', NP='Pronoun | Noun | Article NP', VP='Verb Vmod', Vmod='Adv Vmod | Adv',
                   Adv='PP', PP='Prep NP'),
        'C': Rules(S='NP VP', NP='Pronoun | Article NP | Noun', VP='Verb Adv', Adv='Adv Adv | PP',
                   PP='Prep NP')}
    sentence = 'someone walked slowly to the supermarket'.split()
    generates = {}
    for name, rules in grammars.items():
        parses = Chart(Grammar(name, rules, EX7_LEXICON)).parses(sentence)
        assert all(parse_yield(p) == sentence for p in parses)
        generates[name] = bool(parses)
    assert generates == {'A': False, 'B': True, 'C': True}


def test_ch23_ex10():
    # 23-Natural-Language-For-Communication/ex_10
    cnf = to_cnf_grammar(E0)
    assert all(len(rhs) == 2 and all(s in cnf.rules or s in cnf.lexicon for s in rhs)
               for alts in cnf.rules.values() for rhs in alts)
    assert not any('S' in rhs for alts in cnf.rules.values() for rhs in alts)
    # CYK_parse needs probabilities: 1 for every rule turns it into a recogniser
    as_pcfg = ProbGrammar('E0 CNF', {lhs: [(rhs, 1.0) for rhs in alts] for lhs, alts in cnf.rules.items()},
                          {cat: [(w, 1.0) for w in ws] for cat, ws in cnf.lexicon.items()})
    # words with the same categories are interchangeable: one of each kind, all strings up to 4
    kinds = {}
    for word, categories in E0.categories.items():
        kinds.setdefault(frozenset(categories), word)
    original, converted, sentences = Chart(E0), Chart(cnf), 0
    for n in range(1, 5):
        for s in itertools.product(sorted(kinds.values()), repeat=n):
            accepted = bool(original.parses(list(s)))
            assert bool(converted.parses(list(s))) == accepted
            assert (CYK_parse(list(s), as_pcfg)['S', 0, n] > 0) == accepted
            sentences += accepted
    assert sentences > 100
    rng = random.Random(10)

    def generate(symbol, depth):
        """A random sentence of E0 from symbol, or None if it gets deeper than depth."""
        if symbol in E0.lexicon and (symbol not in E0.rules or rng.random() < 0.5):
            return [rng.choice(E0.lexicon[symbol])]
        if depth == 0:
            return None
        out = []
        for s in rng.choice(E0.rules[symbol]):
            part = generate(s, depth - 1)
            if part is None:
                return None
            out += part
        return out

    longer = [s for s in (generate('S', 6) for _ in range(500)) if s and 5 <= len(s) <= 8][:10]
    assert len(longer) == 10
    for s in longer:
        assert converted.parses(s) and CYK_parse(s, as_pcfg)['S', 0, len(s)] > 0


def count_derivations(rules, lexicon, start, sentence):
    """Number of parse trees, by the inside algorithm with every probability 1."""
    as_pcfg = {lhs: [(tuple(rhs), 1.0) for rhs in alts] for lhs, alts in rules.items()}
    for cat, ws in lexicon.items():
        as_pcfg.setdefault(cat, []).extend(((w,), 1.0) for w in ws)
    return inside_probability(as_pcfg, start, sentence)


def test_ch23_ex11():
    # 23-Natural-Language-For-Communication/ex_11
    rules = Rules(S='NP VP', NP='Noun | NP And NP | NP PP', VP='Verb | VP And VP | VP PP', PP='Prep NP')
    lexicon = Lexicon(Noun='Sally | pools | streams | swims', Prep='in', Verb='pools | streams | swims',
                      And='and')
    sentence = 'Sally swims in streams and pools'.split()
    parses = Chart(Grammar('swims', rules, lexicon)).parses(sentence)
    assert all(parse_yield(p) == sentence for p in parses)
    assert len(parses) == count_derivations(rules, lexicon, 'S', sentence) > 1


def test_ch23_ex12():
    # 23-Natural-Language-For-Communication/ex_12
    grammar = Grammar('agreement',
                      Rules(S='NPplain VPplain | NP3 VP3', NPplain='PronounPlain',
                            NP3='PronounThird | Article Noun', VPplain='VerbPlain NP | VerbPlain',
                            VP3='VerbThird NP | VerbThird', NP='PronounObject | Article Noun'),
                      Lexicon(PronounPlain='I | you | we | they', PronounThird='he | she | it',
                              PronounObject='me | you | him | her | it | us | them',
                              Article='the | a', Noun='wumpus | pit', VerbPlain='smell | shoot',
                              VerbThird='smells | shoots'))
    chart = Chart(grammar)
    assert chart.parses('I smell the wumpus') and chart.parses('it smells the pit')
    assert not chart.parses('I smells the wumpus') and not chart.parses('it smell the pit')


def test_ch23_ex13():
    # 23-Natural-Language-For-Communication/ex_13
    grammar = ProbGrammar('can', ProbRules(S='NP VP [1.0]', VP='Verb NP [0.8] | Modal Verb [0.2]'),
                          # NP -> Noun [0.6] | Pronoun [0.4] folded into the lexicon (CNF)
                          ProbLexicon(NP='I [0.16] | can [0.06] | fish [0.18]', Verb='can [0.01] | fish [0.1]',
                                      Modal='can [0.3]'))
    P = CYK_parse('I can fish'.split(), grammar)
    modal = 1.0 * (0.4 * 0.4) * (0.2 * 0.3 * 0.1)
    verb_np = 1.0 * (0.4 * 0.4) * (0.8 * 0.01 * (0.6 * 0.3))
    assert math.isclose(P['S', 0, 3], max(modal, verb_np)) and modal > verb_np
    assert math.isclose(modal / (modal + verb_np), 0.00096 / (0.00096 + 0.0002304))


def anbncn(s):
    """S(n) -> A(n) B(n) C(n); X(1) -> x; X(SUCCESSOR(n)) -> x X(n)."""
    def run(x, s, n):  # X(n) must cover exactly n copies of x at the start of s
        return s[:n] == x * n

    for n in range(1, len(s) + 1):
        if 3 * n == len(s) and run('a', s, n) and run('b', s[n:], n) and run('c', s[2 * n:], n):
            return True
    return False


def test_ch23_ex14():
    # 23-Natural-Language-For-Communication/ex_14
    for n in range(1, 6):
        assert anbncn('a' * n + 'b' * n + 'c' * n)
        assert not anbncn('a' * n + 'b' * (n + 1) + 'c' * (n - 1))
        assert not anbncn('a' * n + 'c' * n + 'b' * n)
    for n in range(1, 4):  # every other string of the same length is rejected
        for s in map(''.join, itertools.product('abc', repeat=3 * n)):
            assert anbncn(s) == (s == 'a' * n + 'b' * n + 'c' * n)


def test_ch23_ex15():
    # 23-Natural-Language-For-Communication/ex_15
    grammar = Grammar('E1 agreement',
                      Rules(NP='NounPlural | ArticleAny NounPlural | ArticleSg NounSg | AnSg NounSgVowel',
                            S='NP Verb'),
                      Lexicon(NounSg='wumpus | pit', NounSgVowel='agent', NounPlural='agents | wumpuses | pits',
                              ArticleAny='the', ArticleSg='a | the', AnSg='an', Verb='stinks'))
    chart = Chart(grammar)
    for phrase, ok in [('agents', True), ('an agent', True), ('agent', False), ('an agents', False),
                       ('a pit', True), ('the agents', True)]:
        assert bool(chart.parses(phrase, 'NP')) == ok


def test_ch23_ex20():
    # 23-Natural-Language-For-Communication/ex_20
    text = words(open_data('EN-text/pride.txt').read())
    train, test = text[:100000], text[100000:]
    bigrams = Counter(zip(train, train[1:]))
    unigrams = Counter(train)
    vocabulary = len(unigrams) + 1

    def logp(sequence):
        return sum(math.log((bigrams[a, b] + 1) / (unigrams[a] + vocabulary)) for a, b in zip(sequence, sequence[1:]))

    rng = random.Random(20)
    starts = rng.sample(range(len(test) - 4), 100)
    recovered = 0
    for s in starts:
        phrase = test[s:s + 4]
        best = max(itertools.permutations(phrase), key=logp)
        recovered += list(best) == phrase
    assert recovered >= 25  # six times the 1 in 24 of a random order


def test_ch23_ex21():
    # 23-Natural-Language-For-Communication/ex_21
    # the phone HMM for [m]; the HMM starts from X_0, so a silent Start state enters Onset
    states = ['Start', 'Onset', 'Mid', 'End', 'Final']
    transition = [[0, 1, 0, 0, 0], [0, 0.3, 0.7, 0, 0], [0, 0, 0.9, 0.1, 0], [0, 0, 0, 0.4, 0.6],
                  [0, 0, 0, 0, 1]]
    emission = {'Onset': {'C1': 0.5, 'C2': 0.2, 'C3': 0.3}, 'Mid': {'C3': 0.2, 'C4': 0.7, 'C5': 0.1},
                'End': {'C4': 0.1, 'C6': 0.5, 'C7': 0.4}}
    sensor = {'C%d' % k: [emission.get(s, {}).get('C%d' % k, 0.0) for s in states] for k in range(1, 8)}
    hmm = HiddenMarkovModel(transition, sensor, prior=[1, 0, 0, 0, 0], states=states)
    ev = ['C1', 'C2', 'C3', 'C4', 'C4', 'C6', 'C7']

    def joint(path):
        p, previous = 1.0, 'Start'
        for state, e in zip(path, ev):
            p *= transition[states.index(previous)][states.index(state)] * sensor[e][states.index(state)]
            previous = state
        return p

    path, probabilities = viterbi(hmm, ev)
    best = max(joint(p) for p in itertools.product(states, repeat=len(ev)))
    assert joint(path) == best > 0
    assert path == ['Onset', 'Onset', 'Mid', 'Mid', 'Mid', 'End', 'End']
    expected = (0.5 * 0.2 * 0.2 * 0.7 * 0.7 * 0.5 * 0.4) * (0.3 * 0.7 * 0.9 * 0.9 * 0.1 * 0.4)
    assert math.isclose(best, expected) and math.isclose(expected, 1.33358e-5, rel_tol=1e-5)
    # viterbi gives the probability of the best path divided by P(C1) = 0.5
    assert math.isclose(probabilities[-1] * 0.5, expected)
    # as in the community answer: the Viterbi messages, the 5 possible paths, the second best, the total
    # probability, and the best path ending in Final
    assert [round(m * 0.5, 9) for m in probabilities] == [0.5, 0.03, 0.0042, 0.002646, 0.00166698, 0.000083349,
                                                          0.000013336]
    paths = sorted((joint(p) for p in itertools.product(states, repeat=len(ev)) if joint(p) > 0), reverse=True)
    assert len(paths) == 5 and round(paths[1], 8) == 6.67e-6 and round(sum(paths), 7) == 2.13e-5
    assert round(best * 0.6, 8) == 8.00e-6


def test_ch23_ex19():
    # 23-Natural-Language-For-Communication/ex_19
    def distortions(spans):
        """d_i = START(f_i) - END(f_{i-1}) - 1, for the French spans (start, end) of the
        phrases f_1..f_n listed in the order of the English phrases."""
        ends = [0] + [end for _, end in spans]
        return [start - ends[i] - 1 for i, (start, _) in enumerate(spans)]

    # Figure 23.13: Il y a un (1-4), malodorant (6), wumpus (5), qui dort (7-8), à 2 2 (9-11)
    figure = [(1, 4), (6, 6), (5, 5), (7, 8), (9, 11)]
    assert distortions(figure) == [0, 1, -2, 1, 0] and sum(distortions(figure)) == 0
    # "the red car" -> "la voiture rouge": la (1), rouge (3), voiture (2)
    red_car = [(1, 1), (3, 3), (2, 2)]
    assert distortions(red_car) == [0, 1, -2] and sum(distortions(red_car)) == -1  # as in the community answer
    # in general the sum is END(f_n) - N
    for perm in itertools.permutations(range(4)):
        lengths = [1, 2, 1, 3]
        starts, pos = {}, 1
        for k in perm:  # French order
            starts[k], pos = pos, pos + lengths[k]
        spans = [(starts[k], starts[k] + lengths[k] - 1) for k in range(4)]
        assert sum(distortions(spans)) == spans[-1][1] - sum(lengths)  # as in the community answer
