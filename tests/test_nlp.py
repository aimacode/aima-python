import random

import pytest
from aima import nlp

from aima.nlp import load_page_html, strip_raw_html, find_outlinks, only_wikipedia_urls
from aima.nlp import expand_pages, relevant_pages, normalize, ConvergenceDetector, get_in_links
from aima.nlp import get_out_links, Page, determine_inlinks, HITS
from aima.nlp import Rules, Lexicon, Grammar, ProbRules, ProbLexicon, ProbGrammar
from aima.nlp import Chart, CYK_parse, inside_probability, subspan, Tree, astar_search_parsing, beam_search_parsing
from aima.nlp import parse_treebank, tree_words, tree_traces, sentence_tree
# Clumsy imports because we want to access certain nlp.py globals explicitly, because
# they are accessed by functions within nlp.py

from unittest.mock import patch
from io import BytesIO

random.seed("aima-python")


def test_rules():
    check = {'A': [['B', 'C'], ['D', 'E']], 'B': [['E'], ['a'], ['b', 'c']]}
    assert Rules(A="B C | D E", B="E | a | b c") == check


def test_lexicon():
    check = {'Article': ['the', 'a', 'an'], 'Pronoun': ['i', 'you', 'he']}
    lexicon = Lexicon(Article="the | a | an", Pronoun="i | you | he")
    assert lexicon == check


def test_grammar():
    rules = Rules(A="B C | D E", B="E | a | b c")
    lexicon = Lexicon(Article="the | a | an", Pronoun="i | you | he")
    grammar = Grammar("Simplegram", rules, lexicon)

    assert grammar.rewrites_for('A') == [['B', 'C'], ['D', 'E']]
    assert grammar.isa('the', 'Article')

    grammar = nlp.E_Chomsky
    for rule in grammar.cnf_rules():
        assert len(rule) == 3


def test_generation():
    lexicon = Lexicon(Article="the | a | an",
                      Pronoun="i | you | he")

    rules = Rules(
        S="Article | More | Pronoun",
        More="Article Pronoun | Pronoun Pronoun"
    )

    grammar = Grammar("Simplegram", rules, lexicon)

    sentence = grammar.generate_random('S')
    for token in sentence.split():
        found = False
        for non_terminal, terminals in grammar.lexicon.items():
            if token in terminals:
                found = True
        assert found


def test_prob_rules():
    check = {'A': [(['B', 'C'], 0.3), (['D', 'E'], 0.7)],
             'B': [(['E'], 0.1), (['a'], 0.2), (['b', 'c'], 0.7)]}
    rules = ProbRules(A="B C [0.3] | D E [0.7]", B="E [0.1] | a [0.2] | b c [0.7]")
    assert rules == check


def test_prob_lexicon():
    check = {'Article': [('the', 0.5), ('a', 0.25), ('an', 0.25)],
             'Pronoun': [('i', 0.4), ('you', 0.3), ('he', 0.3)]}
    lexicon = ProbLexicon(Article="the [0.5] | a [0.25] | an [0.25]",
                          Pronoun="i [0.4] | you [0.3] | he [0.3]")
    assert lexicon == check


def test_prob_grammar():
    rules = ProbRules(A="B C [0.3] | D E [0.7]", B="E [0.1] | a [0.2] | b c [0.7]")
    lexicon = ProbLexicon(Article="the [0.5] | a [0.25] | an [0.25]",
                          Pronoun="i [0.4] | you [0.3] | he [0.3]")
    grammar = ProbGrammar("Simplegram", rules, lexicon)

    assert grammar.rewrites_for('A') == [(['B', 'C'], 0.3), (['D', 'E'], 0.7)]
    assert grammar.isa('the', 'Article')

    grammar = nlp.E_Prob_Chomsky
    for rule in grammar.cnf_rules():
        assert len(rule) == 4


def test_prob_generation():
    lexicon = ProbLexicon(Verb="am [0.5] | are [0.25] | is [0.25]",
                          Pronoun="i [0.4] | you [0.3] | he [0.3]")

    rules = ProbRules(
        S="Verb [0.5] | More [0.3] | Pronoun [0.1] | nobody is here [0.1]",
        More="Pronoun Verb [0.7] | Pronoun Pronoun [0.3]"
    )

    grammar = ProbGrammar("Simplegram", rules, lexicon)

    sentence = grammar.generate_random('S')
    assert len(sentence) == 2


def test_chart_parsing():
    chart = Chart(nlp.E0)
    parses = chart.parses('the stench is in 2 2')
    assert len(parses) == 1


def test_CYK_parse():
    grammar = nlp.E_Prob_Chomsky
    words = ['the', 'robot', 'is', 'good']
    P = CYK_parse(words, grammar)
    assert len(P) == 52

    grammar = nlp.E_Prob_Chomsky_
    words = ['astronomers', 'saw', 'stars']
    P = CYK_parse(words, grammar)
    assert len(P) == 32


def test_inside_probability():
    # a sentence with one parse tree: the inside probability is that of CYK_parse
    words = ['the', 'robot', 'is', 'good']
    assert inside_probability(words, nlp.E_Prob_Chomsky) == pytest.approx(
        CYK_parse(words, nlp.E_Prob_Chomsky)['S', 0, 4])
    assert inside_probability(words, nlp.E_Prob_Chomsky) == pytest.approx(1 * (0.6 * 0.5 * 0.4) * (0.5 * 0.5 * 0.5))
    # a grammar that is not in CNF is converted first: "he is" has the only parse
    # S -> NP VP, NP -> Pronoun, VP -> Verb
    assert inside_probability(['he', 'is'], nlp.E_Prob) == pytest.approx(0.6 * (0.2 * 0.3) * (0.3 * 0.5))
    # the PP attaches to the VP or to the NP: the probability is the sum of the two trees
    he, is_, the_robot = 0.2 * 0.3, 0.3 * 0.5, 0.15 * 0.5 * 0.4
    pp = 1 * 0.3 * (0.15 * 0.5 * 0.2)
    vp_attachment = 0.15 * (0.2 * is_ * the_robot) * pp
    np_attachment = 0.2 * is_ * (0.15 * the_robot * pp)
    words = 'he is the robot in the fence'.split()
    assert inside_probability(words, nlp.E_Prob) == pytest.approx(0.6 * he * (vp_attachment + np_attachment))
    # a sentence the grammar does not generate
    assert inside_probability(['is', 'he'], nlp.E_Prob) == 0


def test_subspan():
    spans = subspan(3)
    assert spans.__next__() == (1, 1, 2)
    assert spans.__next__() == (2, 2, 3)
    assert spans.__next__() == (1, 1, 3)
    assert spans.__next__() == (1, 2, 3)


def test_text_parsing():
    # NB: canonical nlp.E0 has the adjective "smelly" (not "dead" as in the 4e grammar)
    words = ["the", "wumpus", "is", "smelly"]
    grammar = nlp.E0
    assert astar_search_parsing(words, grammar) == 'S'
    assert beam_search_parsing(words, grammar) == 'S'
    words = ["the", "is", "wupus", "smelly"]
    assert astar_search_parsing(words, grammar) is False
    assert beam_search_parsing(words, grammar) is False


# ______________________________________________________________________________
# Data Setup

test_html = """Keyword String 1: A man is a male human.
            Keyword String 2: Like most other male mammals, a man inherits an
            X from his mom and a Y from his dad.
            Links:
            href="https://google.com.au"
            < href="/wiki/TestThing" > href="/wiki/TestBoy"
            href="/wiki/TestLiving" href="/wiki/TestMan" >"""
test_html2 = "a mom and a dad"
test_html3 = """
            <!DOCTYPE html>
            <html>
            <head>
            <title>Page Title</title>
            </head>
            <body>

            <p>AIMA book</p>

            </body>
            </html>
            """

pA = Page("A", ["B", "C", "E"], ["D"], 1, 6)
pB = Page("B", ["E"], ["A", "C", "D"], 2, 5)
pC = Page("C", ["B", "E"], ["A", "D"], 3, 4)
pD = Page("D", ["A", "B", "C", "E"], [], 4, 3)
pE = Page("E", [], ["A", "B", "C", "D", "F"], 5, 2)
pF = Page("F", ["E"], [], 6, 1)
page_dict = {pA.address: pA, pB.address: pB, pC.address: pC,
            pD.address: pD, pE.address: pE, pF.address: pF}
nlp.pages_index = page_dict
nlp.pages_content = {pA.address: test_html, pB.address: test_html2,
                    pC.address: test_html, pD.address: test_html2,
                    pE.address: test_html, pF.address: test_html2}


# This test takes a long time (> 60 secs)
# def test_load_page_html():
#     # first format all the relative URLs with the base URL
#     addresses = [example_pages_set[0] + x for x in example_pages_set[1:]]
#     loaded_pages = load_page_html(addresses)
#     rel_urls = ['Ancient_Greek','Ethics','Plato','Theology']
#     full_urls = ["https://en.wikipedia.org/wiki/"+x for x in rel_urls]
#     assert all(x in loaded_pages for x in full_urls)
#     assert all(loaded_pages.get(key,"") != "" for key in addresses)


@patch('urllib.request.urlopen', return_value=BytesIO(test_html3.encode()))
def test_strip_raw_html(html_mock):
    addr = "https://en.wikipedia.org/wiki/Ethics"
    a_page = load_page_html([addr])
    some_html = a_page[addr]
    stripped_html = strip_raw_html(some_html)
    assert "<head>" not in stripped_html and "</head>" not in stripped_html
    assert "AIMA book" in some_html and "AIMA book" in stripped_html


def test_determine_inlinks():
    assert set(determine_inlinks(pA)) == set(['B', 'C', 'E'])
    assert set(determine_inlinks(pE)) == set([])
    assert set(determine_inlinks(pF)) == set(['E'])


def test_find_outlinks_wiki():
    test_page = page_dict[pA.address]
    outlinks = find_outlinks(test_page, handle_urls=only_wikipedia_urls)
    assert "https://en.wikipedia.org/wiki/TestThing" in outlinks
    assert "https://en.wikipedia.org/wiki/TestThing" in outlinks
    assert "https://google.com.au" not in outlinks


# ______________________________________________________________________________
# HITS Helper Functions


def test_expand_pages():
    pages = {k: page_dict[k] for k in ('F')}
    pages_two = {k: page_dict[k] for k in ('A', 'E')}
    expanded_pages = expand_pages(pages)
    assert all(x in expanded_pages for x in ['F', 'E'])
    assert all(x not in expanded_pages for x in ['A', 'B', 'C', 'D'])
    expanded_pages = expand_pages(pages_two)
    print(expanded_pages)
    assert all(x in expanded_pages for x in ['A', 'B', 'C', 'D', 'E', 'F'])


def test_relevant_pages():
    pages = relevant_pages("his dad")
    assert all((x in pages) for x in ['A', 'C', 'E'])
    assert all((x not in pages) for x in ['B', 'D', 'F'])
    pages = relevant_pages("mom and dad")
    assert all((x in pages) for x in ['A', 'B', 'C', 'D', 'E', 'F'])
    pages = relevant_pages("philosophy")
    assert all((x not in pages) for x in ['A', 'B', 'C', 'D', 'E', 'F'])


def test_normalize():
    normalize(page_dict)
    print(page.hub for addr, page in nlp.pages_index.items())
    expected_hub = [1 / 91 ** 0.5, 2 / 91 ** 0.5, 3 / 91 ** 0.5, 4 / 91 ** 0.5, 5 / 91 ** 0.5,
                    6 / 91 ** 0.5]  # Works only for sample data above
    expected_auth = list(reversed(expected_hub))
    assert len(expected_hub) == len(expected_auth) == len(nlp.pages_index)
    assert expected_hub == [page.hub for addr, page in sorted(nlp.pages_index.items())]
    assert expected_auth == [page.authority for addr, page in sorted(nlp.pages_index.items())]


def test_detect_convergence():
    # run detect_convergence once to initialise history
    convergence = ConvergenceDetector()
    convergence()
    assert convergence()  # values haven't changed so should return True
    # make tiny increase/decrease to all values
    for _, page in nlp.pages_index.items():
        page.hub += 0.0003
        page.authority += 0.0004
    # retest function with values. Should still return True
    assert convergence()
    for _, page in nlp.pages_index.items():
        page.hub += 3000000
        page.authority += 3000000
    # retest function with values. Should now return false
    assert not convergence()


def test_get_inlinks():
    inlnks = get_in_links(page_dict['A'])
    assert sorted(inlnks) == page_dict['A'].inlinks


def test_get_outlinks():
    outlnks = get_out_links(page_dict['A'])
    assert sorted(outlnks) == page_dict['A'].outlinks


def test_HITS():
    HITS('inherit')
    auth_list = [pA.authority, pB.authority, pC.authority, pD.authority, pE.authority, pF.authority]
    hub_list = [pA.hub, pB.hub, pC.hub, pD.hub, pE.hub, pF.hub]
    assert max(auth_list) == pD.authority
    assert max(hub_list) == pE.hub



def test_HITS_converges_on_the_query_pages():
    # convergence is measured on the pages of the query: many other indexed
    # pages, whose scores never change, must not stop the iterations early
    HITS('inherit')
    expected = [v for p in (pA, pB, pC, pD, pE, pF) for v in (p.authority, p.hub)]
    others = {'X%d' % i: Page('X%d' % i, [], []) for i in range(1000)}
    with patch.dict(nlp.pages_index, others), \
            patch.dict(nlp.pages_content, {addr: '' for addr in others}):
        HITS('inherit')
    assert [v for p in (pA, pB, pC, pD, pE, pF) for v in (p.authority, p.hub)] == pytest.approx(expected)


def test_HITS_without_relevant_pages():
    # no page contains the query, so there is no page to score
    assert HITS('philosophy') == {}


def test_HITS_on_a_single_page():
    # a page without links has no hub and no authority, and nothing to normalize by
    alone = Page('S', [], [])
    with patch.dict(nlp.pages_index, {'S': alone}), patch.dict(nlp.pages_content, {'S': 'solitary'}):
        assert HITS('solitary') == {'S': alone}
    assert (alone.hub, alone.authority) == (0, 0)


if __name__ == '__main__':
    pytest.main()


def test_sentence_tree():
    # [Figure 23.8]
    assert ' '.join(tree_words(sentence_tree)) == "Her eyes were glazed as if she did n't hear or even see him ."
    assert tree_traces(sentence_tree) == {'1': ['him'], '2': ['Her', 'eyes']}
    assert sentence_tree.root == 'S'
    t = parse_treebank('(S (NP I) (VP saw (NP it)))')
    assert tree_words(t) == ['I', 'saw', 'it'] and tree_traces(t) == {}


# Edge cases

def test_chart_on_empty_and_unknown_input():
    chart = Chart(nlp.E0)
    assert chart.parses('') == []
    assert chart.parses('the qwerty is') == []
    single = Grammar('single', Rules(S='Noun'), Lexicon(Noun='gold'))
    assert len(Chart(single).parses('gold')) == 1


def test_cyk_with_unknown_word_and_single_word():
    P = CYK_parse(['zzz'], nlp.E_Prob_Chomsky)
    assert all(v == 0 for v in P.values())
    grammar = ProbGrammar('one', ProbRules(S='A B [1.0]'), ProbLexicon(A='x [1.0]', B='y [1.0]'))
    assert CYK_parse(['x'], grammar)['A', 0, 1] == 1
    assert CYK_parse(['x', 'y'], grammar)['S', 0, 2] == 1


def test_grammar_with_unknown_category():
    assert nlp.E0.rewrites_for('Nothing') == ()
    assert not nlp.E0.isa('gold', 'Verb') and nlp.E0.isa('gold', 'Noun')


def test_subspan_of_one_word():
    assert list(subspan(1)) == []


def test_to_cnf_grammar():
    cnf = nlp.to_cnf_grammar(nlp.E_Prob)
    for lhs, alts in cnf.rules.items():
        assert all(len(rhs) == 2 for rhs, _ in alts)
        # the probabilities of the rules and words of each symbol still sum to 1
        assert abs(sum(p for _, p in alts) + sum(p for _, p in cnf.lexicon.get(lhs, [])) - 1) < 1e-9
    assert not any('S' in rhs for alts in cnf.rules.values() for rhs, _ in alts)
    # NP -> Pronoun [0.2], Pronoun -> you [0.4]: NP -> you [0.08]
    assert dict(cnf.lexicon['NP'])['you'] == pytest.approx(0.08)
    # a sentence keeps its probability: S -> NP VP [0.6], NP -> you, VP -> is [0.3 * 0.5]
    P = CYK_parse(['you', 'is'], cnf)
    assert P['S', 0, 2] == pytest.approx(0.6 * 0.08 * 0.15)
    # a word inside a longer right-hand side gets a symbol of its own
    g = nlp.to_cnf_grammar(Grammar('G', Rules(S='NP likes NP'), Lexicon(NP='John | Mary')))
    assert g.lexicon['W_likes'] == ['likes'] and g.rules['S'] == [['NP', 'W_likes_NP']]
    assert g.rules['W_likes_NP'] == [['W_likes', 'NP']]
    assert Chart(g).parses('John likes Mary') and not Chart(g).parses('John Mary')
    with pytest.raises(ValueError):
        nlp.to_cnf_grammar(ProbGrammar('loop', ProbRules(S='A [1]', A='B [0.5] | x [0.5]', B='A [1]'),
                                       ProbLexicon(A='x [1]')))


def test_cyk_on_no_words_and_without_a_parse():
    assert dict(CYK_parse([], nlp.E_Prob_Chomsky)) == {}
    grammar = ProbGrammar('one', ProbRules(S='A B [1.0]'), ProbLexicon(A='x [1.0]', B='y [1.0]'))
    # every word is known, but y x is not a sentence
    assert CYK_parse(['y', 'x'], grammar)['S', 0, 2] == 0


def test_sentence_tree_of_one_word_and_of_no_text():
    t = parse_treebank('(S gold)')
    assert t.root == 'S' and tree_words(t) == ['gold'] and tree_traces(t) == {}
    with pytest.raises(ValueError):
        parse_treebank('')


def test_parsing_as_search_on_no_words_and_one_word():
    # no word cannot be reduced to S
    assert astar_search_parsing([], nlp.E0) is False and beam_search_parsing([], nlp.E0) is False
    single = Grammar('single', Rules(S='Noun'), Lexicon(Noun='gold'))
    assert astar_search_parsing(['gold'], single) == 'S' and beam_search_parsing(['gold'], single) == 'S'


def test_empty_grammar():
    empty = Grammar('empty', Rules(), Lexicon())
    assert empty.rules == {} and empty.rewrites_for('S') == ()
    assert empty.generate_random() == 'S'  # S has no rewrite, so it stays as it is
    assert Chart(empty).parses('a') == []


def test_probabilistic_grammar_with_an_unknown_word_and_a_rule_of_probability_zero():
    grammar = ProbGrammar('p', ProbRules(S='A [1.0]'), ProbLexicon(A='x [1.0] | z [0.0]'))
    assert not grammar.isa('zzz', 'A') and grammar.rewrites_for('Q') == ()
    # z is in the lexicon with probability 0: it is never generated, and has probability 0
    assert all(grammar.generate_random() == ('x', 1.0) for _ in range(20))
    assert CYK_parse(['z'], grammar)['A', 0, 1] == 0 and CYK_parse(['x'], grammar)['A', 0, 1] == 1
