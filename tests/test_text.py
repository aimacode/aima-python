import random

import numpy as np
import pytest

from aima.text import *
from aima.utils import open_data

random.seed("aima-python")


def test_text_models():
    flatland = open_data("EN-text/flatland.txt").read()
    wordseq = words(flatland)
    P1 = UnigramWordModel(wordseq)
    P2 = NgramWordModel(2, wordseq)
    P3 = NgramWordModel(3, wordseq)

    # Test top
    assert P1.top(5) == [(2081, 'the'), (1479, 'of'),
                         (1021, 'and'), (1008, 'to'),
                         (850, 'a')]

    assert P2.top(5) == [(368, ('of', 'the')), (152, ('to', 'the')),
                         (152, ('in', 'the')), (86, ('of', 'a')),
                         (80, ('it', 'is'))]

    assert P3.top(5) == [(30, ('a', 'straight', 'line')),
                         (19, ('of', 'three', 'dimensions')),
                         (16, ('the', 'sense', 'of')),
                         (13, ('by', 'the', 'sense')),
                         (13, ('as', 'well', 'as'))]

    # Test isclose
    assert np.isclose(P1['the'], 0.0611, rtol=0.001)
    assert np.isclose(P2['of', 'the'], 0.0108, rtol=0.01)
    assert np.isclose(P3['so', 'as', 'to'], 0.000323, rtol=0.001)

    # Test cond_prob.get
    assert P2.cond_prob.get(('went',)) is None
    assert P3.cond_prob['in', 'order'].dictionary == {'to': 6}

    # Test dictionary
    test_string = 'unigram'
    wordseq = words(test_string)
    P1 = UnigramWordModel(wordseq)
    assert P1.dictionary == {('unigram'): 1}

    test_string = 'bigram text'
    wordseq = words(test_string)
    P2 = NgramWordModel(2, wordseq)
    assert P2.dictionary == {('bigram', 'text'): 1}

    test_string = 'test trigram text here'
    wordseq = words(test_string)
    P3 = NgramWordModel(3, wordseq)
    assert ('test', 'trigram', 'text') in P3.dictionary
    assert ('trigram', 'text', 'here') in P3.dictionary


def test_char_models():
    test_string = 'test unigram'
    wordseq = words(test_string)
    P1 = UnigramCharModel(wordseq)

    expected_unigrams = {'n': 1, 's': 1, 'e': 1, 'i': 1, 'm': 1, 'g': 1, 'r': 1, 'a': 1, 't': 2, 'u': 1}
    assert len(P1.dictionary) == len(expected_unigrams)
    for char in test_string.replace(' ', ''):
        assert char in P1.dictionary

    test_string = 'alpha beta'
    wordseq = words(test_string)
    P1 = NgramCharModel(1, wordseq)

    assert len(P1.dictionary) == len(set(test_string))
    for char in set(test_string):
        assert tuple(char) in P1.dictionary

    test_string = 'bigram'
    wordseq = words(test_string)
    P2 = NgramCharModel(2, wordseq)

    expected_bigrams = {(' ', 'b'): 1, ('b', 'i'): 1, ('i', 'g'): 1, ('g', 'r'): 1, ('r', 'a'): 1, ('a', 'm'): 1}

    assert len(P2.dictionary) == len(expected_bigrams)
    for bigram, count in expected_bigrams.items():
        assert bigram in P2.dictionary
        assert P2.dictionary[bigram] == count

    test_string = 'bigram bigram'
    wordseq = words(test_string)
    P2 = NgramCharModel(2, wordseq)

    expected_bigrams = {(' ', 'b'): 2, ('b', 'i'): 2, ('i', 'g'): 2, ('g', 'r'): 2, ('r', 'a'): 2, ('a', 'm'): 2}

    assert len(P2.dictionary) == len(expected_bigrams)
    for bigram, count in expected_bigrams.items():
        assert bigram in P2.dictionary
        assert P2.dictionary[bigram] == count

    test_string = 'trigram'
    wordseq = words(test_string)
    P3 = NgramCharModel(3, wordseq)
    expected_trigrams = {(' ', 't', 'r'): 1, ('t', 'r', 'i'): 1,
                         ('r', 'i', 'g'): 1, ('i', 'g', 'r'): 1,
                         ('g', 'r', 'a'): 1, ('r', 'a', 'm'): 1}

    assert len(P3.dictionary) == len(expected_trigrams)
    for bigram, count in expected_trigrams.items():
        assert bigram in P3.dictionary
        assert P3.dictionary[bigram] == count

    test_string = 'trigram trigram trigram'
    wordseq = words(test_string)
    P3 = NgramCharModel(3, wordseq)
    expected_trigrams = {(' ', 't', 'r'): 3, ('t', 'r', 'i'): 3,
                         ('r', 'i', 'g'): 3, ('i', 'g', 'r'): 3,
                         ('g', 'r', 'a'): 3, ('r', 'a', 'm'): 3}

    assert len(P3.dictionary) == len(expected_trigrams)
    for bigram, count in expected_trigrams.items():
        assert bigram in P3.dictionary
        assert P3.dictionary[bigram] == count


def test_samples():
    story = open_data("EN-text/flatland.txt").read()
    story += open_data("gutenberg.txt").read()
    wordseq = words(story)
    P1 = UnigramWordModel(wordseq)
    P2 = NgramWordModel(2, wordseq)
    P3 = NgramWordModel(3, wordseq)

    s1 = P1.samples(10)
    s2 = P3.samples(10)
    s3 = P3.samples(10)

    assert len(s1.split(' ')) == 10
    assert len(s2.split(' ')) == 10
    assert len(s3.split(' ')) == 10


def test_viterbi_segmentation():
    flatland = open_data("EN-text/flatland.txt").read()
    wordseq = words(flatland)
    P = UnigramWordModel(wordseq)
    text = "itiseasytoreadwordswithoutspaces"

    s, p = viterbi_segment(text, P)
    assert s == [
        'it', 'is', 'easy', 'to', 'read', 'words', 'without', 'spaces']


def test_shift_encoding():
    code = shift_encode("This is a secret message.", 17)

    assert code == 'Kyzj zj r jvtivk dvjjrxv.'


def test_shift_decoding():
    flatland = open_data("EN-text/flatland.txt").read()
    ring = ShiftDecoder(flatland)
    msg = ring.decode('Kyzj zj r jvtivk dvjjrxv.')

    assert msg == 'This is a secret message.'


def test_permutation_decoder():
    gutenberg = open_data("gutenberg.txt").read()
    flatland = open_data("EN-text/flatland.txt").read()

    pd = PermutationDecoder(canonicalize(gutenberg))
    assert pd.decode('aba') in ('ece', 'ete', 'tat', 'tit', 'txt')

    pd = PermutationDecoder(canonicalize(flatland))
    assert pd.decode('aba') in (
        'ded', 'did', 'ece', 'ele', 'eme', 'ere', 'eve', 'eye', 'iti', 'mom', 'ses', 'tat', 'tit')


def test_permutation_decoder_score():
    flatland = canonicalize(open_data("EN-text/flatland.txt").read())
    pd = PermutationDecoder(flatland)
    # letter bigrams are known to the model
    assert pd.P2['th'] > 0
    # the score of a long text does not underflow: the identity code scores
    # better (lower) than a code swapping two frequent letters
    pd.ciphertext = canonicalize(flatland[:5000])
    pd.chardomain = {c for c in pd.ciphertext if c != ' '}
    identity = pd.score({})
    swapped = pd.score({'e': 't', 't': 'e'})
    assert identity != 0 and identity < swapped


def test_rot13_encoding():
    code = rot13('Hello, world!')

    assert code == 'Uryyb, jbeyq!'


def test_rot13_decoding():
    flatland = open_data("EN-text/flatland.txt").read()
    ring = ShiftDecoder(flatland)
    msg = ring.decode(rot13('Hello, world!'))

    assert msg == 'Hello, world!'


def test_counting_probability_distribution():
    D = CountingProbDist()

    for i in range(10000):
        D.add(random.choice('123456'))

    ps = [D[n] for n in '123456']

    assert 1 / 7 <= min(ps) <= max(ps) <= 1 / 5


def test_ir_system():
    from collections import namedtuple
    Results = namedtuple('IRResults', ['score', 'url'])

    uc = UnixConsultant()

    def verify_query(query, expected):
        assert len(expected) == len(query)

        for expected, (score, d) in zip(expected, query):
            doc = uc.documents[d]
            assert "{0:.2f}".format(
                expected.score) == "{0:.2f}".format(score * 100)
            assert os.path.basename(expected.url) == os.path.basename(doc.url)

        return True

    q1 = uc.query("how do I remove a file")
    assert verify_query(q1, [
        Results(76.83, "aima-data/MAN/rm.txt"),
        Results(67.83, "aima-data/MAN/tar.txt"),
        Results(67.79, "aima-data/MAN/cp.txt"),
        Results(66.58, "aima-data/MAN/zip.txt"),
        Results(64.58, "aima-data/MAN/gzip.txt"),
        Results(63.74, "aima-data/MAN/pine.txt"),
        Results(62.95, "aima-data/MAN/shred.txt"),
        Results(57.46, "aima-data/MAN/pico.txt"),
        Results(43.38, "aima-data/MAN/login.txt"),
        Results(41.93, "aima-data/MAN/ln.txt")])

    q2 = uc.query("how do I delete a file")
    assert verify_query(q2, [
        Results(75.47, "aima-data/MAN/diff.txt"),
        Results(69.12, "aima-data/MAN/pine.txt"),
        Results(63.56, "aima-data/MAN/tar.txt"),
        Results(60.63, "aima-data/MAN/zip.txt"),
        Results(57.46, "aima-data/MAN/pico.txt"),
        Results(51.28, "aima-data/MAN/shred.txt"),
        Results(26.72, "aima-data/MAN/tr.txt")])

    q3 = uc.query("email")
    assert verify_query(q3, [
        Results(18.39, "aima-data/MAN/pine.txt"),
        Results(12.01, "aima-data/MAN/info.txt"),
        Results(9.89, "aima-data/MAN/pico.txt"),
        Results(8.73, "aima-data/MAN/grep.txt"),
        Results(8.07, "aima-data/MAN/zip.txt")])

    q4 = uc.query("word count for files")
    assert verify_query(q4, [
        Results(128.15, "aima-data/MAN/grep.txt"),
        Results(94.20, "aima-data/MAN/find.txt"),
        Results(81.71, "aima-data/MAN/du.txt"),
        Results(55.45, "aima-data/MAN/ps.txt"),
        Results(53.42, "aima-data/MAN/more.txt"),
        Results(42.00, "aima-data/MAN/dd.txt"),
        Results(12.85, "aima-data/MAN/who.txt")])

    q5 = uc.query("learn: date")
    assert verify_query(q5, [])

    q6 = uc.query("2003")
    assert verify_query(q6, [
        Results(14.58, "aima-data/MAN/pine.txt"),
        Results(11.62, "aima-data/MAN/jar.txt")])


def test_IRSystem():
    ir = IRSystem(stopwords='the a of')
    ir.index_document('Cats\nthe cat sat on the mat', 'cats.txt')
    ir.index_document('Dogs\nthe dog chased the cat and the cat ran', 'dogs.txt')
    ir.index_document('Birds\nbirds fly', 'birds.txt')
    assert [d.title for d in ir.documents] == ['Cats', 'Dogs', 'Birds']
    assert ir.documents[1].nwords == 10 and ir.index['cat'] == {0: 1, 1: 2} and 'the' not in ir.index
    # score = log(1 + count) / log(1 + document length): log 3 / log 11 beats log 2 / log 8
    results = ir.query('the cat')
    assert [docid for _, docid in results] == [1, 0]
    assert results[0][0] == pytest.approx(np.log(3) / np.log(11))
    assert results[1][0] == pytest.approx(np.log(2) / np.log(8))
    assert ir.query('cat', n=1) == results[:1]
    # only the documents with the rarest query word are candidates
    assert [docid for _, docid in ir.query('cat mat')] == [0]
    assert ir.query('birds fly')[0][1] == 2
    assert ir.query('zebra') == []


def test_words():
    assert words("``EGAD!'' Edgar cried.") == ['egad', 'edgar', 'cried']


def test_canonicalize():
    assert canonicalize("``EGAD!'' Edgar cried.") == 'egad edgar cried'


def test_translate():
    text = 'orange apple lemon '
    func = lambda x: ('s ' + x) if x == ' ' else x

    assert translate(text, func) == 'oranges  apples  lemons  '


def test_bigrams():
    assert bigrams('this') == ['th', 'hi', 'is']
    assert bigrams(['this', 'is', 'a', 'test']) == [['this', 'is'], ['is', 'a'], ['a', 'test']]


if __name__ == '__main__':
    pytest.main()


# Edge cases

def test_models_on_empty_and_single_word_input():
    assert UnigramWordModel([]).n_obs == 0
    assert NgramWordModel(2, ['alone']).n_obs == 0  # one word has no bigram
    P = UnigramWordModel(['only'])
    assert P['only'] == 1 and P['other'] == 0
    assert P.samples(3) == 'only only only'


def test_viterbi_segment_edge_cases():
    P = UnigramWordModel(['a', 'b'])
    assert viterbi_segment('', P) == ([], 1.0)
    assert viterbi_segment('ab', P) == (['a', 'b'], 0.25)
    words_, probability = viterbi_segment('zz', P)
    assert probability == 0


def test_shift_encode_zero_and_full_shift():
    assert shift_encode('Hello', 0) == 'Hello'
    assert shift_encode('Hello', 26) == 'Hello'


def test_words_and_canonicalize_on_empty_text():
    assert words('') == []
    assert canonicalize('') == ''


def test_ir_system_without_matches():
    ir = IRSystem()
    ir.index_document('Cats\na tiny document about cats', 'doc')  # the first line is the title
    assert ir.query('dogs') == []


def test_viterbi_segment_of_a_single_word():
    assert viterbi_segment('a', UnigramWordModel(['a', 'b'])) == (['a'], 0.5)


def test_char_models_on_no_words_one_word_and_an_unknown_ngram():
    empty = NgramCharModel(2, [])
    assert empty.n_obs == 0 and empty[(' ', 'a')] == 0
    # one word gives the bigram of the space marker and its letter
    one = NgramCharModel(2, ['a'])
    assert one.dictionary == {(' ', 'a'): 1} and one[(' ', 'a')] == 1
    assert one[('z', 'q')] == 0


def test_ir_system_with_an_empty_query_and_no_results():
    ir = IRSystem()
    assert ir.query('cats') == []
    ir.index_document('Cats\ncats cats', 'doc')
    # no word left once the stopwords are dropped (this raised ValueError)
    assert ir.query('') == [] and ir.query('the') == []
    assert ir.query('cats', n=0) == []
    assert ir.query('cats') == [(1.0, 0)]


def test_decoders_on_empty_and_single_letter_text():
    assert ShiftDecoder('the quick brown fox').decode('') == ''
    assert PermutationDecoder('the quick brown fox').decode('') == ''
    # the only letter of the training text that stands alone as a word
    assert PermutationDecoder('a a a the').decode('q') == 'a'
