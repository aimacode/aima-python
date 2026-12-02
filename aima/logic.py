"""
Representations and Inference for Logic. (Chapters 7-9, 12)

Covers both Propositional and First-Order Logic. First we have four
important data types:

    KB            Abstract class holds a knowledge base of logical expressions
    KB_Agent      Abstract class subclasses agents.Agent
    Expr          A logical expression, imported from utils.py
    substitution  Implemented as a dictionary of var:value pairs, {x:1, y:x}

Be careful: some functions take an Expr as argument, and some take a KB.

Logical expressions can be created with Expr, imported from utils, or with expr,
which adds the capability to write a string that uses
the connectives ==>, <==, <=>, or <=/=>. But be careful: these have the
operator precedence of commas; you may need to add parens to make precedence work.
See logic.ipynb for examples.

Then we implement various functions for doing logical inference:

    pl_true          Evaluate a propositional logical sentence in a model
    tt_entails       Say if a statement is entailed by a KB
    pl_resolution    Do resolution on propositional sentences
    dpll_satisfiable See if a propositional sentence is satisfiable
    WalkSAT          Try to find a solution for a set of clauses

And a few other functions:

    to_cnf           Convert to conjunctive normal form
    unify            Do unification of two FOL sentences
    diff, simp       Symbolic differentiation and simplification
"""

import heapq
import itertools
import random
import sys
from collections import defaultdict, Counter

import networkx as nx

from aima.agents import Agent, Glitter, Bump, Stench, Breeze, Scream
from aima.csp import parse_neighbors, UniversalDict
from aima.search import astar_search, PlanRoute
from aima.utils import remove_all, unique, first, probability, isnumber, issequence, Expr, expr, subexpressions, extend


class KB:
    """A knowledge base to which you can tell and ask sentences.
    To create a KB, first subclass this class and implement
    tell, ask_generator, and retract. Why ask_generator instead of ask?
    The book is a bit vague on what ask means --
    For a Propositional Logic KB, ask(P & Q) returns True or False, but for an
    FOL KB, something like ask(Brother(x, y)) might return many substitutions
    such as {x: Cain, y: Abel}, {x: Abel, y: Cain}, {x: George, y: Jeb}, etc.
    So ask_generator generates these one at a time, and ask either returns the
    first one or returns False."""

    def __init__(self, sentence=None):
        if sentence:
            self.tell(sentence)

    def tell(self, sentence):
        """Add the sentence to the KB."""
        raise NotImplementedError

    def ask(self, query):
        """Return a substitution that makes the query true, or, failing that, return False."""
        return first(self.ask_generator(query), default=False)

    def ask_generator(self, query):
        """Yield all the substitutions that make query true."""
        raise NotImplementedError

    def retract(self, sentence):
        """Remove sentence from the KB."""
        raise NotImplementedError


class PropKB(KB):
    """A KB for propositional logic. Inefficient, with no indexing."""

    def __init__(self, sentence=None):
        self.clauses = []
        super().__init__(sentence)

    def tell(self, sentence):
        """Add the sentence's clauses to the KB."""
        self.clauses.extend(conjuncts(to_cnf(sentence)))

    def ask_generator(self, query):
        """Yield the empty substitution {} if KB entails query; else no results."""
        if tt_entails(Expr('&', *self.clauses), query):
            yield {}

    def ask_if_true(self, query):
        """Return True if the KB entails query, else return False."""
        for _ in self.ask_generator(query):
            return True
        return False

    def retract(self, sentence):
        """Remove the sentence's clauses from the KB."""
        for c in conjuncts(to_cnf(sentence)):
            if c in self.clauses:
                self.clauses.remove(c)


# ______________________________________________________________________________


def KBAgentProgram(kb):
    """
    [Figure 7.1]
    A generic logical knowledge-based agent program. It returns the action that
    ASK binds in ShouldDo(action, t), or None (no action) when the knowledge base
    entails none, in which case there is no action sentence to tell.
    """
    steps = itertools.count()

    def program(percept):
        t = next(steps)
        kb.tell(make_percept_sentence(percept, t))
        answer = kb.ask(make_action_query(t))
        if not answer:
            return None
        action = answer[expr('action')]
        kb.tell(make_action_sentence(action, t))
        return action

    def make_percept_sentence(percept, t):
        return Expr('Percept')(percept, t)

    def make_action_query(t):
        return expr('ShouldDo(action, {})'.format(t))

    def make_action_sentence(action, t):
        return Expr('Did')(action, t)

    return program


def is_symbol(s):
    """A string s is a symbol if it starts with an alphabetic char.
    >>> is_symbol('R2D2')
    True
    """
    return isinstance(s, str) and s[:1].isalpha()


def is_var_symbol(s):
    """A logic variable symbol is an initial-lowercase string.
    >>> is_var_symbol('EXE')
    False
    """
    return is_symbol(s) and s[0].islower()


def is_prop_symbol(s):
    """A proposition logic symbol is an initial-uppercase string.
    >>> is_prop_symbol('exe')
    False
    """
    return is_symbol(s) and s[0].isupper()


def gensym(prefix='s_'):
    """Return a fresh logic symbol with a unique name, like Lisp's ``gensym`` [#230].

    Successive calls return distinct symbols ``s_0``, ``s_1``, ``s_2``, ... -- handy
    for building an array or dict of symbols, or for standardizing apart. Pass a
    ``prefix`` to control the name stem.
    """
    gensym.counter += 1
    return Expr(prefix + str(gensym.counter))


gensym.counter = -1


def variables(s):
    """Return a set of the variables in expression s.
    >>> variables(expr('F(x, x) & G(x, y) & H(y, z) & R(A, z, 2)')) == {x, y, z}
    True
    """
    return {x for x in subexpressions(s) if is_variable(x)}


def is_definite_clause(s):
    """Returns True for exprs s of the form A & B & ... & C ==> D,
    where all literals are positive. In clause form, this is
    ~A | ~B | ... | ~C | D, where exactly one clause is positive.
    >>> is_definite_clause(expr('Farmer(Mac)'))
    True
    """
    if is_symbol(s.op):
        return True
    elif s.op == '==>':
        antecedent, consequent = s.args
        return is_symbol(consequent.op) and all(is_symbol(arg.op) for arg in conjuncts(antecedent))
    else:
        return False


def parse_definite_clause(s):
    """Return the antecedents and the consequent of a definite clause."""
    assert is_definite_clause(s)
    if is_symbol(s.op):
        return [], s
    else:
        antecedent, consequent = s.args
        return conjuncts(antecedent), consequent


# Useful constant Exprs used in examples and code:
A, B, C, D, E, F, G, P, Q, a, x, y, z, u = map(Expr, 'ABCDEFGPQaxyzu')


# ______________________________________________________________________________


def tt_entails(kb, alpha):
    """
    [Figure 7.10]
    Does kb entail the sentence alpha? Use truth tables. For propositional
    kb's and sentences. Note that the 'kb' should be an Expr which is a
    conjunction of clauses.
    >>> tt_entails(expr('P & Q'), expr('Q'))
    True
    """
    assert not variables(alpha)
    symbols = list(prop_symbols(kb & alpha))
    return tt_check_all(kb, alpha, symbols, {})


def tt_check_all(kb, alpha, symbols, model):
    """Auxiliary routine to implement tt_entails."""
    if not symbols:
        if pl_true(kb, model):
            result = pl_true(alpha, model)
            assert result in (True, False)
            return result
        else:
            return True
    else:
        P, rest = symbols[0], symbols[1:]
        return (tt_check_all(kb, alpha, rest, extend(model, P, True)) and
                tt_check_all(kb, alpha, rest, extend(model, P, False)))


def prop_symbols(x):
    """Return the set of all propositional symbols in x."""
    if not isinstance(x, Expr):
        return set()
    elif is_prop_symbol(x.op):
        return {x}
    else:
        return {symbol for arg in x.args for symbol in prop_symbols(arg)}


def constant_symbols(x):
    """Return the set of all constant symbols in x."""
    if not isinstance(x, Expr):
        return set()
    elif is_prop_symbol(x.op) and not x.args:
        return {x}
    else:
        return {symbol for arg in x.args for symbol in constant_symbols(arg)}


def predicate_symbols(x):
    """Return a set of (symbol_name, arity) in x.
    All symbols (even functional) with arity > 0 are considered."""
    if not isinstance(x, Expr) or not x.args:
        return set()
    pred_set = {(x.op, len(x.args))} if is_prop_symbol(x.op) else set()
    pred_set.update({symbol for arg in x.args for symbol in predicate_symbols(arg)})
    return pred_set


def tt_true(s):
    """Is a propositional sentence a tautology?
    >>> tt_true('P | ~P')
    True
    """
    s = expr(s)
    return tt_entails(True, s)


def pl_true(exp, model={}):
    """Return True if the propositional logic expression is true in the model,
    and False if it is false. If the model does not specify the value for
    every proposition, this may return None to indicate 'not obvious';
    this may happen even when the expression is tautological.
    >>> pl_true(P, {}) is None
    True
    """
    if exp in (True, False):
        return exp
    op, args = exp.op, exp.args
    if is_prop_symbol(op):
        return model.get(exp)
    elif op == '~':
        p = pl_true(args[0], model)
        if p is None:
            return None
        else:
            return not p
    elif op == '|':
        result = False
        for arg in args:
            p = pl_true(arg, model)
            if p is True:
                return True
            if p is None:
                result = None
        return result
    elif op == '&':
        result = True
        for arg in args:
            p = pl_true(arg, model)
            if p is False:
                return False
            if p is None:
                result = None
        return result
    p, q = args
    if op == '==>':
        return pl_true(Expr('|', Expr('~', p), q), model)
    elif op == '<==':
        return pl_true(Expr('|', p, Expr('~', q)), model)
    pt = pl_true(p, model)
    if pt is None:
        return None
    qt = pl_true(q, model)
    if qt is None:
        return None
    if op == '<=>':
        return pt == qt
    elif op == '^':  # xor or 'not equivalent'
        return pt != qt
    else:
        raise ValueError('Illegal operator in logic expression' + str(exp))


# ______________________________________________________________________________

# Convert to Conjunctive Normal Form (CNF)


def to_cnf(s):
    """
    [Page 253]
    Convert a propositional logical sentence to conjunctive normal form.
    That is, to the form ((A | ~B | ...) & (B | C | ...) & ...)
    >>> to_cnf('~(B | C)')
    (~B & ~C)
    """
    s = expr(s)
    if isinstance(s, str):
        s = expr(s)
    s = eliminate_implications(s)  # Steps 1, 2 from p. 253
    s = move_not_inwards(s)  # Step 3
    return distribute_and_over_or(s)  # Step 4


def eliminate_implications(s):
    r"""Change implications into equivalent form with only &, \|, and ~ as logical operators."""
    s = expr(s)
    if isinstance(s, bool) or not s.args or is_symbol(s.op):
        return s  # Atoms and the constants True and False are unchanged.
    args = list(map(eliminate_implications, s.args))
    a, b = args[0], args[-1]
    if s.op == '==>':
        return _or(b, _not(a))
    elif s.op == '<==':
        return _or(a, _not(b))
    elif s.op == '<=>':
        return _and(_or(a, _not(b)), _or(b, _not(a)))
    elif s.op == '^':
        assert len(args) == 2  # TODO: relax this restriction
        return _or(_and(a, _not(b)), _and(_not(a), b))
    elif s.op == '~':
        return _not(a)
    elif s.op == '&':
        return _and(*args)
    else:
        assert s.op == '|'
        return _or(*args)


def _not(a):
    """~a, with ~True = False and ~False = True."""
    return (not a) if isinstance(a, bool) else ~a


def _and(*args):
    """The conjunction of args, simplified: False if one of them is False, and
    without the conjuncts True."""
    if any(a is False for a in args):
        return False
    args = [a for a in args if a is not True]
    return Expr('&', *args) if len(args) > 1 else (args[0] if args else True)


def _or(*args):
    """The disjunction of args, simplified: True if one of them is True, and
    without the disjuncts False."""
    if any(a is True for a in args):
        return True
    args = [a for a in args if a is not False]
    return Expr('|', *args) if len(args) > 1 else (args[0] if args else False)


def move_not_inwards(s):
    """Rewrite sentence s by moving negation sign inward.
    >>> move_not_inwards(~(A | B))
    (~A & ~B)
    """
    s = expr(s)
    if isinstance(s, bool):
        return s
    if s.op == '~':
        def NOT(b):
            return move_not_inwards(_not(b))

        a = s.args[0]
        if isinstance(a, bool):
            return not a
        if a.op == '~':
            return move_not_inwards(a.args[0])  # ~~A ==> A
        if a.op == '&':
            return associate('|', list(map(NOT, a.args)))
        if a.op == '|':
            return associate('&', list(map(NOT, a.args)))
        return s
    elif is_symbol(s.op) or not s.args:
        return s
    else:
        return Expr(s.op, *list(map(move_not_inwards, s.args)))


def distribute_and_over_or(s):
    """Given a sentence s consisting of conjunctions and disjunctions
    of literals, return an equivalent sentence in CNF.
    >>> distribute_and_over_or((A & B) | C)
    ((A | C) & (B | C))
    """
    s = expr(s)
    if isinstance(s, bool):
        return s
    if s.op == '|':
        s = associate('|', s.args)
        if s.op != '|':
            return distribute_and_over_or(s)
        if len(s.args) == 0:
            return False
        if len(s.args) == 1:
            return distribute_and_over_or(s.args[0])
        conj = first(arg for arg in s.args if arg.op == '&')
        if not conj:
            return s
        others = [a for a in s.args if a is not conj]
        rest = associate('|', others)
        return associate('&', [distribute_and_over_or(c | rest)
                               for c in conj.args])
    elif s.op == '&':
        return associate('&', list(map(distribute_and_over_or, s.args)))
    else:
        return s


def associate(op, args):
    r"""Given an associative op, return an expression with the same
    meaning as Expr(op, \*args), but flattened -- that is, with nested
    instances of the same op promoted to the top level.

    >>> associate('&', [(A&B),(B|C),(B&C)])
    (A & B & (B | C) & B & C)
    >>> associate('|', [A|(B|(C|(A&B)))])
    (A | B | C | (A & B))
    """
    args = dissociate(op, args)
    if len(args) == 0:
        return _op_identity[op]
    elif len(args) == 1:
        return args[0]
    else:
        return Expr(op, *args)


_op_identity = {'&': True, '|': False, '+': 0, '*': 1}


def dissociate(op, args):
    r"""Given an associative op, return a flattened list result such
    that Expr(op, \*result) means the same as Expr(op, \*args).

    >>> dissociate('&', [A & B])
    [A, B]
    """
    result = []

    def collect(subargs):
        for arg in subargs:
            if isinstance(arg, bool) and arg is _op_identity.get(op):
                continue  # True in a conjunction, False in a disjunction
            if isinstance(arg, bool):
                result.append(arg)
            elif arg.op == op:
                collect(arg.args)
            else:
                result.append(arg)

    collect(args)
    return result


def conjuncts(s):
    """Return a list of the conjuncts in the sentence s.
    >>> conjuncts(A & B)
    [A, B]
    >>> conjuncts(A | B)
    [(A | B)]
    """
    return dissociate('&', [s])


def disjuncts(s):
    """Return a list of the disjuncts in the sentence s.
    >>> disjuncts(A | B)
    [A, B]
    >>> disjuncts(A & B)
    [(A & B)]
    """
    return dissociate('|', [s])


# ______________________________________________________________________________


def pl_resolution(kb, alpha):
    """
    [Figure 7.12]
    Propositional-logic resolution: say if alpha follows from KB.
    >>> pl_resolution(horn_clauses_KB, A)
    True
    """
    clauses = kb.clauses + conjuncts(to_cnf(_not(expr(alpha))))
    if False in clauses:
        return True  # the empty clause is already there
    new = set()
    while True:
        n = len(clauses)
        pairs = [(clauses[i], clauses[j])
                 for i in range(n) for j in range(i + 1, n)]
        for (ci, cj) in pairs:
            resolvents = pl_resolve(ci, cj)
            if False in resolvents:
                return True
            new = new.union(set(resolvents))
        if new.issubset(set(clauses)):
            return False
        for c in new:
            if c not in clauses:
                clauses.append(c)


def pl_resolve(ci, cj):
    """Return all clauses that can be obtained by resolving clauses ci and cj."""
    clauses = []
    for di in disjuncts(ci):
        for dj in disjuncts(cj):
            if di == ~dj or ~di == dj:
                clauses.append(associate('|', unique(remove_all(di, disjuncts(ci)) + remove_all(dj, disjuncts(cj)))))
    return clauses


# ______________________________________________________________________________


class PropDefiniteKB(PropKB):
    """A KB of propositional definite clauses."""

    def tell(self, sentence):
        """Add a definite clause to this KB."""
        assert is_definite_clause(sentence), "Must be definite clause"
        self.clauses.append(sentence)

    def ask_generator(self, query):
        """Yield the empty substitution if KB implies query; else nothing."""
        if pl_fc_entails(self, query):
            yield {}

    def retract(self, sentence):
        """Remove the given definite clause from this KB."""
        self.clauses.remove(sentence)

    def clauses_with_premise(self, p):
        """Return a list of the clauses in KB that have p in their premise.
        This could be cached away for O(1) speed, but we'll recompute it."""
        return [c for c in self.clauses if c.op == '==>' and p in conjuncts(c.args[0])]


def pl_fc_entails(kb, q):
    """
    [Figure 7.15]
    Use forward chaining to see if a PropDefiniteKB entails symbol q.
    >>> pl_fc_entails(horn_clauses_KB, expr('Q'))
    True
    """
    count = {c: len(conjuncts(c.args[0])) for c in kb.clauses if c.op == '==>'}
    inferred = defaultdict(bool)
    agenda = [s for s in kb.clauses if is_prop_symbol(s.op)]
    while agenda:
        p = agenda.pop()
        if p == q:
            return True
        if not inferred[p]:
            inferred[p] = True
            for c in kb.clauses_with_premise(p):
                count[c] -= 1
                if count[c] == 0:
                    agenda.append(c.args[1])
    return False


"""
[Figure 7.13]
Simple inference in a wumpus world example
"""
wumpus_world_inference = expr('(B11 <=> (P12 | P21))  &  ~B11')

"""
[Figure 7.16]
Propositional Logic Forward Chaining example
"""
horn_clauses_KB = PropDefiniteKB()
for clause in ['P ==> Q',
               '(L & M) ==> P',
               '(B & L) ==> M',
               '(A & P) ==> L',
               '(A & B) ==> L',
               'A', 'B']:
    horn_clauses_KB.tell(expr(clause))

"""
Definite clauses KB example
"""
definite_clauses_KB = PropDefiniteKB()
for clause in ['(B & F) ==> E',
               '(A & E & F) ==> G',
               '(B & C) ==> F',
               '(A & B) ==> D',
               '(E & F) ==> H',
               '(H & I) ==>J',
               'A', 'B', 'C']:
    definite_clauses_KB.tell(expr(clause))


# ______________________________________________________________________________
# Heuristics for SAT Solvers


def no_branching_heuristic(symbols, clauses):
    """Default DPLL branching rule: pick the first remaining symbol and try True."""
    return first(symbols), True


def min_clauses(clauses):
    """Return the clauses of minimum size (treating units as size 2 for MOMS-style heuristics)."""
    min_len = min(map(lambda c: len(c.args), clauses), default=2)
    return filter(lambda c: len(c.args) == (min_len if min_len > 1 else 2), clauses)


def moms(symbols, clauses):
    """
    MOMS (Maximum Occurrence in clauses of Minimum Size) heuristic
    Returns the literal with the most occurrences in all clauses of minimum size
    """
    scores = Counter(l for c in min_clauses(clauses) for l in prop_symbols(c))
    return max(symbols, key=lambda symbol: scores[symbol]), True


def momsf(symbols, clauses, k=0):
    """
    MOMS alternative heuristic
    If f(x) the number of occurrences of the variable x in clauses with minimum size,
    we choose the variable maximizing [f(x) + f(-x)] * 2^k + f(x) * f(-x)
    Returns x if f(x) >= f(-x) otherwise -x
    """
    scores = Counter(l for c in min_clauses(clauses) for l in disjuncts(c))
    P = max(symbols,
            key=lambda symbol: (scores[symbol] + scores[~symbol]) * pow(2, k) + scores[symbol] * scores[~symbol])
    return P, True if scores[P] >= scores[~P] else False


def posit(symbols, clauses):
    """
    Freeman's POSIT version of MOMs
    Counts the positive x and negative x for each variable x in clauses with minimum size
    Returns x if f(x) >= f(-x) otherwise -x
    """
    scores = Counter(l for c in min_clauses(clauses) for l in disjuncts(c))
    # ties go to the first symbol by name (the order of a set changes with PYTHONHASHSEED)
    P = max(sorted(symbols, key=str), key=lambda symbol: scores[symbol] + scores[~symbol])
    return P, True if scores[P] >= scores[~P] else False


def zm(symbols, clauses):
    """
    Zabih and McAllester's version of MOMs
    Counts the negative occurrences only of each variable x in clauses with minimum size
    """
    scores = Counter(l for c in min_clauses(clauses) for l in disjuncts(c) if l.op == '~')
    return max(symbols, key=lambda symbol: scores[~symbol]), True


def dlis(symbols, clauses):
    """
    DLIS (Dynamic Largest Individual Sum) heuristic
    Choose the variable and value that satisfies the maximum number of unsatisfied clauses
    Like DLCS but we only consider the literal (thus Cp and Cn are individual)
    """
    scores = Counter(l for c in clauses for l in disjuncts(c))
    P = max(symbols, key=lambda symbol: scores[symbol])
    return P, True if scores[P] >= scores[~P] else False


def dlcs(symbols, clauses):
    """
    DLCS (Dynamic Largest Combined Sum) heuristic
    Cp the number of clauses containing literal x
    Cn the number of clauses containing literal -x
    Here we select the variable maximizing Cp + Cn
    Returns x if Cp >= Cn otherwise -x
    """
    scores = Counter(l for c in clauses for l in disjuncts(c))
    P = max(symbols, key=lambda symbol: scores[symbol] + scores[~symbol])
    return P, True if scores[P] >= scores[~P] else False


def jw(symbols, clauses):
    r"""
    Jeroslow-Wang heuristic
    For each literal compute J(l) = \sum{l in clause c} 2^{-\|c\|}
    Return the literal maximizing J
    """
    scores = Counter()
    for c in clauses:
        for l in prop_symbols(c):
            scores[l] += pow(2, -len(c.args))
    return max(symbols, key=lambda symbol: scores[symbol]), True


def jw2(symbols, clauses):
    """
    Two Sided Jeroslow-Wang heuristic
    Compute J(l) also counts the negation of l = J(x) + J(-x)
    Returns x if J(x) >= J(-x) otherwise -x
    """
    scores = Counter()
    for c in clauses:
        for l in disjuncts(c):
            scores[l] += pow(2, -len(c.args))
    P = max(symbols, key=lambda symbol: scores[symbol] + scores[~symbol])
    return P, True if scores[P] >= scores[~P] else False


# ______________________________________________________________________________
# DPLL-Satisfiable [Figure 7.17]


def dpll_satisfiable(s, branching_heuristic=no_branching_heuristic):
    """Check satisfiability of a propositional sentence.
    This differs from the book code in two ways: (1) it returns a model
    rather than True when it succeeds; this is more useful. (2) The
    function find_pure_symbol is passed a list of unknown clauses, rather
    than a list of all clauses and the model; this is more efficient.

    >>> dpll_satisfiable(A |'<=>'| B) == {A: True, B: True}
    True

    The empty set of clauses (the sentence True, e.g., the empty conjunction that
    associate('&', []) returns) is satisfied by the empty model, while False has
    no model.
    """
    s = to_cnf(s)
    if s is True or s is False:
        return {} if s else False
    # the symbols in the order of their names, so that the model found is the same
    # in every run (the order of a set changes with PYTHONHASHSEED)
    return dpll(conjuncts(s), sorted(prop_symbols(s), key=str), {}, branching_heuristic)


def dpll(clauses, symbols, model, branching_heuristic=no_branching_heuristic):
    """[Figure 7.17] The Davis-Putnam-Logemann-Loveland procedure: decide whether
    ``clauses`` are satisfiable by depth-first assignment of ``symbols``, accelerated
    by the pure-symbol and unit-clause heuristics (plus an optional branching
    heuristic). Returns the satisfying model, or False."""
    unknown_clauses = []  # clauses with an unknown truth value
    for c in clauses:
        val = pl_true(c, model)
        if val is False:
            return False
        if val is None:
            unknown_clauses.append(c)
    if not unknown_clauses:
        return model
    P, value = find_pure_symbol(symbols, unknown_clauses)
    if P:
        return dpll(clauses, remove_all(P, symbols), extend(model, P, value), branching_heuristic)
    P, value = find_unit_clause(clauses, model)
    if P:
        return dpll(clauses, remove_all(P, symbols), extend(model, P, value), branching_heuristic)
    P, value = branching_heuristic(symbols, unknown_clauses)
    return (dpll(clauses, remove_all(P, symbols), extend(model, P, value), branching_heuristic) or
            dpll(clauses, remove_all(P, symbols), extend(model, P, not value), branching_heuristic))


def traced_dpll_satisfiable(s, branching_heuristic=no_branching_heuristic):
    """Run dpll_satisfiable(s) and return its result together with the calls of
    dpll it made, so that the search can be replayed step by step: a list of
    ('call', model, depth) and ('return', result, depth) events, in order. The
    calls are observed with a profile hook (sys.setprofile), so dpll runs
    unchanged.
    >>> result, events = traced_dpll_satisfiable(A & ~B)
    >>> [event for event in events if event[0] == 'call'][-1][1] == {A: True, B: False}
    True
    """
    events, depth = [], [0]
    previous = sys.getprofile()

    def profile(frame, event, arg):
        if frame.f_code is dpll.__code__:
            if event == 'call':
                events.append(('call', dict(frame.f_locals['model']), depth[0]))
                depth[0] += 1
            elif event == 'return':
                depth[0] -= 1
                events.append(('return', arg, depth[0]))
        if previous is not None:
            previous(frame, event, arg)

    sys.setprofile(profile)
    try:
        result = dpll_satisfiable(s, branching_heuristic)
    finally:
        sys.setprofile(previous)
    return result, events


def find_pure_symbol(symbols, clauses):
    """Find a symbol and its value if it appears only as a positive literal
    (or only as a negative) in clauses.
    >>> find_pure_symbol([A, B, C], [A|~B,~B|~C,C|A])
    (A, True)
    """
    for s in symbols:
        found_pos, found_neg = False, False
        for c in clauses:
            if not found_pos and s in disjuncts(c):
                found_pos = True
            if not found_neg and ~s in disjuncts(c):
                found_neg = True
        if found_pos != found_neg:
            return s, found_pos
    return None, None


def find_unit_clause(clauses, model):
    """Find a forced assignment if possible from a clause with only 1
    variable not bound in the model.
    >>> find_unit_clause([A|B|C, B|~C, ~A|~B], {A:True})
    (B, False)
    """
    for clause in clauses:
        P, value = unit_clause_assign(clause, model)
        if P:
            return P, value
    return None, None


def unit_clause_assign(clause, model):
    """Return a single variable/value pair that makes clause true in
    the model, if possible.
    >>> unit_clause_assign(A|B|C, {A:True})
    (None, None)
    >>> unit_clause_assign(B|~C, {A:True})
    (None, None)
    >>> unit_clause_assign(~A|~B, {A:True})
    (B, False)
    """
    P, value = None, None
    for literal in disjuncts(clause):
        sym, positive = inspect_literal(literal)
        if sym in model:
            if model[sym] == positive:
                return None, None  # clause already True
        elif P:
            return None, None  # more than 1 unbound variable
        else:
            P, value = sym, positive
    return P, value


def inspect_literal(literal):
    """The symbol in this literal, and the value it should take to
    make the literal true.
    >>> inspect_literal(P)
    (P, True)
    >>> inspect_literal(~P)
    (P, False)
    """
    if literal.op == '~':
        return literal.args[0], False
    else:
        return literal, True


# ______________________________________________________________________________
# CDCL - Conflict-Driven Clause Learning with 1UIP Learning Scheme,
# 2WL Lazy Data Structure, VSIDS Branching Heuristic & Restarts


def no_restart(conflicts, restarts, queue_lbd, sum_lbd):
    """Default CDCL restart policy: never restart."""
    return False


def luby(conflicts, restarts, queue_lbd, sum_lbd, unit=512):
    """Restart policy based on the Luby sequence (restart after ``unit * luby(restarts)`` conflicts)."""
    # in the state-of-art tested with unit value 1, 2, 4, 6, 8, 12, 16, 32, 64, 128, 256 and 512
    def _luby(i):
        k = 1
        while True:
            if i == (1 << k) - 1:
                return 1 << (k - 1)
            elif (1 << (k - 1)) <= i < (1 << k) - 1:
                return _luby(i - (1 << (k - 1)) + 1)
            k += 1

    return unit * _luby(restarts) == len(queue_lbd)


def glucose(conflicts, restarts, queue_lbd, sum_lbd, x=100, k=0.7):
    """Glucose-style restart policy based on recent vs. global average literal block distance (LBD)."""
    # in the state-of-art tested with (x, k) as (50, 0.8) and (100, 0.7)
    # if there were at least x conflicts since the last restart, and then the average LBD of the last
    # x learnt clauses was at least k times higher than the average LBD of all learnt clauses
    return len(queue_lbd) >= x and sum(queue_lbd) / len(queue_lbd) * k > sum_lbd / conflicts


def simplify_clauses(clauses):
    """Drop the repeated literals of each clause and the tautologies, since two watched literals
    on the same symbol would never see the clause become unit.
    >>> simplify_clauses([A | A | B, A | ~A, ~B])
    [(A | B), ~B]
    """
    result = []
    for clause in clauses:
        literals = list(dict.fromkeys(disjuncts(clause)))
        if not any(~l in literals for l in literals):
            result.append(associate('|', literals))
    return result


def cdcl_satisfiable(s, vsids_decay=0.95, restart_strategy=no_restart):
    """
    >>> cdcl_satisfiable(A |'<=>'| B) == {A: True, B: True}
    True

    As for dpll_satisfiable, the sentence True (no clauses) has the empty model
    and False has none.
    """
    s = to_cnf(s)
    if s is True or s is False:
        return {} if s else False
    clauses = TwoWLClauseDatabase(simplify_clauses(conjuncts(s)))
    symbols = prop_symbols(s)
    scores = Counter()
    G = nx.DiGraph()
    model = {}
    dl = 0
    conflicts = 0
    restarts = 1
    sum_lbd = 0
    queue_lbd = []
    while True:
        conflict = unit_propagation(clauses, symbols, model, G, dl)
        if conflict:
            if dl == 0:
                return False
            conflicts += 1
            dl, learn, lbd = conflict_analysis(G, dl)
            queue_lbd.append(lbd)
            sum_lbd += lbd
            backjump(symbols, model, G, dl)
            clauses.add(learn, model)
            scores.update(l for l in disjuncts(learn))
            for symbol in scores:
                scores[symbol] *= vsids_decay
            if restart_strategy(conflicts, restarts, queue_lbd, sum_lbd):
                backjump(symbols, model, G)
                queue_lbd.clear()
                restarts += 1
        else:
            if not symbols:
                return model
            dl += 1
            assign_decision_literal(symbols, model, scores, G, dl)


def assign_decision_literal(symbols, model, scores, G, dl):
    """Pick the unassigned symbol with the highest VSIDS score, assign it at decision level ``dl``,
    and record it as a decision node in the implication graph ``G``."""
    P = max(symbols, key=lambda symbol: scores[symbol] + scores[~symbol])
    value = True if scores[P] >= scores[~P] else False
    symbols.remove(P)
    model[P] = value
    G.add_node(P, val=value, dl=dl)


def unit_propagation(clauses, symbols, model, G, dl):
    """Boolean constraint propagation over the two-watched-literal database.

    Repeatedly assigns forced literals from unit clauses (extending ``model`` and the implication
    graph ``G``) until a fixpoint is reached. Returns True if a conflict clause is found, else False.
    """

    def check(c):
        if not model or clauses.get_first_watched(c) == clauses.get_second_watched(c):
            return True
        w1, _ = inspect_literal(clauses.get_first_watched(c))
        if w1 in model:
            return c in (clauses.get_neg_watched(w1) if model[w1] else clauses.get_pos_watched(w1))
        w2, _ = inspect_literal(clauses.get_second_watched(c))
        if w2 in model:
            return c in (clauses.get_neg_watched(w2) if model[w2] else clauses.get_pos_watched(w2))

    def unit_clause(watching):
        w, p = inspect_literal(watching)
        G.add_node(w, val=p, dl=dl)
        G.add_edges_from(zip(prop_symbols(c) - {w}, itertools.cycle([w])), antecedent=c)
        symbols.remove(w)
        model[w] = p

    def conflict_clause(c):
        G.add_edges_from(zip(prop_symbols(c), itertools.cycle('K')), antecedent=c)

    while True:
        bcp = False
        for c in filter(check, clauses.get_clauses()):
            # we need only visit each clause when one of its two watched literals is assigned to 0 because, until
            # this happens, we can guarantee that there cannot be more than n-2 literals in the clause assigned to 0
            first_watched = pl_true(clauses.get_first_watched(c), model)
            second_watched = pl_true(clauses.get_second_watched(c), model)
            if first_watched is None and clauses.get_first_watched(c) == clauses.get_second_watched(c):
                unit_clause(clauses.get_first_watched(c))
                bcp = True
                break
            elif first_watched is False and second_watched is not True:
                if clauses.update_second_watched(c, model):
                    bcp = True
                else:
                    # if the only literal with a non-zero value is the other watched literal then
                    if second_watched is None:  # if it is free, then the clause is a unit clause
                        unit_clause(clauses.get_second_watched(c))
                        bcp = True
                        break
                    else:  # else (it is False) the clause is a conflict clause
                        conflict_clause(c)
                        return True
            elif second_watched is False and first_watched is not True:
                if clauses.update_first_watched(c, model):
                    bcp = True
                else:
                    # if the only literal with a non-zero value is the other watched literal then
                    if first_watched is None:  # if it is free, then the clause is a unit clause
                        unit_clause(clauses.get_first_watched(c))
                        bcp = True
                        break
                    else:  # else (it is False) the clause is a conflict clause
                        conflict_clause(c)
                        return True
        if not bcp:
            return False


def conflict_analysis(G, dl):
    """Analyse a conflict in the implication graph ``G`` using the first-UIP scheme.

    Resolves the conflict clause back to the first unique implication point and returns a tuple
    ``(backjump_level, learnt_clause, lbd)`` where ``lbd`` is the learnt clause's literal block
    distance.
    """
    conflict_clause = next(G[p]['K']['antecedent'] for p in G.pred['K'])
    P = next(node for node in G.nodes() - 'K' if G.nodes[node]['dl'] == dl and G.in_degree(node) == 0)
    first_uip = nx.immediate_dominators(G, P)['K']
    G.remove_node('K')
    conflict_side = nx.descendants(G, first_uip)
    while True:
        for l in prop_symbols(conflict_clause).intersection(conflict_side):
            antecedent = next(G[p][l]['antecedent'] for p in G.pred[l])
            conflict_clause = pl_binary_resolution(conflict_clause, antecedent)
            # the literal block distance is calculated by taking the decision levels from variables of all
            # literals in the clause, and counting how many different decision levels were in this set
            lbd = [G.nodes[l]['dl'] for l in prop_symbols(conflict_clause)]
            if lbd.count(dl) == 1 and first_uip in prop_symbols(conflict_clause):
                return 0 if len(lbd) == 1 else heapq.nlargest(2, lbd)[-1], conflict_clause, len(set(lbd))


def pl_binary_resolution(ci, cj):
    """Resolve two clauses on a complementary pair of literals and return the resolvent."""
    for di in disjuncts(ci):
        for dj in disjuncts(cj):
            if di == ~dj or ~di == dj:
                return pl_binary_resolution(associate('|', remove_all(di, disjuncts(ci))),
                                            associate('|', remove_all(dj, disjuncts(cj))))
    return associate('|', unique(disjuncts(ci) + disjuncts(cj)))


def backjump(symbols, model, G, dl=0):
    """Undo all assignments made above decision level ``dl``, restoring those symbols as unassigned."""
    delete = {node for node in G.nodes() if G.nodes[node]['dl'] > dl}
    G.remove_nodes_from(delete)
    for node in delete:
        del model[node]
    symbols |= delete


class TwoWLClauseDatabase:
    """Clause database using the two-watched-literal lazy data structure for fast unit propagation.

    Maintains, for each clause, two watched literals and, for each literal, the set of clauses in
    which it is watched (split into positive and negative occurrences).
    """

    def __init__(self, clauses):
        self.__twl = {}
        self.__watch_list = defaultdict(lambda: [set(), set()])
        for c in clauses:
            self.add(c, None)

    def get_clauses(self):
        """Return a view of all clauses currently stored in the database."""
        return self.__twl.keys()

    def set_first_watched(self, clause, new_watching):
        """Set the first watched literal of ``clause`` (no-op for clauses of length <= 2)."""
        if len(disjuncts(clause)) > 2:
            self.__twl[clause][0] = new_watching

    def set_second_watched(self, clause, new_watching):
        """Set the second watched literal of ``clause`` (no-op for clauses of length <= 2)."""
        if len(disjuncts(clause)) > 2:
            self.__twl[clause][1] = new_watching

    def get_first_watched(self, clause):
        """Return the first watched literal of ``clause``."""
        if len(disjuncts(clause)) == 2:
            return disjuncts(clause)[0]
        if len(disjuncts(clause)) > 2:
            return self.__twl[clause][0]
        return clause

    def get_second_watched(self, clause):
        """Return the second watched literal of ``clause``."""
        if len(disjuncts(clause)) == 2:
            return disjuncts(clause)[-1]
        if len(disjuncts(clause)) > 2:
            return self.__twl[clause][1]
        return clause

    def get_pos_watched(self, l):
        """Return the set of clauses in which symbol ``l`` is watched positively."""
        return self.__watch_list[l][0]

    def get_neg_watched(self, l):
        """Return the set of clauses in which symbol ``l`` is watched negatively."""
        return self.__watch_list[l][1]

    def add(self, clause, model):
        """Add ``clause`` to the database, choosing its two watched literals given ``model``."""
        self.__twl[clause] = self.__assign_watching_literals(clause, model)
        w1, p1 = inspect_literal(self.get_first_watched(clause))
        w2, p2 = inspect_literal(self.get_second_watched(clause))
        self.__watch_list[w1][0].add(clause) if p1 else self.__watch_list[w1][1].add(clause)
        if w1 != w2:
            self.__watch_list[w2][0].add(clause) if p2 else self.__watch_list[w2][1].add(clause)

    def remove(self, clause):
        """Remove ``clause`` from the database and from its watched literals' watch lists."""
        w1, p1 = inspect_literal(self.get_first_watched(clause))
        w2, p2 = inspect_literal(self.get_second_watched(clause))
        del self.__twl[clause]
        self.__watch_list[w1][0].discard(clause) if p1 else self.__watch_list[w1][1].discard(clause)
        if w1 != w2:
            self.__watch_list[w2][0].discard(clause) if p2 else self.__watch_list[w2][1].discard(clause)

    def update_first_watched(self, clause, model):
        """Try to replace the first watched literal of ``clause`` with another non-falsified literal.

        Returns True if a new watch was installed, otherwise None (the clause stays as is).
        """
        # if a non-zero literal different from the other watched literal is found
        found, new_watching = self.__find_new_watching_literal(clause, self.get_first_watched(clause), model)
        if found:  # then it will replace the watched literal
            w, p = inspect_literal(self.get_second_watched(clause))
            self.__watch_list[w][0].remove(clause) if p else self.__watch_list[w][1].remove(clause)
            self.set_second_watched(clause, new_watching)
            w, p = inspect_literal(new_watching)
            self.__watch_list[w][0].add(clause) if p else self.__watch_list[w][1].add(clause)
            return True

    def update_second_watched(self, clause, model):
        """Try to replace the second watched literal of ``clause`` with another non-falsified literal.

        Returns True if a new watch was installed, otherwise None (the clause stays as is).
        """
        # if a non-zero literal different from the other watched literal is found
        found, new_watching = self.__find_new_watching_literal(clause, self.get_second_watched(clause), model)
        if found:  # then it will replace the watched literal
            w, p = inspect_literal(self.get_first_watched(clause))
            self.__watch_list[w][0].remove(clause) if p else self.__watch_list[w][1].remove(clause)
            self.set_first_watched(clause, new_watching)
            w, p = inspect_literal(new_watching)
            self.__watch_list[w][0].add(clause) if p else self.__watch_list[w][1].add(clause)
            return True

    def __find_new_watching_literal(self, clause, other_watched, model):
        # if a non-zero literal different from the other watched literal is found
        if len(disjuncts(clause)) > 2:
            for l in disjuncts(clause):
                if l != other_watched and pl_true(l, model) is not False:
                    # then it is returned
                    return True, l
        return False, None

    def __assign_watching_literals(self, clause, model=None):
        if len(disjuncts(clause)) > 2:
            if model is None or not model:
                return [disjuncts(clause)[0], disjuncts(clause)[-1]]
            else:
                return [next(l for l in disjuncts(clause) if pl_true(l, model) is None),
                        next(l for l in disjuncts(clause) if pl_true(l, model) is False)]


# ______________________________________________________________________________
# Walk-SAT [Figure 7.18]


def WalkSAT(clauses, p=0.5, max_flips=10000):
    """Checks for satisfiability of all clauses by randomly flipping values of variables
    >>> WalkSAT([A & ~A], 0.5, 100) is None
    True
    """
    if any(clause is False for clause in clauses):
        return None  # the empty clause has no model
    # Set of all symbols in all clauses
    symbols = {sym for clause in clauses for sym in prop_symbols(clause)}
    # model is a random assignment of true/false to the symbols in clauses
    model = {s: random.choice([True, False]) for s in symbols}
    for i in range(max_flips):
        satisfied, unsatisfied = [], []
        for clause in clauses:
            (satisfied if pl_true(clause, model) else unsatisfied).append(clause)
        if not unsatisfied:  # if model satisfies all the clauses
            return model
        clause = random.choice(unsatisfied)
        if probability(p):
            sym = random.choice(list(prop_symbols(clause)))
        else:
            # Flip the symbol in clause that maximizes number of sat. clauses
            def sat_count(sym):
                # Return the the number of clauses satisfied after flipping the symbol.
                model[sym] = not model[sym]
                count = len([clause for clause in clauses if pl_true(clause, model)])
                model[sym] = not model[sym]
                return count

            sym = max(prop_symbols(clause), key=sat_count)
        model[sym] = not model[sym]
    # If no solution is found within the flip limit, we return failure
    return None


# ______________________________________________________________________________
# Map Coloring SAT Problems


def MapColoringSAT(colors, neighbors):
    """Make a SAT for the problem of coloring a map with different colors
    for any two adjacent regions. Arguments are a list of colors, and a
    dict of {region: [neighbor,...]} entries. This dict may also be
    specified as a string of the form defined by parse_neighbors."""
    if isinstance(neighbors, str):
        neighbors = parse_neighbors(neighbors)
    colors = UniversalDict(colors)
    clauses = []
    visited = set()
    for state in neighbors.keys():
        clause = [expr(state + '_' + c) for c in colors[state]]
        clauses.append(clause)
        for t in itertools.combinations(clause, 2):
            clauses.append([~t[0], ~t[1]])
        adj = set(neighbors[state]) - visited
        visited.add(state)
        for n_state in adj:
            for col in colors[n_state]:
                clauses.append([expr('~' + state + '_' + col), expr('~' + n_state + '_' + col)])
    return associate('&', map(lambda c: associate('|', c), clauses))


australia_sat = MapColoringSAT(list('RGB'), """SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: """)

france_sat = MapColoringSAT(list('RGBY'),
                            """AL: LO FC; AQ: MP LI PC; AU: LI CE BO RA LR MP; BO: CE IF CA FC RA
                            AU; BR: NB PL; CA: IF PI LO FC BO; CE: PL NB NH IF BO AU LI PC; FC: BO
                            CA LO AL RA; IF: NH PI CA BO CE; LI: PC CE AU MP AQ; LO: CA AL FC; LR:
                            MP AU RA PA; MP: AQ LI AU LR; NB: NH CE PL BR; NH: PI IF CE NB; NO:
                            PI; PA: LR RA; PC: PL CE LI AQ; PI: NH NO CA IF; PL: BR NB CE PC; RA:
                            AU BO FC PA LR""")

usa_sat = MapColoringSAT(list('RGBY'),
                         """WA: OR ID; OR: ID NV CA; CA: NV AZ; NV: ID UT AZ; ID: MT WY UT;
                         UT: WY CO AZ; MT: ND SD WY; WY: SD NE CO; CO: NE KA OK NM; NM: OK TX AZ;
                         ND: MN SD; SD: MN IA NE; NE: IA MO KA; KA: MO OK; OK: MO AR TX;
                         TX: AR LA; MN: WI IA; IA: WI IL MO; MO: IL KY TN AR; AR: MS TN LA;
                         LA: MS; WI: MI IL; IL: IN KY; IN: OH KY; MS: TN AL; AL: TN GA FL;
                         MI: OH IN; OH: PA WV KY; KY: WV VA TN; TN: VA NC GA; GA: NC SC FL;
                         PA: NY NJ DE MD WV; WV: MD VA; VA: MD DC NC; NC: SC; NY: VT MA CT NJ;
                         NJ: DE; DE: MD; MD: DC; VT: NH MA; MA: NH RI CT; CT: RI; ME: NH;
                         HI: ; AK: """)


# ______________________________________________________________________________


# Expr functions for WumpusKB and HybridWumpusAgent

def facing_east(time):
    """Proposition: the agent is facing east at the given time step."""
    return Expr('FacingEast', time)


def facing_west(time):
    """Proposition: the agent is facing west at the given time step."""
    return Expr('FacingWest', time)


def facing_north(time):
    """Proposition: the agent is facing north at the given time step."""
    return Expr('FacingNorth', time)


def facing_south(time):
    """Proposition: the agent is facing south at the given time step."""
    return Expr('FacingSouth', time)


def wumpus(x, y):
    """Proposition: there is a wumpus in square (x, y)."""
    return Expr('W', x, y)


def pit(x, y):
    """Proposition: there is a pit in square (x, y)."""
    return Expr('P', x, y)


def breeze(x, y):
    """Proposition: there is a breeze in square (x, y)."""
    return Expr('B', x, y)


def stench(x, y):
    """Proposition: there is a stench in square (x, y)."""
    return Expr('S', x, y)


def wumpus_alive(time):
    """Proposition: the wumpus is alive at the given time step."""
    return Expr('WumpusAlive', time)


def have_arrow(time):
    """Proposition: the agent still has its arrow at the given time step."""
    return Expr('HaveArrow', time)


def percept_stench(time):
    """Proposition: the agent perceives a stench at the given time step."""
    return Expr('Stench', time)


def percept_breeze(time):
    """Proposition: the agent perceives a breeze at the given time step."""
    return Expr('Breeze', time)


def percept_glitter(time):
    """Proposition: the agent perceives glitter at the given time step."""
    return Expr('Glitter', time)


def percept_bump(time):
    """Proposition: the agent perceives a bump at the given time step."""
    return Expr('Bump', time)


def percept_scream(time):
    """Proposition: the agent perceives a scream at the given time step."""
    return Expr('Scream', time)


def move_forward(time):
    """Action proposition: the agent moves forward at the given time step."""
    return Expr('Forward', time)


def shoot(time):
    """Action proposition: the agent shoots its arrow at the given time step."""
    return Expr('Shoot', time)


def turn_left(time):
    """Action proposition: the agent turns left at the given time step."""
    return Expr('TurnLeft', time)


def turn_right(time):
    """Action proposition: the agent turns right at the given time step."""
    return Expr('TurnRight', time)


def ok_to_move(x, y, time):
    """Proposition: square (x, y) is safe to move into at the given time step."""
    return Expr('OK', x, y, time)


def location(x, y, time=None):
    """Proposition for the agent being at square (x, y), optionally at a given time step."""
    if time is None:
        return Expr('L', x, y)
    else:
        return Expr('L', x, y, time)


# Symbols

def implies(lhs, rhs):
    """Build the implication ``lhs ==> rhs`` as an Expr."""
    return Expr('==>', lhs, rhs)


def equiv(lhs, rhs):
    """Build the biconditional ``lhs <=> rhs`` as an Expr."""
    return Expr('<=>', lhs, rhs)


# Helper Function

def new_disjunction(sentences):
    """Combine a list of sentences into a single disjunction (their logical OR)."""
    t = sentences[0]
    for i in range(1, len(sentences)):
        t |= sentences[i]
    return t


# ______________________________________________________________________________


class WumpusKB(PropKB):
    """
    Create a Knowledge Base that contains the a temporal "Wumpus physics" and temporal rules with time zero.
    """

    def __init__(self, dimrow):
        super().__init__()
        self.dimrow = dimrow
        self.tell(~wumpus(1, 1))
        self.tell(~pit(1, 1))

        for y in range(1, dimrow + 1):
            for x in range(1, dimrow + 1):

                pits_in = list()
                # as in the book, the stench is in the wumpus' square too (where the
                # agent can be once the wumpus is dead)
                wumpus_in = [wumpus(x, y)]

                if x > 1:  # West room exists
                    pits_in.append(pit(x - 1, y))
                    wumpus_in.append(wumpus(x - 1, y))

                if y < dimrow:  # North room exists
                    pits_in.append(pit(x, y + 1))
                    wumpus_in.append(wumpus(x, y + 1))

                if x < dimrow:  # East room exists
                    pits_in.append(pit(x + 1, y))
                    wumpus_in.append(wumpus(x + 1, y))

                if y > 1:  # South room exists
                    pits_in.append(pit(x, y - 1))
                    wumpus_in.append(wumpus(x, y - 1))

                self.tell(equiv(breeze(x, y), new_disjunction(pits_in)))
                self.tell(equiv(stench(x, y), new_disjunction(wumpus_in)))

        # Rule that describes existence of at least one Wumpus
        wumpus_at_least = list()
        for x in range(1, dimrow + 1):
            for y in range(1, dimrow + 1):
                wumpus_at_least.append(wumpus(x, y))

        self.tell(new_disjunction(wumpus_at_least))

        # Rule that describes existence of at most one Wumpus
        for i in range(1, dimrow + 1):
            for j in range(1, dimrow + 1):
                for u in range(1, dimrow + 1):
                    for v in range(1, dimrow + 1):
                        if i != u or j != v:
                            self.tell(~wumpus(i, j) | ~wumpus(u, v))

        # Temporal rules at time zero
        self.tell(location(1, 1, 0))
        for i in range(1, dimrow + 1):
            for j in range(1, dimrow + 1):
                self.tell(implies(location(i, j, 0), equiv(percept_breeze(0), breeze(i, j))))
                self.tell(implies(location(i, j, 0), equiv(percept_stench(0), stench(i, j))))
                # a square is safe to move into at time 0 iff it has no pit and no
                # live wumpus -- without this the agent cannot even prove [1,1]
                # safe on its first move (the rule was only added for time > 0)
                self.tell(equiv(ok_to_move(i, j, 0), ~pit(i, j) & ~(wumpus(i, j) & wumpus_alive(0))))
                if i != 1 or j != 1:
                    self.tell(~location(i, j, 0))

        self.tell(wumpus_alive(0))
        self.tell(have_arrow(0))
        self.tell(facing_east(0))
        self.tell(~facing_north(0))
        self.tell(~facing_south(0))
        self.tell(~facing_west(0))

    def make_action_sentence(self, action, time):
        """Tell the KB that ``action`` was taken at ``time`` and that no other action was."""
        actions = [move_forward(time), shoot(time), turn_left(time), turn_right(time)]

        for a in actions:
            # the agent names its actions by strings ('Forward', 'Shoot', ...)
            if action == a or action == a.op:
                self.tell(a)
            else:
                self.tell(~a)

    def make_percept_sentence(self, percept, time):
        """Tell the KB which of the five percepts hold (and which do not) at ``time``.

        A single square can yield several percepts at once (e.g. a Stench *and* a
        Breeze), so ``percept`` may be one percept object or a collection of them
        (the format produced by ``WumpusEnvironment.percept``); ``None`` means
        nothing was perceived.
        """
        if isinstance(percept, list) and percept and isinstance(percept[-1], list):
            percept = percept[-1]  # the WumpusEnvironment format: what is perceived here comes last
        if percept is None:
            percepts = []
        elif isinstance(percept, (list, tuple, set)):
            percepts = list(percept)
        else:
            percepts = [percept]

        # for each of the five percepts, assert whether it holds at this time
        for cls, sentence in ((Glitter, percept_glitter), (Bump, percept_bump),
                              (Stench, percept_stench), (Breeze, percept_breeze),
                              (Scream, percept_scream)):
            if any(isinstance(p, cls) for p in percepts):
                self.tell(sentence(time))
            else:
                self.tell(~sentence(time))

    def add_temporal_sentences(self, time):
        """Add the successor-state axioms relating ``time`` to ``time - 1`` (location, orientation,
        arrow possession and wumpus status). Does nothing for ``time == 0``."""
        if time == 0:
            return
        t = time - 1

        # current location rules
        for i in range(1, self.dimrow + 1):
            for j in range(1, self.dimrow + 1):
                self.tell(implies(location(i, j, time), equiv(percept_breeze(time), breeze(i, j))))
                self.tell(implies(location(i, j, time), equiv(percept_stench(time), stench(i, j))))
                # successor-state axiom: the agent is in [i,j] at time iff it was
                # there at t and did not move forward (or bumped into a wall), or it
                # moved forward into [i,j] from a neighbouring square
                s = list()
                s.append(location(i, j, t) & (~move_forward(t) | percept_bump(time)))
                if i != 1:
                    s.append(location(i - 1, j, t) & facing_east(t) & move_forward(t))
                if i != self.dimrow:
                    s.append(location(i + 1, j, t) & facing_west(t) & move_forward(t))
                if j != 1:
                    s.append(location(i, j - 1, t) & facing_north(t) & move_forward(t))
                if j != self.dimrow:
                    s.append(location(i, j + 1, t) & facing_south(t) & move_forward(t))

                # add sentence about location i,j
                self.tell(equiv(location(i, j, time), new_disjunction(s)))

                # add sentence about safety of location i,j
                self.tell(equiv(ok_to_move(i, j, time), ~pit(i, j) & ~(wumpus(i, j) & wumpus_alive(time))))
                # the agent is alive (or it would not be asked), so where it is is safe
                self.tell(implies(location(i, j, time), ok_to_move(i, j, time)))

        # Rules about current orientation

        a = facing_north(t) & turn_right(t)
        b = facing_south(t) & turn_left(t)
        c = facing_east(t) & ~turn_left(t) & ~turn_right(t)
        s = equiv(facing_east(time), a | b | c)
        self.tell(s)

        a = facing_north(t) & turn_left(t)
        b = facing_south(t) & turn_right(t)
        c = facing_west(t) & ~turn_left(t) & ~turn_right(t)
        s = equiv(facing_west(time), a | b | c)
        self.tell(s)

        a = facing_east(t) & turn_left(t)
        b = facing_west(t) & turn_right(t)
        c = facing_north(t) & ~turn_left(t) & ~turn_right(t)
        s = equiv(facing_north(time), a | b | c)
        self.tell(s)

        a = facing_west(t) & turn_left(t)
        b = facing_east(t) & turn_right(t)
        c = facing_south(t) & ~turn_left(t) & ~turn_right(t)
        s = equiv(facing_south(time), a | b | c)
        self.tell(s)

        # Rules about last action: moving forward implies the agent did not turn
        # (the converse does not hold -- the agent may instead grab, shoot or climb)
        self.tell(implies(move_forward(t), ~turn_right(t) & ~turn_left(t)))

        # Rule about the arrow
        self.tell(equiv(have_arrow(time), have_arrow(t) & ~shoot(t)))

        # Rule about Wumpus (dead or alive)
        self.tell(equiv(wumpus_alive(time), wumpus_alive(t) & ~percept_scream(time)))

    def ask_if_true(self, query):
        """Return True if the KB entails ``query``, i.e., if ``KB & ~query`` is unsatisfiable.

        The temporal KB grows at every step, but the percepts and the actions it is told
        fix most of its symbols: the KB keeps the literals that unit propagation derives
        from its clauses and the clauses that they leave open, and updates them as new
        clauses arrive, so that each query is a DPLL search on those few clauses only."""
        units, residual = self._simplified()
        if is_prop_symbol(query.op) or query.op == '~':  # a literal that propagation decided
            symbol, value = inspect_literal(query)
            if symbol in self._numbers and self._numbers[symbol] * (1 if value else -1) in units:
                return True
            if symbol in self._numbers and self._numbers[symbol] * (-1 if value else 1) in units:
                return False
        negated = [self._encode(c) for c in conjuncts(to_cnf(~query))]
        return not _dpll_units(residual + [c for c in negated if c is not None], set(units))

    def _encode(self, clause):
        """The clause as a frozenset of signed integers, or None if it is a tautology."""
        literals = set()
        for literal in disjuncts(clause):
            symbol, value = inspect_literal(literal)
            if symbol not in self._numbers:
                self._numbers[symbol] = len(self._numbers) + 1
            literals.add(self._numbers[symbol] if value else -self._numbers[symbol])
        return None if any(-l in literals for l in literals) else frozenset(literals)

    def _simplified(self):
        """The literals that unit propagation derives from the KB and the clauses left open."""
        if getattr(self, '_told', None) is None or self._told > len(self.clauses):
            self._numbers, self._told, self._units, self._residual = {}, 0, set(), []
        if self._told == len(self.clauses):
            return self._units, self._residual
        new = [self._encode(c) for c in self.clauses[self._told:]]
        self._told = len(self.clauses)
        result = _propagate_units(self._residual + [c for c in new if c is not None], self._units)
        if result is None:
            raise ValueError('the wumpus KB is inconsistent')
        self._residual = result
        return self._units, self._residual


def _propagate_units(clauses, units):
    """Simplify clauses (frozensets of signed integers) by the literals in the set units,
    adding to it the literals of the unit clauses found on the way; return the clauses
    that are not yet satisfied, or None on a conflict."""
    while True:
        open_clauses, found = [], False
        for c in clauses:
            if any(l in units for l in c):
                continue
            c = frozenset(l for l in c if -l not in units)
            if not c:
                return None
            if len(c) == 1:
                units.add(next(iter(c)))
                found = True
            else:
                open_clauses.append(c)
        if not found:
            return open_clauses
        clauses = open_clauses


def _dpll_units(clauses, units):
    """Is the conjunction of clauses and units satisfiable? DPLL with unit propagation,
    branching on a literal of a shortest clause."""
    clauses = _propagate_units(clauses, units)
    if clauses is None:
        return False
    if not clauses:
        return True
    literal = next(iter(min(clauses, key=len)))
    return any(_dpll_units(clauses, units | {l}) for l in (literal, -literal))


# ______________________________________________________________________________


class WumpusPosition:
    """A pose in the wumpus world: a square (x, y) together with an orientation."""

    def __init__(self, x, y, orientation):
        self.X = x
        self.Y = y
        self.orientation = orientation

    def get_location(self):
        """Return the (x, y) coordinates of this position."""
        return self.X, self.Y

    def set_location(self, x, y):
        """Set the (x, y) coordinates of this position."""
        self.X = x
        self.Y = y

    def get_orientation(self):
        """Return the orientation of this position."""
        return self.orientation

    def set_orientation(self, orientation):
        """Set the orientation of this position."""
        self.orientation = orientation

    def __eq__(self, other):
        if other.get_location() == self.get_location() and other.get_orientation() == self.get_orientation():
            return True
        else:
            return False

    def __hash__(self):
        return hash((self.X, self.Y, self.orientation))


# ______________________________________________________________________________


class HybridWumpusAgent(Agent):
    """
    [Figure 7.20]
    An agent for the wumpus world that does logical inference.
    """

    def __init__(self, dimensions):
        self.dimrow = dimensions
        self.kb = WumpusKB(self.dimrow)
        self.t = 0
        self.plan = list()
        self.current_position = WumpusPosition(1, 1, 'RIGHT')  # facing east, as the KB says
        super().__init__(self.execute)

    def execute(self, percept):
        """Update the KB with ``percept``, infer the current state, and return the next action.

        Implements the agent program: it deduces the current pose and safe squares, then either
        grabs the gold, explores unvisited safe squares, shoots at a possible wumpus, takes a
        calculated risk, or heads home and climbs out.
        """
        self.kb.make_percept_sentence(percept, self.t)
        self.kb.add_temporal_sentences(self.t)

        temp = list()

        for i in range(1, self.dimrow + 1):
            for j in range(1, self.dimrow + 1):
                if self.kb.ask_if_true(location(i, j, self.t)):
                    temp.append(i)
                    temp.append(j)

        if len(temp) >= 2:  # a location was entailed; otherwise keep the previous pose
            if self.kb.ask_if_true(facing_north(self.t)):
                self.current_position = WumpusPosition(temp[0], temp[1], 'UP')
            elif self.kb.ask_if_true(facing_south(self.t)):
                self.current_position = WumpusPosition(temp[0], temp[1], 'DOWN')
            elif self.kb.ask_if_true(facing_west(self.t)):
                self.current_position = WumpusPosition(temp[0], temp[1], 'LEFT')
            elif self.kb.ask_if_true(facing_east(self.t)):
                self.current_position = WumpusPosition(temp[0], temp[1], 'RIGHT')

        safe_points = list()
        for i in range(1, self.dimrow + 1):
            for j in range(1, self.dimrow + 1):
                if self.kb.ask_if_true(ok_to_move(i, j, self.t)):
                    safe_points.append([i, j])

        if self.kb.ask_if_true(percept_glitter(self.t)):
            goals = list()
            goals.append([1, 1])
            self.plan.append('Grab')
            actions = self.plan_route(self.current_position, goals, safe_points)
            self.plan.extend(actions)
            self.plan.append('Climb')

        # unvisited = squares the agent has never been located in (for all t' <= t)
        unvisited = list()
        if len(self.plan) == 0:
            for i in range(1, self.dimrow + 1):
                for j in range(1, self.dimrow + 1):
                    if not any(self.kb.ask_if_true(location(i, j, k)) for k in range(self.t + 1)):
                        unvisited.append([i, j])
            unvisited_and_safe = [u for u in unvisited if u in safe_points]

            temp = self.plan_route(self.current_position, unvisited_and_safe, safe_points)
            self.plan.extend(temp)

        if len(self.plan) == 0 and self.kb.ask_if_true(have_arrow(self.t)):
            possible_wumpus = list()
            for i in range(1, self.dimrow + 1):
                for j in range(1, self.dimrow + 1):
                    if not self.kb.ask_if_true(~wumpus(i, j)):
                        possible_wumpus.append([i, j])

            temp = self.plan_shot(self.current_position, possible_wumpus, safe_points)
            self.plan.extend(temp)

        if len(self.plan) == 0:
            # unvisited squares that are not provably unsafe (the current square, always
            # in this set otherwise, would give an empty plan)
            not_unsafe = list()
            for i, j in unvisited:
                if not self.kb.ask_if_true(~ok_to_move(i, j, self.t)):
                    not_unsafe.append([i, j])
            temp = self.plan_route(self.current_position, not_unsafe, safe_points + not_unsafe)
            self.plan.extend(temp)

        if len(self.plan) == 0:
            start = list()
            start.append([1, 1])
            temp = self.plan_route(self.current_position, start, safe_points)
            self.plan.extend(temp)
            self.plan.append('Climb')

        action = self.plan[0]
        self.plan = self.plan[1:]
        self.kb.make_action_sentence(action, self.t)
        self.t += 1

        return action

    def plan_route(self, current, goals, allowed):
        """Return an action sequence from ``current`` to any of ``goals`` through ``allowed`` squares,
        found by A* search."""
        problem = PlanRoute(current, goals, allowed, self.dimrow)
        node = astar_search(problem)
        return node.solution() if node is not None else []

    def plan_shot(self, current, goals, allowed):
        """Return an action sequence that moves to a square lined up with a possible wumpus and shoots."""
        shooting_positions = set()

        for loc in goals:
            x = loc[0]
            y = loc[1]
            for i in range(1, self.dimrow + 1):
                if i < x:
                    shooting_positions.add(WumpusPosition(i, y, 'RIGHT'))  # face east toward the wumpus
                if i > x:
                    shooting_positions.add(WumpusPosition(i, y, 'LEFT'))  # face west
                if i < y:
                    shooting_positions.add(WumpusPosition(x, i, 'UP'))  # face north
                if i > y:
                    shooting_positions.add(WumpusPosition(x, i, 'DOWN'))  # face south

        # Can't have a shooting position from any of the rooms the Wumpus could reside
        orientations = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        for loc in goals:
            for orientation in orientations:
                shooting_positions.discard(WumpusPosition(loc[0], loc[1], orientation))

        actions = list()
        actions.extend(self.plan_route(current, shooting_positions, allowed))
        actions.append('Shoot')
        return actions


# ______________________________________________________________________________
# A hybrid agent with a 1-CNF belief state [Exercise 7.35]


def wumpus_neighbours(square, dimrow):
    """The squares next to square in a dimrow x dimrow cave."""
    x, y = square
    return [(a, b) for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            if 1 <= a <= dimrow and 1 <= b <= dimrow]


def wumpus_models(dimrow, literals):
    """The models of a conjunction of literals over P(x, y), W(x, y), B(x, y) and S(x, y)
    together with the atemporal wumpus physics (B(x, y) iff a pit is next to [x, y],
    S(x, y) iff the wumpus is in [x, y] or next to it, exactly one wumpus), by model checking on the
    symbols that the literals constrain. ``literals`` maps each symbol to its value.
    Return (pits, pit_models, wumpus_squares): pit_models lists the consistent truth
    values of the pits in the squares listed in pits (the unknown pits next to a breeze),
    every other pit being false if a literal says so and unconstrained otherwise; and
    wumpus_squares are the squares where the wumpus can be. Raise ValueError if the
    literals are inconsistent."""
    squares = [(x, y) for x in range(1, dimrow + 1) for y in range(1, dimrow + 1)]
    known = {s: literals[pit(*s)] for s in squares if pit(*s) in literals}
    breezes = {s: literals[breeze(*s)] for s in squares if breeze(*s) in literals}
    for s, b in breezes.items():
        if not b:
            for n in wumpus_neighbours(s, dimrow):
                if known.get(n):
                    raise ValueError('inconsistent literals')
                known[n] = False
    constraints = [wumpus_neighbours(s, dimrow) for s, b in breezes.items() if b]
    pits = sorted({n for c in constraints for n in c if n not in known})
    pit_models = []
    for values in itertools.product((True, False), repeat=len(pits)):
        model = {**known, **dict(zip(pits, values))}
        if all(any(model.get(n) for n in c) for c in constraints):
            pit_models.append(values)
    wumpus_squares = [s for s in squares if literals.get(wumpus(*s)) is not False and
                      all(literals.get(wumpus(*t)) is not True for t in squares if t != s)]
    for s in squares:
        if stench(*s) in literals:
            wumpus_squares = [w for w in wumpus_squares
                              if (w == s or w in wumpus_neighbours(s, dimrow)) == literals[stench(*s)]]
    if not pit_models or not wumpus_squares:
        raise ValueError('inconsistent literals')
    return pits, pit_models, wumpus_squares


def wumpus_entailed_literals(dimrow, literals):
    """[Section 7.7.3] The literals over P(x, y) and W(x, y) that a conjunction of literals
    over P, W, B and S entails together with the wumpus physics: the 1-CNF belief state
    that follows from them."""
    pits, pit_models, wumpus_squares = wumpus_models(dimrow, literals)
    result = {s: v for s, v in literals.items() if s.op == 'P'}
    for x, y in itertools.product(range(1, dimrow + 1), repeat=2):
        if literals.get(breeze(x, y)) is False:
            for n in wumpus_neighbours((x, y), dimrow):
                result[pit(*n)] = False
    for i, s in enumerate(pits):
        values = {m[i] for m in pit_models}
        if len(values) == 1:
            result[pit(*s)] = values.pop()
    for x, y in itertools.product(range(1, dimrow + 1), repeat=2):
        if (x, y) not in wumpus_squares:
            result[wumpus(x, y)] = False
        elif len(wumpus_squares) == 1:
            result[wumpus(x, y)] = True
    return result


class OneCNFWumpusAgent(Agent):
    """[Exercise 7.35] A hybrid wumpus agent (Figure 7.20) for the WumpusEnvironment whose
    belief state is in 1-CNF, a conjunction of literals over the pits P(x, y) and the
    wumpus W(x, y): after each percept the agent keeps exactly the literals that the old
    belief state, the percept and the wumpus physics entail (wumpus_entailed_literals).
    Such a belief state cannot hold a disjunction like P(3, 1) | P(2, 2); with
    extra_symbols=True the agent also keeps the literals B(x, y) and S(x, y) of what it
    perceived, which stand for the disjunctions of the physics (B(2, 1) iff P(1, 1) |
    P(3, 1) | P(2, 2)), and then knows everything that the full knowledge base entails.
    The agent knows where it is by dead reckoning, grabs the gold when it sees it,
    explores the unvisited squares it proves safe, otherwise takes a risk on an unvisited
    square next to a visited one that it cannot prove unsafe (chosen by choose_risk), and
    otherwise climbs out of the cave; it never shoots. It records what it perceived in
    each square in observations, and the squares it took risks on in risks."""

    headings = [(1, 0), (0, -1), (-1, 0), (0, 1)]  # right, down, left, up, as in the WumpusEnvironment

    def __init__(self, dimrow=4, extra_symbols=False):
        super().__init__(self.execute)
        self.dimrow = dimrow
        self.extra_symbols = extra_symbols
        self.belief = {}
        self.location, self.heading = (1, 1), 0
        self.visited = {(1, 1)}
        self.observations = {}
        self.risks = []
        self.plan = []

    def squares(self):
        return [(x, y) for x in range(1, self.dimrow + 1) for y in range(1, self.dimrow + 1)]

    def safe(self, square):
        """The belief state entails that the square has no pit and no wumpus."""
        return self.belief.get(pit(*square)) is False and self.belief.get(wumpus(*square)) is False

    def unsafe(self, square):
        """The belief state entails a pit or the wumpus in the square."""
        return self.belief.get(pit(*square)) is True or self.belief.get(wumpus(*square)) is True

    def tell(self, percept):
        """Update the belief state with what is perceived in the current square."""
        here = percept[4] if percept and isinstance(percept[0], list) else (percept or [])
        b, s = any(isinstance(p, Breeze) for p in here), any(isinstance(p, Stench) for p in here)
        literals = dict(self.belief)
        literals.update({breeze(*self.location): b, stench(*self.location): s,
                         pit(*self.location): False, wumpus(*self.location): False})
        self.belief = wumpus_entailed_literals(self.dimrow, literals)
        self.observations[self.location] = (b, s)
        if self.extra_symbols:
            self.belief.update({k: v for k, v in literals.items() if k.op in ('B', 'S')})
        return any(isinstance(p, Glitter) for p in here)

    def route(self, goals, allowed):
        """Turn and Forward actions along a shortest path to one of goals through allowed."""
        frontier, parents = [self.location], {self.location: None}
        while frontier:
            square = frontier.pop(0)
            if square in goals:
                path = []
                while square != self.location:
                    path.insert(0, square)
                    square = parents[square]
                return self.actions_along(path)
            for n in wumpus_neighbours(square, self.dimrow):
                if n not in parents and (n in allowed or n in goals):
                    parents[n] = square
                    frontier.append(n)
        return []

    def actions_along(self, path):
        actions, square, heading = [], self.location, self.heading
        for nxt in path:
            target = self.headings.index((nxt[0] - square[0], nxt[1] - square[1]))
            turns = (target - heading) % 4
            actions += ['TurnRight'] * turns if turns < 3 else ['TurnLeft']
            actions.append('Forward')
            square, heading = nxt, target
        return actions

    def choose_risk(self, candidates):
        """The square to risk among the candidates (the first one, by default)."""
        return candidates[0]

    def execute(self, percept):
        glitter = self.tell(percept)
        safe = {s for s in self.squares() if self.safe(s)} | self.visited
        if glitter:
            self.plan = ['Grab'] + self.route({(1, 1)}, safe) + ['Climb']
        if not self.plan:
            self.plan = self.route({s for s in safe if s not in self.visited}, safe)
        if not self.plan:
            candidates = [s for s in self.squares() if s not in self.visited and not self.unsafe(s) and
                          any(n in self.visited for n in wumpus_neighbours(s, self.dimrow))]
            if candidates:
                target = self.choose_risk(candidates)
                self.risks.append((target, candidates))
                self.plan = self.route({target}, safe)
        if not self.plan:
            self.plan = self.route({(1, 1)}, safe) + ['Climb']
        action = self.plan.pop(0)
        if action == 'Forward':
            dx, dy = self.headings[self.heading]
            x, y = self.location[0] + dx, self.location[1] + dy
            if 1 <= x <= self.dimrow and 1 <= y <= self.dimrow:
                self.location = (x, y)
                self.visited.add(self.location)
        elif action in ('TurnRight', 'TurnLeft'):
            self.heading = (self.heading + (1 if action == 'TurnRight' else -1)) % 4
        return action


# ______________________________________________________________________________


def SAT_plan(init, transition, goal, t_max, SAT_solver=cdcl_satisfiable):
    """
    [Figure 7.22]
    Converts a planning problem to Satisfaction problem by translating it to a cnf sentence.
    >>> transition = {'A': {'Left': 'A', 'Right': 'B'}, 'B': {'Left': 'A', 'Right': 'C'}, 'C': {'Left': 'B', 'Right': 'C'}}
    >>> SAT_plan('A', transition, 'C', 1) is None
    True
    """

    # Functions used by SAT_plan
    def translate_to_SAT(init, transition, goal, time):
        clauses = []
        states = [state for state in transition]

        # Symbol claiming state s at time t
        state_counter = itertools.count()
        for s in states:
            for t in range(time + 1):
                state_sym[s, t] = Expr('S_{}'.format(next(state_counter)))

        # Add initial state axiom
        clauses.append(state_sym[init, 0])

        # Add goal state axiom
        clauses.append(state_sym[first(clause[0] for clause in state_sym
                                       if set(conjuncts(clause[0])).issuperset(conjuncts(goal))), time]) \
            if isinstance(goal, Expr) else clauses.append(state_sym[goal, time])

        # All possible transitions
        transition_counter = itertools.count()
        for s in states:
            for action in transition[s]:
                s_ = transition[s][action]
                for t in range(time):
                    # Action 'action' taken from state 's' at time 't' to reach 's_'
                    action_sym[s, action, t] = Expr('T_{}'.format(next(transition_counter)))

                    # Change the state from s to s_
                    clauses.append(action_sym[s, action, t] | '==>' | state_sym[s, t])
                    clauses.append(action_sym[s, action, t] | '==>' | state_sym[s_, t + 1])

        # Allow only one state at any time
        for t in range(time + 1):
            # must be a state at any time
            clauses.append(associate('|', [state_sym[s, t] for s in states]))

            for s in states:
                for s_ in states[states.index(s) + 1:]:
                    # for each pair of states s, s_ only one is possible at time t
                    clauses.append((~state_sym[s, t]) | (~state_sym[s_, t]))

        # Restrict to one transition per timestep
        for t in range(time):
            # list of possible transitions at time t
            transitions_t = [tr for tr in action_sym if tr[2] == t]

            # make sure at least one of the transitions happens
            clauses.append(associate('|', [action_sym[tr] for tr in transitions_t]))

            for tr in transitions_t:
                for tr_ in transitions_t[transitions_t.index(tr) + 1:]:
                    # there cannot be two transitions tr and tr_ at time t
                    clauses.append(~action_sym[tr] | ~action_sym[tr_])

        # Combine the clauses to form the cnf
        return associate('&', clauses)

    def extract_solution(model):
        true_transitions = [t for t in action_sym if model[action_sym[t]]]
        # Sort transitions based on time, which is the 3rd element of the tuple
        true_transitions.sort(key=lambda x: x[2])
        return [action for s, action, time in true_transitions]

    # Body of SAT_plan algorithm
    for t in range(t_max + 1):
        # dictionaries to help extract the solution from model
        state_sym = {}
        action_sym = {}

        cnf = translate_to_SAT(init, transition, goal, t)
        model = SAT_solver(cnf)
        if model is not False:
            return extract_solution(model)
    return None


# ______________________________________________________________________________


def unify(x, y, s={}):
    """
    [Figure 9.1]
    Unify expressions x,y with substitution s; return a substitution that
    would make x,y equal, or None if x,y can not unify. x and y can be
    variables (e.g. Expr('x')), constants, lists, or Exprs.
    >>> unify(x, 3, {})
    {x: 3}
    """
    if s is None:
        return None
    elif x == y:
        return s
    elif is_variable(x):
        return unify_var(x, y, s)
    elif is_variable(y):
        return unify_var(y, x, s)
    elif isinstance(x, Expr) and isinstance(y, Expr):
        return unify(x.args, y.args, unify(x.op, y.op, s))
    elif isinstance(x, str) or isinstance(y, str):
        return None
    elif issequence(x) and issequence(y) and len(x) == len(y):
        if not x:
            return s
        return unify(x[1:], y[1:], unify(x[0], y[0], s))
    else:
        return None


def is_variable(x):
    """A variable is an Expr with no args and a lowercase symbol as the op."""
    return isinstance(x, Expr) and not x.args and x.op[0].islower()


def unify_var(var, x, s):
    """Unify the variable ``var`` with ``x`` under substitution ``s``.

    Follows existing bindings, applies the occur-check to avoid cyclic bindings, and returns the
    extended substitution (or None if unification fails).
    """
    if var in s:
        return unify(s[var], x, s)
    elif x in s:
        return unify(var, s[x], s)
    elif occur_check(var, x, s):
        return None
    else:
        new_s = extend(s, var, x)
        cascade_substitution(new_s)
        return new_s


def occur_check(var, x, s):
    """Return true if variable var occurs anywhere in x
    (or in subst(s, x), if s has a binding for x)."""
    if var == x:
        return True
    elif is_variable(x) and x in s:
        return occur_check(var, s[x], s)
    elif isinstance(x, Expr):
        return (occur_check(var, x.op, s) or
                occur_check(var, x.args, s))
    elif isinstance(x, (list, tuple)):
        return any(occur_check(var, e, s) for e in x)
    else:
        return False


def subst(s, x):
    """Substitute the substitution s into the expression x.
    >>> subst({x: 42, y:0}, F(x) + y)
    (F(42) + 0)
    """
    if isinstance(x, list):
        return [subst(s, xi) for xi in x]
    elif isinstance(x, tuple):
        return tuple([subst(s, xi) for xi in x])
    elif not isinstance(x, Expr):
        return x
    elif is_var_symbol(x.op):
        return s.get(x, x)
    else:
        return Expr(x.op, *[subst(s, arg) for arg in x.args])


def cascade_substitution(s):
    """This method allows to return a correct unifier in normal form
    and perform a cascade substitution to s.
    For every mapping in s perform a cascade substitution on s.get(x)
    and if it is replaced with a function ensure that all the function 
    terms are correct updates by passing over them again.
    >>> s = {x: y, y: G(z)}
    >>> cascade_substitution(s)
    >>> s == {x: G(z), y: G(z)}
    True
    """

    for x in s:
        s[x] = subst(s, s.get(x))
        if isinstance(s.get(x), Expr) and not is_variable(s.get(x)):
            # Ensure Function Terms are correct updates by passing over them again
            s[x] = subst(s, s.get(x))


def unify_mm(x, y, s={}):
    """Unify expressions x,y with substitution s using an efficient rule-based
    unification algorithm by Martelli & Montanari; return a substitution that
    would make x,y equal, or None if x,y can not unify. x and y can be
    variables (e.g. Expr('x')), constants, lists, or Exprs.
    >>> unify_mm(x, 3, {})
    {x: 3}
    """

    set_eq = extend(s, x, y)
    s = set_eq.copy()
    while True:
        trans = 0
        for x, y in set_eq.items():
            if x == y:
                # if x = y this mapping is deleted (rule b)
                del s[x]
            elif not is_variable(x) and is_variable(y):
                # if x is not a variable and y is a variable, rewrite it as y = x in s (rule a)
                if s.get(y, None) is None:
                    s[y] = x
                    del s[x]
                else:
                    # if a mapping already exist for variable y then apply
                    # variable elimination (there is a chance to apply rule d)
                    s[x] = vars_elimination(y, s)
            elif not is_variable(x) and not is_variable(y):
                # in which case x and y are not variables, if the two root function symbols
                # are different, stop with failure, else apply term reduction (rule c)
                if isinstance(x, Expr) and isinstance(y, Expr) and x.op == y.op and len(x.args) == len(y.args):
                    term_reduction(x, y, s)
                    del s[x]
                else:
                    return None
            elif isinstance(y, Expr):
                # in which case x is a variable and y is a function or a variable (e.g. F(z) or y),
                # if y is a function, we must check if x occurs in y, then stop with failure, else
                # try to apply variable elimination to y (rule d)
                if occur_check(x, y, s):
                    return None
                s[x] = vars_elimination(y, s)
                if y == s.get(x):
                    trans += 1
            else:
                trans += 1
        if trans == len(set_eq):
            # if no transformation has been applied, stop with success
            return s
        set_eq = s.copy()


def term_reduction(x, y, s):
    """Apply term reduction to x and y if both are functions and the two root function
    symbols are equals (e.g. F(x1, x2, ..., xn) and F(x1', x2', ..., xn')) by returning
    a new mapping obtained by replacing x: y with {x1: x1', x2: x2', ..., xn: xn'}
    """
    for i in range(len(x.args)):
        if x.args[i] in s:
            s[s.get(x.args[i])] = y.args[i]
        else:
            s[x.args[i]] = y.args[i]


def vars_elimination(x, s):
    """Apply variable elimination to x: if x is a variable and occurs in s, return
    the term mapped by x, else if x is a function recursively applies variable
    elimination to each term of the function."""
    if not isinstance(x, Expr):
        return x
    if is_variable(x):
        return s.get(x, x)
    return Expr(x.op, *[vars_elimination(arg, s) for arg in x.args])


def standardize_variables(sentence, dic=None):
    """Replace all the variables in sentence with new variables."""
    if dic is None:
        dic = {}
    if not isinstance(sentence, Expr):
        return sentence
    elif is_var_symbol(sentence.op):
        if sentence in dic:
            return dic[sentence]
        else:
            v = Expr('v_{}'.format(next(standardize_variables.counter)))
            dic[sentence] = v
            return v
    else:
        return Expr(sentence.op, *[standardize_variables(a, dic) for a in sentence.args])


standardize_variables.counter = itertools.count()


# ______________________________________________________________________________


def parse_clauses_from_dimacs(dimacs_cnf):
    """Converts a string into CNF clauses according to the DIMACS format used in SAT competitions"""
    return map(lambda c: associate('|', c),
               map(lambda c: [expr('~X' + str(abs(l))) if l < 0 else expr('X' + str(l)) for l in c],
                   map(lambda line: map(int, line.split()),
                       filter(None, ' '.join(
                           filter(lambda line: line[0] not in ('c', 'p'),
                                  filter(None, dimacs_cnf.strip().replace('\t', ' ').split('\n')))).split(' 0')))))


# ______________________________________________________________________________


class FolKB(KB):
    """A knowledge base consisting of first-order definite clauses.
    >>> kb0 = FolKB([expr('Farmer(Mac)'), expr('Rabbit(Pete)'),
    ...              expr('(Rabbit(r) & Farmer(f)) ==> Hates(f, r)')])
    >>> kb0.tell(expr('Rabbit(Flopsie)'))
    >>> kb0.retract(expr('Rabbit(Pete)'))
    >>> kb0.ask(expr('Hates(Mac, x)'))[x]
    Flopsie
    >>> kb0.ask(expr('Wife(Pete, x)'))
    False
    """

    def __init__(self, clauses=None):
        super().__init__()
        self.clauses = []  # inefficient: no indexing
        if clauses:
            for clause in clauses:
                self.tell(clause)

    def tell(self, sentence):
        """Add a definite clause to the KB, raising an exception if it is not one."""
        if is_definite_clause(sentence):
            self.clauses.append(sentence)
        else:
            raise Exception('Not a definite clause: {}'.format(sentence))

    def ask_generator(self, query):
        """Yield substitutions under which the KB entails ``query`` (via backward chaining)."""
        return fol_bc_ask(self, query)

    def retract(self, sentence):
        """Remove the given clause from the KB."""
        self.clauses.remove(sentence)

    def fetch_rules_for_goal(self, goal):
        """Return the clauses that could be used to prove ``goal`` (here, all clauses)."""
        return self.clauses


def fol_fc_ask(kb, alpha):
    """
    [Figure 9.3]
    A simple forward-chaining algorithm.
    """
    # TODO: improve efficiency
    kb_consts = list({c for clause in kb.clauses for c in constant_symbols(clause)})

    def enum_subst(p):
        query_vars = list({v for clause in p for v in variables(clause)})
        for assignment_list in itertools.product(kb_consts, repeat=len(query_vars)):
            theta = {x: y for x, y in zip(query_vars, assignment_list)}
            yield theta

    # check if we can answer without new inferences
    for q in kb.clauses:
        phi = unify_mm(q, alpha)
        if phi is not None:
            yield phi

    while True:
        new = []
        for rule in kb.clauses:
            p, q = parse_definite_clause(rule)
            for theta in enum_subst(p):
                if set(subst(theta, p)).issubset(set(kb.clauses)):
                    q_ = subst(theta, q)
                    if all([unify_mm(x, q_) is None for x in kb.clauses + new]):
                        new.append(q_)
                        phi = unify_mm(q_, alpha)
                        if phi is not None:
                            yield phi
        if not new:
            break
        for clause in new:
            kb.tell(clause)
    return None


def fol_bc_ask(kb, query):
    """
    [Figure 9.6]
    A simple backward-chaining algorithm for first-order logic.
    KB should be an instance of FolKB, and query an atomic sentence.
    """
    return fol_bc_or(kb, query, {})


def fol_bc_or(kb, goal, theta):
    """Backward-chaining OR step: yield substitutions proving ``goal`` via some rule in ``kb``.

    See [Figure 9.6].
    """
    for rule in kb.fetch_rules_for_goal(goal):
        lhs, rhs = parse_definite_clause(standardize_variables(rule))
        for theta1 in fol_bc_and(kb, lhs, unify_mm(rhs, goal, theta)):
            yield theta1


def fol_bc_and(kb, goals, theta):
    """Backward-chaining AND step: yield substitutions proving every goal in ``goals``.

    See [Figure 9.6].
    """
    if theta is None:
        pass
    elif not goals:
        yield theta
    else:
        first, rest = goals[0], goals[1:]
        for theta1 in fol_bc_or(kb, subst(theta, first), theta):
            for theta2 in fol_bc_and(kb, rest, theta1):
                yield theta2


# ______________________________________________________________________________
# Compiled logic programming (Section 9.4.4)


class LogicVariable:
    """A variable of compiled Prolog code: binding it is destructive, and the
    global trail records it so that backtracking can undo the binding."""

    def __init__(self):
        self.binding = None

    def __repr__(self):
        return '_G{}'.format(id(self) % 10000)


NIL = ()  # the empty Prolog list; a non-empty list is a cons cell ('.', head, tail)

TRAIL = []  # the global trail of bound variables


def cons(head, tail):
    return '.', head, tail


def prolog_list(items, tail=NIL):
    """Build the Prolog list of items, ending with tail."""
    for item in reversed(items):
        tail = cons(item, tail)
    return tail


def deref(term):
    """Follow the bindings of a variable to the term it stands for."""
    while isinstance(term, LogicVariable) and term.binding is not None:
        term = term.binding
    return term


def unify_trail(x, y):
    """Unify two terms by binding variables in place, recording each binding on
    TRAIL. On failure some bindings may remain: the caller resets the trail."""
    x, y = deref(x), deref(y)
    if x is y or x == y:
        return True
    if isinstance(x, LogicVariable):
        x.binding = y
        TRAIL.append(x)
        return True
    if isinstance(y, LogicVariable):
        y.binding = x
        TRAIL.append(y)
        return True
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        return all(unify_trail(a, b) for a, b in zip(x, y))
    return False


def reset_trail(mark):
    """Undo the bindings made since the trail had length mark."""
    while len(TRAIL) > mark:
        TRAIL.pop().binding = None


def append(ax, y, az, continuation):
    """[Figure 9.8] The compiled form of the Prolog predicate
    Append([], Y, Y) and Append([A|X], Y, [A|Z]) :- Append(X, Y, Z):
    it calls continuation once for every way of satisfying Append(ax, y, az)."""
    trail = len(TRAIL)
    if unify_trail(ax, NIL) and unify_trail(y, az):
        continuation()
    reset_trail(trail)
    a, x, z = LogicVariable(), LogicVariable(), LogicVariable()
    if unify_trail(ax, cons(a, x)) and unify_trail(az, cons(a, z)):
        append(x, y, z, continuation)


def resolve(term):
    """The term with every bound variable replaced by its value, and Prolog lists
    turned back into Python lists when they end with NIL."""
    term = deref(term)
    if term == NIL:
        return []
    if isinstance(term, tuple) and len(term) == 3 and term[0] == '.':
        items = []
        while isinstance(term, tuple) and len(term) == 3 and term[0] == '.':
            items.append(resolve(term[1]))
            term = deref(term[2])
        return items if term == NIL else items + [resolve(term)]
    return term


def append_solutions(ax, y, az):
    """All the solutions of Append(ax, y, az) as (ax, y, az) triples of Python
    lists; Python lists are taken as Prolog lists, LogicVariable as unknowns."""
    ax, y, az = (prolog_list(t) if isinstance(t, list) else t for t in (ax, y, az))
    solutions = []
    mark = len(TRAIL)
    append(ax, y, az, lambda: solutions.append((resolve(ax), resolve(y), resolve(az))))
    reset_trail(mark)
    return solutions


# ______________________________________________________________________________
# First-order resolution (Section 9.5)
# Clauses are disjunctions of literals in conjunctive normal form, with Skolem
# functions in place of existential variables and the other variables implicitly
# universally quantified, as in Figure 9.12; equality is the predicate Equal.


def full_subst(theta, x):
    """Apply theta to x until no bound variable is left (unify may return chains)."""
    while True:
        y = subst(theta, x)
        if y == x:
            return y
        x = y


def negate_literal(literal):
    return literal.args[0] if literal.op == '~' else Expr('~', literal)


def atom(literal):
    return literal.args[0] if literal.op == '~' else literal


def make_clause(literals):
    """The clause of the given literals (False when there are none, i.e., the
    empty clause), without duplicates, kept in a fixed order."""
    literals = list(dict.fromkeys(literals))
    return associate('|', literals) if literals else False


def canonical_clause(clause):
    """A string that is the same for clauses equal up to the order of their
    literals and the names of their variables."""
    names = {}

    def rename(x):
        if not isinstance(x, Expr):
            return x
        if is_var_symbol(x.op) and not x.args:
            return names.setdefault(x, Expr('V{}'.format(len(names))))
        return Expr(x.op, *map(rename, x.args))

    return ' | '.join(sorted(str(rename(lit)) for lit in sorted(disjuncts(clause), key=str)))


def is_tautology(clause):
    lits = set(disjuncts(clause))
    return any(negate_literal(lit) in lits for lit in lits)


def fol_resolvents(ci, cj):
    """All the binary resolvents of two clauses, after renaming the variables of cj
    apart from those of ci."""
    cj = standardize_variables(cj)
    resolvents = []
    for li in disjuncts(ci):
        for lj in disjuncts(cj):
            if (li.op == '~') != (lj.op == '~'):
                theta = unify(atom(li), atom(lj), {})
                if theta is not None:
                    rest = [lit for lit in disjuncts(ci) if lit is not li] + [lit for lit in disjuncts(cj) if lit is not lj]
                    resolvents.append(make_clause([full_subst(theta, lit) for lit in rest]))
    return resolvents


def fol_factors(clause):
    """The factors of a clause: two literals of the same sign that unify become one."""
    lits = disjuncts(clause)
    factors = []
    for i, li in enumerate(lits):
        for lj in lits[i + 1:]:
            if (li.op == '~') == (lj.op == '~'):
                theta = unify(li, lj, {})
                if theta is not None:
                    factors.append(make_clause([full_subst(theta, lit) for lit in lits]))
    return factors


def subterms(x, path=()):
    """Yield (path, subterm) for every compound term or constant inside the
    arguments of x; a path is a tuple of argument indices."""
    for k, arg in enumerate(x.args):
        if isinstance(arg, Expr) and not (is_var_symbol(arg.op) and not arg.args):
            yield path + (k,), arg
            yield from subterms(arg, path + (k,))


def replace_at(x, path, new):
    if not path:
        return new
    k = path[0]
    return Expr(x.op, *[replace_at(a, path[1:], new) if i == k else a for i, a in enumerate(x.args)])


def match(pattern, term, theta=None):
    """One-way unification: a substitution for the variables of pattern only that
    makes it equal to term, or None."""
    theta = {} if theta is None else theta
    if is_var_symbol(getattr(pattern, 'op', '')) and not pattern.args:
        if pattern in theta:
            return theta if theta[pattern] == term else None
        return {**theta, pattern: term}
    if not isinstance(pattern, Expr) or not isinstance(term, Expr):
        return theta if pattern == term else None
    if pattern.op != term.op or len(pattern.args) != len(term.args):
        return None
    for p, t in zip(pattern.args, term.args):
        theta = match(p, t, theta)
        if theta is None:
            return None
    return theta


def demodulate(equation, clause):
    """[Section 9.5.5] Demodulation: rewrite, until none is left, every subterm of
    clause that is an instance of the left side of the unit equation Equal(x, z)
    with the matching instance of its right side."""
    x, z = equation.args
    changed = True
    while changed:
        changed = False
        new_lits = []
        for lit in disjuncts(clause):
            a = atom(lit)
            for path, t in subterms(a):
                theta = match(x, t)
                if theta is not None:
                    a = replace_at(a, path, subst(theta, z))
                    changed = True
                    break
            new_lits.append(Expr('~', a) if lit.op == '~' else a)
        clause = make_clause(new_lits)
    return clause


def paramodulate(c1, c2):
    """[Section 9.5.5] Paramodulation: for every literal Equal(x, z) of c1 and every
    subterm of c2 that unifies with x, the clause of the other literals of c1 and
    of c2 with that subterm replaced by z, under the unifier; equality being
    symmetric, Equal(x, z) is also used to replace z by x."""
    c2 = standardize_variables(c2)
    results = []
    for eq in disjuncts(c1):
        if eq.op != 'Equal':
            continue
        others1 = [lit for lit in disjuncts(c1) if lit is not eq]
        for x, z in (eq.args, eq.args[::-1]):
            for lit in disjuncts(c2):
                a = atom(lit)
                for path, t in subterms(a):
                    theta = unify(x, t, {})
                    if theta is not None:
                        new_a = replace_at(a, path, z)
                        new_lit = Expr('~', new_a) if lit.op == '~' else new_a
                        rest = others1 + [new_lit if l is lit else l for l in disjuncts(c2)]
                        results.append(make_clause([full_subst(theta, l) for l in rest]))
    return results


def is_quantified(s):
    """Whether s is ForAll(x, body) or Exists(x, body), the quantifiers read by fol_to_cnf."""
    return isinstance(s, Expr) and s.op in ('ForAll', 'Exists') and len(s.args) == 2


def fol_eliminate_implications(s):
    r"""Rewrite ==>, <==, <=> and ^ with &, \|, ~, also inside the quantifiers."""
    if is_quantified(s):
        return Expr(s.op, s.args[0], fol_eliminate_implications(s.args[1]))
    if not s.args or is_symbol(s.op):
        return s
    return eliminate_implications(Expr(s.op, *map(fol_eliminate_implications, s.args)))


def fol_move_not_inwards(s):
    """Move the negations inwards down to the atoms, with ~ForAll(x, p) giving
    Exists(x, ~p) and ~Exists(x, p) giving ForAll(x, ~p)."""
    if s.op == '~':
        a = s.args[0]
        if a.op == '~':
            return fol_move_not_inwards(a.args[0])
        if a.op in ('&', '|'):
            return associate('|' if a.op == '&' else '&', [fol_move_not_inwards(~b) for b in a.args])
        if is_quantified(a):
            return Expr('Exists' if a.op == 'ForAll' else 'ForAll', a.args[0], fol_move_not_inwards(~a.args[1]))
        return s
    if is_quantified(s):
        return Expr(s.op, s.args[0], fol_move_not_inwards(s.args[1]))
    if is_symbol(s.op) or not s.args:
        return s
    return Expr(s.op, *map(fol_move_not_inwards, s.args))


def standardize_quantified_variables(s, env=None):
    """Give every quantifier a variable of its own, never used elsewhere."""
    env = env or {}
    if is_quantified(s):
        v = Expr('v_{}'.format(next(standardize_variables.counter)))
        return Expr(s.op, v, standardize_quantified_variables(s.args[1], {**env, s.args[0]: v}))
    if not isinstance(s, Expr):
        return s
    if is_var_symbol(s.op) and not s.args:
        return env.get(s, s)
    return Expr(s.op, *[standardize_quantified_variables(a, env) for a in s.args])


def skolemize(s, universals=()):
    """Drop the quantifiers of s, whose variables are standardized apart: the
    universal variables become implicit and each existential variable is replaced
    by a new Skolem function of the universal variables in whose scope it is (a
    Skolem constant when there are none)."""
    if s.op == 'ForAll' and is_quantified(s):
        return skolemize(s.args[1], universals + (s.args[0],))
    if s.op == 'Exists' and is_quantified(s):
        term = Expr('Sk{}'.format(next(skolemize.counter)), *universals)
        return skolemize(subst({s.args[0]: term}, s.args[1]), universals)
    if s.op in ('&', '|', '~'):
        return Expr(s.op, *[skolemize(a, universals) for a in s.args])
    return s


skolemize.counter = itertools.count(1)


def fol_to_cnf(s):
    r"""[Section 9.5.1] Convert a first-order sentence, with the quantifiers
    written ForAll(x, body) and Exists(x, body), to conjunctive normal form:
    eliminate implications, move ~ inwards, standardize the variables, Skolemize,
    drop the universal quantifiers and distribute & over \|. For instance,
    ``ForAll(x, Cat(x) ==> Animal(x))`` becomes ``(Animal(v_1) | ~Cat(v_1))``,
    with a fresh variable v_1."""
    s = fol_move_not_inwards(fol_eliminate_implications(expr(s)))
    return distribute_and_over_or(skolemize(standardize_quantified_variables(s)))


def subsumes(c, d):
    """[Section 9.5.6] Whether clause c subsumes clause d, i.e., some substitution
    for the variables of c maps every literal of c onto a literal of d (d is then
    more specific than c and can be dropped). The empty clause, False, has no
    literal to map, so it subsumes every clause, and is subsumed only by itself."""
    d_lits = [] if d is False else disjuncts(d)

    def cover(lits, theta):
        return not lits or any(t is not None and cover(lits[1:], t)
                               for t in (match(lits[0], lit, theta) for lit in d_lits))

    return cover([] if c is False else disjuncts(c), {})


def fol_resolution(clauses, query, equality=False, max_clauses=5000, subsumption=False):
    """[Section 9.5] Prove query from clauses by refutation: add the clause of
    the negated query (its variables existential, so universal once negated) and
    resolve until the empty clause appears. The set-of-support strategy resolves
    only with a clause derived from the negated query, shortest first (unit
    preference), and factors every new clause. With equality, paramodulation and
    the resolution of ~Equal(s, t) with unifiable s and t are added. With
    subsumption, a new clause subsumed by one already kept is dropped. Returns
    True when the empty clause is derived, False when the clauses are saturated
    or max_clauses have been generated. Of course, as section 9.5.6 remarks, the
    strategy is complete only when the clauses outside the set of support are
    jointly satisfiable: two clauses of an inconsistent knowledge base are never
    resolved with each other, so a contradiction that does not involve the
    negated query is missed and the answer is False (e.g., P(A) and ~P(A) do not
    give Q(B)), whereas the query follows vacuously from such a knowledge base."""
    # the input clauses and the negated query are factored too, as resolution
    # without their factors is incomplete (e.g., on S(Sk, q) | S(q, q))
    usable = [d for c in clauses for d in [c] + fol_factors(c) if not is_tautology(d)]
    seen = {canonical_clause(c) for c in usable}
    negated = make_clause([negate_literal(c) for c in conjuncts(query)])
    support = [negated] + fol_factors(negated)
    seen.update(canonical_clause(c) for c in support)
    while support:
        support.sort(key=lambda c: len(disjuncts(c)))
        given = support.pop(0)
        new = []
        for other in usable + [given]:
            new.extend(fol_resolvents(given, other))
            if equality:
                new.extend(paramodulate(given, other))
                new.extend(paramodulate(other, given))
        if equality:
            for lit in disjuncts(given):
                if lit.op == '~' and lit.args[0].op == 'Equal':
                    theta = unify(*lit.args[0].args, {})
                    if theta is not None:
                        new.append(make_clause([full_subst(theta, l) for l in disjuncts(given) if l is not lit]))
        usable.append(given)
        for c in new:
            if c is False:
                return True
            for d in [c] + fol_factors(c):
                key = canonical_clause(d)
                if key not in seen and not is_tautology(d):
                    seen.add(key)
                    if not (subsumption and any(subsumes(e, d) for e in usable + support)):
                        support.append(d)
        if len(seen) > max_clauses:
            return False
    return False


# A simple KB that defines the relevant conditions of the Wumpus World as in Figure 7.4.
# See Sec. 7.4.3
wumpus_kb = PropKB()

P11, P12, P21, P22, P31, B11, B21 = expr('P11, P12, P21, P22, P31, B11, B21')
wumpus_kb.tell(~P11)
wumpus_kb.tell(B11 | '<=>' | (P12 | P21))
wumpus_kb.tell(B21 | '<=>' | (P11 | P22 | P31))
wumpus_kb.tell(~B11)
wumpus_kb.tell(B21)

test_kb = FolKB(map(expr, ['Farmer(Mac)',
                           'Rabbit(Pete)',
                           'Mother(MrsMac, Mac)',
                           'Mother(MrsRabbit, Pete)',
                           '(Rabbit(r) & Farmer(f)) ==> Hates(f, r)',
                           '(Mother(m, c)) ==> Loves(m, c)',
                           '(Mother(m, r) & Rabbit(r)) ==> Rabbit(m)',
                           '(Farmer(f)) ==> Human(f)',
                           # Note that this order of conjuncts
                           # would result in infinite recursion:
                           # '(Human(h) & Mother(m, h)) ==> Human(m)'
                           '(Mother(m, h) & Human(h)) ==> Human(m)']))

crime_kb = FolKB(map(expr, ['(American(x) & Weapon(y) & Sells(x, y, z) & Hostile(z)) ==> Criminal(x)',
                            'Owns(Nono, M1)',
                            'Missile(M1)',
                            '(Missile(x) & Owns(Nono, x)) ==> Sells(West, x, Nono)',
                            'Missile(x) ==> Weapon(x)',
                            'Enemy(x, America) ==> Hostile(x)',
                            'American(West)',
                            'Enemy(Nono, America)']))


# ______________________________________________________________________________

# Example application (not in the book).
# You can use the Expr class to do symbolic differentiation. This used to be
# a part of AI; now it is considered a separate field, Symbolic Algebra.


def diff(y, x):
    """Return the symbolic derivative, dy/dx, as an Expr.
    However, you probably want to simplify the results with simp.
    >>> diff(x * x, x)
    ((x * 1) + (x * 1))
    """
    if y == x:
        return 1
    elif isnumber(y) or not y.args:
        return 0
    else:
        u, op, v = y.args[0], y.op, y.args[-1]
        if op == '+':
            return diff(u, x) + diff(v, x)
        elif op == '-' and len(y.args) == 1:
            return -diff(u, x)
        elif op == '-':
            return diff(u, x) - diff(v, x)
        elif op == '*':
            return u * diff(v, x) + v * diff(u, x)
        elif op == '/':
            return (v * diff(u, x) - u * diff(v, x)) / (v * v)
        elif op == '**' and isnumber(v):
            return v * u ** (v - 1) * diff(u, x)
        elif op == '**':
            return (v * u ** (v - 1) * diff(u, x) +
                    u ** v * Expr('log')(u) * diff(v, x))
        elif op == 'log':
            return diff(u, x) / u
        else:
            raise ValueError('Unknown op: {} in diff({}, {})'.format(op, y, x))


def simp(x):
    """Simplify the expression x."""
    if isnumber(x) or not x.args:
        return x
    args = list(map(simp, x.args))
    u, op, v = args[0], x.op, args[-1]
    if op == '+':
        if v == 0:
            return u
        if u == 0:
            return v
        if u == v:
            return 2 * u
        if u == -v or v == -u:
            return 0
    elif op == '-' and len(args) == 1:
        if isnumber(u):
            return -u
        if u.op == '-' and len(u.args) == 1:
            return u.args[0]  # --y ==> y
    elif op == '-':
        if v == 0:
            return u
        if u == 0:
            return -v
        if u == v:
            return 0
        if u == -v or v == -u:
            return 2 * u  # u - (-u)
    elif op == '*':
        if u == 0 or v == 0:
            return 0
        if u == 1:
            return v
        if v == 1:
            return u
        if u == v:
            return u ** 2
    elif op == '/':
        if u == 0:
            return 0
        if v == 0:
            return Expr('Undefined')
        if u == v:
            return 1
        if u == -v or v == -u:
            return -1
    elif op == '**':
        if u == 0:
            return 0
        if v == 0:
            return 1
        if u == 1:
            return 1
        if v == 1:
            return u
    elif op == 'log':
        if u == 1:
            return 0
    else:
        raise ValueError('Unknown op: ' + op)
    # If we fall through to here, we can not simplify further
    return Expr(op, *args)


def d(y, x):
    """Differentiate and then simplify.
    >>> d(x * x - x, x)
    ((2 * x) - 1)
    """
    return simp(diff(y, x))
