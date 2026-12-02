import pytest

from aima.logic import *
from aima.utils import expr_handle_infix_ops, count

random.seed("aima-python")

definite_clauses_KB = PropDefiniteKB()
for clause in ['(B & F) ==> E',
               '(A & E & F) ==> G',
               '(B & C) ==> F',
               '(A & B) ==> D',
               '(E & F) ==> H',
               '(H & I) ==> J',
               'A', 'B', 'C']:
    definite_clauses_KB.tell(expr(clause))


def test_is_symbol():
    assert is_symbol('x')
    assert is_symbol('X')
    assert is_symbol('N245')
    assert not is_symbol('')
    assert not is_symbol('1L')
    assert not is_symbol([1, 2, 3])


def test_is_var_symbol():
    assert is_var_symbol('xt')
    assert not is_var_symbol('Txt')
    assert not is_var_symbol('')
    assert not is_var_symbol('52')


def test_is_prop_symbol():
    assert not is_prop_symbol('xt')
    assert is_prop_symbol('Txt')
    assert not is_prop_symbol('')
    assert not is_prop_symbol('52')


def test_variables():
    assert variables(expr('F(x, x) & G(x, y) & H(y, z) & R(A, z, 2)')) == {x, y, z}
    assert variables(expr('(x ==> y) & B(x, y) & A')) == {x, y}


def test_expr():
    assert repr(expr('P <=> Q(1)')) == '(P <=> Q(1))'
    assert repr(expr('P & Q | ~R(x, F(x))')) == '((P & Q) | ~R(x, F(x)))'
    assert expr_handle_infix_ops('P & Q ==> R & ~S') == "P & Q |'==>'| R & ~S"


def test_extend():
    assert extend({x: 1}, y, 2) == {x: 1, y: 2}


def test_subst():
    assert subst({x: 42, y: 0}, F(x) + y) == (F(42) + 0)


def test_PropKB():
    kb = PropKB()
    assert count(kb.ask(expr) for expr in [A, C, D, E, Q]) is 0
    kb.tell(A & E)
    assert kb.ask(A) == kb.ask(E) == {}
    kb.tell(E | '==>' | C)
    assert kb.ask(C) == {}
    kb.retract(E)
    assert not kb.ask(E)
    assert not kb.ask(C)


def test_PropKB_initial_sentence():
    kb = PropKB(A & (A | '==>' | B))
    assert kb.ask(B) == {}


def test_PropDefiniteKB_ask():
    assert definite_clauses_KB.ask(expr('G')) == {}
    assert definite_clauses_KB.ask(expr('J')) is False


def test_wumpus_kb():
    # Statement: There is no pit in [1,1].
    assert wumpus_kb.ask(~P11) == {}

    # Statement: There is no pit in [1,2].
    assert wumpus_kb.ask(~P12) == {}

    # Statement: There is a pit in [2,2].
    assert not wumpus_kb.ask(P22)

    # Statement: There is a pit in [3,1].
    assert not wumpus_kb.ask(P31)

    # Statement: Neither [1,2] nor [2,1] contains a pit.
    assert wumpus_kb.ask(~P12 & ~P21) == {}

    # Statement: There is a pit in either [2,2] or [3,1].
    assert wumpus_kb.ask(P22 | P31) == {}


def test_is_definite_clause():
    assert is_definite_clause(expr('A & B & C & D ==> E'))
    assert is_definite_clause(expr('Farmer(Mac)'))
    assert not is_definite_clause(expr('~Farmer(Mac)'))
    assert is_definite_clause(expr('(Farmer(f) & Rabbit(r)) ==> Hates(f, r)'))
    assert not is_definite_clause(expr('(Farmer(f) & ~Rabbit(r)) ==> Hates(f, r)'))
    assert not is_definite_clause(expr('(Farmer(f) | Rabbit(r)) ==> Hates(f, r)'))


def test_parse_definite_clause():
    assert parse_definite_clause(expr('A & B & C & D ==> E')) == ([A, B, C, D], E)
    assert parse_definite_clause(expr('Farmer(Mac)')) == ([], expr('Farmer(Mac)'))
    assert parse_definite_clause(expr('(Farmer(f) & Rabbit(r)) ==> Hates(f, r)')) == (
        [expr('Farmer(f)'), expr('Rabbit(r)')], expr('Hates(f, r)'))


def test_pl_true():
    assert pl_true(P, {}) is None
    assert not pl_true(P, {P: False})
    assert pl_true(P | Q, {P: True})
    assert pl_true((A | B) & (C | D), {A: False, B: True, D: True})
    assert not pl_true((A & B) & (C | D), {A: False, B: True, D: True})
    assert not pl_true((A & B) | (A & C), {A: False, B: True, C: True})
    assert pl_true((A | B) & (C | D), {A: True, D: False}) is None
    assert pl_true(P | P, {}) is None


def test_tt_true():
    assert tt_true(P | ~P)
    assert tt_true('~~P <=> P')
    assert not tt_true((P | ~Q) & (~P | Q))
    assert not tt_true(P & ~P)
    assert not tt_true(P & Q)
    assert tt_true((P | ~Q) | (~P | Q))
    assert tt_true('(A & B) ==> (A | B)')
    assert tt_true('((A & B) & C) <=> (A & (B & C))')
    assert tt_true('((A | B) | C) <=> (A | (B | C))')
    assert tt_true('(A ==> B) <=> (~B ==> ~A)')
    assert tt_true('(A ==> B) <=> (~A | B)')
    assert tt_true('(A <=> B) <=> ((A ==> B) & (B ==> A))')
    assert tt_true('~(A & B) <=> (~A | ~B)')
    assert tt_true('~(A | B) <=> (~A & ~B)')
    assert tt_true('(A & (B | C)) <=> ((A & B) | (A & C))')
    assert tt_true('(A | (B & C)) <=> ((A | B) & (A | C))')


def test_dpll_satisfiable():
    assert dpll_satisfiable(A & ~B & C & (A | ~D) & (~E | ~D) & (C | ~D) & (~A | ~F) & (E | ~F) & (~D | ~F) &
                            (B | ~C | D) & (A | ~E | F) & (~A | E | D)) == \
           {B: False, C: True, A: True, F: False, D: True, E: False}
    assert dpll_satisfiable(A & B & ~C & D) == {C: False, A: True, D: True, B: True}
    assert dpll_satisfiable((A | (B & C)) | '<=>' | ((A | B) & (A | C))) == {C: True, A: True} or {C: True, B: True}
    assert dpll_satisfiable(A | '<=>' | B) == {A: True, B: True}
    assert dpll_satisfiable(A & ~B) == {A: True, B: False}
    assert dpll_satisfiable(P & ~P) is False


def test_cdcl_satisfiable():
    assert cdcl_satisfiable(A & ~B & C & (A | ~D) & (~E | ~D) & (C | ~D) & (~A | ~F) & (E | ~F) & (~D | ~F) &
                            (B | ~C | D) & (A | ~E | F) & (~A | E | D)) == \
           {B: False, C: True, A: True, F: False, D: True, E: False}
    assert cdcl_satisfiable(A & B & ~C & D) == {C: False, A: True, D: True, B: True}
    assert cdcl_satisfiable((A | (B & C)) | '<=>' | ((A | B) & (A | C))) == {C: True, A: True} or {C: True, B: True}
    assert cdcl_satisfiable(A | '<=>' | B) == {A: True, B: True}
    assert cdcl_satisfiable(A & ~B) == {A: True, B: False}
    assert cdcl_satisfiable(P & ~P) is False


def test_dpll_branching_heuristics():
    # every branching heuristic must still return a satisfying model on a SAT
    # instance and report UNSAT on an unsatisfiable one
    sat = (A | B | C) & (~A | ~B) & (~B | ~C) & (A | C)
    for heuristic in (no_branching_heuristic, moms, momsf, posit, dlis, dlcs, jw, jw2, zm):
        model = dpll_satisfiable(sat, branching_heuristic=heuristic)
        assert model and pl_true(sat, model)
        assert dpll_satisfiable(P & ~P, branching_heuristic=heuristic) is False


def test_cdcl_restart_strategies():
    # every restart strategy must still return a satisfying model on a SAT
    # instance and report UNSAT on an unsatisfiable one
    sat = (A | B | C) & (~A | ~B) & (~B | ~C) & (A | C) & (D | ~A) & (~D | B)
    for restart_strategy in (no_restart, luby, glucose):
        model = cdcl_satisfiable(sat, restart_strategy=restart_strategy)
        assert model and pl_true(sat, model)
        assert cdcl_satisfiable(P & ~P, restart_strategy=restart_strategy) is False


def test_find_pure_symbol():
    assert find_pure_symbol([A, B, C], [A | ~B, ~B | ~C, C | A]) == (A, True)
    assert find_pure_symbol([A, B, C], [~A | ~B, ~B | ~C, C | A]) == (B, False)
    assert find_pure_symbol([A, B, C], [~A | B, ~B | ~C, C | A]) == (None, None)


def test_unit_clause_assign():
    assert unit_clause_assign(A | B | C, {A: True}) == (None, None)
    assert unit_clause_assign(B | C, {A: True}) == (None, None)
    assert unit_clause_assign(B | ~A, {A: True}) == (B, True)


def test_find_unit_clause():
    assert find_unit_clause([A | B | C, B | ~C, ~A | ~B], {A: True}) == (B, False)


def test_unify():
    assert unify(x, x, {}) == {}
    assert unify(x, 3, {}) == {x: 3}
    assert unify(x & 4 & y, 6 & y & 4, {}) == {x: 6, y: 4}
    assert unify(expr('A(x)'), expr('A(B)')) == {x: B}
    assert unify(expr('American(x) & Weapon(B)'), expr('American(A) & Weapon(y)')) == {x: A, y: B}
    assert unify(expr('P(F(x,z), G(u, z))'), expr('P(F(y,a), y)')) == {x: G(u, a), z: a, y: G(u, a)}

    # tests for https://github.com/aimacode/aima-python/issues/1053
    # unify(expr('P(A, x, F(G(y)))'), expr('P(z, F(z), F(u))')) 
    # must return {z: A, x: F(A), u: G(y)} and not {z: A, x: F(z), u: G(y)}
    assert unify(expr('P(A, x, F(G(y)))'), expr('P(z, F(z), F(u))')) == {z: A, x: F(A), u: G(y)}
    assert unify(expr('P(x, A, F(G(y)))'), expr('P(F(z), z, F(u))')) == {x: F(A), z: A, u: G(y)}


def test_unify_mm():
    assert unify_mm(x, x) == {}
    assert unify_mm(x, 3) == {x: 3}
    assert unify_mm(x & 4 & y, 6 & y & 4) == {x: 6, y: 4}
    assert unify_mm(expr('A(x)'), expr('A(B)')) == {x: B}
    assert unify_mm(expr('American(x) & Weapon(B)'), expr('American(A) & Weapon(y)')) == {x: A, y: B}
    assert unify_mm(expr('P(F(x,z), G(u, z))'), expr('P(F(y,a), y)')) == {x: G(u, a), z: a, y: G(u, a)}

    # tests for https://github.com/aimacode/aima-python/issues/1053
    # unify(expr('P(A, x, F(G(y)))'), expr('P(z, F(z), F(u))'))
    # must return {z: A, x: F(A), u: G(y)} and not {z: A, x: F(z), u: G(y)}
    assert unify_mm(expr('P(A, x, F(G(y)))'), expr('P(z, F(z), F(u))')) == {z: A, x: F(A), u: G(y)}
    assert unify_mm(expr('P(x, A, F(G(y)))'), expr('P(F(z), z, F(u))')) == {x: F(A), z: A, u: G(y)}


def test_pl_fc_entails():
    assert pl_fc_entails(horn_clauses_KB, expr('Q'))
    assert pl_fc_entails(definite_clauses_KB, expr('G'))
    assert pl_fc_entails(definite_clauses_KB, expr('H'))
    assert not pl_fc_entails(definite_clauses_KB, expr('I'))
    assert not pl_fc_entails(definite_clauses_KB, expr('J'))
    assert not pl_fc_entails(horn_clauses_KB, expr('SomethingSilly'))


def test_tt_entails():
    assert tt_entails(P & Q, Q)
    assert not tt_entails(P | Q, Q)
    assert tt_entails(A & (B | C) & E & F & ~(P | Q), A & E & F & ~P & ~Q)
    assert not tt_entails(P | '<=>' | Q, Q)
    assert tt_entails((P | '==>' | Q) & P, Q)
    assert not tt_entails((P | '<=>' | Q) & ~P, Q)


def test_prop_symbols():
    assert prop_symbols(expr('x & y & z | A')) == {A}
    assert prop_symbols(expr('(x & B(z)) ==> Farmer(y) | A')) == {A, expr('Farmer(y)'), expr('B(z)')}


def test_constant_symbols():
    assert constant_symbols(expr('x & y & z | A')) == {A}
    assert constant_symbols(expr('(x & B(z)) & Father(John) ==> Farmer(y) | A')) == {A, expr('John')}


def test_predicate_symbols():
    assert predicate_symbols(expr('x & y & z | A')) == set()
    assert predicate_symbols(expr('(x & B(z)) & Father(John) ==> Farmer(y) | A')) == {
        ('B', 1),
        ('Father', 1),
        ('Farmer', 1)}
    assert predicate_symbols(expr('(x & B(x, y, z)) & F(G(x, y), x) ==> P(Q(R(x, y)), x, y, z)')) == {
        ('B', 3),
        ('F', 2),
        ('G', 2),
        ('P', 4),
        ('Q', 1),
        ('R', 2)}


def test_eliminate_implications():
    assert repr(eliminate_implications('A ==> (~B <== C)')) == '((~B | ~C) | ~A)'
    assert repr(eliminate_implications(A ^ B)) == '((A & ~B) | (~A & B))'
    assert repr(eliminate_implications(A & B | C & ~D)) == '((A & B) | (C & ~D))'


def test_dissociate():
    assert dissociate('&', [A & B]) == [A, B]
    assert dissociate('|', [A, B, C & D, P | Q]) == [A, B, C & D, P, Q]
    assert dissociate('&', [A, B, C & D, P | Q]) == [A, B, C, D, P | Q]


def test_associate():
    assert repr(associate('&', [(A & B), (B | C), (B & C)])) == '(A & B & (B | C) & B & C)'
    assert repr(associate('|', [A | (B | (C | (A & B)))])) == '(A | B | C | (A & B))'


def test_move_not_inwards():
    assert repr(move_not_inwards(~(A | B))) == '(~A & ~B)'
    assert repr(move_not_inwards(~(A & B))) == '(~A | ~B)'
    assert repr(move_not_inwards(~(~(A | ~B) | ~~C))) == '((A | ~B) & ~C)'


def test_distribute_and_over_or():
    def test_entailment(s, has_and=False):
        result = distribute_and_over_or(s)
        if has_and:
            assert result.op == '&'
        assert tt_entails(s, result)
        assert tt_entails(result, s)

    test_entailment((A & B) | C, True)
    test_entailment((A | B) & C, True)
    test_entailment((A | B) | C, False)
    test_entailment((A & B) | (C | D), True)


def test_to_cnf():
    assert repr(to_cnf(wumpus_world_inference & ~expr('~P12'))) == \
           '((~P12 | B11) & (~P21 | B11) & (P12 | P21 | ~B11) & ~B11 & P12)'
    assert repr(to_cnf((P & Q) | (~P & ~Q))) == '((~P | P) & (~Q | P) & (~P | Q) & (~Q | Q))'
    assert repr(to_cnf('A <=> B')) == '((A | ~B) & (B | ~A))'
    assert repr(to_cnf('B <=> (P1 | P2)')) == '((~P1 | B) & (~P2 | B) & (P1 | P2 | ~B))'
    assert repr(to_cnf('A <=> (B & C)')) == '((A | ~B | ~C) & (B | ~A) & (C | ~A))'
    assert repr(to_cnf('a | (b & c) | d')) == '((b | a | d) & (c | a | d))'
    assert repr(to_cnf('A & (B | (D & E))')) == '(A & (D | B) & (E | B))'
    assert repr(to_cnf('A | (B | (C | (D & E)))')) == '((D | A | B | C) & (E | A | B | C))'
    assert repr(to_cnf('(A <=> ~B) ==> (C | ~D)')) == \
           '((B | ~A | C | ~D) & (A | ~A | C | ~D) & (B | ~B | C | ~D) & (A | ~B | C | ~D))'


def test_pl_resolution():
    assert pl_resolution(wumpus_kb, ~P11)
    assert pl_resolution(wumpus_kb, ~B11)
    assert not pl_resolution(wumpus_kb, P22)
    assert pl_resolution(horn_clauses_KB, A)
    assert pl_resolution(horn_clauses_KB, B)
    assert not pl_resolution(horn_clauses_KB, P)
    assert not pl_resolution(definite_clauses_KB, P)


def test_standardize_variables():
    e = expr('F(a, b, c) & G(c, A, 23)')
    assert len(variables(standardize_variables(e))) == 3
    assert is_variable(standardize_variables(expr('x')))


def test_fol_bc_ask():
    def test_ask(query, kb=None):
        q = expr(query)
        answers = fol_bc_ask(kb or test_kb, q)
        return sorted([dict((x, v) for x, v in list(a.items()) if x in variables(q))
                       for a in answers], key=repr)

    assert repr(test_ask('Farmer(x)')) == '[{x: Mac}]'
    assert repr(test_ask('Human(x)')) == '[{x: Mac}, {x: MrsMac}]'
    assert repr(test_ask('Rabbit(x)')) == '[{x: MrsRabbit}, {x: Pete}]'
    assert repr(test_ask('Criminal(x)', crime_kb)) == '[{x: West}]'


def test_fol_fc_ask():
    def test_ask(query, kb=None):
        q = expr(query)
        answers = fol_fc_ask(kb or test_kb, q)
        return sorted([dict((x, v) for x, v in list(a.items()) if x in variables(q))
                       for a in answers], key=repr)

    assert repr(test_ask('Criminal(x)', crime_kb)) == '[{x: West}]'
    assert repr(test_ask('Enemy(x, America)', crime_kb)) == '[{x: Nono}]'
    assert repr(test_ask('Farmer(x)')) == '[{x: Mac}]'
    assert repr(test_ask('Human(x)')) == '[{x: Mac}, {x: MrsMac}]'
    assert repr(test_ask('Rabbit(x)')) == '[{x: MrsRabbit}, {x: Pete}]'


def test_d():
    assert d(x * x - x, x) == 2 * x - 1


def test_WalkSAT():
    def check_SAT(clauses, single_solution=None):
        # Make sure the solution is correct if it is returned by WalkSat
        # Sometimes WalkSat may run out of flips before finding a solution
        if single_solution is None:
            single_solution = {}
        sol = WalkSAT(clauses)
        if sol:
            assert all(pl_true(x, sol) for x in clauses)
            if single_solution:  # Cross check the solution if only one exists
                assert all(pl_true(x, single_solution) for x in clauses)
                assert sol == single_solution

    # Test WalkSat for problems with solution
    check_SAT([A & B, A & C])
    check_SAT([A | B, P & Q, P & B])
    check_SAT([A & B, C | D, ~(D | P)], {A: True, B: True, C: True, D: False, P: False})
    check_SAT([A, B, ~C, D], {C: False, A: True, B: True, D: True})
    # Test WalkSat for problems without solution
    assert WalkSAT([A & ~A], 0.5, 100) is None
    assert WalkSAT([A & B, C | D, ~(D | B)], 0.5, 100) is None
    assert WalkSAT([A | B, ~A, ~(B | C), C | D, P | Q], 0.5, 100) is None
    assert WalkSAT([A | B, B & C, C | D, D & A, P, ~P], 0.5, 100) is None


def test_SAT_plan():
    transition = {'A': {'Left': 'A', 'Right': 'B'},
                  'B': {'Left': 'A', 'Right': 'C'},
                  'C': {'Left': 'B', 'Right': 'C'}}
    assert SAT_plan('A', transition, 'C', 1) is None
    assert SAT_plan('A', transition, 'B', 2) == ['Right']
    assert SAT_plan('C', transition, 'A', 2) == ['Left', 'Left']

    transition = {(0, 0): {'Right': (0, 1), 'Down': (1, 0)},
                  (0, 1): {'Left': (1, 0), 'Down': (1, 1)},
                  (1, 0): {'Right': (1, 0), 'Up': (1, 0), 'Left': (1, 0), 'Down': (1, 0)},
                  (1, 1): {'Left': (1, 0), 'Up': (0, 1)}}
    assert SAT_plan((0, 0), transition, (1, 1), 4) == ['Right', 'Down']


def test_hybrid_wumpus_agent_make_percept_sentence():
    # a single square can yield several percepts at once (Stench *and* Breeze);
    # the old elif-chain recorded only the first one
    from aima.agents import Stench, Breeze
    kb = WumpusKB(2)
    kb.make_percept_sentence([Stench(), Breeze()], 0)
    assert percept_stench(0) in kb.clauses
    assert percept_breeze(0) in kb.clauses
    assert ~percept_glitter(0) in kb.clauses


def test_wumpus_kb_successor_state_axioms():
    # [Section 7.7] moving forward from [1,1] facing east takes the agent to [2,1]
    kb = WumpusKB(2)
    kb.make_action_sentence('Forward', 0)
    assert move_forward(0) in kb.clauses and ~shoot(0) in kb.clauses
    kb.make_percept_sentence(None, 1)
    kb.add_temporal_sentences(1)
    assert kb.ask_if_true(location(2, 1, 1))
    assert kb.ask_if_true(~location(1, 1, 1))


def test_wumpus_kb_ok_with_dead_wumpus():
    # OK is ~P & ~(W & WumpusAlive): once the wumpus is dead its square is safe
    from aima.agents import Scream
    kb = WumpusKB(2)
    kb.tell(wumpus(2, 2))
    kb.tell(~pit(2, 2))
    kb.make_action_sentence('Shoot', 0)
    kb.make_percept_sentence([Scream()], 1)
    kb.add_temporal_sentences(1)
    assert kb.ask_if_true(ok_to_move(2, 2, 1))
    assert kb.ask_if_true(~ok_to_move(2, 2, 0))


def test_hybrid_wumpus_agent_plan_shot():
    # plan_shot lines up with a possible wumpus and ends by shooting, using the
    # same UP/DOWN/LEFT/RIGHT orientations as PlanRoute (it used to use EAST/WEST/…)
    agent = HybridWumpusAgent(2)
    actions = agent.plan_shot(WumpusPosition(1, 1, 'RIGHT'), [[2, 2]],
                              [[1, 1], [2, 1], [1, 2], [2, 2]])
    assert actions and actions[-1] == 'Shoot'


def test_hybrid_wumpus_agent_plan_route_no_path():
    # an unreachable / empty goal set yields an empty plan instead of crashing
    agent = HybridWumpusAgent(2)
    assert agent.plan_route(WumpusPosition(1, 1, 'RIGHT'), [], [[1, 1]]) == []


def test_hybrid_wumpus_agent_first_action():
    # end-to-end first step: from [1,1] (provably safe at t=0) the agent returns a
    # legal action and records its pose. (Only t=0 is exercised: the propositional
    # Fig 7.20 inference grows expensive as the temporal KB accumulates.)
    agent = HybridWumpusAgent(2)
    action = agent.program(None)
    assert action in {'Forward', 'TurnLeft', 'TurnRight', 'Grab', 'Shoot', 'Climb'}
    assert agent.current_position.get_location() == (1, 1)


def test_gensym():
    s1, s2, s3 = gensym(), gensym(), gensym()
    assert len({s1, s2, s3}) == 3                         # all distinct
    assert all(is_symbol(s.op) for s in (s1, s2, s3))     # genuine symbols
    assert gensym('v_').op.startswith('v_')               # custom prefix
    assert variables(s1 | s2) == {s1, s2}                 # usable in expressions

def test_cdcl_repeated_literals_and_tautologies():
    assert simplify_clauses([A | A | B, A | ~A, ~B]) == [A | B, ~B]
    assert cdcl_satisfiable((A | A) & ~A) is False
    assert cdcl_satisfiable(A | ~A) == {A: True}
    model = cdcl_satisfiable((A | A | B) & (~A | ~A) & (~B | C | ~B) & (A | ~A | C))
    assert model and pl_true((A | B) & ~A & (~B | C), model)


def test_traced_dpll_satisfiable():
    # the trace does not change the result, and the calls build the model one symbol at a time
    for sentence in (expr('(A | B) & (~A | C) & (~C | ~B)'), expr('A & ~A'), expr('P12') & associate('&', wumpus_kb.clauses)):
        result, events = traced_dpll_satisfiable(sentence)
        assert result == dpll_satisfiable(sentence)
        calls = [event for event in events if event[0] == 'call']
        assert calls[0] == ('call', {}, 0)
        assert all(len(model) == depth for _, model, depth in calls)
        assert len(calls) == len([event for event in events if event[0] == 'return'])


if __name__ == '__main__':
    pytest.main()


def test_compiled_append():
    # [Figure 9.8] every way of splitting [1, 2, 3], found by backtracking over the trail
    x, y = LogicVariable(), LogicVariable()
    assert append_solutions(x, y, [1, 2, 3]) == [([], [1, 2, 3], [1, 2, 3]), ([1], [2, 3], [1, 2, 3]),
                                                 ([1, 2], [3], [1, 2, 3]), ([1, 2, 3], [], [1, 2, 3])]
    z = LogicVariable()
    assert append_solutions([1, 2], [3], z) == [([1, 2], [3], [1, 2, 3])]
    assert append_solutions([1], [2], [1, 3]) == []
    assert not TRAIL  # every binding was undone


def test_fol_resolution():
    # [Figure 9.12] Curiosity killed the cat, in conjunctive normal form
    cat = [expr(s) for s in ['Animal(F(x)) | Loves(G(x), x)', '~Loves(x, F(x)) | Loves(G(x), x)',
                             '~Loves(y, x) | ~Animal(z) | ~Kills(x, z)', '~Animal(x) | Loves(Jack, x)',
                             'Kills(Jack, Tuna) | Kills(Curiosity, Tuna)', 'Cat(Tuna)', '~Cat(x) | Animal(x)']]
    assert fol_resolution(cat, expr('Kills(Curiosity, Tuna)'))
    assert not fol_resolution(cat, expr('Kills(Jack, Tuna)'), max_clauses=800)
    # [Figure 9.11] the crime KB: the query may have a variable, read existentially
    west = [expr(s) for s in ['~American(x) | ~Weapon(y) | ~Sells(x, y, z) | ~Hostile(z) | Criminal(x)',
                              '~Missile(x) | ~Owns(Nono, x) | Sells(West, x, Nono)', '~Enemy(x, America) | Hostile(x)',
                              '~Missile(x) | Weapon(x)', 'Owns(Nono, M1)', 'Missile(M1)', 'American(West)',
                              'Enemy(Nono, America)']]
    assert fol_resolution(west, expr('Criminal(West)')) and fol_resolution(west, expr('Criminal(x)'))
    assert not fol_resolution(west, expr('Criminal(Nono)'))


def test_demodulation_and_paramodulation():
    # [Section 9.5.5] the examples of the book
    assert demodulate(expr('Equal(Father(Father(x)), PaternalGrandfather(x))'),
                      expr('Birthdate(Father(Father(Bella)), 1926)')) == expr('Birthdate(PaternalGrandfather(Bella), 1926)')
    results = paramodulate(expr('Equal(F(A, y), y) | R(y)'), expr('P(F(x, B), x) | Q(x)'))
    assert {expr('P(B, A)'), expr('Q(A)'), expr('R(B)')} in [set(disjuncts(p)) for p in results]
    kb = [expr('Equal(F(A), B)'), expr('P(F(A))')]
    assert not fol_resolution(kb, expr('P(B)'))
    assert fol_resolution(kb, expr('P(B)'), equality=True)


def test_KB():
    # the abstract KB leaves tell/ask_generator/retract to subclasses; ask is the first answer or False
    with pytest.raises(NotImplementedError):
        KB().tell(expr('P'))

    class ListKB(KB):
        def __init__(self, sentence=None):
            self.facts = []
            super().__init__(sentence)

        def tell(self, sentence):
            self.facts.append(sentence)

        def ask_generator(self, query):
            for fact in self.facts:
                theta = unify(query, fact, {})
                if theta is not None:
                    yield theta

    kb = ListKB(expr('Brother(Cain, Abel)'))
    kb.tell(expr('Brother(Abel, Cain)'))
    assert kb.ask(expr('Brother(x, Abel)')) == {x: expr('Cain')}
    assert list(kb.ask_generator(expr('Brother(x, y)'))) == [{x: expr('Cain'), y: expr('Abel')},
                                                              {x: expr('Abel'), y: expr('Cain')}]
    assert kb.ask(expr('Sister(x, Abel)')) is False


def test_KBAgentProgram():
    # [Figure 7.1] tell the percept, ask for the action, tell the action taken
    kb = FolKB([expr('Percept(Dirty, t) ==> ShouldDo(Suck, t)'), expr('Percept(Clean, t) ==> ShouldDo(Right, t)')])
    program = KBAgentProgram(kb)
    assert program(expr('Dirty')) == expr('Suck')
    assert program(expr('Clean')) == expr('Right')
    assert program(expr('Dirty')) == expr('Suck')
    assert kb.clauses[-6:] == [expr('Percept(Dirty, 0)'), expr('Did(Suck, 0)'), expr('Percept(Clean, 1)'),
                               expr('Did(Right, 1)'), expr('Percept(Dirty, 2)'), expr('Did(Suck, 2)')]


def test_KBAgentProgram_without_an_entailed_action():
    # ASK finds no action for an unknown percept: no action, and no Did sentence
    kb = FolKB([expr('Percept(Dirty, t) ==> ShouldDo(Suck, t)')])
    program = KBAgentProgram(kb)
    assert program(expr('Smoke')) is None
    assert kb.clauses[-1] == expr('Percept(Smoke, 0)')
    assert program(expr('Dirty')) == expr('Suck')


def test_unify_mm_numbers():
    # numbers are constants: distinct ones do not unify
    assert unify_mm(expr('P(0)'), expr('P(1)')) is None
    assert unify_mm(expr('P(x, 1)'), expr('P(0, 1)')) == {x: 0}


def test_MapColoringSAT():
    neighbors = parse_neighbors('SA: WA NT Q NSW V; NT: WA Q; NSW: Q V; T: ')
    model = dpll_satisfiable(australia_sat)
    colour = {}
    for region in neighbors:
        chosen = [c for c in 'RGB' if model.get(expr(region + '_' + c))]
        assert len(chosen) == 1  # exactly one colour per region
        colour[region] = chosen[0]
    assert all(colour[a] != colour[b] for a in neighbors for b in neighbors[a])
    # a triangle cannot be coloured with two colours, but can with three
    assert dpll_satisfiable(MapColoringSAT(list('RG'), 'A: B C; B: C; C: ')) is False
    assert dpll_satisfiable(MapColoringSAT(list('RGB'), 'A: B C; B: C; C: '))
    # each pair of neighbours is constrained once, not once per direction
    assert len(conjuncts(MapColoringSAT(list('RG'), 'A: B'))) == 6


def rename_skolem(clause, names):
    """The clause with the Skolem functions renamed after names, for comparisons."""
    if not isinstance(clause, Expr):
        return clause
    return Expr(names.get(clause.op, clause.op), *[rename_skolem(a, names) for a in clause.args])


def test_fol_to_cnf():
    # [Section 9.5.1] everyone who loves all animals is loved by someone
    cnf = fol_to_cnf('ForAll(x, ForAll(y, Animal(y) ==> Loves(x, y)) ==> Exists(y, Loves(y, x)))')
    clauses = conjuncts(cnf)
    assert len(clauses) == 2
    lits = [lit for c in clauses for lit in disjuncts(c)]
    names = {first(lit for lit in lits if lit.op == 'Animal').args[0].op: 'F',
             first(lit for lit in lits if lit.op == 'Loves').args[0].op: 'G'}
    assert {canonical_clause(rename_skolem(c, names)) for c in clauses} == {
        canonical_clause(expr('Animal(F(x)) | Loves(G(x), x)')),
        canonical_clause(expr('~Loves(x, F(x)) | Loves(G(x), x)'))}
    # an existential outside every universal becomes a Skolem constant
    cnf = fol_to_cnf('Exists(x, Crown(x) & OnHead(x, John))')
    crown = conjuncts(cnf)[0].args[0]
    assert not crown.args and cnf == Expr('&', Expr('Crown', crown), Expr('OnHead', crown, expr('John')))
    # ~ForAll becomes Exists: the negation of "all cats are animals" is a Skolemized counterexample
    cnf = fol_to_cnf('~ForAll(x, Cat(x) ==> Animal(x))')
    assert {lit.op for lit in conjuncts(cnf)} == {'Cat', '~'} and all(not variables(lit) for lit in conjuncts(cnf))
    # [Section 9.5.3] the curiosity KB in first-order form, converted and proved by resolution
    kb = [c for s in ['ForAll(x, ForAll(y, Animal(y) ==> Loves(x, y)) ==> Exists(y, Loves(y, x)))',
                      'ForAll(x, Exists(z, Animal(z) & Kills(x, z)) ==> ForAll(y, ~Loves(y, x)))',
                      'ForAll(x, Animal(x) ==> Loves(Jack, x))', 'Kills(Jack, Tuna) | Kills(Curiosity, Tuna)',
                      'Cat(Tuna)', 'ForAll(x, Cat(x) ==> Animal(x))']
          for c in conjuncts(fol_to_cnf(s))]
    assert len(kb) == 7
    assert fol_resolution(kb, expr('Kills(Curiosity, Tuna)'))


def test_subsumption():
    # [Section 9.5.6] P(x) subsumes P(A) and P(A) | Q(B), not the other way round
    assert subsumes(expr('P(x)'), expr('P(A)'))
    assert subsumes(expr('P(x)'), expr('P(A) | Q(B)'))
    assert not subsumes(expr('P(A)'), expr('P(x)'))
    assert subsumes(expr('P(x) | Q(x)'), expr('P(A) | Q(A) | R(B)'))
    assert not subsumes(expr('P(x) | Q(x)'), expr('P(A) | Q(B)'))
    assert not subsumes(expr('P(x)'), expr('~P(A)'))
    # resolution with subsumption still proves (and fails to prove) the same queries
    cat = [expr(s) for s in ['Animal(F(x)) | Loves(G(x), x)', '~Loves(x, F(x)) | Loves(G(x), x)',
                             '~Loves(y, x) | ~Animal(z) | ~Kills(x, z)', '~Animal(x) | Loves(Jack, x)',
                             'Kills(Jack, Tuna) | Kills(Curiosity, Tuna)', 'Cat(Tuna)', '~Cat(x) | Animal(x)']]
    assert fol_resolution(cat, expr('Kills(Curiosity, Tuna)'), subsumption=True)
    west = [expr(s) for s in ['~American(x) | ~Weapon(y) | ~Sells(x, y, z) | ~Hostile(z) | Criminal(x)',
                              '~Missile(x) | ~Owns(Nono, x) | Sells(West, x, Nono)', '~Enemy(x, America) | Hostile(x)',
                              '~Missile(x) | Weapon(x)', 'Owns(Nono, M1)', 'Missile(M1)', 'American(West)',
                              'Enemy(Nono, America)']]
    assert fol_resolution(west, expr('Criminal(x)'), subsumption=True)
    assert not fol_resolution(west, expr('Criminal(Nono)'), subsumption=True)


# Edge cases

def test_entailment_from_empty_and_contradictory_kb():
    assert tt_entails(expr('A | ~A'), expr('B | ~B'))
    assert not tt_entails(expr('A | ~A'), expr('B'))
    assert tt_entails(expr('A & ~A'), expr('B'))
    assert pl_resolution(PropKB(), expr('A | ~A'))
    assert not pl_resolution(PropKB(), expr('A'))


def test_sat_solvers_single_symbol_and_unsatisfiable():
    assert dpll_satisfiable(expr('A')) == {A: True}
    assert dpll_satisfiable(expr('~A')) == {A: False}
    assert dpll_satisfiable(expr('A & ~A')) is False
    assert cdcl_satisfiable(expr('A & ~A')) is False
    assert WalkSAT([], 0.5, 10) == {}
    assert WalkSAT([expr('A')], 0.5, 10) == {A: True}


def test_forward_chaining_query_not_entailed():
    assert not pl_fc_entails(horn_clauses_KB, expr('Z'))
    assert pl_fc_entails(horn_clauses_KB, expr('A'))  # a fact is entailed at once


def test_unify_edge_cases():
    assert unify(expr('P(x)'), expr('P(x)'), {}) == {}
    assert unify(expr('P(x)'), expr('Q(x)'), {}) is None
    assert unify(expr('P(x, y)'), expr('P(A)'), {}) is None
    assert unify(expr('x'), expr('F(x)'), {}) is None  # occurs check
    assert unify(expr('P(A)'), expr('P(B)'), None) is None


def test_fol_ask_without_answer():
    kb = FolKB([expr('Farmer(Mac)')])
    assert list(fol_bc_ask(kb, expr('Rabbit(x)'))) == []
    assert list(fol_fc_ask(kb, expr('Rabbit(x)'))) == []
    assert not fol_resolution([expr('Farmer(Mac)')], expr('Rabbit(Pete)'))


def test_sat_plan_goal_already_true_and_unreachable():
    transition = {'A': {'Left': 'A', 'Right': 'B'}, 'B': {'Left': 'A', 'Right': 'B'}, 'C': {'Left': 'C'}}
    assert SAT_plan('A', transition, 'A', 0) == []
    assert SAT_plan('A', transition, 'C', 3) is None


def test_to_cnf_of_literals():
    assert to_cnf(expr('A')) == expr('A')
    assert to_cnf(expr('~~A')) == expr('A')
    assert to_cnf(expr('~(A | B)')) == expr('~A & ~B')


def test_cdcl_with_symbols_that_have_arguments():
    # a unit clause P(1, 1) has two arguments but one literal
    model = cdcl_satisfiable(expr('P(1, 1) & ~Q(1, 2) & (P(1, 1) ==> R(2, 3))'))
    assert model == {expr('P(1, 1)'): True, expr('Q(1, 2)'): False, expr('R(2, 3)'): True}
    assert cdcl_satisfiable(expr('P(1, 1) & ~P(1, 1)')) is False


def test_wumpus_entailed_literals_agrees_with_sat():
    # the atemporal physics of a 3 x 3 cave, for the check by a SAT solver
    n = 3
    squares = [(x, y) for x in range(1, n + 1) for y in range(1, n + 1)]
    axioms = [new_disjunction([wumpus(*s) for s in squares])]
    axioms += [~wumpus(*a) | ~wumpus(*b) for a in squares for b in squares if a < b]
    for s in squares:
        axioms.append(equiv(breeze(*s), new_disjunction([pit(*m) for m in wumpus_neighbours(s, n)])))
        axioms.append(equiv(stench(*s), new_disjunction([wumpus(*m) for m in [s] + wumpus_neighbours(s, n)])))
    rng = random.Random(7)
    for _ in range(2):
        pits = {s for s in squares[1:] if rng.random() < 0.3}
        w = rng.choice(squares[1:])
        literals = {pit(1, 1): False, wumpus(1, 1): False}
        for s in rng.sample(squares, 3):
            literals[breeze(*s)] = any(m in pits for m in wumpus_neighbours(s, n))
            literals[stench(*s)] = w in wumpus_neighbours(s, n)
        clauses = conjuncts(to_cnf(associate('&', axioms + [l if v else ~l for l, v in literals.items()])))
        entailed = wumpus_entailed_literals(n, literals)
        for s in squares:
            for q in (pit(*s), wumpus(*s)):
                if not cdcl_satisfiable(associate('&', clauses + [~q])):
                    assert entailed.get(q) is True
                elif not cdcl_satisfiable(associate('&', clauses + [q])):
                    assert entailed.get(q) is False
                else:
                    assert q not in entailed


def test_one_cnf_wumpus_agent_first_moves():
    from aima.agents import Breeze
    agent = OneCNFWumpusAgent(4)
    assert agent.program([[], [], [], [], [None]]) == 'Forward'  # nothing here: [2,1] is safe
    assert agent.location == (2, 1) and agent.safe((1, 2))
    agent.program([[], [], [], [], [Breeze()]])  # breeze in [2,1]: P(3,1) | P(2,2), lost in 1-CNF
    assert pit(3, 1) not in agent.belief and pit(2, 2) not in agent.belief
    agent = OneCNFWumpusAgent(4, extra_symbols=True)
    agent.program([[], [], [], [], [None]])
    agent.program([[], [], [], [], [Breeze()]])
    assert agent.belief[breeze(2, 1)] is True


def test_hybrid_wumpus_agent_in_the_wumpus_environment():
    import contextlib
    import io
    from aima.agents import Explorer, Gold, Pit, Wumpus, WumpusEnvironment

    def neighbours(square):
        x, y = square
        return [(a, b) for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)) if 1 <= a <= 4 and 1 <= b <= 4]

    with_gold = 0
    for seed in [0, 1, 3, 8, 9, 13, 16]:
        random.seed(seed)
        env = WumpusEnvironment(lambda percept: None)
        explorer = next(a for a in env.agents if isinstance(a, Explorer))
        agent = HybridWumpusAgent(4)
        explorer.program = agent.program
        danger = {t.location for t in env.things if isinstance(t, (Pit, Wumpus))}
        gold = next(t.location for t in env.things if isinstance(t, Gold))
        # the squares with no breeze and no stench that one reaches from [1,1] through such squares
        quiet = {(x, y) for x in range(1, 5) for y in range(1, 5)
                 if (x, y) not in danger and not any(n in danger for n in neighbours((x, y)))}
        reached, frontier = set(), [(1, 1)] if (1, 1) in quiet else []
        while frontier:
            square = frontier.pop()
            reached.add(square)
            frontier += [n for n in neighbours(square) if n in quiet and n not in reached]
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(150):
                if env.is_done():
                    break
                before = explorer.location
                env.step()
                if explorer.location != before:  # it never enters a square the KB proves unsafe
                    assert not agent.kb.ask_if_true(~ok_to_move(*explorer.location, agent.t - 1))
        assert env.is_done()
        if gold in reached or any(n in reached for n in neighbours(gold)):
            # every square on the way is proved safe: the agent grabs the gold and climbs out
            assert explorer not in env.things and explorer.alive and explorer.performance > 900
            with_gold += 1
    assert with_gold >= 3


def test_pl_resolution_from_a_contradiction():
    # a contradictory KB entails every sentence
    kb = PropKB()
    kb.tell(A)
    kb.tell(~A)
    assert pl_resolution(kb, B) and pl_resolution(kb, ~B)
    assert pl_resolution(PropKB(), A | ~A) and not pl_resolution(PropKB(), A)


def test_pl_fc_entails_from_an_empty_kb():
    assert pl_fc_entails(PropDefiniteKB(), A) is False


def test_satisfiability_of_no_clauses():
    # the empty conjunction True has the empty model
    for sat in (dpll_satisfiable, cdcl_satisfiable):
        assert sat(associate('&', [])) == {}
        assert sat(A & ~A) is False
    assert WalkSAT([], 0.5, 1) == {}


def test_WalkSAT_without_flips_and_with_certain_choices():
    # the model is checked only inside the loop of max_flips steps, so 0 flips is a failure
    assert WalkSAT([A], 0.5, 0) is None
    assert WalkSAT([], 0.5, 0) is None
    # p = 0 always flips the best symbol, p = 1 a random one: both reach the only model
    for p in (0, 1):
        random.seed(p)
        assert WalkSAT([A | B, ~A], p, 100) == {A: False, B: True}


def test_hybrid_wumpus_agent_on_the_gold():
    # the gold is in [1,1]: grab it, and climb out with no move
    agent = HybridWumpusAgent(2)
    assert agent.program([Glitter()]) == 'Grab'
    assert agent.plan == ['Climb']


def test_to_cnf_of_a_sentence_already_in_cnf():
    for s in (A, ~A, A | B, (A | B) & C, (A | ~B) & (~A | C)):
        assert to_cnf(s) == s
    assert fol_to_cnf('P(A) & Q(B)') == expr('P(A) & Q(B)')
    assert fol_to_cnf('P(x) | ~Q(x)') == expr('P(x) | ~Q(x)')
    assert fol_to_cnf('P(A)') == expr('P(A)')


def test_branching_heuristics_on_no_clauses_one_symbol_and_ties():
    for heuristic in (moms, momsf, posit, zm, dlis, dlcs, jw, jw2):
        # no clause to score: the only symbol is chosen, positive
        assert heuristic([A], []) == (A, True)
        assert heuristic([A], [A | B]) == (A, True)
        # A and B tie in A | B: max keeps the first symbol
        assert heuristic([A, B], [A | B]) == (A, True)
        assert dpll_satisfiable(A, branching_heuristic=heuristic) == {A: True}
        assert dpll_satisfiable(associate('&', []), branching_heuristic=heuristic) == {}


def test_restart_strategies_with_no_and_one_learnt_clause():
    for restart in (no_restart, luby, glucose):
        assert restart(1, 1, [], 1) is False
    assert no_restart(1, 1, [1], 1) is False
    # luby with unit 1 restarts after 1 * luby(1) = 1 conflict
    assert luby(1, 1, [1], 1, unit=1) is True
    # glucose restarts when the recent average LBD, times k, exceeds the global one
    assert glucose(1, 1, [1], 1, x=1) is False
    assert glucose(2, 1, [4], 2, x=1) is True
    for restart in (no_restart, luby, glucose):
        assert cdcl_satisfiable(A, restart_strategy=restart) == {A: True}


def test_MapColoringSAT_with_one_region_and_no_region():
    sat = MapColoringSAT(list('R'), 'X: ')
    assert sat == expr('X_R') and dpll_satisfiable(sat) == {expr('X_R'): True}
    assert MapColoringSAT(list('RG'), {}) is True
    assert dpll_satisfiable(MapColoringSAT(list('RG'), {})) == {}


def test_first_order_chaining_on_an_empty_kb():
    assert list(fol_fc_ask(FolKB(), expr('P(x)'))) == []
    assert list(fol_bc_ask(FolKB(), expr('P(x)'))) == []


def test_subst_with_no_binding_and_an_unbound_variable():
    assert subst({}, expr('P(x, A)')) == expr('P(x, A)')
    assert subst({y: A}, expr('P(x)')) == expr('P(x)')
    assert subst({x: A}, expr('P(x, y)')) == expr('P(A, y)')


def test_fol_resolution_on_no_clauses_a_solved_query_and_a_contradiction():
    assert fol_resolution([], expr('P(A)')) is False
    assert fol_resolution([expr('P(A)')], expr('P(A)')) is True
    assert fol_resolution([expr('P(A)'), expr('~P(A)')], expr('P(A)')) is True
    # the set of support is complete only for a consistent knowledge base (section
    # 9.5.6): a contradiction that does not involve the negated query is missed
    assert fol_resolution([expr('P(A)'), expr('~P(A)')], expr('Q(B)')) is False


def test_demodulation_and_paramodulation_without_a_match():
    # no subterm is an instance of the left side: the clause is unchanged, and nothing is derived
    assert demodulate(expr('Equal(A, B)'), expr('P(C)')) == expr('P(C)')
    assert paramodulate(expr('Equal(A, B)'), expr('P(C)')) == []


def test_subsumption_of_the_empty_clause_one_literal_and_ties():
    # the empty clause (False) subsumes every clause, and only itself subsumes it
    assert subsumes(False, expr('P(A)')) and subsumes(False, False)
    assert not subsumes(expr('P(x)'), False)
    assert subsumes(expr('P(x)'), expr('P(A)'))
    # P(x) | P(y) maps both literals onto P(A)
    assert subsumes(expr('P(x) | P(y)'), expr('P(A)'))
    assert not subsumes(expr('P(x) | Q(x)'), expr('P(A) | Q(B)'))


def test_unify_mm_occurs_check():
    assert unify_mm(x, expr('F(x)')) is None
    assert unify(x, expr('F(x)')) is None


def test_dpll_and_cdcl_do_not_depend_on_the_hash_seed():
    # the symbols were taken from a set, so the model of A | B changed with PYTHONHASHSEED
    import os
    import subprocess
    import sys
    code = ('from aima.logic import *; '
            'print(dpll_satisfiable(expr("A | B | C")), sorted(cdcl_satisfiable(expr("(A | B) & (C | D)")).items(), key=str))')
    outputs = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                              env={**os.environ, 'PYTHONHASHSEED': seed}).stdout for seed in ('0', '1', '2', '3')}
    assert len(outputs) == 1 and outputs != {''}
    assert dpll_satisfiable(expr('A | B | C')) == {A: True}


def test_propositional_constants_inside_a_sentence():
    # True and False are constants: A & False is unsatisfiable, A | False is A and
    # A | True is valid; ~False is True (Python made it the integer -1)
    sentences = ['False', 'True', 'A & False', 'A | False', 'A | True', '~False']
    assert expr('~False') is True and expr('~~False') is False and expr('~(True)') is False
    assert [to_cnf(s) for s in sentences] == [False, True, False, A, True, True]
    models = [False, {}, False, {A: True}, {}, {}]
    for sat in (dpll_satisfiable, cdcl_satisfiable):
        assert [sat(expr(s)) for s in sentences] == models
    random.seed(0)
    walksat = [WalkSAT(conjuncts(to_cnf(s)), 0.5, 100) for s in sentences]
    assert walksat == [None, {}, None, {A: True}, {}, {}]
    # from an empty KB only the valid sentences follow
    entailed = [pl_resolution(PropKB(), expr(s)) for s in sentences]
    assert entailed == [False, True, False, False, True, True]
    assert pl_resolution(PropKB(expr('A & False')), B)
    assert pl_resolution(PropKB(expr('A | False')), A)
    assert not pl_resolution(PropKB(expr('A | True')), A)
    # the constants are operands of ==>, <== and <=> too
    assert expr('False ==> A') == Expr('==>', False, A)
    assert expr('A <== True') == Expr('<==', A, True)
    assert to_cnf('False ==> A') is True and to_cnf('A ==> False') == ~A
    assert to_cnf('True <=> A') == A
    assert to_cnf('False <=> A') == ~A and to_cnf('True ==> A') == A
    assert pl_resolution(PropKB(), expr('False ==> A'))
    assert dpll_satisfiable(expr('A ==> False')) == {A: False}
    assert cdcl_satisfiable(expr('True <=> A')) == {A: True} and tt_true('False ==> A')
