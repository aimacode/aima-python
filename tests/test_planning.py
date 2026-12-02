import random

import pytest

from aima.planning import *
from aima.search import astar_search
from aima.utils import expr
from aima.logic import FolKB, conjuncts

random.seed('aima-python')



def plan_reaches_goal(problem, plan):
    """Execute the plan on the problem and tell whether it ends in a goal state
    (False if an action is not applicable)."""
    try:
        for action in plan:
            problem.act(action)
    except Exception:
        return False
    return problem.goal_test()

def test_action():
    precond = 'At(c, a) & At(p, a) & Cargo(c) & Plane(p) & Airport(a)'
    effect = 'In(c, p) & ~At(c, a)'
    a = Action('Load(c, p, a)', precond, effect)
    args = [expr('C1'), expr('P1'), expr('SFO')]
    assert a.substitute(expr('Load(c, p, a)'), args) == expr('Load(C1, P1, SFO)')
    test_kb = FolKB(conjuncts(expr('At(C1, SFO) & At(C2, JFK) & At(P1, SFO) & At(P2, JFK) & Cargo(C1) & Cargo(C2) & '
                                   'Plane(P1) & Plane(P2) & Airport(SFO) & Airport(JFK)')))
    assert a.check_precond(test_kb, args)
    a.act(test_kb, args)
    assert test_kb.ask(expr('In(C1, P2)')) is False
    assert test_kb.ask(expr('In(C1, P1)')) is not False
    assert test_kb.ask(expr('Plane(P2)')) is not False
    assert not a.check_precond(test_kb, args)


def test_air_cargo_1():
    p = air_cargo()
    assert p.goal_test() is False
    solution_1 = [expr('Load(C1 , P1, SFO)'),
                  expr('Fly(P1, SFO, JFK)'),
                  expr('Unload(C1, P1, JFK)'),
                  expr('Load(C2, P2, JFK)'),
                  expr('Fly(P2, JFK, SFO)'),
                  expr('Unload(C2, P2, SFO)')]

    for action in solution_1:
        p.act(action)

    assert p.goal_test()


def test_air_cargo_2():
    p = air_cargo()
    assert p.goal_test() is False
    solution_2 = [expr('Load(C1 , P1, SFO)'),
                  expr('Fly(P1, SFO, JFK)'),
                  expr('Unload(C1, P1, JFK)'),
                  expr('Load(C2, P1, JFK)'),
                  expr('Fly(P1, JFK, SFO)'),
                  expr('Unload(C2, P1, SFO)')]

    for action in solution_2:
        p.act(action)

    assert p.goal_test()


def test_air_cargo_3():
    p = air_cargo()
    assert p.goal_test() is False
    solution_3 = [expr('Load(C2, P2, JFK)'),
                  expr('Fly(P2, JFK, SFO)'),
                  expr('Unload(C2, P2, SFO)'),
                  expr('Load(C1 , P1, SFO)'),
                  expr('Fly(P1, SFO, JFK)'),
                  expr('Unload(C1, P1, JFK)')]

    for action in solution_3:
        p.act(action)

    assert p.goal_test()


def test_air_cargo_4():
    p = air_cargo()
    assert p.goal_test() is False
    solution_4 = [expr('Load(C2, P2, JFK)'),
                  expr('Fly(P2, JFK, SFO)'),
                  expr('Unload(C2, P2, SFO)'),
                  expr('Load(C1, P2, SFO)'),
                  expr('Fly(P2, SFO, JFK)'),
                  expr('Unload(C1, P2, JFK)')]

    for action in solution_4:
        p.act(action)

    assert p.goal_test()


def test_spare_tire_1():
    p = spare_tire()
    assert p.goal_test() is False
    solution_1 = [expr('Remove(Flat, Axle)'),
                  expr('Remove(Spare, Trunk)'),
                  expr('PutOn(Spare, Axle)')]

    for action in solution_1:
        p.act(action)

    assert p.goal_test()


def test_spare_tire_2():
    p = spare_tire()
    assert p.goal_test() is False
    solution_2 = [expr('Remove(Spare, Trunk)'),
                  expr('Remove(Flat, Axle)'),
                  expr('PutOn(Spare, Axle)')]

    for action in solution_2:
        p.act(action)

    assert p.goal_test()


def test_three_block_tower():
    p = three_block_tower()
    assert p.goal_test() is False
    solution = [expr('MoveToTable(C, A)'),
                expr('Move(B, Table, C)'),
                expr('Move(A, Table, B)')]

    for action in solution:
        p.act(action)

    assert p.goal_test()


def test_simple_blocks_world():
    p = simple_blocks_world()
    assert p.goal_test() is False
    solution = [expr('ToTable(A, B)'),
                expr('FromTable(B, A)'),
                expr('FromTable(C, B)')]

    for action in solution:
        p.act(action)

    assert p.goal_test()


def test_have_cake_and_eat_cake_too():
    p = have_cake_and_eat_cake_too()
    assert p.goal_test() is False
    solution = [expr('Eat(Cake)'),
                expr('Bake(Cake)')]

    for action in solution:
        p.act(action)

    assert p.goal_test()


def test_shopping_problem_1():
    p = shopping_problem()
    assert p.goal_test() is False
    solution_1 = [expr('Go(Home, SM)'),
                  expr('Buy(Banana, SM)'),
                  expr('Buy(Milk, SM)'),
                  expr('Go(SM, HW)'),
                  expr('Buy(Drill, HW)')]

    for action in solution_1:
        p.act(action)

    assert p.goal_test()


def test_shopping_problem_2():
    p = shopping_problem()
    assert p.goal_test() is False
    solution_2 = [expr('Go(Home, HW)'),
                  expr('Buy(Drill, HW)'),
                  expr('Go(HW, SM)'),
                  expr('Buy(Banana, SM)'),
                  expr('Buy(Milk, SM)')]

    for action in solution_2:
        p.act(action)

    assert p.goal_test()


def test_graph_call():
    planning_problem = spare_tire()
    graph = Graph(planning_problem)

    levels_size = len(graph.levels)
    graph()

    assert levels_size == len(graph.levels) - 1


def test_graph_plan():
    spare_tire_solution = spare_tire_graph_plan()
    spare_tire_solution = linearize(spare_tire_solution)
    assert expr('Remove(Flat, Axle)') in spare_tire_solution
    assert expr('Remove(Spare, Trunk)') in spare_tire_solution
    assert expr('PutOn(Spare, Axle)') in spare_tire_solution

    cake_solution = have_cake_and_eat_cake_too_graph_plan()
    cake_solution = linearize(cake_solution)
    assert expr('Eat(Cake)') in cake_solution
    assert expr('Bake(Cake)') in cake_solution

    air_cargo_solution = air_cargo_graph_plan()
    air_cargo_solution = linearize(air_cargo_solution)
    assert expr('Load(C1, P1, SFO)') in air_cargo_solution
    assert expr('Load(C2, P2, JFK)') in air_cargo_solution
    assert expr('Fly(P1, SFO, JFK)') in air_cargo_solution
    assert expr('Fly(P2, JFK, SFO)') in air_cargo_solution
    assert expr('Unload(C1, P1, JFK)') in air_cargo_solution
    assert expr('Unload(C2, P2, SFO)') in air_cargo_solution

    sussman_anomaly_solution = three_block_tower_graph_plan()
    sussman_anomaly_solution = linearize(sussman_anomaly_solution)
    assert expr('MoveToTable(C, A)') in sussman_anomaly_solution
    assert expr('Move(B, Table, C)') in sussman_anomaly_solution
    assert expr('Move(A, Table, B)') in sussman_anomaly_solution

    blocks_world_solution = simple_blocks_world_graph_plan()
    blocks_world_solution = linearize(blocks_world_solution)
    assert expr('ToTable(A, B)') in blocks_world_solution
    assert expr('FromTable(B, A)') in blocks_world_solution
    assert expr('FromTable(C, B)') in blocks_world_solution

    shopping_problem_solution = shopping_graph_plan()
    shopping_problem_solution = linearize(shopping_problem_solution)
    # The plan must visit both stores; the route may be reached either directly
    # from Home or by hopping between the stores (e.g. Home -> SM -> HW).
    assert (expr('Go(Home, HW)') in shopping_problem_solution or
            expr('Go(SM, HW)') in shopping_problem_solution)
    assert (expr('Go(Home, SM)') in shopping_problem_solution or
            expr('Go(HW, SM)') in shopping_problem_solution)
    assert expr('Buy(Drill, HW)') in shopping_problem_solution
    assert expr('Buy(Banana, SM)') in shopping_problem_solution
    assert expr('Buy(Milk, SM)') in shopping_problem_solution


def test_forward_plan():
    spare_tire_solution = astar_search(ForwardPlan(spare_tire())).solution()
    spare_tire_solution = list(map(lambda action: Expr(action.name, *action.args), spare_tire_solution))
    assert expr('Remove(Flat, Axle)') in spare_tire_solution
    assert expr('Remove(Spare, Trunk)') in spare_tire_solution
    assert expr('PutOn(Spare, Axle)') in spare_tire_solution

    cake_solution = astar_search(ForwardPlan(have_cake_and_eat_cake_too())).solution()
    cake_solution = list(map(lambda action: Expr(action.name, *action.args), cake_solution))
    assert expr('Eat(Cake)') in cake_solution
    assert expr('Bake(Cake)') in cake_solution

    air_cargo_solution = astar_search(ForwardPlan(air_cargo())).solution()
    air_cargo_solution = list(map(lambda action: Expr(action.name, *action.args), air_cargo_solution))
    assert expr('Load(C2, P2, JFK)') in air_cargo_solution
    assert expr('Fly(P2, JFK, SFO)') in air_cargo_solution
    assert expr('Unload(C2, P2, SFO)') in air_cargo_solution
    assert expr('Load(C1, P1, SFO)') in air_cargo_solution
    assert expr('Fly(P1, SFO, JFK)') in air_cargo_solution
    assert expr('Unload(C1, P1, JFK)') in air_cargo_solution

    sussman_anomaly_solution = astar_search(ForwardPlan(three_block_tower())).solution()
    sussman_anomaly_solution = list(map(lambda action: Expr(action.name, *action.args), sussman_anomaly_solution))
    assert expr('MoveToTable(C, A)') in sussman_anomaly_solution
    assert expr('Move(B, Table, C)') in sussman_anomaly_solution
    assert expr('Move(A, Table, B)') in sussman_anomaly_solution

    blocks_world_solution = astar_search(ForwardPlan(simple_blocks_world())).solution()
    blocks_world_solution = list(map(lambda action: Expr(action.name, *action.args), blocks_world_solution))
    assert expr('ToTable(A, B)') in blocks_world_solution
    assert expr('FromTable(B, A)') in blocks_world_solution
    assert expr('FromTable(C, B)') in blocks_world_solution

    shopping_problem_solution = astar_search(ForwardPlan(shopping_problem())).solution()
    shopping_problem_solution = list(map(lambda action: Expr(action.name, *action.args), shopping_problem_solution))
    assert expr('Buy(Banana, SM)') in shopping_problem_solution
    assert expr('Buy(Milk, SM)') in shopping_problem_solution
    assert expr('Buy(Drill, HW)') in shopping_problem_solution
    # the plan must reach both stores; the exact route may vary by tie-breaking
    assert expr('Go(Home, SM)') in shopping_problem_solution or expr('Go(HW, SM)') in shopping_problem_solution
    assert expr('Go(Home, HW)') in shopping_problem_solution or expr('Go(SM, HW)') in shopping_problem_solution


def test_backward_plan():
    spare_tire_solution = astar_search(BackwardPlan(spare_tire())).solution()
    spare_tire_solution = list(map(lambda action: Expr(action.name, *action.args), spare_tire_solution))
    assert expr('Remove(Flat, Axle)') in spare_tire_solution
    assert expr('Remove(Spare, Trunk)') in spare_tire_solution
    assert expr('PutOn(Spare, Axle)') in spare_tire_solution

    cake_solution = astar_search(BackwardPlan(have_cake_and_eat_cake_too())).solution()
    cake_solution = list(map(lambda action: Expr(action.name, *action.args), cake_solution))
    assert expr('Eat(Cake)') in cake_solution
    assert expr('Bake(Cake)') in cake_solution

    air_cargo_solution = astar_search(BackwardPlan(air_cargo())).solution()
    air_cargo_solution = list(map(lambda action: Expr(action.name, *action.args), air_cargo_solution))
    # several plans are optimal: check that this one reaches the goal
    assert (plan_reaches_goal(air_cargo(), air_cargo_solution) or
            plan_reaches_goal(air_cargo(), air_cargo_solution[::-1]))

    sussman_anomaly_solution = astar_search(BackwardPlan(three_block_tower())).solution()
    sussman_anomaly_solution = list(map(lambda action: Expr(action.name, *action.args), sussman_anomaly_solution))
    assert expr('MoveToTable(C, A)') in sussman_anomaly_solution
    assert expr('Move(B, Table, C)') in sussman_anomaly_solution
    assert expr('Move(A, Table, B)') in sussman_anomaly_solution

    blocks_world_solution = astar_search(BackwardPlan(simple_blocks_world())).solution()
    blocks_world_solution = list(map(lambda action: Expr(action.name, *action.args), blocks_world_solution))
    assert expr('ToTable(A, B)') in blocks_world_solution
    assert expr('FromTable(B, A)') in blocks_world_solution
    assert expr('FromTable(C, B)') in blocks_world_solution

    shopping_problem_solution = astar_search(BackwardPlan(shopping_problem())).solution()
    shopping_problem_solution = list(map(lambda action: Expr(action.name, *action.args), shopping_problem_solution))
    # several plans are optimal: check that this one reaches the goal
    assert (plan_reaches_goal(shopping_problem(), shopping_problem_solution) or
            plan_reaches_goal(shopping_problem(), shopping_problem_solution[::-1]))


def test_CSPlan():
    spare_tire_solution = CSPlan(spare_tire(), 3)
    assert expr('Remove(Flat, Axle)') in spare_tire_solution
    assert expr('Remove(Spare, Trunk)') in spare_tire_solution
    assert expr('PutOn(Spare, Axle)') in spare_tire_solution

    cake_solution = CSPlan(have_cake_and_eat_cake_too(), 2)
    assert expr('Eat(Cake)') in cake_solution
    assert expr('Bake(Cake)') in cake_solution

    air_cargo_solution = CSPlan(air_cargo(), 6)
    # several plans are optimal: check that this one reaches the goal
    assert plan_reaches_goal(air_cargo(), air_cargo_solution)

    sussman_anomaly_solution = CSPlan(three_block_tower(), 3)
    assert expr('MoveToTable(C, A)') in sussman_anomaly_solution
    assert expr('Move(B, Table, C)') in sussman_anomaly_solution
    assert expr('Move(A, Table, B)') in sussman_anomaly_solution

    blocks_world_solution = CSPlan(simple_blocks_world(), 3)
    assert expr('ToTable(A, B)') in blocks_world_solution
    assert expr('FromTable(B, A)') in blocks_world_solution
    assert expr('FromTable(C, B)') in blocks_world_solution

    shopping_problem_solution = CSPlan(shopping_problem(), 5)
    # several plans are optimal: check that this one reaches the goal
    assert plan_reaches_goal(shopping_problem(), shopping_problem_solution)


def test_SATPlan():
    spare_tire_solution = SATPlan(spare_tire(), 3)
    assert expr('Remove(Flat, Axle)') in spare_tire_solution
    assert expr('Remove(Spare, Trunk)') in spare_tire_solution
    assert expr('PutOn(Spare, Axle)') in spare_tire_solution

    cake_solution = SATPlan(have_cake_and_eat_cake_too(), 2)
    assert expr('Eat(Cake)') in cake_solution
    assert expr('Bake(Cake)') in cake_solution

    sussman_anomaly_solution = SATPlan(three_block_tower(), 3)
    assert expr('MoveToTable(C, A)') in sussman_anomaly_solution
    assert expr('Move(B, Table, C)') in sussman_anomaly_solution
    assert expr('Move(A, Table, B)') in sussman_anomaly_solution

    blocks_world_solution = SATPlan(simple_blocks_world(), 3)
    assert expr('ToTable(A, B)') in blocks_world_solution
    assert expr('FromTable(B, A)') in blocks_world_solution
    assert expr('FromTable(C, B)') in blocks_world_solution


def test_linearize_class():
    st = spare_tire()
    possible_solutions = [[expr('Remove(Spare, Trunk)'), expr('Remove(Flat, Axle)'), expr('PutOn(Spare, Axle)')],
                          [expr('Remove(Flat, Axle)'), expr('Remove(Spare, Trunk)'), expr('PutOn(Spare, Axle)')]]
    assert Linearize(st).execute() in possible_solutions

    ac = air_cargo()
    possible_solutions = [
        [expr('Load(C1, P1, SFO)'), expr('Load(C2, P2, JFK)'), expr('Fly(P1, SFO, JFK)'), expr('Fly(P2, JFK, SFO)'),
         expr('Unload(C1, P1, JFK)'), expr('Unload(C2, P2, SFO)')],
        [expr('Load(C1, P1, SFO)'), expr('Load(C2, P2, JFK)'), expr('Fly(P1, SFO, JFK)'), expr('Fly(P2, JFK, SFO)'),
         expr('Unload(C2, P2, SFO)'), expr('Unload(C1, P1, JFK)')],
        [expr('Load(C1, P1, SFO)'), expr('Load(C2, P2, JFK)'), expr('Fly(P2, JFK, SFO)'), expr('Fly(P1, SFO, JFK)'),
         expr('Unload(C1, P1, JFK)'), expr('Unload(C2, P2, SFO)')],
        [expr('Load(C1, P1, SFO)'), expr('Load(C2, P2, JFK)'), expr('Fly(P2, JFK, SFO)'), expr('Fly(P1, SFO, JFK)'),
         expr('Unload(C2, P2, SFO)'), expr('Unload(C1, P1, JFK)')],
        [expr('Load(C2, P2, JFK)'), expr('Load(C1, P1, SFO)'), expr('Fly(P1, SFO, JFK)'), expr('Fly(P2, JFK, SFO)'),
         expr('Unload(C1, P1, JFK)'), expr('Unload(C2, P2, SFO)')],
        [expr('Load(C2, P2, JFK)'), expr('Load(C1, P1, SFO)'), expr('Fly(P1, SFO, JFK)'), expr('Fly(P2, JFK, SFO)'),
         expr('Unload(C2, P2, SFO)'), expr('Unload(C1, P1, JFK)')],
        [expr('Load(C2, P2, JFK)'), expr('Load(C1, P1, SFO)'), expr('Fly(P2, JFK, SFO)'), expr('Fly(P1, SFO, JFK)'),
         expr('Unload(C1, P1, JFK)'), expr('Unload(C2, P2, SFO)')],
        [expr('Load(C2, P2, JFK)'), expr('Load(C1, P1, SFO)'), expr('Fly(P2, JFK, SFO)'), expr('Fly(P1, SFO, JFK)'),
         expr('Unload(C2, P2, SFO)'), expr('Unload(C1, P1, JFK)')],
        [expr('Load(C1, P1, SFO)'), expr('Fly(P1, SFO, JFK)'), expr('Load(C2, P2, JFK)'), expr('Fly(P2, JFK, SFO)'),
         expr('Unload(C1, P1, JFK)'), expr('Unload(C2, P2, SFO)')],
        [expr('Load(C1, P1, SFO)'), expr('Fly(P1, SFO, JFK)'), expr('Load(C2, P2, JFK)'), expr('Fly(P2, JFK, SFO)'),
         expr('Unload(C2, P2, SFO)'), expr('Unload(C1, P1, JFK)')],
        [expr('Load(C2, P2, JFK)'), expr('Fly(P2, JFK, SFO)'), expr('Load(C1, P1, SFO)'), expr('Fly(P1, SFO, JFK)'),
         expr('Unload(C1, P1, JFK)'), expr('Unload(C2, P2, SFO)')],
        [expr('Load(C2, P2, JFK)'), expr('Fly(P2, JFK, SFO)'), expr('Load(C1, P1, SFO)'), expr('Fly(P1, SFO, JFK)'),
         expr('Unload(C2, P2, SFO)'), expr('Unload(C1, P1, JFK)')]]
    assert Linearize(ac).execute() in possible_solutions

    ss = socks_and_shoes()
    possible_solutions = [[expr('LeftSock'), expr('RightSock'), expr('LeftShoe'), expr('RightShoe')],
                          [expr('LeftSock'), expr('RightSock'), expr('RightShoe'), expr('LeftShoe')],
                          [expr('RightSock'), expr('LeftSock'), expr('LeftShoe'), expr('RightShoe')],
                          [expr('RightSock'), expr('LeftSock'), expr('RightShoe'), expr('LeftShoe')],
                          [expr('LeftSock'), expr('LeftShoe'), expr('RightSock'), expr('RightShoe')],
                          [expr('RightSock'), expr('RightShoe'), expr('LeftSock'), expr('LeftShoe')]]
    assert Linearize(ss).execute() in possible_solutions


def test_expand_actions():
    assert len(spare_tire().expand_actions()) == 9
    assert len(air_cargo().expand_actions()) == 20
    assert len(have_cake_and_eat_cake_too().expand_actions()) == 2
    assert len(socks_and_shoes().expand_actions()) == 4
    assert len(simple_blocks_world().expand_actions()) == 12
    assert len(three_block_tower().expand_actions()) == 18
    assert len(shopping_problem().expand_actions()) == 12


def test_expand_feats_values():
    assert len(spare_tire().expand_fluents()) == 10
    assert len(air_cargo().expand_fluents()) == 18
    assert len(have_cake_and_eat_cake_too().expand_fluents()) == 2
    assert len(socks_and_shoes().expand_fluents()) == 4
    assert len(simple_blocks_world().expand_fluents()) == 12
    assert len(three_block_tower().expand_fluents()) == 16
    assert len(shopping_problem().expand_fluents()) == 20


def test_find_open_precondition():
    st = spare_tire()
    pop = PartialOrderPlanner(st)
    assert pop.find_open_precondition()[0] == expr('At(Spare, Axle)')
    assert pop.find_open_precondition()[1] == pop.finish
    assert pop.find_open_precondition()[2][0].name == 'PutOn'

    ss = socks_and_shoes()
    pop = PartialOrderPlanner(ss)
    assert (pop.find_open_precondition()[0] == expr('LeftShoeOn') and
            pop.find_open_precondition()[2][0].name == 'LeftShoe') or (
                   pop.find_open_precondition()[0] == expr('RightShoeOn') and
                   pop.find_open_precondition()[2][0].name == 'RightShoe')
    assert pop.find_open_precondition()[1] == pop.finish

    cp = have_cake_and_eat_cake_too()
    pop = PartialOrderPlanner(cp)
    assert pop.find_open_precondition()[0] == expr('Eaten(Cake)')
    assert pop.find_open_precondition()[1] == pop.finish
    assert pop.find_open_precondition()[2][0].name == 'Eat'


def test_cyclic():
    st = spare_tire()
    pop = PartialOrderPlanner(st)
    graph = [('a', 'b'), ('a', 'c'), ('b', 'c'), ('b', 'd'), ('d', 'e'), ('e', 'c')]
    assert not pop.cyclic(graph)

    graph = [('a', 'b'), ('a', 'c'), ('b', 'c'), ('b', 'd'), ('d', 'e'), ('e', 'c'), ('e', 'b')]
    assert pop.cyclic(graph)

    graph = [('a', 'b'), ('a', 'c'), ('b', 'c'), ('b', 'd'), ('d', 'e'), ('e', 'c'), ('b', 'e'), ('a', 'e')]
    assert not pop.cyclic(graph)

    graph = [('a', 'b'), ('a', 'c'), ('b', 'c'), ('b', 'd'), ('d', 'e'), ('e', 'c'), ('e', 'b'), ('b', 'e'), ('a', 'e')]
    assert pop.cyclic(graph)


def test_partial_order_planner():
    ss = socks_and_shoes()
    pop = PartialOrderPlanner(ss)
    pop.execute(display=False)
    plan = list(reversed(list(pop.toposort(pop.convert(pop.constraints)))))
    assert list(plan[0])[0].name == 'Start'
    assert (list(plan[1])[0].name == 'LeftSock' and list(plan[1])[1].name == 'RightSock') or (
            list(plan[1])[0].name == 'RightSock' and list(plan[1])[1].name == 'LeftSock')
    assert (list(plan[2])[0].name == 'LeftShoe' and list(plan[2])[1].name == 'RightShoe') or (
            list(plan[2])[0].name == 'RightShoe' and list(plan[2])[1].name == 'LeftShoe')
    assert list(plan[3])[0].name == 'Finish'


def test_partial_order_planner_solves_standard_problems():
    # the planner must return a valid, executable plan (one that reaches the goal)
    # for every standard problem, deterministically (not just the threat-free
    # socks_and_shoes case)
    for factory in (spare_tire, socks_and_shoes, have_cake_and_eat_cake_too,
                    three_block_tower, air_cargo, shopping_problem, simple_blocks_world):
        problem = factory()  # fresh problem instance to simulate the plan on
        pop = PartialOrderPlanner(factory())
        pop.execute(display=False)
        levels = list(reversed(list(pop.toposort(pop.convert(pop.constraints)))))
        plan = [action for level in levels for action in level
                if action.name not in ('Start', 'Finish')]
        assert plan, 'no plan found for ' + factory.__name__
        for action in plan:
            act_expr = expr(action.name)(*action.args) if action.args else expr(action.name)
            problem.act(act_expr)  # raises if a precondition is unmet
        assert problem.goal_test(), 'plan does not reach the goal for ' + factory.__name__


def test_double_tennis():
    p = double_tennis_problem()
    assert not goal_test(p.goals, p.initial)

    # [Figure 18.2] the joint plan of the book: A goes to the right baseline and hits the
    # ball, while B stays at the right net
    p.act(expr('Go(A, RightBaseLine, LeftBaseLine)'))
    assert not goal_test(p.goals, p.initial)
    p.act(expr('Hit(A, Ball, RightBaseLine)'))
    assert goal_test(p.goals, p.initial) and p.goal_test()


def test_job_shop_problem():
    p = job_shop_problem()
    assert p.goal_test() is False

    solution = [p.jobs[1][0],
                p.jobs[0][0],
                p.jobs[0][1],
                p.jobs[0][2],
                p.jobs[1][1],
                p.jobs[1][2]]

    for action in solution:
        p.act(action)

    assert p.goal_test()


# hierarchies
library_1 = {
    'HLA': ['Go(Home,SFO)', 'Go(Home,SFO)', 'Drive(Home, SFOLongTermParking)', 'Shuttle(SFOLongTermParking, SFO)',
            'Taxi(Home, SFO)'],
    'steps': [['Drive(Home, SFOLongTermParking)', 'Shuttle(SFOLongTermParking, SFO)'], ['Taxi(Home, SFO)'], [], [], []],
    'precond': [['At(Home) & Have(Car)'], ['At(Home)'], ['At(Home) & Have(Car)'], ['At(SFOLongTermParking)'],
                ['At(Home)']],
    'effect': [['At(SFO) & ~At(Home)'], ['At(SFO) & ~At(Home) & ~Have(Cash)'], ['At(SFOLongTermParking) & ~At(Home)'],
               ['At(SFO) & ~At(LongTermParking)'], ['At(SFO) & ~At(Home) & ~Have(Cash)']]}

library_2 = {
    'HLA': ['Go(Home,SFO)', 'Go(Home,SFO)', 'Bus(Home, MetroStop)', 'Metro(MetroStop, SFO)', 'Metro(MetroStop, SFO)',
            'Metro1(MetroStop, SFO)', 'Metro2(MetroStop, SFO)', 'Taxi(Home, SFO)'],
    'steps': [['Bus(Home, MetroStop)', 'Metro(MetroStop, SFO)'], ['Taxi(Home, SFO)'], [], ['Metro1(MetroStop, SFO)'],
              ['Metro2(MetroStop, SFO)'], [], [], []],
    'precond': [['At(Home)'], ['At(Home)'], ['At(Home)'], ['At(MetroStop)'], ['At(MetroStop)'], ['At(MetroStop)'],
                ['At(MetroStop)'], ['At(Home) & Have(Cash)']],
    'effect': [['At(SFO) & ~At(Home)'], ['At(SFO) & ~At(Home) & ~Have(Cash)'], ['At(MetroStop) & ~At(Home)'],
               ['At(SFO) & ~At(MetroStop)'], ['At(SFO) & ~At(MetroStop)'], ['At(SFO) & ~At(MetroStop)'],
               ['At(SFO) & ~At(MetroStop)'], ['At(SFO) & ~At(Home) & ~Have(Cash)']]}

# HLA's
go_SFO = HLA('Go(Home,SFO)', precond='At(Home)', effect='At(SFO) & ~At(Home)')
taxi_SFO = HLA('Taxi(Home,SFO)', precond='At(Home)', effect='At(SFO) & ~At(Home) & ~Have(Cash)')
drive_SFOLongTermParking = HLA('Drive(Home, SFOLongTermParking)', 'At(Home) & Have(Car)',
                               'At(SFOLongTermParking) & ~At(Home)')
shuttle_SFO = HLA('Shuttle(SFOLongTermParking, SFO)', 'At(SFOLongTermParking)', 'At(SFO) & ~At(LongTermParking)')

# Angelic HLA's
angelic_opt_description = AngelicHLA('Go(Home, SFO)', precond='At(Home)', effect='$+At(SFO) & $-At(Home)')
angelic_pes_description = AngelicHLA('Go(Home, SFO)', precond='At(Home)', effect='$+At(SFO) & ~At(Home)')

# Angelic Nodes
plan1 = AngelicNode('At(Home)', None, [angelic_opt_description], [angelic_pes_description])
plan2 = AngelicNode('At(Home)', None, [taxi_SFO])
plan3 = AngelicNode('At(Home)', None, [drive_SFOLongTermParking, shuttle_SFO])

# Problems
prob_1 = RealWorldPlanningProblem('At(Home) & Have(Cash) & Have(Car) ', 'At(SFO) & Have(Cash)',
                                  [go_SFO, taxi_SFO, drive_SFOLongTermParking, shuttle_SFO])

initial_plan = [AngelicNode(prob_1.initial, None, [angelic_opt_description], [angelic_pes_description])]


def test_refinements():
    result = [i for i in RealWorldPlanningProblem.refinements(go_SFO, library_1)]

    assert (result[0][0].name == drive_SFOLongTermParking.name)
    assert (result[0][0].args == drive_SFOLongTermParking.args)
    assert (result[0][0].precond == drive_SFOLongTermParking.precond)
    assert (result[0][0].effect == drive_SFOLongTermParking.effect)

    assert (result[0][1].name == shuttle_SFO.name)
    assert (result[0][1].args == shuttle_SFO.args)
    assert (result[0][1].precond == shuttle_SFO.precond)
    assert (result[0][1].effect == shuttle_SFO.effect)

    assert (result[1][0].name == taxi_SFO.name)
    assert (result[1][0].args == taxi_SFO.args)
    assert (result[1][0].precond == taxi_SFO.precond)
    assert (result[1][0].effect == taxi_SFO.effect)


def test_hierarchical_search():
    # test_1
    prob_1 = RealWorldPlanningProblem('At(Home) & Have(Cash) & Have(Car) ', 'At(SFO) & Have(Cash)', [go_SFO])

    solution = RealWorldPlanningProblem.hierarchical_search(prob_1, library_1)

    assert (len(solution) == 2)

    assert (solution[0].name == drive_SFOLongTermParking.name)
    assert (solution[0].args == drive_SFOLongTermParking.args)

    assert (solution[1].name == shuttle_SFO.name)
    assert (solution[1].args == shuttle_SFO.args)

    # test_2
    solution_2 = RealWorldPlanningProblem.hierarchical_search(prob_1, library_2)

    assert (len(solution_2) == 2)

    assert (solution_2[0].name == 'Bus')
    assert (solution_2[0].args == (expr('Home'), expr('MetroStop')))

    assert (solution_2[1].name == 'Metro1')
    assert (solution_2[1].args == (expr('MetroStop'), expr('SFO')))


def test_hierarchical_search_max_depth():
    # a recursive hierarchy: Walk refines to [Step, Walk] (recursive) or [] (base);
    # without a bound, hierarchical_search loops forever when the goal is unreachable
    recursive_library = {
        'HLA': ['Walk()', 'Walk()', 'Step()'],
        'steps': [['Step()', 'Walk()'], [], []],
        'precond': [['At(Home)'], ['At(Home)'], ['At(Home)']],
        'effect': [['At(Home)'], ['At(Home)'], ['At(Home)']]}
    walk = HLA('Walk()', precond='At(Home)', effect='At(Home)')

    # unreachable goal: max_depth guarantees termination, returning None
    prob = RealWorldPlanningProblem('At(Home)', 'At(Mars)', [walk])
    assert RealWorldPlanningProblem.hierarchical_search(prob, recursive_library, max_depth=8) is None

    # a goal that already holds: the empty plan (the refinement of Act with no steps)
    prob_ok = RealWorldPlanningProblem('At(Home)', 'At(Home)', [walk])
    assert RealWorldPlanningProblem.hierarchical_search(prob_ok, recursive_library, max_depth=8) == []


def test_convert_angelic_HLA():
    """ 
    Converts angelic HLA's into expressions that correspond to their actions
    ~ : Delete (Not)
    $+ : Possibly add (PosYes)
    $-: Possibly delete (PosNo)
    $$: Possibly add / delete (PosYesNo)
    """
    ang1 = AngelicHLA('Test', precond=None, effect='~A')
    ang2 = AngelicHLA('Test', precond=None, effect='$+A')
    ang3 = AngelicHLA('Test', precond=None, effect='$-A')
    ang4 = AngelicHLA('Test', precond=None, effect='$$A')

    assert (ang1.convert(ang1.effect) == [expr('NotA')])
    assert (ang2.convert(ang2.effect) == [expr('PosYesA')])
    assert (ang3.convert(ang3.effect) == [expr('PosNotA')])
    assert (ang4.convert(ang4.effect) == [expr('PosYesNotA')])


def test_is_primitive():
    """
    Tests if a plan is consisted out of primitive HLA's (angelic HLA's)
    """
    assert (not RealWorldPlanningProblem.is_primitive(plan1, library_1))
    assert (RealWorldPlanningProblem.is_primitive(plan2, library_1))
    assert (RealWorldPlanningProblem.is_primitive(plan3, library_1))


def test_angelic_action():
    """ 
    Finds the HLA actions that correspond to the HLA actions with angelic semantics 

    h1 : precondition positive: B                                  _______  (add A) or (add A and remove B)
         effect: add A and possibly remove B

    h2 : precondition positive: A                                  _______ (add A and add C) or (delete A and add C) or
                                                                           (add C) or (add A and delete C) or
         effect: possibly add/remove A and possibly add/remove  C          (delete A and delete C) or (delete C) or
                                                                           (add A) or (delete A) or []

    """
    h_1 = AngelicHLA(expr('h1'), 'B', 'A & $-B')
    h_2 = AngelicHLA(expr('h2'), 'A', '$$A & $$C')
    action_1 = AngelicHLA.angelic_action(h_1)
    action_2 = AngelicHLA.angelic_action(h_2)

    assert ([a.effect for a in action_1] == [[expr('A'), expr('NotB')], [expr('A')]])
    assert ([a.effect for a in action_2] == [[expr('A'), expr('C')], [expr('NotA'), expr('C')], [expr('C')],
                                             [expr('A'), expr('NotC')], [expr('NotA'), expr('NotC')], [expr('NotC')],
                                             [expr('A')], [expr('NotA')], [None]])


def test_optimistic_reachable_set():
    """
    Find optimistic reachable set given a problem initial state and a plan
    """
    h_1 = AngelicHLA('h1', 'B', '$+A & $-B ')
    h_2 = AngelicHLA('h2', 'A', '$$A & $$C')
    f_1 = HLA('h1', 'B', 'A & ~B')
    f_2 = HLA('h2', 'A', 'A & C')
    problem = RealWorldPlanningProblem('B', 'A', [f_1, f_2])
    plan = AngelicNode(problem.initial, None, [h_1, h_2], [h_1, h_2])
    opt_reachable_set = RealWorldPlanningProblem.reach_opt(problem.initial, plan)
    assert (opt_reachable_set[1] == [[expr('A'), expr('NotB')], [expr('NotB')], [expr('B'), expr('A')], [expr('B')]])
    assert (problem.intersects_goal(opt_reachable_set))


def test_pessimistic_reachable_set():
    """
    Find pessimistic reachable set given a problem initial state and a plan
    """
    h_1 = AngelicHLA('h1', 'B', '$+A & $-B ')
    h_2 = AngelicHLA('h2', 'A', '$$A & $$C')
    f_1 = HLA('h1', 'B', 'A & ~B')
    f_2 = HLA('h2', 'A', 'A & C')
    problem = RealWorldPlanningProblem('B', 'A', [f_1, f_2])
    plan = AngelicNode(problem.initial, None, [h_1, h_2], [h_1, h_2])
    pes_reachable_set = RealWorldPlanningProblem.reach_pes(problem.initial, plan)
    assert (pes_reachable_set[1] == [[expr('A'), expr('NotB')], [expr('NotB')], [expr('B'), expr('A')], [expr('B')]])
    assert (problem.intersects_goal(pes_reachable_set))


def test_find_reachable_set():
    h_1 = AngelicHLA('h1', 'B', '$+A & $-B ')
    f_1 = HLA('h1', 'B', 'A & ~B')
    problem = RealWorldPlanningProblem('B', 'A', [f_1])
    reachable_set = {0: [problem.initial]}
    action_description = [h_1]

    reachable_set = RealWorldPlanningProblem.find_reachable_set(reachable_set, action_description)
    assert (reachable_set[1] == [[expr('A'), expr('NotB')], [expr('NotB')], [expr('B'), expr('A')], [expr('B')]])


def test_find_reachable_set_applies_each_step_once():
    # step 1 applies only the first action: drive must not also be applied from home
    plan = AngelicNode(prob_1.initial, None, [taxi_SFO, drive_SFOLongTermParking])
    reachable_set = RealWorldPlanningProblem.reach_opt(prob_1.initial, plan)
    assert len(reachable_set[1]) == 1 and expr('At(SFO)') in reachable_set[1][0]
    assert reachable_set[2] == []  # drive needs At(Home), which the taxi has left


def test_intersects_goal():
    problem_1 = RealWorldPlanningProblem('At(SFO)', 'At(SFO)', [])
    problem_2 = RealWorldPlanningProblem('At(Home) & Have(Cash) & Have(Car) ', 'At(SFO) & Have(Cash)', [])
    reachable_set_1 = {0: [problem_1.initial]}
    reachable_set_2 = {0: [problem_2.initial]}

    assert (RealWorldPlanningProblem.intersects_goal(problem_1, reachable_set_1))
    assert (not RealWorldPlanningProblem.intersects_goal(problem_2, reachable_set_2))


def test_making_progress():
    """
    function not yet implemented
    """

    plan_1 = AngelicNode(prob_1.initial, None, [angelic_opt_description], [angelic_pes_description])

    assert (not RealWorldPlanningProblem.making_progress(plan_1, initial_plan))


def test_angelic_search():
    """
    Test angelic search for problem, hierarchy, initial_plan
    """
    # test_1
    solution = RealWorldPlanningProblem.angelic_search(prob_1, library_1, initial_plan)

    assert (len(solution) == 2)

    assert (solution[0].name == drive_SFOLongTermParking.name)
    assert (solution[0].args == drive_SFOLongTermParking.args)

    assert (solution[1].name == shuttle_SFO.name)
    assert (solution[1].args == shuttle_SFO.args)

    # test_2
    solution_2 = RealWorldPlanningProblem.angelic_search(prob_1, library_2, initial_plan)

    assert (len(solution_2) == 2)

    assert (solution_2[0].name == 'Bus')
    assert (solution_2[0].args == (expr('Home'), expr('MetroStop')))

    assert (solution_2[1].name == 'Metro1')
    assert (solution_2[1].args == (expr('MetroStop'), expr('SFO')))


if __name__ == '__main__':
    pytest.main()


# Edge cases

def test_planning_problem_already_solved():
    problem = PlanningProblem(initial='At(Home)', goals='At(Home)', actions=[])
    assert problem.goal_test()
    from aima.search import breadth_first_graph_search
    assert breadth_first_graph_search(ForwardPlan(problem)).solution() == []


def test_action_with_unsatisfied_precondition():
    problem = spare_tire()
    with pytest.raises(Exception, match='pre-conditions not satisfied'):
        problem.act(expr('PutOn(Spare, Axle)'))
    with pytest.raises(Exception, match='not found'):
        problem.act(expr('Fly(P1, SFO, JFK)'))  # not an action of this problem


def test_forward_plan_without_solution():
    problem = PlanningProblem(initial='At(Home)', goals='At(Moon)',
                              actions=[Action('Go(x, y)', precond='At(x)', effect='At(y) & ~At(x)',
                                              domain='Place(x) & Place(y)')],
                              domain='Place(Home) & Place(Work)')
    from aima.search import breadth_first_graph_search
    assert breadth_first_graph_search(ForwardPlan(problem)) is None


def test_planning_heuristics_on_solved_solvable_and_unsolvable_problems():
    from aima.search import Node
    # the relaxed problem of the spare tire drops the negative preconditions too, so h
    # is finite on this solvable problem (it was inf); 3 = Remove(Flat, Axle),
    # Remove(Spare, Trunk), PutOn(Spare, Axle)
    for plan in (ForwardPlan(spare_tire()), BackwardPlan(spare_tire())):
        assert plan.h(Node(plan.initial)) == 3
    go = [Action('Go(A, B)', precond='At(A)', effect='At(B) & ~At(A)')]
    solved = ForwardPlan(PlanningProblem(initial='At(A)', goals='At(A)', actions=go))
    assert solved.h(Node(solved.initial)) == 0
    for plan in (ForwardPlan, BackwardPlan):
        unsolvable = plan(PlanningProblem(initial='At(A)', goals='At(C)', actions=go))
        assert unsolvable.h(Node(unsolvable.initial)) == np.inf


def test_CSPlan_and_SATPlan_on_solved_and_unsolvable_problems():
    cake = have_cake_and_eat_cake_too()
    solved = PlanningProblem(initial='Have(Cake) & Eaten(Cake)', goals='Have(Cake)', actions=cake.actions)
    # plan lengths start at 0, so a goal that already holds gives the empty plan
    for planner in (CSPlan, SATPlan):
        assert planner(solved, 3) == []
        assert planner(solved, 0) == []
        # no plan of 0 or 1 actions eats the cake and has it
        assert planner(cake, 0) is None
        assert planner(cake, 1) is None


def with_initial(problem, initial):
    """The problem with another initial state (and the same domain facts)."""
    problem.initial = problem.convert(initial) + (problem.convert(problem.domain) if problem.domain else [])
    return problem


def test_planners_on_problems_already_solved():
    from aima.search import Node
    solved = [with_initial(air_cargo(), 'At(C1, JFK) & At(C2, SFO) & At(P1, SFO) & At(P2, JFK)'),
              with_initial(spare_tire(), 'At(Spare, Axle) & At(Flat, Ground)'),
              with_initial(three_block_tower(), 'On(A, B) & On(B, C) & On(C, Table) & Clear(A)'),
              with_initial(have_cake_and_eat_cake_too(), 'Have(Cake) & Eaten(Cake)'),
              blocks_world('On(A, B) & On(B, Table) & Clear(A)', 'On(A, B)', ['A', 'B'])]
    for problem in solved:
        assert problem.goal_test()
        assert astar_search(ForwardPlan(problem)).solution() == []
        assert astar_search(BackwardPlan(problem)).solution() == []
        assert Linearize(problem).execute() == []
    # the partial-order plan has only Start before Finish, which takes its preconditions from Start
    pop = PartialOrderPlanner(with_initial(have_cake_and_eat_cake_too(), 'Have(Cake) & Eaten(Cake)'))
    constraints, causal_links = pop.execute(display=False)
    assert {(a.name, b.name) for a, b in constraints} == {('Start', 'Finish')}
    assert {(a.name, b.name) for a, _, b in causal_links} == {('Start', 'Finish')}
    tennis = double_tennis_problem()
    tennis.initial = tennis.convert('At(A, LeftNet) & At(B, RightNet) & Returned(Ball)')
    assert goal_test(tennis.goals, tennis.initial)


def test_planners_on_problems_without_solution():
    # no spare tire to put on the axle
    tire = with_initial(spare_tire(), 'At(Flat, Axle)')
    assert astar_search(BackwardPlan(tire)) is None
    assert GraphPlan(with_initial(spare_tire(), 'At(Flat, Axle)')).execute() is None
    # no plane to fly the cargo
    assert astar_search(ForwardPlan(with_initial(air_cargo(), 'At(C1, SFO) & At(C2, JFK)'))) is None
    assert GraphPlan(with_initial(air_cargo(), 'At(C1, SFO) & At(C2, JFK)')).execute() is None
    # two blocks cannot be on each other
    tower = three_block_tower()
    tower.goals = tower.convert('On(A, B) & On(B, A)')
    assert GraphPlan(tower).execute() is None
    assert Linearize(tower).execute() is None
    pop = PartialOrderPlanner(with_initial(spare_tire(), 'At(Flat, Axle)'))
    assert pop.execute(display=False) == (None, None)
    # nobody can hit a ball that is not approaching
    tennis = double_tennis_problem()
    tennis.initial = tennis.convert('At(A, LeftBaseLine) & At(B, RightNet) & Partner(A, B) & Partner(B, A)')
    assert not any(action.name == 'Hit' and action.check_precond(tennis.initial, args)
                   for action in tennis.actions
                   for args in [(expr(p), expr('Ball'), expr(loc)) for p in 'AB'
                                for loc in ('LeftBaseLine', 'RightBaseLine', 'LeftNet', 'RightNet')])


def test_refinements_of_an_empty_library_and_of_an_unknown_HLA():
    empty = {'HLA': [], 'steps': [], 'precond': [], 'effect': []}
    assert list(RealWorldPlanningProblem.refinements(go_SFO, empty)) == []
    assert list(RealWorldPlanningProblem.refinements(HLA('Fly(Home, Moon)', 'At(Home)', 'At(Moon)'), library_1)) == []


def test_hierarchical_and_angelic_search_on_solved_and_unsolvable_problems():
    # already at SFO with the cash: the empty plan; it was a plan of two actions
    # that cannot be executed (Drive needs At(Home))
    solved = RealWorldPlanningProblem('At(SFO) & Have(Cash)', 'At(SFO) & Have(Cash)', [go_SFO])
    plan = [AngelicNode(solved.initial, None, [angelic_opt_description], [angelic_pes_description])]
    assert RealWorldPlanningProblem.hierarchical_search(solved, library_1) == []
    assert RealWorldPlanningProblem.angelic_search(solved, library_1, plan) == []
    # without a car the long-term parking is out of reach, and the taxi spends the cash
    unsolvable = RealWorldPlanningProblem('At(Home) & Have(Cash)', 'At(SFO) & Have(Cash)', [go_SFO])
    plan = [AngelicNode(unsolvable.initial, None, [angelic_opt_description], [angelic_pes_description])]
    assert RealWorldPlanningProblem.hierarchical_search(unsolvable, library_1) is None
    assert RealWorldPlanningProblem.angelic_search(unsolvable, library_1, plan) is None


def test_job_shop_without_jobs_with_one_and_without_resources():
    assert RealWorldPlanningProblem('Car(C1)', '', [], jobs=[], resources={}).goal_test()
    engine = HLA('AddEngine1', precond='~Has(C1, E1)', effect='Has(C1, E1)', duration=30, use={'EngineHoists': 1})
    problem = RealWorldPlanningProblem('Car(C1) & ~Has(C1, E1)', 'Has(C1, E1)', [engine], jobs=[[engine]],
                                       resources={'EngineHoists': 1})
    problem.act(engine)
    assert problem.goal_test()
    # 10 lug nuts are not enough for the 20 that a wheel takes
    wheels = HLA('AddWheels1', precond='~Has(C1, W1)', effect='Has(C1, W1)', duration=30,
                 use={'WheelStations': 1}, consume={'LugNuts': 20})
    problem = RealWorldPlanningProblem('Car(C1) & ~Has(C1, W1)', 'Has(C1, W1)', [wheels], jobs=[[wheels]],
                                       resources={'WheelStations': 1, 'LugNuts': 10})
    with pytest.raises(Exception, match='Not enough consumable resources'):
        problem.act(wheels)
    assert not problem.goal_test()



def test_result_and_hierarchical_search_with_an_action_that_is_not_applicable():
    # Jump needs At(Roof), which never holds: RESULT(s, Jump) is undefined, the plan
    # [Jump, Walk] is not executable, and hierarchical search returns [Walk]
    library = {
        'HLA': ['Go(Home, B)', 'Go(Home, B)', 'Jump(Home, B)', 'Walk(Home, B)'],
        'steps': [['Jump(Home, B)', 'Walk(Home, B)'], ['Walk(Home, B)'], [], []],
        'precond': [['At(Home)'], ['At(Home)'], ['At(Roof)'], ['At(Home)']],
        'effect': [['At(B) & ~At(Home)'], ['At(B) & ~At(Home)'], ['At(B)'], ['At(B) & ~At(Home)']]}
    go = HLA('Go(Home, B)', precond='At(Home)', effect='At(B) & ~At(Home)')
    jump = HLA('Jump(Home, B)', precond='At(Roof)', effect='At(B)')
    walk = HLA('Walk(Home, B)', precond='At(Home)', effect='At(B) & ~At(Home)')
    initial = expr('At(Home)')
    with pytest.raises(ValueError, match='not applicable'):
        RealWorldPlanningProblem.result([initial], [jump, walk])
    assert not RealWorldPlanningProblem.executable([initial], [jump, walk])
    assert RealWorldPlanningProblem.executable([initial], [walk])
    problem = RealWorldPlanningProblem('At(Home)', 'At(B)', [go])
    plan = RealWorldPlanningProblem.hierarchical_search(problem, library)
    assert [a.name for a in plan] == ['Walk']
