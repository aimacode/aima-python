"""Tests for the exercises of chapter 4 (Beyond Classical Search)."""
import itertools
import math
import random
from collections import deque

from aima.search import (Graph, InstrumentedProblem, PolygonNavigationAgentProgram, PolygonNavigationProblem, GraphProblemStochastic, LRTAStarAgent, Node, OnlineDFSAgent,
                         OnlineSearchProblem, PeakFindingProblem, Problem, and_or_graph_search,
                         astar_search, directions4, hill_climbing, local_beam_search,
                         random_restart_hill_climbing, simulated_annealing_full, vacuum_world)
from aima.agents import Agent, PolygonWorld
from aima.utils import distance


def bfs_cost(problem):
    reached, frontier = {problem.initial: 0}, deque([problem.initial])
    while frontier:
        state = frontier.popleft()
        if problem.goal_test(state):
            return reached[state]
        for action in problem.actions(state):
            child = problem.result(state, action)
            if child not in reached:
                reached[child] = reached[state] + 1
                frontier.append(child)
    return None


# ex_1 ________________________________________________________________________

GRID = [[1, 2, 3, 4, 5],
        [2, 9, 4, 6, 7],
        [3, 4, 8, 11, 12],
        [5, 6, 10, 13, 30],
        [7, 8, 14, 15, 16]]


def test_ch04_ex1():
    # 4-Beyond-Classical-Search/ex_1
    for start in [(0, 0), (4, 0), (2, 2), (0, 4)]:
        problem = PeakFindingProblem(start, GRID, directions4)
        assert local_beam_search(problem, k=1) == hill_climbing(problem)
        # with a vanishing temperature simulated annealing only moves uphill
        random.seed(1)
        states = simulated_annealing_full(problem, lambda t: 1e-9 if t < 200 else 0)
        values = [problem.value(s) for s in states]
        assert values == sorted(values)


# ex_3 ________________________________________________________________________

def tour_cost(cities, tour):
    return sum(distance(cities[a], cities[b]) for a, b in zip(tour, tour[1:] + tour[:1]))


class TSPLocalProblem(Problem):
    """Complete-state TSP: a state is a tour, a neighbour reverses a segment (2-opt)."""

    def __init__(self, cities):
        super().__init__(tuple(cities))
        self.cities = cities

    def actions(self, state):
        return [(i, j) for i in range(1, len(state)) for j in range(i + 1, len(state))]

    def result(self, state, action):
        i, j = action
        return state[:i] + state[i:j + 1][::-1] + state[j + 1:]

    def value(self, state):
        return -tour_cost(self.cities, state)


def permutation_ga(cities, rng, population=30, generations=60):
    def order_crossover(x, y):
        i, j = sorted(rng.sample(range(len(x)), 2))
        middle = x[i:j]
        rest = [c for c in y if c not in middle]
        return tuple(rest[:i] + list(middle) + rest[i:])

    def mutate(tour):
        i, j = rng.sample(range(len(tour)), 2)
        tour = list(tour)
        tour[i], tour[j] = tour[j], tour[i]
        return tuple(tour)

    names = list(cities)
    pool = [tuple(rng.sample(names, len(names))) for _ in range(population)]
    for _ in range(generations):
        pool.sort(key=lambda t: tour_cost(cities, t))
        parents = pool[:population // 2]
        children = [order_crossover(*rng.sample(parents, 2)) for _ in range(population - len(parents))]
        pool = parents + [mutate(c) if rng.random() < 0.2 else c for c in children]
    return min(pool, key=lambda t: tour_cost(cities, t))


def test_ch04_ex3():
    # 4-Beyond-Classical-Search/ex_3
    rng = random.Random(3)
    random.seed(3)
    optima = []
    for _ in range(3):
        cities = {i: (rng.random(), rng.random()) for i in range(7)}
        optimum = min(tour_cost(cities, (0,) + p) for p in itertools.permutations(range(1, 7)))
        optima.append(round(optimum, 4))
        for tour in (hill_climbing(TSPLocalProblem(cities)), permutation_ga(cities, rng)):
            assert sorted(tour) == list(range(7))
            assert tour_cost(cities, tour) >= optimum - 1e-12
            # as in the community answer: both find the optimal tour
            assert math.isclose(tour_cost(cities, tour), optimum)
    # as in the community answer
    assert optima == [2.7012, 2.6456, 2.7664]


# ex_4 ________________________________________________________________________

class QueensLocalProblem(Problem):
    """Complete-state n-queens: move one queen within its column; value = -attacking pairs."""

    def __init__(self, initial):
        super().__init__(tuple(initial))
        self.n = len(initial)

    def actions(self, state):
        return [(c, r) for c in range(self.n) for r in range(self.n) if state[c] != r]

    def result(self, state, action):
        c, r = action
        return state[:c] + (r,) + state[c + 1:]

    def value(self, state):
        return -sum(state[a] == state[b] or abs(state[a] - state[b]) == b - a
                    for a in range(self.n) for b in range(a + 1, self.n))


def test_ch04_ex4():
    # 4-Beyond-Classical-Search/ex_4
    random.seed(4)
    rng = random.Random(4)
    for _ in range(5):
        problem = QueensLocalProblem([rng.randrange(8) for _ in range(8)])
        state = hill_climbing(problem)
        assert all(problem.value(problem.result(state, a)) <= problem.value(state)
                   for a in problem.actions(state))
    problem = QueensLocalProblem([0] * 8)
    best = random_restart_hill_climbing(problem, lambda: tuple(rng.randrange(8) for _ in range(8)),
                                        restarts=60)
    assert problem.value(best) == 0
    # every state has 56 neighbours, as in the community answer
    assert len(problem.actions(problem.initial)) == 56


# ex_5 ________________________________________________________________________

def outcomes(graph, state, action):
    """The possible results of an action; an action missing from the graph leaves the state."""
    return graph.graph_dict[state].get(action, [state])


def all_actions(graph):
    return sorted({a for d in graph.graph_dict.values() for a in d})


class ErraticVacuum(GraphProblemStochastic):
    def actions(self, state):
        return list(self.graph.graph_dict[state])


def plan_reaches_goal(problem, state, plan):
    if problem.goal_test(state):
        return True
    if not plan:
        return False
    action, branches = plan
    return all(s in branches and plan_reaches_goal(problem, s, branches[s])
               for s in problem.result(state, action))


def and_or_search_with_table(problem):
    """AND-OR search that remembers every state solved (with its subplan) and every
    state that failed for reasons independent of the current path."""
    solved, failed = {}, set()

    def or_search(state, path):
        if problem.goal_test(state):
            return [], False
        if state in solved:
            return solved[state], False
        if state in failed:
            return None, False
        if state in path:
            return None, True
        loop = False
        for action in problem.actions(state):
            plan, hit = and_search(problem.result(state, action), path + [state])
            loop = loop or hit
            if plan is not None:
                solved[state] = [action, plan]
                return solved[state], False
        if not loop:
            failed.add(state)
        return None, loop

    def and_search(states, path):
        plan, loop = {}, False
        for s in states:
            plan[s], hit = or_search(s, path)
            loop = loop or hit
            if plan[s] is None:
                return None, loop
        return plan, loop

    return or_search(problem.initial, [])[0]


def test_ch04_ex5():
    # 4-Beyond-Classical-Search/ex_5
    for start in ['State_%d' % i for i in range(1, 9)]:
        problem = ErraticVacuum(start, ['State_7', 'State_8'], vacuum_world)
        original, tabled = and_or_graph_search(problem), and_or_search_with_table(problem)
        assert (original is None) == (tabled is None)
        if tabled is not None:
            assert plan_reaches_goal(problem, start, original)
            assert plan_reaches_goal(problem, start, tabled)


# ex_6 ________________________________________________________________________

def slippery_vacuum_world():
    """States (agent, dirt at A, dirt at B); a move may fail and leave the agent in place."""
    graph = {}
    for loc, da, db in itertools.product('AB', (True, False), (True, False)):
        state = (loc, da, db)
        sucked = (loc, da and loc != 'A', db and loc != 'B')
        graph[state] = {'Suck': [sucked],
                        'Left': [('A', da, db), state] if loc == 'B' else [state],
                        'Right': [('B', da, db), state] if loc == 'A' else [state]}
    return Graph(graph)


def strong_cyclic_plan(graph, goals):
    """Labelled cyclic plan {state: action}: from every state it covers, each outcome is
    covered again and some outcome brings the agent strictly closer to a goal."""
    alive = set(graph.graph_dict)
    while True:
        dist, frontier, policy = {g: 0 for g in goals if g in alive}, deque(g for g in goals if g in alive), {}
        while frontier:
            target = frontier.popleft()
            for s in alive - set(dist):
                for a, outs in graph.graph_dict[s].items():
                    if target in outs and set(outs) <= alive:
                        dist[s], policy[s] = dist[target] + 1, a
                        frontier.append(s)
                        break
        if set(dist) == alive:
            return policy
        alive = set(dist)


def test_ch04_ex6():
    # 4-Beyond-Classical-Search/ex_6
    graph = slippery_vacuum_world()
    goals = [('A', False, False), ('B', False, False)]
    start = ('A', True, True)
    # no acyclic plan exists: a failed move could repeat forever
    assert and_or_graph_search(ErraticVacuum(start, goals, graph)) is None
    policy = strong_cyclic_plan(graph, goals)
    assert start in policy
    # [Suck, L: Right, if State = 5 then L else Suck], as in the community answer
    assert policy[start] == 'Suck'
    assert policy[('A', False, True)] == 'Right' and policy[('B', False, True)] == 'Suck'
    rng = random.Random(6)
    for _ in range(50):
        state, steps = start, 0
        while state not in goals:
            state = rng.choice(graph.graph_dict[state][policy[state]])
            steps += 1
            assert steps < 1000
    # every state the plan can reach is covered by the plan or is a goal
    seen, frontier = {start}, [start]
    while frontier:
        s = frontier.pop()
        if s in goals:
            continue
        for t in graph.graph_dict[s][policy[s]]:
            assert t in policy or t in goals
            if t not in seen:
                seen.add(t)
                frontier.append(t)


# ex_7, ex_10, ex_11 __________________________________________________________

class SensorlessProblem(Problem):
    """Belief-state problem of a sensorless agent in a (possibly nondeterministic) world."""

    def __init__(self, initial, goals, graph):
        super().__init__(frozenset(initial))
        self.goals, self.graph = set(goals), graph

    def actions(self, belief):
        return all_actions(self.graph)

    def result(self, belief, action):
        return frozenset(t for s in belief for t in outcomes(self.graph, s, action))

    def goal_test(self, belief):
        return belief <= self.goals


def deterministic_vacuum_world():
    graph = {}
    for loc, da, db in itertools.product('AB', (True, False), (True, False)):
        graph[(loc, da, db)] = {'Suck': [(loc, da and loc != 'A', db and loc != 'B')],
                                'Left': [('A', da, db)], 'Right': [('B', da, db)]}
    return Graph(graph)


def test_ch04_ex7():
    # 4-Beyond-Classical-Search/ex_7
    graph = deterministic_vacuum_world()
    goals = [s for s in graph.graph_dict if not s[1] and not s[2]]
    h_star = {s: bfs_cost(SensorlessProblem({s}, goals, graph)) for s in graph.graph_dict}

    def h(node):
        return max(h_star[s] for s in node.state)

    states = list(graph.graph_dict)
    for r in range(1, len(states) + 1):
        for belief in itertools.combinations(states, r):
            problem = SensorlessProblem(belief, goals, graph)
            optimal = bfs_cost(problem)
            assert h(Node(problem.initial)) <= optimal
    problem = SensorlessProblem(states, goals, graph)
    assert astar_search(problem, h).path_cost == bfs_cost(problem)
    # as in the community answer
    assert sorted(h_star.values()) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert h(Node(problem.initial)) == 3 and bfs_cost(problem) == 4
    assert sum(h(Node(frozenset(b))) == bfs_cost(SensorlessProblem(b, goals, graph))
               for r in range(1, len(states) + 1) for b in itertools.combinations(states, r)) == 95
    expanded = []
    for heuristic in (h, lambda node: 0):
        instrumented = InstrumentedProblem(problem)
        astar_search(instrumented, heuristic)
        expanded.append(instrumented.succs)
    assert expanded == [10, 10]


def reachable_beliefs(problem):
    seen, frontier = {problem.initial}, [problem.initial]
    while frontier:
        b = frontier.pop()
        for a in problem.actions(b):
            c = problem.result(b, a)
            if c not in seen:
                seen.add(c)
                frontier.append(c)
    return seen


def test_ch04_ex10():
    # 4-Beyond-Classical-Search/ex_10
    problem = SensorlessProblem(['State_%d' % i for i in range(1, 9)], ['State_7', 'State_8'],
                                vacuum_world)
    assert bfs_cost(problem) is None
    assert not any(problem.goal_test(b) for b in reachable_beliefs(problem))
    # as in the community answer: only three belief states are reachable
    left = frozenset('State_%d' % i for i in (1, 3, 5, 7))
    right = frozenset('State_%d' % i for i in (2, 4, 6, 8))
    assert reachable_beliefs(problem) == {problem.initial, left, right}
    assert problem.result(problem.initial, 'Suck') == problem.initial
    assert problem.result(left, 'Suck') == left and problem.result(right, 'Suck') == right


def test_ch04_ex11():
    # 4-Beyond-Classical-Search/ex_11
    problem = SensorlessProblem(['State_1', 'State_3', 'State_5', 'State_7'],
                                ['State_7', 'State_8'], vacuum_world)
    assert bfs_cost(problem) is None
    assert not any(problem.goal_test(b) for b in reachable_beliefs(problem))
    # two belief states, Suck leaves each unchanged, as in the community answer
    left = frozenset(['State_1', 'State_3', 'State_5', 'State_7'])
    right = frozenset(['State_2', 'State_4', 'State_6', 'State_8'])
    assert reachable_beliefs(problem) == {left, right}
    assert problem.result(left, 'Suck') == left and problem.result(right, 'Suck') == right
    assert problem.result(left, 'Right') == right and problem.result(right, 'Left') == left


# ex_13 _______________________________________________________________________

def test_ch04_ex13():
    # 4-Beyond-Classical-Search/ex_13
    squares = [(x, y) for x in range(1, 4) for y in range(1, 4)]
    edges = [(a, b) for a in squares for b in squares
             if a < b and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1]
    assert len(edges) == 12  # as in the community answer
    assert 2 ** len(edges) == 4096  # as in the community answer
    assert len(squares) * 2 ** len(edges) == 36864  # as in the community answer
    assert len(squares) * 3 ** len(edges) == 4782969  # as in the community answer
    # the moves out of (1,1) that may be blocked by an internal wall
    open_moves = [d for d in directions4.values()
                  if (1 + d[0], 1 + d[1]) in squares]
    assert len(open_moves) == 2 and 2 ** len(open_moves) == 4  # as in the community answer


# ex_15 _______________________________________________________________________

# a U-shaped (nonconvex) obstacle opening away from the goal
WALL = {(4, y) for y in range(2, 9)} | {(x, 2) for x in range(1, 5)} | {(x, 8) for x in range(1, 5)}
GOAL15, START15 = (9, 5), (2, 5)


# The world of exercise 3.9, with the goal in the top right corner.
POLYGONS = [[(2, 1), (4, 1), (4, 4), (2, 4)], [(5, 2), (7, 3), (6, 6)], [(1, 5), (3, 5), (3, 7), (1, 7)]]
GOAL = (8, 7)


def navigate(error, recovery, seed, episodes=20, max_steps=1000):
    """Run the agent until it has reached the goal `episodes` times; return the world,
    the agent, its program and, per episode, the start and the distance travelled."""
    world = PolygonWorld(POLYGONS, GOAL, error=error, rng=random.Random(seed))
    program = PolygonNavigationAgentProgram(world.obstacles(), GOAL, recovery)
    agent = Agent(program)
    world.add_thing(agent)
    runs, start, travelled = [], agent.location, 0.0
    for _ in range(max_steps):
        if world.goals_reached == episodes:
            break
        goals = world.goals_reached
        world.step()
        if world.goals_reached > goals:
            runs.append((start, world.distance - travelled))
            start, travelled = agent.location, world.distance
    return world, agent, program, runs


def test_ch04_ex12():
    # 4-Beyond-Classical-Search/ex_12
    world, agent, program, runs = navigate(0.0, 'replan', 12)
    assert world.goals_reached == 20 and len(runs) == 20
    assert math.isclose(agent.performance, 1000 * 20 - world.distance)
    for start, travelled in runs:  # each run is a shortest path from where the agent landed
        best = astar_search(PolygonNavigationProblem(start, GOAL, world.obstacles())).path_cost
        assert math.isclose(travelled, best, abs_tol=1e-6) and travelled >= distance(start, GOAL) - 1e-9
    # with motion errors every recovery scheme still reaches the goal every time
    totals, errors = {}, {}
    for recovery in ('back', 'route', 'replan'):
        totals[recovery], runs_with_two_errors, errors[recovery] = 0.0, 0, 0
        for seed in range(10):
            world, agent, program, runs = navigate(0.3, recovery, seed)
            assert world.goals_reached == 20
            assert math.isclose(agent.performance, 1000 * 20 - world.distance)
            totals[recovery] += world.distance
            episodes = ' '.join(program.log).split('at the goal')
            runs_with_two_errors += sum(e.count('motion error') >= 2 for e in episodes)
            errors[recovery] += ' '.join(program.log).count('motion error')
        assert runs_with_two_errors > 0  # the agent overcomes two motion errors in a run
        if recovery == 'back':
            assert runs_with_two_errors == 38  # as in the community answer
    # going back to where the error happened costs more than replanning from where one is
    assert totals['replan'] < totals['back']
    # as in the community answer: distance per episode, over 200 episodes
    assert {r: round(t / 200, 2) for r, t in totals.items()} == {'back': 11.63, 'route': 7.29, 'replan': 6.61}
    assert errors == {'back': 209, 'route': 124, 'replan': 101}
    world, agent, program, runs = navigate(0.0, 'replan', 12, episodes=100)
    assert world.goals_reached == 100
    assert round(world.distance, 1) == 501.9 and round(agent.performance, 1) == 99498.1
    assert (round(min(t for _, t in runs), 2), round(max(t for _, t in runs), 2)) == (0.56, 10.88)


def free(cell):
    return 0 <= cell[0] < 11 and 0 <= cell[1] < 11 and cell not in WALL


def grid_graph():
    graph = {}
    for x, y in itertools.product(range(11), range(11)):
        if free((x, y)):
            graph[(x, y)] = {d: (x + dx, y + dy) for d, (dx, dy) in directions4.items()
                             if free((x + dx, y + dy))}
    g = Graph(graph)
    g.least_costs = {s: abs(s[0] - GOAL15[0]) + abs(s[1] - GOAL15[1]) for s in graph}
    return g


class GridLocalProblem(Problem):
    def __init__(self, initial, graph):
        super().__init__(initial, GOAL15)
        self.graph = graph

    def actions(self, state):
        return list(self.graph.graph_dict[state])

    def result(self, state, action):
        return self.graph.graph_dict[state][action]

    def value(self, state):
        return -distance(state, GOAL15)


def test_ch04_ex15():
    # 4-Beyond-Classical-Search/ex_15
    graph = grid_graph()
    stuck = hill_climbing(GridLocalProblem(START15, graph))
    assert stuck != GOAL15
    agent = LRTAStarAgent(OnlineSearchProblem(START15, GOAL15, graph))
    state, steps = START15, 0
    action = agent(state)
    while action is not None:
        state = graph.graph_dict[state][action]
        action = agent(state)
        steps += 1
        assert steps < 500
    assert state == GOAL15


# ex_16 _______________________________________________________________________

UNIT = {(1, 0): 'R', (0, 1): 'U', (-1, 0): 'L', (0, -1): 'D'}


class InfiniteGrid(Problem):
    def actions(self, state):
        # OnlineDFSAgent pops untried actions from the end: right is tried first
        return [(0, -1), (-1, 0), (0, 1), (1, 0)]

    def result(self, state, action):
        return state[0] + action[0], state[1] + action[1]


def complete_online_agent(problem):
    """Seeing every successor, the agent walks to the nearest state it has seen but not
    visited, so states are visited in order of distance from the start."""
    visited, seen, plan = set(), {}, []

    def program(state):
        nonlocal plan
        visited.add(state)
        if problem.goal_test(state):
            return None
        for a in problem.actions(state):
            seen.setdefault(problem.result(state, a), len(seen))
        if not plan:
            known = visited | set(seen)
            parents, frontier = {state: None}, deque([state])
            while frontier:
                s = frontier.popleft()
                for a in problem.actions(s):
                    t = problem.result(s, a)
                    if t in known and t not in parents:
                        parents[t] = (s, a)
                        frontier.append(t)
            target = min((t for t in seen if t not in visited),
                         key=lambda t: (abs(t[0]) + abs(t[1]), seen[t]))
            plan = []
            while parents[target] is not None:
                target, a = parents[target]
                plan.insert(0, a)
        return plan.pop(0)

    return program


def test_ch04_ex16():
    # 4-Beyond-Classical-Search/ex_16
    goal, steps = (1, -1), 200
    for agent, reaches in [(OnlineDFSAgent(InfiniteGrid((0, 0), goal)), False),
                           (complete_online_agent(InfiniteGrid((0, 0), goal)), True)]:
        state = (0, 0)
        for _ in range(steps):
            action = agent(state)
            if action is None:
                break
            state = InfiniteGrid((0, 0)).result(state, action)
        assert (state == goal) == reaches


def online_iterative_deepening(problem, start):
    """The complete agent of the community answer: depth-limited walks of growing limit
    from the start, goal-testing the observed successors and walking back on failure."""
    visited = [start]

    def move(state):
        visited.append(state)

    def dls(s, limit, path):
        for a in problem.actions(s):
            if problem.goal_test(problem.result(s, a)):
                move(problem.result(s, a))
                return True
        if limit == 0:
            return False
        for a in problem.actions(s):
            s2 = problem.result(s, a)
            if s2 not in path:
                move(s2)
                if dls(s2, limit - 1, path | {s2}):
                    return True
                move(s)
        return False

    for limit in itertools.count():
        if problem.goal_test(start) or dls(start, limit, {start}):
            return visited


def test_ch04_ex16_values():
    # 4-Beyond-Classical-Search/ex_16
    class Ordered(InfiniteGrid):
        def actions(self, state):
            return [(1, 0), (0, 1), (-1, 0), (0, -1)]

    # online DFS only walks along the positive x axis, as in the community answer
    agent, state, seen = OnlineDFSAgent(InfiniteGrid((0, 0), (1, -1))), (0, 0), set()
    for _ in range(50):
        seen.add(state)
        state = InfiniteGrid((0, 0)).result(state, agent(state))
    assert seen == {(x, 0) for x in range(50)}
    # the complete agent visits (0, 0), (1, 0), (1, -1), as in the community answer
    assert online_iterative_deepening(Ordered((0, 0), (1, -1)), (0, 0)) == [(0, 0), (1, 0), (1, -1)]


# The scene of the figure (geometric-scene), in the units of its drawing.
FIGURE_POLYGONS = [
    [(1255.16, 585.992), (1073.1, 1214.09), (909.242, 585.992)],
    [(1592.2, 792.758), (1716.1, 221.57), (1979.44, 470.551)],
    [(1878.71, 672.465), (1878.71, 1491.73), (2402.12, 1491.73), (2402.12, 672.465)],
    [(281.148, 26.1602), (281.148, 422.141), (1532.79, 422.141), (1532.79, 26.1602)],
    [(221.973, 717.98), (656.637, 617.848), (893.313, 1136.71), (602.016, 1537.24),
     (146.875, 1127.61)],
    [(2677.48, 444.898), (2679.76, 133.121), (2424.87, 5.67969), (2179.1, 151.328),
     (2179.1, 442.621), (2461.29, 633.781)],
    [(2661.84, 1505.6), (2807.69, 1350.64), (2734.77, 584.961), (2470.41, 1387.1)],
    [(1590.6, 1537.33), (1809.38, 1309.44), (1280.67, 999.52), (1280.67, 1500.86)]]
FIGURE_S, FIGURE_G = (165.02, 204.059), (2880.02, 1479.07)


def test_ch04_ex15_figure():
    # 4-Beyond-Classical-Search/ex_15
    world = PolygonWorld(FIGURE_POLYGONS, FIGURE_G, width=3000, height=1600)
    problem = PolygonNavigationProblem(FIGURE_S, FIGURE_G, world.obstacles())
    state, path = FIGURE_S, [FIGURE_S]
    while state != FIGURE_G:
        best = min(problem.actions(state), key=lambda q: distance(q, FIGURE_G))
        assert distance(best, FIGURE_G) < distance(state, FIGURE_G)  # never stuck here
        state = best
        path.append(state)
    # as in the community answer: pentagon left and top vertices, quadrilateral top-left
    # corner, top of the thin quadrilateral, G; about 3816 against 3344
    assert path == [FIGURE_S, (146.875, 1127.61), (602.016, 1537.24), (1590.6, 1537.33),
                    (2661.84, 1505.6), FIGURE_G]
    length = sum(distance(a, b) for a, b in zip(path, path[1:]))
    shortest = astar_search(problem).path_cost
    assert round(length) == 3816 and round(shortest) == 3344
    assert round(length / shortest - 1, 2) == 0.14


def test_ch04_ex14():
    # 4-Beyond-Classical-Search/ex_14
    # as in the community answer: the depth-first contingency plan from (3,3) to (1,1) in the 3x3 maze
    # with unknown internal walls, trying Left, Down, Right, Up, over all 2^12 wall configurations
    cells = [(x, y) for x in (1, 2, 3) for y in (1, 2, 3)]
    edges = [(c, (c[0] + 1, c[1])) for c in cells if c[0] < 3] + [(c, (c[0], c[1] + 1)) for c in cells if c[1] < 3]
    moves = [(-1, 0), (0, -1), (1, 0), (0, 1)]  # Left, Down, Right, Up

    def run(walls):
        def legal(c):
            return tuple(m for m in moves if (c[0] + m[0], c[1] + m[1]) in cells
                         and frozenset((c, (c[0] + m[0], c[1] + m[1]))) not in walls)
        c, visited, path, percepts, n_moves = (3, 3), {(3, 3)}, [(3, 3)], [legal((3, 3))], 0
        while c != (1, 1):
            new = [(c[0] + m[0], c[1] + m[1]) for m in legal(c) if (c[0] + m[0], c[1] + m[1]) not in visited]
            if new:
                c = new[0]
                visited.add(c)
                path.append(c)
            else:
                path.pop()
                if not path:
                    break
                c = path[-1]
            n_moves += 1
            percepts.append(legal(c))
        return tuple(percepts), n_moves

    assert len(edges) == 12
    runs = [run({frozenset(e) for e, wall in zip(edges, bits) if wall})
            for bits in itertools.product((False, True), repeat=12)]
    leaves = {p for p, _ in runs}
    nodes = {p[:i] for p in leaves for i in range(len(p) + 1)}
    assert len({p[0] for p in leaves}) == 4
    assert len(leaves) == 706 and len(nodes) == 2989
    assert max(n for _, n in runs) == 14
