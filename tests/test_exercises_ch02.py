"""Tests for the exercises of chapter 2 (Intelligent Agents)."""
import itertools
import random

from aima.agents import (Agent, Dirt, Direction, ModelBasedVacuumAgent,
                         ReflexVacuumAgent, TrivialVacuumEnvironment,
                         VacuumEnvironment, Wall, loc_A, loc_B)


class ScoredVacuumEnvironment(TrivialVacuumEnvironment):
    """Two-square vacuum world scored as in the book: one point for each clean
    square after each step, minus move_cost for each movement. The status
    history is recorded so the score can be recomputed independently."""

    def __init__(self, status, move_cost=0):
        super().__init__()
        self.status = dict(status)
        self.move_cost = move_cost
        self.history = []
        self.moves = 0

    def execute_action(self, agent, action):
        if action in ('Right', 'Left'):
            agent.location = loc_B if action == 'Right' else loc_A
            agent.performance -= self.move_cost
            self.moves += 1
        elif action == 'Suck':
            self.status[agent.location] = 'Clean'

    def exogenous_change(self):
        self.history.append(dict(self.status))
        for agent in self.agents:
            agent.performance += sum(s == 'Clean' for s in self.status.values())


def all_configurations():
    for a, b, loc in itertools.product(['Clean', 'Dirty'], ['Clean', 'Dirty'], [loc_A, loc_B]):
        yield {loc_A: a, loc_B: b}, loc


def run(agent, status, loc, steps, move_cost=0):
    env = ScoredVacuumEnvironment(status, move_cost)
    env.add_thing(agent, loc)
    env.run(steps)
    return env, agent.performance


def best_score(status, loc, steps, move_cost=0):
    """Brute force over every action sequence of the given length."""
    best = None
    for seq in itertools.product(['Left', 'Right', 'Suck', 'NoOp'], repeat=steps):
        it = iter(seq)
        _, score = run(Agent(lambda percept: next(it)), status, loc, steps, move_cost)
        best = score if best is None else max(best, score)
    return best


def test_ch02_ex2():
    # 2-Intelligent-Agent/ex_2
    for status, loc in all_configurations():
        for steps in (1, 2, 3, 4):
            _, score = run(ReflexVacuumAgent(), status, loc, steps)
            assert score == best_score(status, loc, steps)
    # over 1000 steps, starting in A, as in the community answer
    for a, b, expected in [('Clean', 'Clean', 2000), ('Dirty', 'Clean', 2000),
                           ('Clean', 'Dirty', 1999), ('Dirty', 'Dirty', 1998)]:
        assert run(ReflexVacuumAgent(), {loc_A: a, loc_B: b}, loc_A, 1000)[1] == expected
    # going to B first when both are dirty scores 1996, as in the community answer
    plan = iter(['Right', 'Suck', 'Left', 'Suck'] + ['NoOp'] * 996)
    assert run(Agent(lambda percept: next(plan)), {loc_A: 'Dirty', loc_B: 'Dirty'},
               loc_A, 1000)[1] == 1996


def test_ch02_ex11():
    # 2-Intelligent-Agent/ex_11
    random.seed(11)
    for status, loc in all_configurations():
        program = ReflexVacuumAgent().program
        env, score = run(Agent(lambda p: random.choice(['Left', 'Right', 'Suck', program(p)])),
                         status, loc, 20)
        assert len(env.history) == 20
        assert score == sum(list(h.values()).count('Clean') for h in env.history)
    # the reflex agent averages 1999.25 over the 8 configurations, as in the community answer
    scores = [run(ReflexVacuumAgent(), status, loc, 1000)[1]
              for status, loc in all_configurations()]
    assert sum(scores) / 8 == 1999.25


def test_ch02_ex12():
    # 2-Intelligent-Agent/ex_12
    scores = []
    for status, loc in all_configurations():
        env, score = run(ReflexVacuumAgent(), status, loc, 1000)
        assert set(env.status.values()) == {'Clean'}
        assert score == sum(list(h.values()).count('Clean') for h in env.history)
        scores.append(score)
    assert len(scores) == 8
    # the score loses one point for each step after which a square is still
    # dirty: only the far square can be, for one step plus one if the near
    # square had to be sucked first
    assert sum(scores) / 8 == 2000 - sum(
        (status[loc_B if loc == loc_A else loc_A] == 'Dirty') * (1 + (status[loc] == 'Dirty'))
        for status, loc in all_configurations()) / 8
    # as in the community answer
    assert scores == [2000, 2000, 1999, 2000, 2000, 1999, 1998, 1998]
    assert sum(scores) / 8 == 1999.25


def test_ch02_ex13():
    # 2-Intelligent-Agent/ex_13
    for status, loc in all_configurations():
        env, model_score = run(ModelBasedVacuumAgent(), status, loc, 50, move_cost=1)
        assert set(env.status.values()) == {'Clean'}
        assert env.moves <= 1
        _, reflex_score = run(ReflexVacuumAgent(), status, loc, 50, move_cost=1)
        assert model_score >= reflex_score


# Two-dimensional vacuum world of unknown geography (ex_14 and ex_15)

def walled_room(width, height, inner_walls=(), dirt=()):
    env = VacuumEnvironment(width, height)
    for loc in inner_walls:
        env.add_thing(Wall(), loc)
    for loc in dirt:
        env.add_thing(Dirt(), loc)
    return env


def reachable(env, start):
    frontier, seen = [start], {start}
    while frontier:
        x, y = frontier.pop()
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if n not in seen and not env.some_things_at(n, Wall):
                seen.add(n)
                frontier.append(n)
    return seen


def place(env, agent, loc):
    agent.direction = Direction(Direction.R)
    env.add_thing(agent, loc)
    visited = {loc}
    original = env.execute_action

    def tracked(a, action):
        original(a, action)
        visited.add(a.location)

    env.execute_action = tracked
    return visited


def deterministic_reflex_program(percept):
    status, bump = percept
    if status == 'Dirty':
        return 'Suck'
    return 'TurnRight' if bump == 'Bump' else 'Forward'


def randomized_reflex_program(rng):
    def program(percept):
        status, bump = percept
        if status == 'Dirty':
            return 'Suck'
        return rng.choice(['Forward', 'Forward', 'TurnLeft', 'TurnRight'])
    return program


LAYOUTS = [(6, 6, [], [(2, 2), (3, 3), (1, 4)]),
           (7, 5, [(3, 1), (3, 2)], [(4, 1), (2, 3), (5, 3)]),
           (8, 6, [(2, 2), (3, 2), (5, 3), (5, 4)], [(4, 3), (6, 1), (1, 4)])]


def test_ch02_ex14():
    # 2-Intelligent-Agent/ex_14
    rng = random.Random(14)
    for width, height, walls, dirt in LAYOUTS:
        env = walled_room(width, height, walls, dirt)
        agent = Agent(randomized_reflex_program(rng))
        place(env, agent, (1, 1))
        env.run(3000)
        assert not any(env.some_things_at(d, Dirt) for d in dirt)
    # the deterministic reflex agent only follows the walls of an empty room,
    # so it never cleans the dirt in the middle
    env = walled_room(6, 6, [], [(2, 2)])
    agent = Agent(deterministic_reflex_program)
    visited = place(env, agent, (1, 1))
    env.run(1000)
    assert env.some_things_at((2, 2), Dirt)
    assert (2, 2) not in visited


def bump_only_explorer():
    """Reflex agent with state that uses only the dirt and bump percepts: it keeps
    its position relative to the start by dead reckoning and explores depth first."""
    moves = {Direction.R: (1, 0), Direction.L: (-1, 0), Direction.U: (0, -1), Direction.D: (0, 1)}
    state = dict(pos=(0, 0), heading=Direction.R, visited={(0, 0)}, blocked=set(),
                 path=[], pending=None, plan=[])

    def turn_towards(target):
        order = [Direction.U, Direction.R, Direction.D, Direction.L]
        i, j = order.index(state['heading']), order.index(target)
        return ['TurnRight'] * ((j - i) % 4) if (j - i) % 4 != 3 else ['TurnLeft']

    def go(direction, backtracking):
        state['plan'] = turn_towards(direction) + ['Forward']
        state['pending'] = (direction, backtracking)

    def program(percept):
        status, bump = percept
        if status == 'Dirty':
            return 'Suck'
        if state['plan']:
            action = state['plan'].pop(0)
            if action == 'TurnRight':
                state['heading'] = (Direction(state['heading']) + Direction.R).direction
            elif action == 'TurnLeft':
                state['heading'] = (Direction(state['heading']) + Direction.L).direction
            return action
        if state['pending'] is not None:
            direction, backtracking = state['pending']
            state['pending'] = None
            dx, dy = moves[direction]
            target = (state['pos'][0] + dx, state['pos'][1] + dy)
            if bump == 'Bump':
                state['blocked'].add(target)
            else:
                if not backtracking:
                    state['path'].append(state['pos'])
                state['pos'] = target
                state['visited'].add(target)
        x, y = state['pos']
        for direction, (dx, dy) in moves.items():
            n = (x + dx, y + dy)
            if n not in state['visited'] and n not in state['blocked']:
                go(direction, False)
                return program(percept)
        if not state['path']:
            return 'NoOp'
        px, py = state['path'].pop()
        go(next(d for d, v in moves.items() if v == (px - x, py - y)), True)
        return program(percept)

    return program


def test_ch02_ex15():
    # 2-Intelligent-Agent/ex_15
    finished = []
    for width, height, walls, dirt in LAYOUTS:
        env = walled_room(width, height, walls, dirt)
        agent = Agent(bump_only_explorer())
        visited = place(env, agent, (1, 1))
        cells = reachable(env, (1, 1))
        # every reachable square is entered, every wall bumped and every
        # square left at most a few times, each move needing at most 3 turns
        done = None
        for t in range(1, 16 * len(cells) + 1):
            env.step()
            if done is None and visited == cells and not any(env.some_things_at(d, Dirt) for d in dirt):
                done = t
        assert visited == cells
        assert not any(env.some_things_at(d, Dirt) for d in dirt)
        finished.append((len(cells), done))
    # as in the community answer
    assert finished == [(16, 36), (13, 35), (20, 79)]
