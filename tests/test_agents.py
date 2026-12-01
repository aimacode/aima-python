import random

import pytest

from aima.agents import (ReflexVacuumAgent, ModelBasedVacuumAgent, TrivialVacuumEnvironment, compare_agents,
                    RandomVacuumAgent, TableDrivenVacuumAgent, TableDrivenAgentProgram, RandomAgentProgram,
                    SimpleReflexAgentProgram, ModelBasedReflexAgentProgram, Wall, Gold, Explorer, Thing, Bump, Glitter,
                    WumpusEnvironment, Pit, VacuumEnvironment, Dirt, Direction, Agent, Environment,
                    XYEnvironment, Obstacle, Wumpus)

# random seed may affect the placement
# of things in the environment which may
# lead to failure of tests. Please change
# the seed if the tests are failing with
# current changes in any stochastic method
# function or variable.
random.seed(9)

def test_move_forward():
    d = Direction("up")
    l1 = d.move_forward((0, 0))
    assert l1 == (0, -1)

    d = Direction(Direction.R)
    l1 = d.move_forward((0, 0))
    assert l1 == (1, 0)

    d = Direction(Direction.D)
    l1 = d.move_forward((0, 0))
    assert l1 == (0, 1)

    d = Direction("left")
    l1 = d.move_forward((0, 0))
    assert l1 == (-1, 0)

    l2 = d.move_forward((1, 0))
    assert l2 == (0, 0)


def test_add():
    d = Direction(Direction.U)
    l1 = d + "right"
    l2 = d + "left"
    assert l1.direction == Direction.R
    assert l2.direction == Direction.L

    d = Direction("right")
    l1 = d.__add__(Direction.L)
    l2 = d.__add__(Direction.R)
    assert l1.direction == "up"
    assert l2.direction == "down"

    d = Direction("down")
    l1 = d.__add__("right")
    l2 = d.__add__("left")
    assert l1.direction == Direction.L
    assert l2.direction == Direction.R

    d = Direction(Direction.L)
    l1 = d + Direction.R
    l2 = d + Direction.L
    assert l1.direction == Direction.U
    assert l2.direction == Direction.D


def test_RandomAgentProgram():
    # create a list of all the actions a Vacuum cleaner can perform
    list = ['Right', 'Left', 'Suck', 'NoOp']
    # create a program and then an object of the RandomAgentProgram
    program = RandomAgentProgram(list)

    agent = Agent(program)
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_RandomVacuumAgent():
    # create an object of the RandomVacuumAgent
    agent = RandomVacuumAgent()
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_TableDrivenAgent():
    random.seed(10)
    loc_A, loc_B = (0, 0), (1, 0)
    # table defining all the possible states of the agent
    table = {((loc_A, 'Clean'),): 'Right',
             ((loc_A, 'Dirty'),): 'Suck',
             ((loc_B, 'Clean'),): 'Left',
             ((loc_B, 'Dirty'),): 'Suck',
             ((loc_A, 'Dirty'), (loc_A, 'Clean')): 'Right',
             ((loc_A, 'Clean'), (loc_B, 'Dirty')): 'Suck',
             ((loc_B, 'Clean'), (loc_A, 'Dirty')): 'Suck',
             ((loc_B, 'Dirty'), (loc_B, 'Clean')): 'Left',
             ((loc_A, 'Dirty'), (loc_A, 'Clean'), (loc_B, 'Dirty')): 'Suck',
             ((loc_B, 'Dirty'), (loc_B, 'Clean'), (loc_A, 'Dirty')): 'Suck'}

    # create an program and then an object of the TableDrivenAgent
    program = TableDrivenAgentProgram(table)
    agent = Agent(program)
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # initializing some environment status
    environment.status = {loc_A: 'Dirty', loc_B: 'Dirty'}
    # add agent to the environment
    environment.add_thing(agent)

    # run the environment by single step every time to check how environment evolves using TableDrivenAgentProgram
    environment.run(steps=1)
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Dirty'}

    environment.run(steps=1)
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Dirty'}

    environment.run(steps=1)
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_ReflexVacuumAgent():
    # create an object of the ReflexVacuumAgent
    agent = ReflexVacuumAgent()
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_SimpleReflexAgentProgram():
    class Rule:

        def __init__(self, state, action):
            self.__state = state
            self.action = action

        def matches(self, state):
            return self.__state == state

    loc_A = (0, 0)
    loc_B = (1, 0)

    # create rules for a two state Vacuum Environment
    rules = [Rule((loc_A, "Dirty"), "Suck"), Rule((loc_A, "Clean"), "Right"),
             Rule((loc_B, "Dirty"), "Suck"), Rule((loc_B, "Clean"), "Left")]

    def interpret_input(state):
        return state

    # create a program and then an object of the SimpleReflexAgentProgram
    program = SimpleReflexAgentProgram(rules, interpret_input)
    agent = Agent(program)
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_ModelBasedReflexAgentProgram():
    class Rule:

        def __init__(self, state, action):
            self.__state = state
            self.action = action

        def matches(self, state):
            return self.__state == state

    loc_A = (0, 0)
    loc_B = (1, 0)

    # create rules for a two-state Vacuum Environment
    rules = [Rule((loc_A, "Dirty"), "Suck"), Rule((loc_A, "Clean"), "Right"),
             Rule((loc_B, "Dirty"), "Suck"), Rule((loc_B, "Clean"), "Left")]

    def update_state(state, action, percept, model):
        return percept

    # create a program and then an object of the ModelBasedReflexAgentProgram class
    program = ModelBasedReflexAgentProgram(rules, update_state, None)
    agent = Agent(program)
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}



def test_ModelBasedReflexAgentProgram_remembers_its_action():
    # Figure 2.12: UPDATE-STATE receives the most recent action of the agent
    class Rule:
        def __init__(self, state, action):
            self.state, self.action = state, action

        def matches(self, state):
            return self.state == state

    seen = []

    def update_state(state, action, percept, model):
        seen.append(action)
        return percept

    program = ModelBasedReflexAgentProgram([Rule('A', 'Right'), Rule('B', 'Left')], update_state, None)
    assert [program('A'), program('B'), program('A')] == ['Right', 'Left', 'Right']
    assert seen == [None, 'Right', 'Left']

def test_ModelBasedVacuumAgent():
    # create an object of the ModelBasedVacuumAgent
    agent = ModelBasedVacuumAgent()
    # create an object of TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_TableDrivenVacuumAgent():
    # create an object of the TableDrivenVacuumAgent
    agent = TableDrivenVacuumAgent()
    # create an object of the TrivialVacuumEnvironment
    environment = TrivialVacuumEnvironment()
    # add agent to the environment
    environment.add_thing(agent)
    # run the environment
    environment.run()
    # check final status of the environment
    assert environment.status == {(1, 0): 'Clean', (0, 0): 'Clean'}


def test_compare_agents():
    environment = TrivialVacuumEnvironment
    agents = [ModelBasedVacuumAgent, ReflexVacuumAgent]

    result = compare_agents(environment, agents)
    performance_ModelBasedVacuumAgent = result[0][1]
    performance_ReflexVacuumAgent = result[1][1]

    # The performance of ModelBasedVacuumAgent will be at least as good as that of
    # ReflexVacuumAgent, since ModelBasedVacuumAgent can identify when it has
    # reached the terminal state (both locations being clean) and will perform
    # NoOp leading to 0 performance change, whereas ReflexVacuumAgent cannot
    # identify the terminal state and thus will keep moving, leading to worse
    # performance compared to ModelBasedVacuumAgent.
    assert performance_ReflexVacuumAgent <= performance_ModelBasedVacuumAgent


def test_TableDrivenAgentProgram():
    table = {(('foo', 1),): 'action1',
             (('foo', 2),): 'action2',
             (('bar', 1),): 'action3',
             (('bar', 2),): 'action1',
             (('foo', 1), ('foo', 1),): 'action2',
             (('foo', 1), ('foo', 2),): 'action3'}
    agent_program = TableDrivenAgentProgram(table)
    assert agent_program(('foo', 1)) == 'action1'
    assert agent_program(('foo', 2)) == 'action3'
    assert agent_program(('invalid percept',)) is None


def test_Agent():
    def constant_prog(percept):
        return percept

    agent = Agent(constant_prog)
    result = agent.program(5)
    assert result == 5


def test_Environment():
    # the abstract environment: subclasses give percept and execute_action
    with pytest.raises(NotImplementedError):
        Environment().percept(None)

    class Counter(Environment):
        """Each agent perceives its own counter; 'inc' adds 1, 'die' ends its life."""

        def percept(self, agent):
            return agent.performance

        def execute_action(self, agent, action):
            if action == 'inc':
                agent.performance += 1
            elif action == 'die':
                agent.alive = False

    env = Counter()
    # a bare program is wrapped into an Agent, with performance 0
    env.add_thing(lambda percept: 'inc' if percept < 3 else 'die', location=0)
    agent = env.agents[0]
    assert isinstance(agent, Agent) and env.things == [agent] and agent.performance == 0
    thing = Thing()
    env.add_thing(thing, location=5)
    assert env.list_things_at(5) == [thing] and env.some_things_at(0, Agent) and not env.some_things_at(5, Agent)
    env.step()
    assert agent.performance == 1 and not env.is_done()
    # run stops once no agent is alive
    env.run(steps=100)
    assert agent.performance == 3 and not agent.alive and env.is_done()
    env.delete_thing(thing)
    assert env.things == [agent] and env.agents == [agent]


def test_XYEnvironment():
    class Grabber(Agent):
        def can_grab(self, thing):
            return isinstance(thing, Gold)

    env = XYEnvironment(width=5, height=5)
    agent = Grabber(lambda percept: 'Forward')
    agent.direction = Direction(Direction.R)
    env.add_thing(agent, (1, 1))
    gold = Gold()
    env.add_thing(gold, (2, 1))
    # things within the perceptible distance (1) are perceived, with radius^2 - distance^2
    assert (gold, 0) in env.percept(agent) and (agent, 1) in env.percept(agent)
    assert env.things_near((4, 4)) == []
    env.step()
    assert agent.location == (2, 1) and not agent.bump
    # grab the gold, then carry it along
    env.execute_action(agent, 'Grab')
    assert agent.holding == [gold] and gold not in env.things
    env.execute_action(agent, 'TurnRight')
    assert agent.direction.direction == Direction.D
    env.execute_action(agent, 'Forward')
    assert agent.location == (2, 2)
    env.execute_action(agent, 'Release')
    assert agent.holding == [] and env.list_things_at((2, 2), Gold) == [gold]
    # an obstacle stops the agent and makes it bump
    env.add_thing(Obstacle(), (2, 3))
    env.execute_action(agent, 'Forward')
    assert agent.location == (2, 2) and agent.bump
    # locations outside the grid are refused
    assert env.is_inbounds((4, 4)) and not env.is_inbounds((5, 0))
    env.add_thing(Thing(), (7, 7))
    assert env.list_things_at((7, 7)) == []
    # walls around the border: things added without a location avoid them
    walled = XYEnvironment(width=4, height=4)
    walled.add_walls()
    assert len(walled.things) == 12 and walled.some_things_at((0, 2), Wall)
    state = random.getstate()  # the later tests depend on the seed set above
    thing = Thing()
    walled.add_thing(thing)
    random.setstate(state)
    assert not walled.some_things_at(thing.location, Wall)


def test_VacuumEnvironment():
    # initialize Vacuum Environment
    v = VacuumEnvironment(6, 6)
    # get an agent
    agent = ModelBasedVacuumAgent()
    agent.direction = Direction(Direction.R)
    v.add_thing(agent)
    v.add_thing(Dirt(), location=(2, 1))

    # check if things are added properly
    assert len([x for x in v.things if isinstance(x, Wall)]) == 20
    assert len([x for x in v.things if isinstance(x, Dirt)]) == 1

    # let the action begin!
    assert v.percept(agent) == ("Clean", "None")
    v.execute_action(agent, "Forward")
    assert v.percept(agent) == ("Dirty", "None")
    v.execute_action(agent, "TurnLeft")
    v.execute_action(agent, "Forward")
    assert v.percept(agent) == ("Dirty", "Bump")
    v.execute_action(agent, "Suck")
    assert v.percept(agent) == ("Clean", "None")
    old_performance = agent.performance
    v.execute_action(agent, "NoOp")
    assert old_performance == agent.performance


def test_WumpusEnvironment():
    def constant_prog(percept):
        return percept

    # initialize Wumpus Environment
    w = WumpusEnvironment(constant_prog)

    # check if things are added properly
    assert len([x for x in w.things if isinstance(x, Wall)]) == 20
    assert any(map(lambda x: isinstance(x, Gold), w.things))
    assert any(map(lambda x: isinstance(x, Explorer), w.things))
    assert not any(map(lambda x: not isinstance(x, Thing), w.things))

    # check that gold and wumpus are not present on (1,1)
    assert not any(map(lambda x: isinstance(x, Gold) or isinstance(x, WumpusEnvironment), w.list_things_at((1, 1))))

    # check if w.get_world() segments objects correctly
    assert len(w.get_world()) == 6
    for row in w.get_world():
        assert len(row) == 6

    # start the game!
    agent = [x for x in w.things if isinstance(x, Explorer)][0]
    gold = [x for x in w.things if isinstance(x, Gold)][0]
    pit = [x for x in w.things if isinstance(x, Pit)][0]

    assert not w.is_done()

    # check Walls
    agent.location = (1, 2)
    percepts = w.percept(agent)
    assert len(percepts) == 5
    assert any(map(lambda x: isinstance(x, Bump), percepts[0]))

    # check Gold
    agent.location = gold.location
    percepts = w.percept(agent)
    assert any(map(lambda x: isinstance(x, Glitter), percepts[4]))
    agent.location = (gold.location[0], gold.location[1] + 1)
    percepts = w.percept(agent)
    assert not any(map(lambda x: isinstance(x, Glitter), percepts[4]))

    # check agent death
    agent.location = pit.location
    assert w.in_danger(agent)
    assert not agent.alive
    assert agent.killed_by == Pit.__name__
    assert agent.performance == -1000

    assert w.is_done()


def test_WumpusEnvironmentActions():
    random.seed(9)
    def constant_prog(percept):
        return percept

    # initialize Wumpus Environment
    w = WumpusEnvironment(constant_prog)

    agent = [x for x in w.things if isinstance(x, Explorer)][0]
    gold = [x for x in w.things if isinstance(x, Gold)][0]
    pit = [x for x in w.things if isinstance(x, Pit)][0]

    agent.location = (1, 1)
    assert agent.direction.direction == "right"
    w.execute_action(agent, 'TurnRight')
    assert agent.direction.direction == "down"
    w.execute_action(agent, 'TurnLeft')
    assert agent.direction.direction == "right"
    w.execute_action(agent, 'Forward')
    assert agent.location == (2, 1)

    agent.location = gold.location
    w.execute_action(agent, 'Grab')
    assert agent.holding == [gold]

    agent.location = (1, 1)
    w.execute_action(agent, 'Climb')
    assert not any(map(lambda x: isinstance(x, Explorer), w.things))

    assert w.is_done()


def test_WumpusEnvironment_shoot():
    # the arrow flies square by square until it hits the wumpus or a wall
    w = WumpusEnvironment(lambda percept: percept)
    for pit in [x for x in w.things if isinstance(x, Pit)]:  # a pit in (1, 2) would kill the agent first
        w.delete_thing(pit)
    agent = [x for x in w.things if isinstance(x, Explorer)][0]
    wumpus = [x for x in w.things if isinstance(x, Wumpus)][0]
    wumpus.location = (3, 2)
    agent.location = (1, 2)
    assert agent.direction.direction == "right"
    w.execute_action(agent, 'Shoot')
    assert not wumpus.alive and not agent.has_arrow
    # a missed shot ends at the wall
    wumpus.alive, agent.has_arrow = True, True
    agent.location = (1, 1)
    w.execute_action(agent, 'Shoot')
    assert wumpus.alive and not agent.has_arrow


if __name__ == "__main__":
    pytest.main()


# Edge cases

def test_TableDrivenAgentProgram_unknown_percept_sequence():
    program = TableDrivenAgentProgram({(('A', 'Clean'),): 'Right'})
    assert program(('A', 'Dirty')) is None
    # the percept history keeps growing, so a later known percept does not match
    assert program(('A', 'Clean')) is None


def test_TableDrivenAgentProgram_empty_table():
    assert TableDrivenAgentProgram({})(('A', 'Clean')) is None


def test_RandomAgentProgram_single_action():
    program = RandomAgentProgram(['NoOp'])
    assert {program(None) for _ in range(10)} == {'NoOp'}


def test_vacuum_agents_on_clean_world():
    for factory in (ReflexVacuumAgent, ModelBasedVacuumAgent):
        env = TrivialVacuumEnvironment()
        env.status = {(0, 0): 'Clean', (1, 0): 'Clean'}
        agent = factory()
        env.add_thing(agent, (0, 0))
        env.run(10)
        assert env.status == {(0, 0): 'Clean', (1, 0): 'Clean'}
        # the reflex agent moves at every step, while the model-based one stops
        # after learning that both squares are clean
        assert agent.performance == {ReflexVacuumAgent: -10, ModelBasedVacuumAgent: -1}[factory]


def test_Environment_run_zero_steps():
    env = TrivialVacuumEnvironment()
    env.status = {(0, 0): 'Dirty', (1, 0): 'Dirty'}
    agent = ReflexVacuumAgent()
    env.add_thing(agent, (0, 0))
    env.run(0)
    assert env.status == {(0, 0): 'Dirty', (1, 0): 'Dirty'}
    assert agent.performance == 0


def test_Environment_without_agents_is_done():
    env = TrivialVacuumEnvironment()
    assert env.is_done()
    env.run()
    assert env.agents == []


def test_XYEnvironment_bump_into_wall():
    env = VacuumEnvironment(4, 4)
    agent = Agent(lambda percept: 'Forward')
    agent.direction = Direction(Direction.L)
    env.add_thing(agent, (1, 1))
    env.step()
    assert agent.location == (1, 1)
    assert env.percept(agent) == ('Clean', 'Bump')


def test_polygon_world():
    from aima.agents import PolygonObstacle, PolygonWorld
    square = PolygonObstacle([(1, 1), (3, 1), (3, 3), (1, 3)])
    assert square.contains((2, 2)) and not square.contains((1, 2)) and not square.contains((4, 2))
    assert square.entry((0, 2), (4, 2)) == pytest.approx(0.25)
    assert square.entry((1, 1), (3, 1)) is None and square.entry((0, 0), (1, 1)) is None
    world = PolygonWorld([[(1, 1), (3, 1), (3, 3), (1, 3)]], (4, 2), rng=random.Random(1))
    agent = Agent(lambda percept: None)
    world.add_thing(agent, (0, 2))
    assert sorted(world.percept(agent)) == [(1, -1), (1, 1)]
    world.execute_action(agent, (4, 0))  # stopped by the square
    assert agent.location == pytest.approx((1, 2)) and agent.performance == pytest.approx(-1)
    agent.location = (4, 2)
    world.execute_action(agent, (0, 0))  # at the goal: reward and teleport
    assert world.goals_reached == 1 and agent.performance == pytest.approx(999)
    assert agent.location != (4, 2) and not square.contains(agent.location)


def test_wumpus_environment_start_square_and_rooms():
    for seed in range(50):
        random.seed(seed)
        w = WumpusEnvironment(lambda percept: percept)
        assert not any(isinstance(t, Pit) for t in w.list_things_at((1, 1)))
        for thing in w.things:
            if isinstance(thing, (Gold, Wumpus, Pit)):
                assert 1 <= thing.location[0] <= 4 and 1 <= thing.location[1] <= 4


def test_wumpus_environment_book_conventions():
    random.seed(3)
    w = WumpusEnvironment(lambda percept: percept)
    for thing in [t for t in w.things if isinstance(t, (Pit, Wumpus))]:
        w.delete_thing(thing)
    agent = [x for x in w.things if isinstance(x, Explorer)][0]
    # 'up' is north, towards a larger y, as in the book where [1,1] is the bottom left square
    w.execute_action(agent, 'TurnLeft')
    assert agent.direction.direction == 'up'
    w.execute_action(agent, 'Forward')
    assert agent.location == (1, 2)
    # walking into a wall: the agent stays and feels a bump
    w.execute_action(agent, 'TurnLeft')
    w.execute_action(agent, 'Forward')
    assert agent.location == (1, 2) and any(isinstance(p, Bump) for p in w.percept(agent)[-1])
    # entering a pit kills at once
    w.add_thing(Pit(), (1, 3), True)
    w.execute_action(agent, 'TurnRight')
    w.execute_action(agent, 'Forward')
    assert agent.location == (1, 3) and not agent.alive and agent.killed_by == 'Pit' and w.is_done()


class _Rule:
    """A condition-action rule that matches one state."""

    def __init__(self, state, action):
        self.state, self.action = state, action

    def matches(self, state):
        return self.state == state


def test_reflex_agent_programs_without_a_matching_rule():
    # no rule matches the state (or there is no rule at all): no action
    rules = [_Rule(('A', 'Dirty'), 'Suck')]
    assert SimpleReflexAgentProgram(rules, lambda percept: percept)(('A', 'Smoke')) is None
    assert SimpleReflexAgentProgram([], lambda percept: percept)(('A', 'Dirty')) is None
    program = ModelBasedReflexAgentProgram(rules, lambda state, action, percept, model: percept, None)
    assert program(('A', 'Smoke')) is None
    assert program(('A', 'Dirty')) == 'Suck'


def test_reflex_agent_programs_with_rules_that_tie():
    # RULE-MATCH returns the first of the rules that match the state
    rules = [_Rule('A', 'Suck'), _Rule('A', 'Right')]
    assert SimpleReflexAgentProgram(rules, lambda percept: percept)('A') == 'Suck'
    program = ModelBasedReflexAgentProgram(rules, lambda state, action, percept, model: percept, None)
    assert program('A') == 'Suck'


def test_TableDrivenVacuumAgent_on_an_unknown_percept_and_a_clean_world():
    agent = TableDrivenVacuumAgent()
    assert agent.program(((0, 0), 'Wet')) is None
    # in a clean world the table moves the agent to the other square, then has no entry
    env = TrivialVacuumEnvironment()
    env.status = {(0, 0): 'Clean', (1, 0): 'Clean'}
    agent = TableDrivenVacuumAgent()
    env.add_thing(agent, (0, 0))
    env.run(3)
    assert env.status == {(0, 0): 'Clean', (1, 0): 'Clean'} and agent.location == (1, 0)


def test_RandomAgentProgram_without_actions():
    assert RandomAgentProgram([])(('A', 'Clean')) is None


def test_Agent_without_a_program_asks_for_the_action(monkeypatch):
    # an Agent built without a program falls back to asking the user for each action
    monkeypatch.setattr('builtins.input', lambda prompt: "'NoOp'")
    agent = Agent()
    assert agent.program(('A', 'Clean')) == 'NoOp'

