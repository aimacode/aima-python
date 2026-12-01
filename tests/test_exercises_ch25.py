"""Tests for the exercises of chapter 25 (Robotics)."""
import itertools
import math
import random
from collections import Counter, deque

from aima.probability import MCLmap, monte_carlo_localization
from aima.search import OnlineDFSAgent, Problem, SlidingManipulatorsProblem, hill_climbing
from aima.utils import vector_add

SENSOR = [0.8, 0.4, 0.1, 0.1]  # P(z | x_i)


def resampled_distribution(n):
    """Exact distribution of one particle resampled from n uniform particles weighted
    by P(z | x), averaging over every way of drawing the n particles."""
    dist = [0.0] * 4
    for sample in itertools.product(range(4), repeat=n):
        total = sum(SENSOR[x] for x in sample)
        for x in sample:
            dist[x] += SENSOR[x] / total / 4 ** n
    return dist


def test_ch25_ex1():
    # 25-Robotics/ex_1
    posterior = [w / sum(SENSOR) for w in SENSOR]
    assert resampled_distribution(1) == [0.25] * 4
    errors = []
    for n in range(1, 7):
        dist = resampled_distribution(n)
        assert math.isclose(sum(dist), 1)
        errors.append(sum(abs(d - p) for d, p in zip(dist, posterior)))
    assert all(b < a for a, b in zip(errors, errors[1:]))  # the bias shrinks as n grows
    rng = random.Random(1)
    counts, runs = Counter(), 40000
    for _ in range(runs):
        sample = [rng.randrange(4) for _ in range(3)]
        counts[rng.choices(sample, weights=[SENSOR[x] for x in sample])[0]] += 1
    exact = resampled_distribution(3)
    assert all(abs(counts[x] / runs - exact[x]) < 0.01 for x in range(4))
    # as in the community answer: Q_N and KL(Q_N, P), KL(P, Q_N) for N = 2, 5, 10
    table = {2: ([0.3681, 0.3042, 0.1639, 0.1639], 0.1293, 0.1149),
             5: ([0.4886, 0.3115, 0.1000, 0.1000], 0.0176, 0.0168),
             10: ([0.5328, 0.3006, 0.0833, 0.0833], 0.0036, 0.0035)}
    for n, (row, kl_qp, kl_pq) in table.items():
        q = resampled_distribution(n)
        assert [round(x, 4) for x in q] == row
        assert round(sum(a * math.log(a / b) for a, b in zip(q, posterior)), 4) == kl_qp
        assert round(sum(b * math.log(b / a) for a, b in zip(q, posterior)), 4) == kl_pq


MAP = [[0, 0, 0, 0, 0, 0, 1, 0],
       [0, 1, 1, 0, 0, 0, 1, 0],
       [0, 0, 0, 0, 1, 0, 0, 0],
       [1, 0, 0, 0, 1, 0, 0, 0],
       [0, 0, 1, 0, 0, 0, 1, 1],
       [0, 0, 1, 0, 0, 0, 0, 0]]


def motion(kin_state, v, w):
    orient = (kin_state[2] + w) % 4
    for _ in range(orient):
        v = (v[1], -v[0])
    return vector_add(kin_state[:2], v) + (orient,)


def sensor(x, y):
    return 0.8 if x == y else 0.05 if abs(x - y) <= 2 else 0


def test_ch25_ex2():
    # 25-Robotics/ex_2
    random.seed(25)
    m = MCLmap(MAP)
    pose = (5, 0, 0)
    # facing north the whole time: east, three squares north, two east
    moves = [{'v': (0, 0), 'w': 0}, {'v': (0, 1), 'w': 0}] + [{'v': (-1, 0), 'w': 0}] * 3 + \
        [{'v': (0, 1), 'w': 0}] * 2
    particles = None
    for a in moves:
        pose = motion(pose, a['v'], a['w'])
        assert not MAP[pose[0]][pose[1]]
        z = tuple(m.ray_cast(k, pose) for k in range(4))
        particles = monte_carlo_localization(a, z, 1000, motion, sensor, m, particles)
    near = sum(abs(p[0] - pose[0]) + abs(p[1] - pose[1]) <= 1 for p in particles)
    assert near > 600


def test_ch25_ex4():
    # 25-Robotics/ex_4
    start, goal = (-0.5, 7), (-0.5, -7)
    plain = SlidingManipulatorsProblem(start, goal)

    def out_of_the_way(state):
        # rewards A for leaving B's path (|x| >= 2.5) while B has not gone past A
        x, y = state
        return plain.default_potential(state) + (10 * max(0, 2.5 - abs(x)) if y > -2 else 0)

    helped = SlidingManipulatorsProblem(start, goal, potential=out_of_the_way)
    for seed in range(20):  # hill_climbing breaks ties at random
        random.seed(seed)
        stuck = hill_climbing(plain)
        assert stuck != goal and stuck[1] > 2  # B stops above A
        assert all(plain.value(plain.result(stuck, a)) < plain.value(stuck) for a in plain.actions(stuck))
        assert hill_climbing(helped) == goal
        # as in the community answer: B stops just above A, at potential 94.25
        assert stuck == (-0.5, 2.5) and math.isclose(plain.potential(stuck), 94.25)
    assert math.isclose(plain.potential(start), 196.04)


def components(grid):
    labels, k = {}, 0
    for cell in [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c]]:
        if cell in labels:
            continue
        k += 1
        frontier = [cell]
        labels[cell] = k
        while frontier:
            r, c = frontier.pop()
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if n not in labels and 0 <= n[0] < len(grid) and 0 <= n[1] < len(grid[0]) and grid[n[0]][n[1]]:
                    labels[n] = k
                    frontier.append(n)
    return labels


def voronoi(grid):
    """Free cells as far (in grid steps) from two different obstacles as from the
    nearest: a wavefront from every obstacle cell, labelled by obstacle."""
    labels = components(grid)
    dist, owner = {}, {}
    frontier = deque()
    for cell, k in labels.items():
        dist[cell], owner[cell] = 0, {k}
        frontier.append(cell)
    rows, cols = len(grid), len(grid[0])
    while frontier:
        r, c = frontier.popleft()
        for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= n[0] < rows and 0 <= n[1] < cols:
                if n not in dist:
                    dist[n], owner[n] = dist[(r, c)] + 1, set(owner[(r, c)])
                    frontier.append(n)
                elif dist[n] == dist[(r, c)] + 1:
                    owner[n] |= owner[(r, c)]
    return {cell for cell in dist if not grid[cell[0]][cell[1]] and len(owner[cell]) > 1}


def test_ch25_ex7():
    # 25-Robotics/ex_7
    rng = random.Random(7)
    for _ in range(10):
        grid = [[rng.random() < 0.15 for _ in range(9)] for _ in range(9)]
        labels = components(grid)
        if len(set(labels.values())) < 2:
            continue
        cells = voronoi(grid)
        for r, c in itertools.product(range(9), range(9)):
            if grid[r][c]:
                continue
            nearest = {}
            for (orow, ocol), k in labels.items():
                d = abs(orow - r) + abs(ocol - c)
                nearest[k] = min(nearest.get(k, d), d)
            best = sorted(nearest.values())
            assert ((r, c) in cells) == (len(best) > 1 and best[0] == best[1])


class Maze(Problem):
    """An unknown grid maze; at each cell the robot senses which neighbours are free."""

    def __init__(self, grid, start, goal):
        super().__init__(start, goal)
        self.grid = grid

    def actions(self, state):
        r, c = state
        return [(dr, dc) for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= r + dr < len(self.grid) and 0 <= c + dc < len(self.grid[0]) and not self.grid[r + dr][c + dc]]


def reachable(grid, start):
    seen, frontier = {start}, [start]
    while frontier:
        r, c = frontier.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < len(grid) and 0 <= n[1] < len(grid[0]) and not grid[n[0]][n[1]] and n not in seen:
                seen.add(n)
                frontier.append(n)
    return seen


def test_ch25_ex10():
    # 25-Robotics/ex_10
    rng = random.Random(10)
    tested = 0
    while tested < 10:
        grid = [[rng.random() < 0.3 for _ in range(8)] for _ in range(8)]
        grid[0][0] = grid[7][7] = False
        free = reachable(grid, (0, 0))
        if (7, 7) not in free:
            continue
        tested += 1
        maze = Maze(grid, (0, 0), (7, 7))
        agent, state = OnlineDFSAgent(maze), (0, 0)
        # each action is tried once and undone at most once
        for steps in range(2 * sum(len(maze.actions(cell)) for cell in free)):
            action = agent(state)
            if action is None:
                break
            state = (state[0] + action[0], state[1] + action[1])
        assert state == (7, 7)


def greedy_move(maze, state):
    """Memoryless and deterministic: a free neighbor closer to the goal, else the first free one."""
    def distance(cell):
        return abs(cell[0] - maze.goal[0]) + abs(cell[1] - maze.goal[1])

    actions = maze.actions(state)
    closer = [a for a in actions if distance((state[0] + a[0], state[1] + a[1])) < distance(state)]
    return (closer or actions)[0]


def free_space_steps(grid, start, goal):
    """Steps of the deliberate controller: plan by breadth-first search on the map, where the
    cells not yet sensed as occupied are taken as free, take one step, sense, replan."""
    rows, cols = len(grid), len(grid[0])
    occupied, state, steps = set(), start, 0
    while state != goal:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (state[0] + dr, state[1] + dc)
            if 0 <= n[0] < rows and 0 <= n[1] < cols and grid[n[0]][n[1]]:
                occupied.add(n)
        parent, frontier = {state: None}, deque([state])
        while frontier:
            r, c = frontier.popleft()
            for n in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= n[0] < rows and 0 <= n[1] < cols and n not in occupied and n not in parent:
                    parent[n] = (r, c)
                    frontier.append(n)
        if goal not in parent:
            return None
        cell = goal
        while parent[cell] != state:
            cell = parent[cell]
        state, steps = cell, steps + 1
    return steps


def walk(maze, controller, limit):
    """Number of steps to the goal, or None if it is not reached within limit steps."""
    state = maze.initial
    for t in range(limit):
        if state == maze.goal:
            return t
        action = controller(state)
        state = (state[0] + action[0], state[1] + action[1])
    return limit if state == maze.goal else None


def test_ch25_ex10_controllers():
    # 25-Robotics/ex_10, as in the community answer
    cup = [[0] * 5 for _ in range(5)]
    for r, c in [(1, 1), (2, 1), (2, 2), (2, 3), (1, 3)]:
        cup[r][c] = 1
    maze = Maze(cup, (0, 2), (4, 2))
    assert walk(maze, lambda s: greedy_move(maze, s), 1000) is None  # back and forth in the cup
    assert free_space_steps(cup, (0, 2), (4, 2)) == 10
    rng = random.Random(10)
    greedy_failures, deliberate, averages, bounds, longest = 0, [], [], [], 0
    while len(deliberate) < 10:
        grid = [[rng.random() < 0.3 for _ in range(8)] for _ in range(8)]
        grid[0][0] = grid[7][7] = False
        free = reachable(grid, (0, 0))
        if (7, 7) not in free:
            continue
        maze = Maze(grid, (0, 0), (7, 7))
        greedy_failures += walk(maze, lambda s: greedy_move(maze, s), 1000) is None
        deliberate.append(free_space_steps(grid, (0, 0), (7, 7)))
        # the reactive controller: a uniformly random free neighbour
        walker = random.Random(len(deliberate))
        runs = [walk(maze, lambda s: walker.choice(maze.actions(s)), 10 ** 6) for _ in range(200)]
        assert None not in runs
        edges = sum(len(maze.actions(cell)) for cell in free) // 2
        averages.append(round(sum(runs) / len(runs)))
        longest = max(longest, max(runs))
        bounds.append(2 * edges * (len(free) - 1))
    assert greedy_failures == 8
    assert deliberate == [18, 14, 16, 16, 16, 18, 36, 14, 18, 16]
    assert min(averages) == 239 and max(averages) == 1141
    assert min(bounds) == 3420 and max(bounds) == 7592
    assert all(a < b for a, b in zip(averages, bounds)) and longest == 7072


def test_ch25_ex5():
    # 25-Robotics/ex_5: base 60 cm, upper arm and forearm 40 cm each
    def forward(phi_s, phi_e):
        return (40 * math.cos(phi_s) + 40 * math.cos(phi_s + phi_e),
                60 + 40 * math.sin(phi_s) + 40 * math.sin(phi_s + phi_e))

    def inverse(x, z):
        rho, gamma = math.hypot(x, z - 60), math.atan2(z - 60, x)
        if rho > 80:
            return []
        phi_e = 2 * math.acos(min(1.0, rho / 80))
        return sorted({(round(gamma - e / 2, 12), round(e, 12)) for e in (phi_e, -phi_e)})

    rng = random.Random(5)
    for _ in range(200):
        phi_s, phi_e = rng.uniform(-math.pi, math.pi), rng.uniform(-3, 3)
        x, z = forward(phi_s, phi_e)
        solutions = inverse(x, z)
        assert len(solutions) == 2  # as in the community answer: elbow up and elbow down
        for s, e in solutions:
            assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(forward(s, e), (x, z)))
    assert len(inverse(80 * math.cos(0.3), 60 + 80 * math.sin(0.3))) == 1  # as in the community answer: rho = 80
    assert inverse(81, 60) == []


def test_ch25_ex9():
    # 25-Robotics/ex_9
    def final(phi1, phi2):  # orientations in degrees after the two rotations
        r1, r2 = math.radians(phi1), math.radians(phi2)
        return math.cos(r1) + 2 * math.cos(r2), math.sin(r1) + 2 * math.sin(r2)

    x, y = final(60, 85)
    assert (round(x, 3), round(y, 3)) == (0.674, 2.858)  # as in the community answer
    states = [(final(60 + a / 10, 85 + a / 10 + b / 10), 85 + a / 10 + b / 10)
              for a in range(-100, 101) for b in range(-100, 101)]
    xs, ys, phis = [s[0][0] for s in states], [s[0][1] for s in states], [s[1] for s in states]
    assert (round(min(xs), 3), round(max(xs), 3)) == (-0.176, 1.488)  # as in the community answer
    assert (round(min(ys), 3), round(max(ys), 3)) == (2.579, 2.940)  # as in the community answer
    assert (min(phis), max(phis)) == (65, 105)  # as in the community answer
    corners = [final(50, 65), final(50, 85), final(70, 85), final(70, 105)]
    assert [round(c[1], 3) for c in corners] == [2.579, 2.758, 2.932, 2.872]  # as in the community answer
    # part (c): the mean of points of the unit circle lies inside it
    rng = random.Random(9)
    thetas = [rng.gauss(math.pi / 2, math.radians(10)) for _ in range(20000)]
    mean = (sum(map(math.cos, thetas)) / len(thetas), sum(map(math.sin, thetas)) / len(thetas))
    assert math.hypot(*mean) < 0.99
