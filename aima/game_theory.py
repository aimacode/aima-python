"""Multiagent decision making: game theory and social choice (Chapter 18)."""

from collections import Counter, defaultdict
from itertools import combinations, permutations
from math import factorial

import numpy as np
from scipy.optimize import linprog


def dominates(payoff, s, t, strongly=True):
    """
    [Section 18.2]
    True if, for the player whose payoff matrix is 'payoff' (rows = that player's
    own strategies, columns = the opponents' joint strategies), strategy s
    dominates strategy t. Strong domination requires s to be strictly better than
    t against every opponent strategy; weak domination requires s to be no worse
    everywhere and strictly better in at least one column.
    """
    payoff = np.asarray(payoff, dtype=float)
    if strongly:
        return bool(np.all(payoff[s] > payoff[t]))
    return bool(np.all(payoff[s] >= payoff[t]) and np.any(payoff[s] > payoff[t]))


def dominant_strategy(payoff, strongly=True):
    """
    [Section 18.2]
    Return the strategy (row index) that dominates all of the player's other
    strategies, or None if the player has no such dominant strategy. To analyze
    the column player of a game, pass the transpose of their payoff matrix so
    that their strategies become the rows.
    """
    payoff = np.asarray(payoff, dtype=float)
    for s in range(payoff.shape[0]):
        if all(dominates(payoff, s, t, strongly) for t in range(payoff.shape[0]) if t != s):
            return s
    return None


def iterated_dominance(payoff1, payoff2, strongly=True):
    """
    [Section 18.2]
    Iterated elimination of dominated strategies: since a rational player never
    plays a dominated strategy, we can repeatedly delete, for either player, any
    strategy that is dominated among the strategies still in play, until none
    remains. 'payoff1'/'payoff2' are the row and column player's payoff matrices.
    Returns the surviving (rows, cols) strategy indices of the original game.
    """
    A, B = np.asarray(payoff1, dtype=float), np.asarray(payoff2, dtype=float)
    rows, cols = list(range(A.shape[0])), list(range(A.shape[1]))

    def find_dominated(payoff, own, opponent):
        """A strategy in 'own' that is dominated against the surviving 'opponent' strategies."""
        for s in own:
            for t in own:
                if s != t:
                    better, worse = payoff[t][opponent], payoff[s][opponent]
                    if (np.all(better > worse) if strongly else
                            np.all(better >= worse) and np.any(better > worse)):
                        return s
        return None

    eliminated = True
    while eliminated:
        # the row player's payoff is A[row][col]; the column player's is B.T[col][row]
        row = find_dominated(A, rows, cols)
        if row is not None:
            rows.remove(row)
        col = find_dominated(B.T, cols, rows)
        if col is not None:
            cols.remove(col)
        eliminated = row is not None or col is not None

    return rows, cols


def pure_nash_equilibria(payoff1, payoff2):
    """
    [Section 18.2]
    All pure-strategy Nash equilibria of a two-player game, given the payoff
    matrices payoff1[i][j] and payoff2[i][j] for the row and column player when
    the row player plays i and the column player plays j. A profile (i, j) is a
    Nash equilibrium when each player is playing a best response to the other, so
    neither can gain by deviating unilaterally. Returns a list of (i, j) profiles
    (possibly empty, e.g. for matching pennies).
    """
    payoff1, payoff2 = np.asarray(payoff1, dtype=float), np.asarray(payoff2, dtype=float)
    m, n = payoff1.shape
    return [(i, j) for i in range(m) for j in range(n)
            # row player best-responds within column j and column player within row i
            if payoff1[i, j] >= payoff1[:, j].max() and payoff2[i, j] >= payoff2[i, :].max()]


def mixed_nash_equilibria(payoff1, payoff2, tol=1e-9):
    """
    [Section 18.2]
    The Nash equilibria, in mixed strategies, of a two-player general-sum game with
    the payoff matrices payoff1[i][j] and payoff2[i][j] of the row and the column
    player, by support enumeration. For each pair of supports I and J of the same
    size k, the column strategy y on J must make the row player indifferent among
    the rows of I (sum_j payoff1[i][j] y_j = u for i in I) and the row strategy x on
    I must make the column player indifferent among the columns of J; the solution
    of these linear systems is an equilibrium if x and y are positive on I and J and
    no row (column) outside I (J) pays more than u (than w). Every equilibrium of a
    nondegenerate game, where a strategy with support of size k has at most k pure
    best responses, has supports of the same size, and so is found; in a degenerate
    game the equilibria are found only at the extreme points of the sets where
    they lie. Returns a list of (x, y) pairs of arrays, the pure equilibria included.
    """
    payoff1, payoff2 = np.asarray(payoff1, dtype=float), np.asarray(payoff2, dtype=float)
    m, n = payoff1.shape
    equilibria = []

    def indifferent(payoff, rows, cols):
        # the mix over cols that makes the player of payoff indifferent among rows
        k = len(rows)
        A = np.zeros((k + 1, k + 1))
        A[:k, :k], A[:k, k], A[k, :k] = payoff[np.ix_(rows, cols)], -1, 1
        try:
            solution = np.linalg.solve(A, np.append(np.zeros(k), 1))
        except np.linalg.LinAlgError:
            return None, None
        return solution[:k], solution[k]

    for k in range(1, min(m, n) + 1):
        for I in combinations(range(m), k):
            for J in combinations(range(n), k):
                y_J, u = indifferent(payoff1, list(I), list(J))
                x_I, w = indifferent(payoff2.T, list(J), list(I))
                if y_J is None or x_I is None or min(y_J.min(), x_I.min()) <= tol:
                    continue
                x, y = np.zeros(m), np.zeros(n)
                x[list(I)], y[list(J)] = x_I, y_J
                # no pure strategy outside the supports is a better response
                if (payoff1 @ y).max() <= u + tol and (x @ payoff2).max() <= w + tol:
                    equilibria.append((x, y))
    return equilibria


def solve_zero_sum_game(payoff):
    """
    [Section 18.2]
    Solve a two-player zero-sum game by linear programming. 'payoff' is the payoff
    to the row (maximizing) player; the column (minimizing) player receives its
    negation. By von Neumann's minimax theorem the game has a value v and optimal
    mixed strategies x, y such that x maximizes the row player's guaranteed payoff
    (for every column j, sum_i x_i payoff[i][j] >= v) and y minimizes the column
    player's guaranteed loss. Returns (value, row_strategy, col_strategy).
    """
    payoff = np.asarray(payoff, dtype=float)
    m, n = payoff.shape

    # row player: maximize v s.t. for every column j, sum_i x_i payoff[i][j] >= v;
    # variables are [x_1, ..., x_m, v], and linprog minimizes, so we minimize -v
    res = linprog(c=np.append(np.zeros(m), -1),
                  A_ub=np.column_stack([-payoff.T, np.ones(n)]), b_ub=np.zeros(n),
                  A_eq=np.append(np.ones(m), 0).reshape(1, -1), b_eq=[1],
                  bounds=[(0, None)] * m + [(None, None)])
    value, row_strategy = res.x[m], res.x[:m]

    # column player: minimize w s.t. for every row i, sum_j payoff[i][j] y_j <= w
    res = linprog(c=np.append(np.zeros(n), 1),
                  A_ub=np.column_stack([payoff, -np.ones(m)]), b_ub=np.zeros(m),
                  A_eq=np.append(np.ones(n), 0).reshape(1, -1), b_eq=[1],
                  bounds=[(0, None)] * n + [(None, None)])
    col_strategy = res.x[:n]

    return value, row_strategy, col_strategy


# ______________________________________________________________________________
# 18.3 Cooperative Game Theory


def shapley_value(players, characteristic_function):
    """
    [Section 18.3]
    The Shapley value of a cooperative game (players, v): a fair division of the
    grand coalition's value v(N) that pays each player the average, over all n!
    orderings of the players, of the marginal contribution
    mc_i(C) = v(C and {i}) - v(C) they make to the players preceding them. The
    'characteristic_function' is a callable mapping a frozenset of players to its
    value. Returns a dict mapping each player to their Shapley value.
    """
    players = list(players)
    phi = {i: 0.0 for i in players}
    for order in permutations(players):
        preceding = set()
        for i in order:
            phi[i] += (characteristic_function(frozenset(preceding | {i}))
                       - characteristic_function(frozenset(preceding)))
            preceding.add(i)
    return {i: phi[i] / factorial(len(players)) for i in players}


def is_in_core(players, characteristic_function, payoff):
    """
    [Section 18.3]
    True if 'payoff' (a dict mapping each player to their share) lies in the core
    of the cooperative game (players, v): it must distribute exactly the grand
    coalition's value (sum of shares = v(N)) and be immune to defection, i.e. for
    every coalition C the players in C receive at least v(C) (otherwise C would be
    better off on its own). An empty core means the grand coalition cannot form.
    """
    players, v = list(players), characteristic_function
    # efficiency: the grand coalition's value is fully distributed
    if not np.isclose(sum(payoff[i] for i in players), v(frozenset(players))):
        return False
    # no coalition can object: x(C) >= v(C) for every coalition C
    return all(sum(payoff[i] for i in coalition) >= v(frozenset(coalition)) - 1e-9
               for size in range(1, len(players)) for coalition in combinations(players, size))


def core_point(players, characteristic_function):
    """
    [Section 18.3]
    A payoff vector in the core of the cooperative game (players, v), as a dict from
    each player to its share, or None if the core is empty. The linear program
    minimizes sum_i x_i subject to x(C) >= v(C) for every nonempty coalition C, the
    grand coalition N included: the core is nonempty if and only if the minimum is
    v(N), and then every optimal x is in the core.
    """
    players, v = list(players), characteristic_function
    coalitions = [c for size in range(1, len(players) + 1) for c in combinations(players, size)]
    # linprog wants A_ub x <= b_ub, so x(C) >= v(C) becomes -x(C) <= -v(C)
    A = [[-1 if i in c else 0 for i in players] for c in coalitions]
    res = linprog(c=np.ones(len(players)), A_ub=A, b_ub=[-v(frozenset(c)) for c in coalitions],
                  bounds=[(None, None)] * len(players))
    if res.status != 0 or res.fun > v(frozenset(players)) + 1e-9 * max(1, abs(res.fun)):
        return None
    return {i: float(x) + 0.0 for i, x in zip(players, res.x)}


def is_core_empty(players, characteristic_function):
    """
    [Section 18.3]
    True if the core of the cooperative game (players, v) is empty, i.e., if every
    division of v(N) leaves some coalition that would be better off on its own.
    """
    return core_point(players, characteristic_function) is None


# ______________________________________________________________________________
# Extensive-form games


def backward_induction(tree, history=()):
    """
    [Section 18.2.4]
    Solve a finite extensive-form game of perfect information by backward induction.
    A leaf of tree is a tuple of payoffs, one per player (the players being numbered
    from 0); a decision node is a pair (player, {action: subtree}), where player
    chooses the action. At each node the player picks the action whose subtree gives
    it the largest payoff (the first such action, on ties), so the choices make up a
    subgame-perfect equilibrium. Returns (payoffs, strategy), the payoffs of the
    equilibrium and the strategy as a dict from the history of a decision node (the
    tuple of the actions that lead to it from the root) to the action chosen there;
    the equilibrium path is the sequence of the actions chosen from the root on.
    """
    player, moves = tree if len(tree) == 2 and isinstance(tree[1], dict) else (None, None)
    if moves is None:
        return tuple(tree), {}
    strategy, best = {}, None
    for action, subtree in moves.items():
        payoffs, substrategy = backward_induction(subtree, history + (action,))
        strategy.update(substrategy)
        if best is None or payoffs[player] > best[1][player]:
            best = (action, payoffs)
    strategy[history] = best[0]
    return best[1], strategy


# ______________________________________________________________________________
# 18.4 Making Collective Decisions


def plurality_winner(preferences):
    """
    [Section 18.4]
    Winner under plurality voting: the candidate ranked first by the most voters.
    'preferences' is a list of ballots, each a list of candidates ordered from
    most to least preferred. With no ballot nobody is elected (None); a tie goes
    to the tied candidate that first appears at the top of a ballot.
    """
    first_choices = Counter(ballot[0] for ballot in preferences)
    return max(first_choices, key=first_choices.get, default=None)


def borda_winner(preferences):
    """
    [Section 18.4]
    Winner under the Borda count: with k candidates each voter awards k points to
    their top choice, k-1 to the next, down to 1 for the last; the candidate with
    the highest total score wins. With no ballot nobody is elected (None); a tie goes
    to the tied candidate that appears first in the ballots.
    """
    scores = defaultdict(int)
    for ballot in preferences:
        for rank, candidate in enumerate(ballot):
            scores[candidate] += len(ballot) - rank
    return max(scores, key=scores.get, default=None)


def condorcet_winner(preferences):
    """
    [Section 18.4]
    The Condorcet winner: the candidate that beats every other candidate in a
    pairwise majority comparison. Returns None when no such candidate exists
    (Condorcet's paradox), in which case majority preference is cyclic, and also
    with no ballot at all.
    """
    if not preferences:
        return None
    candidates = list(preferences[0])

    def beats(a, b):  # a majority of voters rank a above b
        votes = sum(ballot.index(a) < ballot.index(b) for ballot in preferences)
        return votes > len(preferences) / 2

    return next((a for a in candidates if all(a == b or beats(a, b) for b in candidates)), None)


def vickrey_auction(bids, reserve=0):
    """
    [Section 18.4]
    Sealed-bid second-price (Vickrey) auction: 'bids' maps each bidder to their
    bid, a bid below the 'reserve' price of the seller is not taken, and the
    highest bidder wins and pays the second highest bid, but never less than the
    reserve; so a single bidder pays the reserve price, 0 by default. Because the
    price does not depend on the winner's own bid, bidding one's true value is a
    dominant strategy (the mechanism is truth-revealing). Returns the (winner,
    price) pair; with no bid left there is no sale, i.e., (None, None), and
    between equal highest bids the first bidder wins, and pays that same bid.
    """
    valid = {bidder: bid for bidder, bid in bids.items() if bid >= reserve}
    if not valid:
        return None, None
    ranked = sorted(valid.values(), reverse=True)
    winner = max(valid, key=valid.get)
    price = max(reserve, ranked[1]) if len(ranked) > 1 else reserve
    return winner, price


def contract_net(tasks, agents, bid, select=min):
    """
    [Section 18.4.1]
    The contract net protocol for task allocation. For each task the manager
    broadcasts a task announcement; every agent submits a bid through the callable
    bid(agent, task), which returns a numeric bid or None when the agent cannot or
    will not perform the task. The manager then awards the task to the agent with
    the best bid ('select' = min for costs, max for values). Returns a dict mapping
    each task to an (agent, bid) award, or to None if nobody bid.
    """
    allocation = {}
    for task in tasks:
        bids = {agent: bid(agent, task) for agent in agents}
        bids = {agent: b for agent, b in bids.items() if b is not None}
        allocation[task] = (select(bids, key=bids.get), select(bids.values())) if bids else None
    return allocation


def alternating_offers_bargaining(discount_a, discount_b):
    """
    [Section 18.4.4]
    Rubinstein's alternating-offers bargaining over how to split a pie of size 1
    between two impatient agents with discount factors discount_a and discount_b
    in [0, 1). In the unique subgame-perfect equilibrium the agent who makes the
    first offer (A) keeps a share (1 - discount_b) / (1 - discount_a * discount_b)
    and B receives the rest; the more patient an agent is (larger discount factor)
    the larger the share it secures. Returns the (share_a, share_b) pair.
    """
    share_a = (1 - discount_b) / (1 - discount_a * discount_b)
    return share_a, 1 - share_a
