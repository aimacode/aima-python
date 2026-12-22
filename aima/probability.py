"""Probability models (Chapter 13-15)"""

import copy
import itertools
import math
import random
import re
from collections import defaultdict
from functools import reduce

from aima.agents import Agent
from aima.logic import OneCNFWumpusAgent, pit, wumpus_models
from aima.utils import *


def DTAgentProgram(belief_state):
    """
    [Figure 13.1]
    A decision-theoretic agent.
    """

    def program(percept):
        belief_state.observe(program.action, percept)
        program.action = max(belief_state.actions(), key=belief_state.expected_outcome_utility)
        return program.action

    program.action = None
    return program


# ______________________________________________________________________________


class ProbDist:
    """A discrete probability distribution. You name the random variable
    in the constructor, then assign and query probability of values.
    >>> P = ProbDist('Flip'); P['H'], P['T'] = 0.25, 0.75; P['H']
    0.25
    >>> P = ProbDist('X', {'lo': 125, 'med': 375, 'hi': 500})
    >>> P['lo'], P['med'], P['hi']
    (0.125, 0.375, 0.5)
    """

    def __init__(self, var_name='?', freq=None):
        """If freq is given, it is a dictionary of values - frequency pairs,
        then ProbDist is normalized."""
        self.prob = {}
        self.var_name = var_name
        self.values = []
        if freq:
            for (v, p) in freq.items():
                self[v] = p
            self.normalize()

    def __getitem__(self, val):
        """Given a value, return P(value)."""
        try:
            return self.prob[val]
        except KeyError:
            return 0

    def __setitem__(self, val, p):
        """Set P(val) = p."""
        if val not in self.values:
            self.values.append(val)
        self.prob[val] = p

    def normalize(self):
        """Make sure the probabilities of all values sum to 1.
        Returns the normalized distribution.
        Raises a ValueError if the sum of the values is 0, since then there
        is no distribution to normalize to."""
        total = sum(self.prob.values())
        if total == 0:
            raise ValueError('ProbDist.normalize: the probabilities sum to 0, '
                             'so they cannot be normalized')
        # divide even when the total is close to 1, or the error builds up over
        # repeated updates (np.isclose would accept totals off by 1e-5)
        if total != 1:
            for val in self.prob:
                self.prob[val] /= total
        return self

    def show_approx(self, numfmt='{:.3g}'):
        """Show the probabilities rounded and sorted by key, for the
        sake of portable doctests."""
        return ', '.join([('{}: ' + numfmt).format(v, p) for (v, p) in sorted(self.prob.items())])

    def __repr__(self):
        return "P({})".format(self.var_name)


class JointProbDist(ProbDist):
    """A discrete probability distribute over a set of variables.
    >>> P = JointProbDist(['X', 'Y']); P[1, 1] = 0.25
    >>> P[1, 1]
    0.25
    >>> P[dict(X=0, Y=1)] = 0.5
    >>> P[dict(X=0, Y=1)]
    0.5"""

    def __init__(self, variables):
        self.prob = {}
        self.variables = variables
        self.vals = defaultdict(list)

    def __getitem__(self, values):
        """Given a tuple or dict of values, return P(values)."""
        values = event_values(values, self.variables)
        return ProbDist.__getitem__(self, values)

    def __setitem__(self, values, p):
        """Set P(values) = p. Values can be a tuple or a dict; it must
        have a value for each of the variables in the joint. Also keep track
        of the values we have seen so far for each variable."""
        values = event_values(values, self.variables)
        self.prob[values] = p
        for var, val in zip(self.variables, values):
            if val not in self.vals[var]:
                self.vals[var].append(val)

    def values(self, var):
        """Return the set of possible values for a variable."""
        return self.vals[var]

    def __repr__(self):
        return "P({})".format(self.variables)


def event_values(event, variables):
    """Return a tuple of the values of variables in event.
    >>> event_values ({'A': 10, 'B': 9, 'C': 8}, ['C', 'A'])
    (8, 10)
    >>> event_values ((1, 2), ['C', 'A'])
    (1, 2)
    """
    if isinstance(event, tuple) and len(event) == len(variables):
        return event
    else:
        return tuple([event[var] for var in variables])


# ______________________________________________________________________________


def enumerate_joint_ask(X, e, P):
    """
    [Section 13.3]
    Return a probability distribution over the values of the variable X,
    given the {var:val} observations e, in the JointProbDist P.
    >>> P = JointProbDist(['X', 'Y'])
    >>> P[0,0] = 0.25; P[0,1] = 0.5; P[1,1] = P[2,1] = 0.125
    >>> enumerate_joint_ask('X', dict(Y=1), P).show_approx()
    '0: 0.667, 1: 0.167, 2: 0.167'

    If X is itself observed in e, the evidence extended with any other value of X
    is contradictory, so all the probability goes to the observed value.
    """
    Q = ProbDist(X)  # probability distribution for X, initially empty
    Y = [v for v in P.variables if v != X and v not in e]  # hidden variables.
    for xi in P.values(X):
        Q[xi] = 0 if X in e and e[X] != xi else enumerate_joint(Y, extend(e, X, xi), P)
    return Q.normalize()


def enumerate_joint(variables, e, P):
    """Return the sum of those entries in P consistent with e,
    provided variables is P's remaining variables (the ones not in e)."""
    if not variables:
        return P[e]
    Y, rest = variables[0], variables[1:]
    return sum([enumerate_joint(rest, extend(e, Y, y), P) for y in P.values(Y)])


# ______________________________________________________________________________
# Independence


def is_independent(variables, P, tol=1e-9):
    """
    Return whether a list of variables are independent given their distribution P
    P is an instance of JoinProbDist. Two probabilities are taken as equal when they
    differ by at most tol, since a product such as 0.8 * 0.75 is not exactly 0.6 in
    floating point; with tol=0 the comparison is exact (e.g., on Fractions).
    >>> P = JointProbDist(['X', 'Y'])
    >>> P[0,0] = 0.25; P[0,1] = 0.5; P[1,1] = P[1,0] = 0.125
    >>> is_independent(['X', 'Y'], P)
    False
    """
    for var in variables:
        event_vars = variables[:]
        event_vars.remove(var)
        event = {}
        distribution = enumerate_joint_ask(var, event, P)
        events = gen_possible_events(event_vars, P)
        for e in events:
            conditional_distr = enumerate_joint_ask(var, e, P)
            if any(abs(conditional_distr[x] - distribution[x]) > tol for x in P.values(var)):
                return False
    return True


def gen_possible_events(vars, P):
    """Generate all possible events of a collection of vars according to distribution of P"""
    events = []

    def backtrack(vars, P, temp):
        if not vars:
            events.append(temp)
            return
        var = vars[0]
        for val in P.values(var):
            temp[var] = val
            backtrack([v for v in vars if v != var], P, copy.copy(temp))

    backtrack(vars, P, {})
    return events


# ______________________________________________________________________________


class BayesNet:
    """Bayesian network containing only boolean-variable nodes."""

    def __init__(self, node_specs=None):
        """Nodes must be ordered with parents before children."""
        self.nodes = []
        self.variables = []
        node_specs = node_specs or []
        for node_spec in node_specs:
            self.add(node_spec)

    def add(self, node_spec):
        """Add a node to the net. Its parents must already be in the
        net, and its variable must not."""
        node = BayesNode(*node_spec)
        assert node.variable not in self.variables
        assert all((parent in self.variables) for parent in node.parents)
        self.nodes.append(node)
        self.variables.append(node.variable)
        for parent in node.parents:
            self.variable_node(parent).children.append(node)

    def variable_node(self, var):
        """Return the node for the variable named var.
        >>> burglary.variable_node('Burglary').variable
        'Burglary'"""
        for n in self.nodes:
            if n.variable == var:
                return n
        raise Exception("No such variable: {}".format(var))

    def variable_values(self, var):
        """Return the domain of var."""
        return [True, False]

    def __repr__(self):
        return 'BayesNet({0!r})'.format(self.nodes)


class DecisionNetwork(BayesNet):
    """[Section 16.5] A decision network: a Bayesian network of chance nodes, extended
    with a decision node, whose value is the action chosen by the agent, and a utility
    node, whose utility depends on the action and on the values of its chance parents.

    ``action`` is the name of the decision node and ``actions`` its values; the chance
    nodes, given as ``node_specs`` or added later with ``add``, may have the decision
    node among their parents, and those whose parents take other values than True and
    False (a decision node with other actions, for one) are given as the
    ``(name, parents, values, cpt)`` specs of :class:`DiscreteBayesNode`. The utility
    is ``utility(action, state)``, where ``state`` maps each of ``utility_parents`` to
    its value; a subclass may override ``get_utility`` instead. ``infer(X, e, net)``
    is the exact or approximate inference algorithm (e.g., :func:`enumeration_ask`)
    that gives the posterior distribution of the chance variable X given the evidence
    e, the decision node included in e."""

    def __init__(self, action, infer, actions=(True, False), utility=None, utility_parents=(),
                 node_specs=None):
        super(DecisionNetwork, self).__init__()
        self.action = action
        self.actions = list(actions)
        self.infer = infer
        self.utility = utility
        self.utility_parents = list(utility_parents)
        for node_spec in node_specs or []:
            self.add(node_spec)

    def add(self, node_spec):
        """Add a chance node, given as a :class:`BayesNode` spec or as a 4-tuple spec
        (or an instance) of :class:`DiscreteBayesNode`; its parents must be the
        decision node or chance nodes already in the net."""
        if isinstance(node_spec, DiscreteBayesNode):
            node = node_spec
        elif len(node_spec) == 4:
            node = DiscreteBayesNode(*node_spec)
        else:
            node = BayesNode(*node_spec)
        assert node.variable not in self.variables and node.variable != self.action
        assert all(parent == self.action or parent in self.variables for parent in node.parents)
        self.nodes.append(node)
        self.variables.append(node.variable)
        for parent in node.parents:
            if parent != self.action:
                self.variable_node(parent).children.append(node)

    def variable_values(self, var):
        """Return the domain of var: the actions for the decision node, the values of
        a discrete node, True and False for a boolean one."""
        if var == self.action:
            return self.actions
        return getattr(self.variable_node(var), 'values', [True, False])

    def get_utility(self, action, state):
        """Return the utility of the action when the parents of the utility node take
        the values in state."""
        if self.utility is None:
            raise NotImplementedError
        return self.utility(action, state)

    def posterior(self, variables, evidence):
        """Yield each assignment of values to variables with its posterior probability
        given evidence, computed by the chain rule P(x1, ..., xk | e) =
        P(x1 | e) P(x2 | e, x1) ... P(xk | e, x1, ..., x(k-1)), each factor by infer."""
        if not variables:
            yield {}, 1.0
            return
        X, rest = variables[0], variables[1:]
        if X in evidence:
            dist = {evidence[X]: 1.0}
        else:
            dist = self.infer(X, evidence, self).prob
        for x, p in dist.items():
            if p > 0:
                for state, q in self.posterior(rest, extend(evidence, X, x)):
                    yield extend(state, X, x), p * q

    def get_expected_utility(self, action, evidence=None):
        """Return the expected utility EU(a | e) of [Section 16.5.2]: the decision node
        is set to the action, as evidence, the posterior distribution of the parents of
        the utility node is computed by inference, and the utility is averaged over it."""
        e = extend(evidence or {}, self.action, action)
        return sum(p * self.get_utility(action, state) for state, p in self.posterior(self.utility_parents, e))

    def best_action(self, evidence=None):
        """Return the action of maximum expected utility given the evidence (the first
        one, in the order of actions, in a tie)."""
        return max(self.actions, key=lambda a: self.get_expected_utility(a, evidence))

    def meu(self, evidence=None):
        """Return the maximum expected utility MEU(e) of the actions given the evidence."""
        return max(self.get_expected_utility(a, evidence) for a in self.actions)


class InformationGatheringAgent(Agent):
    """
    [Figure 16.9]
    A simple information gathering agent. The agent works by repeatedly selecting
    the observation with the highest information value, until the cost of the next
    observation is greater than its expected benefit."""

    def __init__(self, decnet, infer, initial_evidence=None):
        """decnet: a decision network
        infer: the preferred method to carry out inference on the given decision network
        initial_evidence: initial evidence, a dict from variables to their values"""
        self.decnet = decnet
        self.infer = infer
        self.observation = dict(initial_evidence or {})
        self.variables = self.decnet.nodes

    def integrate_percept(self, percept):
        """Integrate the given percept into the evidence, and return the new evidence
        (a dict from variables to their values)"""
        raise NotImplementedError

    def execute(self, percept):
        """Execute the information gathering algorithm; without variables to observe
        there is no request to make, and the agent takes the best action."""
        self.observation = self.integrate_percept(percept)
        if not self.variables:
            return self.decnet.best_action(self.observation)
        vpis = self.vpi_cost_ratio(self.variables)
        j = max(range(len(vpis)), key=vpis.__getitem__)
        variable = self.variables[j]

        if self.vpi(variable) > self.cost(variable):
            return self.request(variable)

        return self.decnet.best_action(self.observation)

    def request(self, variable):
        """Return the value of the given random variable as the next percept"""
        raise NotImplementedError

    def cost(self, var):
        """Return the cost of obtaining evidence through tests, consultants or questions"""
        raise NotImplementedError

    def vpi_cost_ratio(self, variables):
        """Return the VPI to cost ratio for the given variables"""
        v_by_c = []
        for var in variables:
            v_by_c.append(self.vpi(var) / self.cost(var))
        return v_by_c

    def vpi(self, variable):
        """Return the value of perfect information of the node variable given the
        current evidence e, as in [Section 16.6.2]::

            VPI_e(E) = sum_k P(E = e_k | e) MEU(e, E = e_k) - MEU(e);

        it is 0 if the variable has been observed already."""
        name = variable.variable
        if name in self.observation:
            return 0.0
        prob_dist = self.infer(name, self.observation, self.decnet).prob
        value = sum(p * self.decnet.meu(extend(self.observation, name, x)) for x, p in prob_dist.items() if p > 0)
        return value - self.decnet.meu(self.observation)


class ProbabilisticWumpusAgent(OneCNFWumpusAgent):
    """[Exercise 13.31] A hybrid wumpus agent that, when no unvisited square is provably
    safe, takes the risk with the least probability of death, computed as in Section
    13.6: the pits are independent a priori, each with probability pit_probability
    (except in [1,1]), the wumpus is equally likely in every square but [1,1], and the
    posterior of a pit sums the prior of the pit configurations of the frontier that
    agree with the breezes perceived, while that of the wumpus counts the squares that
    agree with the stenches. The logical part is that of OneCNFWumpusAgent with the extra
    symbols, i.e., everything the percepts entail."""

    def __init__(self, dimrow=4, pit_probability=0.2):
        super().__init__(dimrow, extra_symbols=True)
        self.pit_probability = pit_probability

    def danger(self):
        """P(pit or wumpus) for every square, given the percepts."""
        pits, models, wumpus_squares = wumpus_models(self.dimrow, self.belief)
        p = self.pit_probability
        weights = [math.prod(p if v else 1 - p for v in m) for m in models]
        result = {}
        for square in self.squares():
            if square in pits:
                i = pits.index(square)
                p_pit = sum(w for w, m in zip(weights, models) if m[i]) / sum(weights)
            else:
                p_pit = {True: 1.0, False: 0.0}.get(self.belief.get(pit(*square)), p)
            p_wumpus = 1 / len(wumpus_squares) if square in wumpus_squares else 0.0
            result[square] = 1 - (1 - p_pit) * (1 - p_wumpus)
        return result

    def choose_risk(self, candidates):
        danger = self.danger()
        return min(candidates, key=lambda square: danger[square])


class BayesNode:
    """A conditional probability distribution for a boolean variable,
    P(X | parents). Part of a BayesNet."""

    def __init__(self, X, parents, cpt):
        """X is a variable name, and parents a sequence of variable
        names or a space-separated string. cpt, the conditional
        probability table, takes one of these forms:

        * A number, the unconditional probability P(X=true). You can
          use this form when there are no parents.

        * A dict {v: p, ...}, the conditional probability distribution
          P(X=true | parent=v) = p. When there's just one parent.

        * A dict {(v1, v2, ...): p, ...}, the distribution P(X=true |
          parent1=v1, parent2=v2, ...) = p. Each key must have as many
          values as there are parents. You can use this form always;
          the first two are just conveniences.

        In all cases the probability of X being false is left implicit,
        since it follows from P(X=true).

        >>> X = BayesNode('X', '', 0.2)
        >>> Y = BayesNode('Y', 'P', {T: 0.2, F: 0.7})
        >>> Z = BayesNode('Z', 'P Q',
        ...    {(T, T): 0.2, (T, F): 0.3, (F, T): 0.5, (F, F): 0.7})
        """
        if isinstance(parents, str):
            parents = parents.split()

        # We store the table always in the third form above.
        if isinstance(cpt, (float, int)):  # no parents, 0-tuple
            cpt = {(): cpt}
        elif isinstance(cpt, dict):
            # one parent, 1-tuple
            if cpt and isinstance(list(cpt.keys())[0], bool):
                cpt = {(v,): p for v, p in cpt.items()}

        assert isinstance(cpt, dict)
        for vs, p in cpt.items():
            assert isinstance(vs, tuple) and len(vs) == len(parents)
            assert all(isinstance(v, bool) for v in vs)
            assert 0 <= p <= 1

        self.variable = X
        self.parents = parents
        self.cpt = cpt
        self.children = []

    def p(self, value, event):
        """Return the conditional probability
        P(X=value | parents=parent_values), where parent_values
        are the values of parents in event. (event must assign each
        parent a value.)
        >>> bn = BayesNode('X', 'Burglary', {T: 0.2, F: 0.625})
        >>> bn.p(False, {'Burglary': False, 'Earthquake': True})
        0.375"""
        assert isinstance(value, bool)
        ptrue = self.cpt[event_values(event, self.parents)]
        return ptrue if value else 1 - ptrue

    def sample(self, event):
        """Sample from the distribution for this variable conditioned
        on event's values for parent_variables. That is, return True/False
        at random according with the conditional probability given the
        parents."""
        return probability(self.p(True, event))

    def __repr__(self):
        return repr((self.variable, ' '.join(self.parents)))


class DiscreteBayesNode:
    """A node of a discrete Bayesian network whose variable may take more than two
    values (unlike :class:`BayesNode`, which is boolean).

    ``values`` is the variable's domain. ``cpt`` maps each tuple of parent values
    (ordered as in ``parents``) to the probabilities over ``values`` -- either a
    sequence in domain order or a ``{value: prob}`` dict. A root node uses the
    empty tuple ``()`` as its only key.
    """

    def __init__(self, X, parents, values, cpt):
        if isinstance(parents, str):
            parents = parents.split()
        self.variable = X
        self.parents = parents
        self.values = list(values)
        self.cpt = {}
        for key, dist in cpt.items():
            key = key if isinstance(key, tuple) else (key,)
            assert len(key) == len(self.parents)
            self.cpt[key] = dist if isinstance(dist, dict) else dict(zip(self.values, dist))
        self.children = []

    def p(self, value, event):
        """Return P(X = ``value`` | parents = their values in ``event``)."""
        return self.cpt[tuple(event[parent] for parent in self.parents)][value]

    def __repr__(self):
        return repr((self.variable, ' '.join(self.parents)))


class DiscreteBayesNet:
    """A Bayesian network of :class:`DiscreteBayesNode`\\ s (variables with arbitrary
    finite domains). Exact inference works through the generic
    :func:`enumeration_ask` / :func:`elimination_ask`, which rely only on
    ``node.p`` and ``variable_values`` and so work unchanged for multi-valued nodes.
    """

    def __init__(self, node_specs=None):
        self.nodes = []
        self.variables = []
        for spec in node_specs or []:
            self.add(spec)

    def add(self, node_spec):
        """Add a ``DiscreteBayesNode`` (or a ``(name, parents, values, cpt)`` spec);
        its parents must already be in the net and its variable must not."""
        node = node_spec if isinstance(node_spec, DiscreteBayesNode) else DiscreteBayesNode(*node_spec)
        assert node.variable not in self.variables
        assert all(parent in self.variables for parent in node.parents)
        self.nodes.append(node)
        self.variables.append(node.variable)
        for parent in node.parents:
            self.variable_node(parent).children.append(node)

    def variable_node(self, var):
        for n in self.nodes:
            if n.variable == var:
                return n
        raise Exception("No such variable: {}".format(var))

    def variable_values(self, var):
        """Return the domain of var."""
        return self.variable_node(var).values

    def __repr__(self):
        return 'DiscreteBayesNet({0!r})'.format(self.nodes)


def read_bif(source):
    """Parse a Bayesian network in BIF (Bayesian Interchange Format) into a
    :class:`DiscreteBayesNet`. ``source`` is the BIF text or an open file object.

    BIF is the format used by the Bayesian Network Repository
    (https://www.bnlearn.com/bnrepository/), so this lets aima load standard
    multi-valued networks such as the car-insurance ("Insurance") model.
    """
    text = source.read() if hasattr(source, 'read') else source

    # variable NAME { type discrete [ k ] { v1, v2, ... }; }
    domains = {name: [v.strip() for v in vals.split(',') if v.strip()]
               for name, vals in re.findall(r'variable\s+(\w+)\s*\{[^}]*?\{([^}]*)\}', text)}

    # probability ( VAR [ | P1, P2, ... ] ) { table ... ;  |  (pv, ...) p, ... ; }
    specs = {}
    for header, body in re.findall(r'probability\s*\(\s*([^)]*?)\s*\)\s*\{(.*?)\}', text, re.S):
        if '|' in header:
            var, parent_str = header.split('|')
            var, parents = var.strip(), [p.strip() for p in parent_str.split(',') if p.strip()]
        else:
            var, parents = header.strip(), []
        cpt = {}
        table = re.search(r'table\s+([^;]+);', body)
        if table:
            cpt[()] = [float(x) for x in table.group(1).split(',')]
        else:
            for key, probs in re.findall(r'\(([^)]*)\)\s*([^;]+);', body):
                cpt[tuple(v.strip() for v in key.split(',') if v.strip())] = \
                    [float(x) for x in probs.split(',')]
        if var not in domains or any(parent not in domains for parent in parents):
            raise ValueError('BIF probability block for an undeclared variable: {}'.format(header))
        specs[var] = (parents, domains[var], cpt)

    # add nodes parents-before-children (the BIF order need not be topological)
    net, added = DiscreteBayesNet(), set()

    def add_node(name):
        if name in added:
            return
        parents, values, cpt = specs[name]
        for parent in parents:
            add_node(parent)
        net.add(DiscreteBayesNode(name, parents, values, cpt))
        added.add(name)

    for name in specs:
        add_node(name)
    return net


def insurance():
    """Return the car-insurance ("Insurance") Bayesian network as a
    :class:`DiscreteBayesNet`, loaded from ``aima-data/insurance.bif``.

    This is the 27-variable discrete model of Binder, Koller, Russell & Kanazawa
    (1997) referenced by the AIMA 4e car-insurance case study (Section 16); the
    book notes the discrete conditional distributions are provided in the code
    repository, and this is them.
    """
    return read_bif(open_data('insurance.bif').read())


# Burglary example [Figure 14.2]

T, F = True, False

burglary = BayesNet([('Burglary', '', 0.001),
                     ('Earthquake', '', 0.002),
                     ('Alarm', 'Burglary Earthquake',
                      {(T, T): 0.95, (T, F): 0.94, (F, T): 0.29, (F, F): 0.001}),
                     ('JohnCalls', 'Alarm', {T: 0.90, F: 0.05}),
                     ('MaryCalls', 'Alarm', {T: 0.70, F: 0.01})])



# ______________________________________________________________________________
# Conditional independence in Bayesian networks


def _variable_set(variables):
    """A single variable name or an iterable of names, as a set."""
    return {variables} if isinstance(variables, str) else set(variables)


def markov_blanket(bn, X):
    """[Section 13.2.1] The Markov blanket of X in bn: its parents, its children and
    the other parents of its children. Given its Markov blanket, X is conditionally
    independent of every other variable of the network.
    >>> sorted(markov_blanket(burglary, 'Earthquake'))
    ['Alarm', 'Burglary']"""
    parents = {v: bn.variable_node(v).parents for v in bn.variables}
    children = [v for v in bn.variables if X in parents[v]]
    blanket = set(parents[X]) | set(children)
    for child in children:
        blanket |= set(parents[child])
    return blanket - {X}


def d_separated(bn, X, Y, Z=()):
    """[Section 13.2.1] Whether the variables X and Y of bn are d-separated by the
    variables Z (each a name or a collection of names), in which case X and Y are
    conditionally independent given Z in every distribution the network can carry.
    The search is the reachability one of Koller and Friedman (2009, Algorithm 3.1),
    a form of the Bayes ball of Shachter (1998): a trail from X is followed node by
    node, remembering whether it entered the node from a child (going up) or from a
    parent (going down). A node not in Z lets the trail through, except that a trail
    going down cannot turn up again; a node in Z blocks it, except that a trail going
    down into a node with a descendant in Z (a v-structure X -> W <- Y whose common
    effect W, or one of its descendants, is observed) turns up to the parents. X and
    Y are d-separated when no node of Y is reached.
    >>> d_separated(burglary, 'Burglary', 'Earthquake')
    True
    >>> d_separated(burglary, 'Burglary', 'Earthquake', 'JohnCalls')
    False"""
    X, Y, Z = _variable_set(X), _variable_set(Y), _variable_set(Z)
    parents = {v: bn.variable_node(v).parents for v in bn.variables}
    children = {v: [w for w in bn.variables if v in parents[w]] for v in bn.variables}
    # the nodes of Z and their ancestors: those through which a v-structure is active
    ancestors, frontier = set(), list(Z)
    while frontier:
        v = frontier.pop()
        if v not in ancestors:
            ancestors.add(v)
            frontier.extend(parents[v])
    reached, visited = set(), set()
    frontier = [(x, 'up') for x in X]
    while frontier:
        v, direction = frontier.pop()
        if (v, direction) in visited:
            continue
        visited.add((v, direction))
        if v not in Z:
            reached.add(v)
        if direction == 'up' and v not in Z:
            frontier.extend((p, 'up') for p in parents[v])
            frontier.extend((c, 'down') for c in children[v])
        elif direction == 'down':
            if v not in Z:
                frontier.extend((c, 'down') for c in children[v])
            if v in ancestors:
                frontier.extend((p, 'up') for p in parents[v])
    return not (reached & Y)


# ______________________________________________________________________________
# Bayesian nets with continuous variables


def gaussian_probability(param, event, value):
    """
    Gaussian probability of a continuous Bayesian network node on condition of
    certain event and the parameters determined by the event

    :param param: parameters determined by discrete parent events of current node
    :param event: a dict, continuous event of current node, the values are used
                  as parameters in calculating distribution
    :param value: float, the value of current continuous node
    :return: float, the calculated probability

    >>> param = {'sigma':0.5, 'b':1, 'a':{'h1':0.5, 'h2': 1.5}}
    >>> event = {'h1':0.6, 'h2': 0.3}
    >>> gaussian_probability(param, event, 1)
    0.2590351913317835
    """

    assert isinstance(event, dict)
    assert isinstance(param, dict)
    buff = 0
    for k, v in event.items():
        # buffer varianle to calculate h1*a_h1 + h2*a_h2
        buff += param['a'][k] * v
    res = 1 / (param['sigma'] * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((value - buff - param['b']) / param['sigma']) ** 2)
    return res


def logistic_probability(param, event, value):
    """
    Logistic probability of a discrete node in Bayesian network with continuous parents,
    :param param: a dict, parameters determined by discrete parents of current node
    :param event: a dict, names and values of continuous parent variables of current node
    :param value: boolean, True or False
    :return: int, probability
    """

    buff = 1
    for _, v in event.items():
        # buffer variable to calculate (value-mu)/sigma

        buff *= (v - param['mu']) / param['sigma']
    p = 1 - 1 / (1 + np.exp(-4 / np.sqrt(2 * np.pi) * buff))
    return p if value else 1 - p


class ContinuousBayesNode:
    """ A Bayesian network node with continuous distribution or with continuous distributed parents """

    def __init__(self, name, d_parents, c_parents, parameters, type):
        """
        A continuous Bayesian node has two types of parents: discrete and continuous.
        :param d_parents: str, name of discrete parents, value of which determines distribution parameters
        :param c_parents: str, name of continuous parents, value of which is used to calculate distribution
        :param parameters: a dict, parameters for distribution of current node, keys corresponds to discrete parents
        :param type: str, type of current node's value, either 'd' (discrete) or 'c'(continuous)
        """

        self.parameters = parameters
        self.type = type
        self.d_parents = d_parents.split()
        self.c_parents = c_parents.split()
        self.parents = self.d_parents + self.c_parents
        self.variable = name
        self.children = []

    def continuous_p(self, value, c_event, d_event):
        """
        Probability given the value of current node and its parents
        :param c_event: event of continuous nodes
        :param d_event: event of discrete nodes
        """
        assert isinstance(c_event, dict)
        assert isinstance(d_event, dict)

        d_event_vals = event_values(d_event, self.d_parents)
        if len(d_event_vals) == 1:
            d_event_vals = d_event_vals[0]
        param = self.parameters[d_event_vals]
        if self.type == "c":
            p = gaussian_probability(param, c_event, value)
        if self.type == "d":
            p = logistic_probability(param, c_event, value)
        return p


# ______________________________________________________________________________


def enumeration_ask(X, e, bn):
    """
    [Figure 14.9]
    Return the conditional probability distribution of variable X
    given evidence e, from BayesNet bn.
    >>> enumeration_ask('Burglary', dict(JohnCalls=T, MaryCalls=T), burglary
    ...  ).show_approx()
    'False: 0.716, True: 0.284'

    If X is itself observed in e, e extended with any other value of X is
    contradictory, so all the probability goes to the observed value."""
    Q = ProbDist(X)
    for xi in bn.variable_values(X):
        Q[xi] = 0 if X in e and e[X] != xi else enumerate_all(bn.variables, extend(e, X, xi), bn)
    return Q.normalize()


def enumerate_all(variables, e, bn):
    """Return the sum of those entries in P(variables | e{others})
    consistent with e, where P is the joint distribution represented
    by bn, and e{others} means e restricted to bn's other variables
    (the ones other than variables). Parents must precede children in variables."""
    if not variables:
        return 1.0
    Y, rest = variables[0], variables[1:]
    Ynode = bn.variable_node(Y)
    if Y in e:
        return Ynode.p(e[Y], e) * enumerate_all(rest, e, bn)
    else:
        return sum(Ynode.p(y, e) * enumerate_all(rest, extend(e, Y, y), bn)
                   for y in bn.variable_values(Y))


# ______________________________________________________________________________


def elimination_ask(X, e, bn, order=None, trace=None):
    """
    [Figure 14.11]
    Compute bn's P(X|e) by variable elimination.
    >>> elimination_ask('Burglary', dict(JohnCalls=T, MaryCalls=T), burglary
    ...  ).show_approx()
    'False: 0.716, True: 0.284'

    If X is itself observed in e, the elimination runs on the rest of the evidence
    and the values of X other than the observed one get probability 0, so that all
    the probability goes to the observed value.

    By default the hidden variables are summed out in the reverse of the order of
    bn.variables, as in the figure; order, a list of the hidden variables, gives
    another elimination order (the product, then the sum, of section 13.3.2), and
    then the factors of all the variables are made first. If trace is a list, each
    elimination appends to it the pair (var, scope), where scope is the frozenset
    of the variables of the factor that summing out var creates.
    >>> steps = []
    >>> _ = elimination_ask('Burglary', dict(JohnCalls=T, MaryCalls=T), burglary,
    ...                     order=['Earthquake', 'Alarm'], trace=steps)
    >>> [(var, sorted(scope)) for var, scope in steps]
    [('Earthquake', ['Alarm', 'Burglary']), ('Alarm', ['Burglary'])]"""
    if X in e:
        Q = elimination_ask(X, {var: val for var, val in e.items() if var != X}, bn, order, trace)
        for xi in Q.values:
            if xi != e[X]:
                Q[xi] = 0
        return Q.normalize()
    if order is None:
        factors = []
        for var in reversed(bn.variables):
            factors.append(make_factor(var, e, bn))
            if is_hidden(var, X, e):
                factors = sum_out(var, factors, bn, trace)
    else:
        hidden = [var for var in bn.variables if is_hidden(var, X, e)]
        if sorted(order) != sorted(hidden):
            raise ValueError('the order must list each hidden variable once: {}'.format(hidden))
        factors = [make_factor(var, e, bn) for var in bn.variables]
        for var in order:
            factors = sum_out(var, factors, bn, trace)
    return pointwise_product(factors, bn).normalize()


def is_hidden(var, X, e):
    """Is var a hidden variable when querying P(X|e)?"""
    return var != X and var not in e


def make_factor(var, e, bn):
    """Return the factor for var in bn's joint distribution given e.
    That is, bn's full joint distribution, projected to accord with e,
    is the pointwise product of these factors for bn's variables."""
    node = bn.variable_node(var)
    variables = [X for X in [var] + node.parents if X not in e]
    cpt = {event_values(e1, variables): node.p(e1[var], e1)
           for e1 in all_events(variables, bn, e)}
    return Factor(variables, cpt)


def pointwise_product(factors, bn):
    """Multiply a sequence of factors together into a single factor over the union of their
    variables, using the Bayes net ``bn`` to enumerate variable values."""
    return reduce(lambda f, g: f.pointwise_product(g, bn), factors)


def sum_out(var, factors, bn, trace=None):
    """Eliminate var from all factors by summing over its values. If trace is a list,
    append to it the pair (var, scope), scope being the frozenset of the variables of
    the new factor."""
    result, var_factors = [], []
    for f in factors:
        (var_factors if var in f.variables else result).append(f)
    result.append(pointwise_product(var_factors, bn).sum_out(var, bn))
    if trace is not None:
        trace.append((var, frozenset(result[-1].variables)))
    return result


class Factor:
    """A factor in a joint distribution."""

    def __init__(self, variables, cpt):
        self.variables = variables
        self.cpt = cpt

    def pointwise_product(self, other, bn):
        """Multiply two factors, combining their variables."""
        variables = list(set(self.variables) | set(other.variables))
        cpt = {event_values(e, variables): self.p(e) * other.p(e) for e in all_events(variables, bn, {})}
        return Factor(variables, cpt)

    def sum_out(self, var, bn):
        """Make a factor eliminating var by summing over its values."""
        variables = [X for X in self.variables if X != var]
        cpt = {event_values(e, variables): sum(self.p(extend(e, var, val)) for val in bn.variable_values(var))
               for e in all_events(variables, bn, {})}
        return Factor(variables, cpt)

    def normalize(self):
        """Return my probabilities; must be down to one variable."""
        assert len(self.variables) == 1
        return ProbDist(self.variables[0], {k: v for ((k,), v) in self.cpt.items()})

    def p(self, e):
        """Look up my value tabulated for e."""
        return self.cpt[event_values(e, self.variables)]


def all_events(variables, bn, e):
    """Yield every way of extending e with values for all variables."""
    if not variables:
        yield e
    else:
        X, rest = variables[0], variables[1:]
        for e1 in all_events(rest, bn, e):
            for x in bn.variable_values(X):
                yield extend(e1, X, x)


# ______________________________________________________________________________

# [Figure 14.12a]: sprinkler network


sprinkler = BayesNet([('Cloudy', '', 0.5),
                      ('Sprinkler', 'Cloudy', {T: 0.10, F: 0.50}),
                      ('Rain', 'Cloudy', {T: 0.80, F: 0.20}),
                      ('WetGrass', 'Sprinkler Rain',
                       {(T, T): 0.99, (T, F): 0.90, (F, T): 0.90, (F, F): 0.00})])


# ______________________________________________________________________________


def prior_sample(bn):
    """
    [Figure 14.13]
    Randomly sample from bn's full joint distribution.
    The result is a {variable: value} dict.
    """
    event = {}
    for node in bn.nodes:
        event[node.variable] = node.sample(event)
    return event


# _________________________________________________________________________


def rejection_sampling(X, e, bn, N=10000):
    """
    [Figure 14.14]
    Estimate the probability distribution of variable X given
    evidence e in BayesNet bn, using N samples.
    Figure 14.14 ends with NORMALIZE(N), which is undefined when all the N
    samples are rejected, i.e., inconsistent with e (always the case when
    P(e) = 0): then a ValueError is raised that says so.
    >>> random.seed(47)
    >>> rejection_sampling('Burglary', dict(JohnCalls=T, MaryCalls=T),
    ...   burglary, 10000).show_approx()
    'False: 0.7, True: 0.3'
    """
    counts = {x: 0 for x in bn.variable_values(X)}  # bold N in [Figure 14.14]
    for j in range(N):
        sample = prior_sample(bn)  # boldface x in [Figure 14.14]
        if consistent_with(sample, e):
            counts[sample[X]] += 1
    if not any(counts.values()):
        raise ValueError('rejection_sampling: all the {} samples are inconsistent with the '
                         'evidence {}, whose probability may be 0'.format(N, e))
    return ProbDist(X, counts)


def consistent_with(event, evidence):
    """Is event consistent with the given evidence?"""
    return all(evidence.get(k, v) == v for k, v in event.items())


# _________________________________________________________________________


def likelihood_weighting(X, e, bn, N=10000):
    """
    [Figure 14.15]
    Estimate the probability distribution of variable X given
    evidence e in BayesNet bn. Figure 14.15 ends with NORMALIZE(W), which is
    undefined when every sample has weight 0 (always the case when P(e) = 0):
    then a ValueError is raised that says so.
    >>> random.seed(1017)
    >>> likelihood_weighting('Burglary', dict(JohnCalls=T, MaryCalls=T),
    ...   burglary, 10000).show_approx()
    'False: 0.702, True: 0.298'
    """
    W = {x: 0 for x in bn.variable_values(X)}
    for j in range(N):
        sample, weight = weighted_sample(bn, e)  # boldface x, w in [Figure 14.15]
        W[sample[X]] += weight
    if not any(W.values()):
        raise ValueError('likelihood_weighting: all the {} samples have weight 0 given the '
                         'evidence {}, whose probability may be 0'.format(N, e))
    return ProbDist(X, W)


def weighted_sample(bn, e):
    """
    Sample an event from bn that's consistent with the evidence e;
    return the event and its weight, the likelihood that the event
    accords to the evidence.
    """
    w = 1
    event = dict(e)  # boldface x in [Figure 14.15]
    for node in bn.nodes:
        Xi = node.variable
        if Xi in e:
            w *= node.p(e[Xi], event)
        else:
            event[Xi] = node.sample(event)
    return event, w


# _________________________________________________________________________


def gibbs_ask(X, e, bn, N=1000):
    """[Figure 14.16] Approximate P(X | e) by Gibbs sampling: from a random state
    consistent with the evidence, repeatedly resample each nonevidence variable from
    its Markov blanket and tally how often X takes each value. If X is itself
    observed in e, it is not among the nonevidence variables Z and keeps its
    observed value, which gets every count; if every variable is observed, Z is
    empty and the fixed state is counted once per step."""
    counts = {x: 0 for x in bn.variable_values(X)}  # bold N in [Figure 14.16]
    Z = [var for var in bn.variables if var not in e]
    state = dict(e)  # boldface x in [Figure 14.16]
    for Zi in Z:
        state[Zi] = random.choice(bn.variable_values(Zi))
    for j in range(N):
        for Zi in Z:
            state[Zi] = markov_blanket_sample(Zi, state, bn)
            counts[state[X]] += 1
        if not Z:
            counts[state[X]] += 1
    return ProbDist(X, counts)


def markov_blanket_sample(X, e, bn):
    """Return a sample from P(X | mb) where mb denotes that the
    variables in the Markov blanket of X take their values from event
    e (which must assign a value to each). The Markov blanket of X is
    X's parents, children, and children's parents."""
    Xnode = bn.variable_node(X)
    Q = ProbDist(X)
    for xi in bn.variable_values(X):
        ei = extend(e, X, xi)
        # [Equation 14.12]
        Q[xi] = Xnode.p(xi, e) * product(Yj.p(ei[Yj.variable], ei) for Yj in Xnode.children)
    if not any(Q[xi] for xi in Q.values):
        # the rest of the state has probability 0 (e.g., a random initial state that a
        # deterministic CPT rules out): no value is better, so pick one uniformly
        return random.choice(Q.values)
    Q.normalize()
    if set(Q.values) == {True, False}:
        return probability(Q[True])
    # a multi-valued variable (DiscreteBayesNet): pick a value by its weight
    return weighted_sampler(Q.values, [Q[v] for v in Q.values])()


# _________________________________________________________________________


class HiddenMarkovModel:
    """A Hidden Markov Model with any number of states, defined by a transition model and a
    sensor model. transition_model[i][j] is P(X_t+1 = j | X_t = i). The sensor model is either
    a pair of rows for boolean evidence (sensor_model[0][i] = P(e = True | X = i) and
    sensor_model[1][i] = P(e = False | X = i), as in the umbrella world), or a dict that maps
    each evidence symbol e to the vector of P(e | X = i) over the states. The prior is the
    distribution of X_0 (uniform by default), and states names the states in the paths that
    viterbi returns (True and False for two states, the indices 0..n-1 otherwise)."""

    def __init__(self, transition_model, sensor_model, prior=None, states=None):
        self.transition_model = transition_model
        self.sensor_model = sensor_model
        n = len(transition_model)
        self.prior = prior or [1 / n] * n
        self.states = states or ([True, False] if n == 2 else list(range(n)))

    def sensor_dist(self, ev):
        """Return the sensor (observation) distribution corresponding to the evidence ``ev``:
        the vector of P(ev | X = i) for a dict sensor model; for boolean evidence the first
        row of the sensor model when ``ev`` is True, otherwise the second."""
        if isinstance(self.sensor_model, dict):
            return self.sensor_model[ev]
        if ev is True:
            return self.sensor_model[0]
        else:
            return self.sensor_model[1]


def forward(HMM, fv, ev):
    """Perform one forward (filtering) step of an HMM: project the forward message ``fv``
    through the transition model, weight it by the sensor distribution for evidence ``ev``,
    and return the normalized next forward message. [Figure 15.4]"""
    prediction = np.dot(fv, HMM.transition_model)
    sensor_dist = HMM.sensor_dist(ev)

    return normalize(element_wise_product(sensor_dist, prediction))


def backward(HMM, b, ev):
    """Perform one backward step of an HMM: weight the backward message ``b`` by the sensor
    distribution for evidence ``ev`` and propagate it through the transition model, returning
    the normalized previous backward message. [Figure 15.4]"""
    sensor_dist = HMM.sensor_dist(ev)
    prediction = element_wise_product(sensor_dist, b)

    # b_k(i) = sum_j P(x_j | x_i) P(e | x_j) b(j): row i of the transition model
    return normalize([dot_product(row, prediction) for row in HMM.transition_model])


def forward_backward(HMM, ev):
    """
    [Figure 15.4]
    Forward-Backward algorithm for smoothing. Computes posterior probabilities
    of a sequence of states given a sequence of observations: as in the figure,
    the result sv holds the smoothed estimates for the steps 1, ..., t, one per
    observation (the empty list when there is no evidence), and the prior of
    step 0 is not among them.
    """
    t = len(ev)
    ev = [None] + list(ev)  # ev[1..t], as in the pseudocode

    fv = [HMM.prior] + [None] * t
    for i in range(1, t + 1):
        fv[i] = forward(HMM, fv[i - 1], ev[i])

    b = [1.0] * len(HMM.prior)
    sv = [None] * (t + 1)
    for i in range(t, 0, -1):
        sv[i] = normalize(element_wise_product(fv[i], b))
        b = backward(HMM, b, ev[i])

    return sv[1:]


def forward_likelihood(HMM, ev):
    """[Section 14.2.1] The likelihood P(e_1:t) of the evidence sequence ev under the
    HMM, by the forward recursion without the normalization: the message
    l_1:t(x_t) = P(x_t, e_1:t) follows l_1:t+1 = P(e_t+1 | X_t+1) sum_x_t P(X_t+1 | x_t) l_1:t(x_t),
    starting from the prior of X_0, and the likelihood is the sum of the entries of
    the last message (1 when ev is empty). With the umbrella world of Figure 14.2 and
    the prior <0.5, 0.5>, P(u_1) = 0.5 * 0.9 + 0.5 * 0.2 = 0.55.
    >>> umbrella = HiddenMarkovModel([[0.7, 0.3], [0.3, 0.7]], [[0.9, 0.2], [0.1, 0.8]])
    >>> round(forward_likelihood(umbrella, [True]), 10)
    0.55"""
    message = np.asarray(HMM.prior, dtype=float)
    transition = np.asarray(HMM.transition_model, dtype=float)
    for e in ev:
        message = np.asarray(HMM.sensor_dist(e), dtype=float) * (message @ transition)
    return float(message.sum())


def viterbi(HMM, ev):
    """
    [Equation 15.11]
    Viterbi algorithm to find the most likely sequence. Computes the best path and the
    corresponding probabilities, given an HMM model and a sequence of observations.
    The path is a list of HMM.states; the probability of step i is that of the best path
    ending there, divided by P(e_1), since the recursion starts from forward(prior, e_1).
    With no evidence (t = 0) the recursion over the steps 1, ..., t is empty, and the
    most likely sequence is the empty one.
    """
    t = len(ev)
    if t == 0:
        return [], []
    ev = ev.copy()
    ev.insert(0, None)

    m = [None] * (len(ev) - 1)

    # the recursion is initialized with m1 = forward(P(X0), e1)
    m[0] = np.array(forward(HMM, HMM.prior, ev[1]), dtype=float)
    # keep track of maximizing predecessors
    backtracking_graph = []

    # the probability of reaching state j from state i is transition_model[i][j]
    transition = np.array(HMM.transition_model, dtype=float)
    for i in range(1, t):
        reach = m[i - 1][:, None] * transition
        m[i] = np.asarray(HMM.sensor_dist(ev[i + 1]), dtype=float) * reach.max(axis=0)
        backtracking_graph.append(reach.argmax(axis=0))

    # computed probabilities
    ml_probabilities = [0.0] * (len(ev) - 1)
    # most likely sequence
    ml_path = [True] * (len(ev) - 1)

    # the construction of the most likely sequence starts in the final state with the largest probability, and
    # runs backwards; the algorithm needs to store for each xt its predecessor xt-1 maximizing its probability
    i_max = np.argmax(m[-1])

    for i in range(t - 1, -1, -1):
        ml_probabilities[i] = float(m[i][i_max])
        ml_path[i] = HMM.states[i_max]
        if i > 0:
            i_max = backtracking_graph[i - 1][i_max]

    return ml_path, ml_probabilities


def hmm_sample(HMM, steps, rng=random, prior=None):
    """Sample a run of the HMM: X_0 from the prior (or from the given distribution over
    HMM.states), then for t = 1..steps a transition and an evidence symbol drawn from the
    (dict) sensor model. Return the states X_1..X_steps and the evidence e_1..e_steps."""
    n = len(HMM.transition_model)
    symbols = list(HMM.sensor_model)
    i = rng.choices(range(n), weights=prior or HMM.prior)[0]
    states, evidence = [], []
    for _ in range(steps):
        i = rng.choices(range(n), weights=HMM.transition_model[i])[0]
        states.append(HMM.states[i])
        evidence.append(rng.choices(symbols, weights=[HMM.sensor_model[e][i] for e in symbols])[0])
    return states, evidence


def hmm_mixture(hmms, weights=None):
    """[Exercise 15.9] An HMM for a process that follows one of several HMMs, chosen at
    the start with the given probabilities (uniform by default) and kept for ever: its
    states are the pairs (k, state of hmms[k]), its transition model is block diagonal,
    and its filtered distribution, summed over each block, is the posterior of each model.
    The HMMs must have dict sensor models."""
    weights = weights or [1 / len(hmms)] * len(hmms)
    sizes = [len(h.transition_model) for h in hmms]
    n, offsets = sum(sizes), [sum(sizes[:k]) for k in range(len(hmms))]
    transition = [[0.0] * n for _ in range(n)]
    for h, o, m in zip(hmms, offsets, sizes):
        for i in range(m):
            transition[o + i][o:o + m] = list(h.transition_model[i])
    symbols = dict.fromkeys(e for h in hmms for e in h.sensor_model)
    sensor = {e: [p for h, m in zip(hmms, sizes)
                  for p in (h.sensor_model[e] if e in h.sensor_model else [0.0] * m)] for e in symbols}
    prior = [w * p for h, w in zip(hmms, weights) for p in h.prior]
    states = [(k, s) for k, h in enumerate(hmms) for s in h.states]
    return HiddenMarkovModel(np.array(transition), {e: np.array(v) for e, v in sensor.items()}, prior, states)


# The vacuum robot of Section 15.3.2 in a maze: a list of strings where '#' is a wall;
# a cell is (row, column), north is up, and the sensor reports a wall bit per heading.

MAZE_HEADINGS = {'N': (-1, 0), 'S': (1, 0), 'W': (0, -1), 'E': (0, 1)}


def maze_cells(maze):
    """The free squares of the maze."""
    return [(r, c) for r, row in enumerate(maze) for c, ch in enumerate(row) if ch != '#']


def maze_free(maze, cell, heading):
    """Is the square next to cell in the direction of heading free?"""
    r, c = cell[0] + MAZE_HEADINGS[heading][0], cell[1] + MAZE_HEADINGS[heading][1]
    return 0 <= r < len(maze) and 0 <= c < len(maze[r]) and maze[r][c] != '#'


def maze_move(cell, heading):
    """The square next to cell in the direction of heading."""
    return cell[0] + MAZE_HEADINGS[heading][0], cell[1] + MAZE_HEADINGS[heading][1]


def maze_hmm(maze, epsilon, policy='random', bias=0.0):
    """[Section 15.3.2] The localisation HMM of the vacuum robot in a maze: the sensor
    reports a wall bit per heading (N, S, W, E), each wrong with probability epsilon, and
    the transition model follows the policy of the robot:
    'random', a move to a neighbouring square chosen uniformly, as in the book;
    'southeast' (exercise 15.7), with probability bias a move to the south or east
    neighbours if there are any, and otherwise a random move;
    'bump' (exercise 15.8), going straight as long as it can and taking a new heading at
    random among the free ones when it meets an obstacle; its states are (cell, heading).
    The prior is uniform."""
    cells = maze_cells(maze)
    headings = list(MAZE_HEADINGS)
    states = [(cell, h) for cell in cells for h in headings] if policy == 'bump' else cells
    index = {s: i for i, s in enumerate(states)}
    transition = [[0.0] * len(states) for _ in states]
    for s in states:
        cell = s[0] if policy == 'bump' else s
        free = [h for h in headings if maze_free(maze, cell, h)]
        if policy == 'bump':
            moves = {s[1]: 1.0} if s[1] in free else {h: 1 / len(free) for h in free}
            for h, p in moves.items():
                transition[index[s]][index[(maze_move(cell, h), h)]] += p
            continue
        moves = {h: 1 / len(free) for h in free}
        southeast = [h for h in free if h in 'SE']
        if policy == 'southeast' and southeast:
            moves = {h: (1 - bias) / len(free) + (bias / len(southeast) if h in southeast else 0) for h in free}
        for h, p in moves.items():
            transition[index[s]][index[maze_move(cell, h)]] += p
    walls = [tuple(not maze_free(maze, s[0] if policy == 'bump' else s, h) for h in headings) for s in states]
    sensor = {}
    for bits in itertools.product((True, False), repeat=4):
        errors = [sum(a != b for a, b in zip(bits, w)) for w in walls]
        sensor[bits] = np.array([epsilon ** d * (1 - epsilon) ** (4 - d) for d in errors])
    return HiddenMarkovModel(np.array(transition), sensor, states=states)


def baum_welch(HMM, observations, iterations=100):
    """
    [Section 20.3]
    Baum-Welch algorithm: the instance of EM that learns the parameters of a
    Hidden Markov Model (transition model, sensor model and prior) from a single
    sequence of boolean 'observations', starting from the initial guess in 'HMM'.
    Each iteration runs a (scaled) forward-backward pass to compute the smoothed
    state marginals gamma_t(i) = P(X_t=i | e_1:T) and transition marginals
    xi_t(i,j) = P(X_t=i, X_t+1=j | e_1:T) (E-step), then re-estimates every
    parameter as the corresponding normalized expected count (M-step)::

        prior_i     = gamma_0(i)
        A_ij        = sum_t xi_t(i, j) / sum_t gamma_t(i)
        sensor_oi   = sum_{t: e_t = o} gamma_t(i) / sum_t gamma_t(i)

    Returns a new HiddenMarkovModel with the learned parameters. A parameter with
    no expected count keeps its value: with no observation nothing changes, and
    with a single one there is no transition to count, so the transition model
    stays as it is.
    """
    A = np.array(HMM.transition_model, dtype=float)
    prior = np.array(HMM.prior, dtype=float)
    # sensor[0] = P(e=True | state), sensor[1] = P(e=False | state)
    sensor = np.array(HMM.sensor_model, dtype=float)
    obs = list(observations)
    n, t_max = len(prior), len(obs)

    for _ in range(iterations if t_max else 0):
        # emission vectors b_t(i) = P(e_t | X_t = i), recomputed from current sensor
        B = np.array([sensor[0] if e else sensor[1] for e in obs])

        # E-step: scaled forward (alpha) and backward (beta) messages
        alpha, c = np.zeros((t_max, n)), np.zeros(t_max)
        alpha[0] = prior * B[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, t_max):
            alpha[t] = B[t] * (alpha[t - 1] @ A)
            c[t] = alpha[t].sum()
            alpha[t] /= c[t]
        beta = np.zeros((t_max, n))
        beta[-1] = 1
        for t in range(t_max - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]

        # smoothed state and transition marginals (normalized, so the per-step
        # scaling factors cancel out)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((t_max - 1, n, n))
        for t in range(t_max - 1):
            xi[t] = alpha[t][:, None] * A * B[t + 1] * beta[t + 1]
            xi[t] /= xi[t].sum()

        # M-step: re-estimate every parameter from the expected counts
        prior = gamma[0]
        if t_max > 1:
            A = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
        mask = np.array(obs, dtype=bool)
        p_true = gamma[mask].sum(axis=0) / gamma.sum(axis=0)
        sensor = np.array([p_true, 1 - p_true])

    return HiddenMarkovModel(A.tolist(), sensor.tolist(), prior.tolist())


# _________________________________________________________________________


def fixed_lag_smoothing(e_t, HMM, d, ev, t):
    """
    [Figure 15.6]
    Smoothing algorithm with a fixed time lag of 'd' steps.
    Computes the smoothed estimate P(X_{t-d} | e_{1:t}) for the slice that lies
    'd' steps in the past, given the evidence sequence ev = [e_1, ..., e_t].
    Returns None when there is not yet enough evidence (t <= d).
    """
    if t <= d:
        return None

    T_model = np.array(HMM.transition_model)

    # forward message advanced over e_1 .. e_{t-d}
    f = HMM.prior
    for i in range(t - d):
        f = forward(HMM, f, ev[i])

    # backward transformation accumulated over the lag window e_{t-d+1} .. e_t
    B = np.eye(len(f))
    for i in range(t - d, t):
        O_i = np.diag(HMM.sensor_dist(ev[i]))
        B = B @ T_model @ O_i

    return normalize((np.array(f) * (B @ np.ones(len(f)))).tolist())


# _________________________________________________________________________


def particle_filtering(e, N, HMM):
    """Particle filtering considering two states variables."""
    dist = [0.5, 0.5]
    # Weight Initialization
    w = [0 for _ in range(N)]
    # STEP 1
    # Propagate one step using transition model given prior state
    dist = vector_add(scalar_vector_product(dist[0], HMM.transition_model[0]),
                      scalar_vector_product(dist[1], HMM.transition_model[1]))
    # Assign state according to probability
    s = ['A' if probability(dist[0]) else 'B' for _ in range(N)]
    w_tot = 0
    # Calculate importance weight given evidence e
    for i in range(N):
        if s[i] == 'A':
            # P(U|A)*P(A)
            w_i = HMM.sensor_dist(e)[0] * dist[0]
        if s[i] == 'B':
            # P(U|B)*P(B)
            w_i = HMM.sensor_dist(e)[1] * dist[1]
        w[i] = w_i
        w_tot += w_i

    # Normalize all the weights; evidence of probability 0 in every state gives no
    # reason to prefer a particle, and the propagated particles are kept with equal weights
    for i in range(N):
        w[i] = w[i] / w_tot if w_tot else 1 / N

    # Limit weights to 4 digits
    for i in range(N):
        w[i] = float("{0:.4f}".format(w[i]))

    # STEP 2
    s = weighted_sample_with_replacement(N, s, w)

    return s


# _________________________________________________________________________


class KalmanFilter:
    """
    [Section 15.4]
    Kalman filter for a linear-Gaussian dynamical system. The hidden state
    evolves and is observed according to the linear-Gaussian model

        x_{t+1} = F x_t + noise,   noise ~ N(0, Sigma_x)   (transition model)
        z_t     = H x_t + noise,   noise ~ N(0, Sigma_z)   (sensor model)

    where F is the transition matrix, H the sensor matrix, Sigma_x the
    transition (process) noise covariance and Sigma_z the sensor (measurement)
    noise covariance. Because the family of Gaussians is closed under the
    Bayesian filtering update, the forward message stays Gaussian and is fully
    described by a mean vector and a covariance matrix at every step.
    """

    def __init__(self, transition_model, sensor_model, transition_noise, sensor_noise):
        self.F = np.atleast_2d(transition_model)  # transition matrix
        self.H = np.atleast_2d(sensor_model)  # sensor matrix
        self.Sigma_x = np.atleast_2d(transition_noise)  # transition noise covariance
        self.Sigma_z = np.atleast_2d(sensor_noise)  # sensor noise covariance

    def predict(self, mean, cov):
        """Time update: project the Gaussian estimate one step forward through F."""
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + self.Sigma_x
        return mean, cov

    def update(self, mean, cov, z):
        """Measurement update: condition the predicted Gaussian on observation z."""
        # Kalman gain [Equation 15.21]
        K = cov @ self.H.T @ np.linalg.inv(self.H @ cov @ self.H.T + self.Sigma_z)
        mean = mean + K @ (np.atleast_1d(z) - self.H @ mean)
        cov = (np.eye(cov.shape[0]) - K @ self.H) @ cov
        return mean, cov

    def filter(self, mean, cov, z):
        """One predict-then-update cycle for a single new observation z."""
        mean, cov = self.predict(mean, cov)
        return self.update(mean, cov, z)


def kalman_filter(KF, mean0, cov0, observations):
    """
    [Section 15.4]
    Run the Kalman filter 'KF' over a sequence of 'observations', starting from
    the Gaussian prior N(mean0, cov0). Returns, for each time step, the filtered
    Gaussian estimate as a (mean, covariance) pair.
    """
    mean, cov = np.atleast_1d(mean0).astype(float), np.atleast_2d(cov0).astype(float)
    estimates = []
    for z in observations:
        mean, cov = KF.filter(mean, cov, z)
        estimates.append((mean, cov))

    return estimates


# _________________________________________________________________________


class DynamicBayesNet:
    """
    [Section 15.5]
    A dynamic Bayesian network for a stationary first-order Markov process. It is
    specified by a prior network over the state variables at slice 0 and a single
    transition + sensor network describing, for one time step, the distribution of
    each state variable (given the previous slice) and of each evidence variable
    (given the current slice). The DBN can be 'unrolled' into an ordinary BayesNet
    spanning any number of slices and then queried with the exact inference
    algorithms; in particular filtering is the query for the last state variable
    given the whole evidence sequence.

    Each spec is a (variable, parents, cpt) triple as for a BayesNode. In a
    transition spec, a parent named '<var>_prev' refers to state variable <var> at
    the previous slice; every other parent refers to the current slice.
    """

    def __init__(self, prior, transition, sensors):
        self.prior = prior
        self.transition = transition
        self.sensors = sensors
        self.state_variables = [spec[0] for spec in prior]
        self.evidence_variables = [spec[0] for spec in sensors]

    @staticmethod
    def _rename(parents, t, t_prev):
        """Map the parent names of a slice template to concrete unrolled names."""
        if isinstance(parents, str):
            parents = parents.split()
        return [f'{p[:-len("_prev")]}_{t_prev}' if p.endswith('_prev') else f'{p}_{t}' for p in parents]

    def unroll(self, steps):
        """Unroll the DBN into a BayesNet over slices 0..steps (evidence at 1..steps)."""
        specs = [(f'{var}_0', self._rename(parents, 0, 0), cpt) for var, parents, cpt in self.prior]
        for t in range(1, steps + 1):
            for var, parents, cpt in self.transition + self.sensors:
                specs.append((f'{var}_{t}', self._rename(parents, t, t - 1), cpt))
        return BayesNet(specs)

    def filter(self, evidence, query, infer=elimination_ask):
        """
        Filtering: the posterior over 'query' at the last slice given the whole
        observation sequence. 'evidence' is a list of dicts, one per time step
        t = 1, 2, ..., each mapping evidence variables to their observed values.
        """
        steps = len(evidence)
        net = self.unroll(steps)
        e = {f'{var}_{t}': val for t, obs in enumerate(evidence, 1) for var, val in obs.items()}
        return infer(f'{query}_{steps}', e, net)


# _________________________________________________________________________


class MCLmap:
    """Map which provides probability distributions and sensor readings.
    Consists of discrete cells which are either an obstacle or empty"""

    def __init__(self, m):
        self.m = m
        self.nrows = len(m)
        self.ncols = len(m[0])
        # list of empty spaces in the map
        self.empty = [(i, j) for i in range(self.nrows) for j in range(self.ncols) if not m[i][j]]

    def sample(self):
        """Returns a random kinematic state possible in the map"""
        pos = random.choice(self.empty)
        # 0N 1E 2S 3W
        orient = random.choice(range(4))
        kin_state = pos + (orient,)
        return kin_state

    def ray_cast(self, sensor_num, kin_state):
        """Returns distance to nearest obstacle or map boundary in the direction of sensor"""
        pos = kin_state[:2]
        orient = kin_state[2]
        # sensor layout when orientation is 0 (towards North)
        #  0
        # 3R1
        #  2
        delta = ((sensor_num % 2 == 0) * (sensor_num - 1), (sensor_num % 2 == 1) * (2 - sensor_num))
        # sensor direction changes based on orientation
        for _ in range(orient):
            delta = (delta[1], -delta[0])
        range_count = 0
        while 0 <= pos[0] < self.nrows and 0 <= pos[1] < self.ncols and not self.m[pos[0]][pos[1]]:
            pos = vector_add(pos, delta)
            range_count += 1
        return range_count


def monte_carlo_localization(a, z, N, P_motion_sample, P_sensor, m, S=None):
    """
    [Figure 25.9]
    Monte Carlo localization algorithm. When every weight is 0 (no moved sample
    agrees with the readings z), WEIGHTED-SAMPLE-WITH-REPLACEMENT has nothing to
    draw from: the robot is lost, and the samples are drawn again from P(X0), as
    in the initialization phase.
    """

    def ray_cast(sensor_num, kin_state, m):
        return m.ray_cast(sensor_num, kin_state)

    M = len(z)
    S_ = [0] * N
    W_ = [0] * N
    v = a['v']
    w = a['w']

    if S is None:
        S = [m.sample() for _ in range(N)]

    for i in range(N):
        S_[i] = P_motion_sample(S[i], v, w)
        W_[i] = 1
        for j in range(M):
            z_ = ray_cast(j, S_[i], m)
            W_[i] = W_[i] * P_sensor(z[j], z_)

    if N and not any(W_):
        return [m.sample() for _ in range(N)]
    S = weighted_sample_with_replacement(N, S_, W_)
    return S


class ContinuousMCLmap:
    """[Figure 25.10]
    A continuous 2-D map for Monte Carlo localization. The world is a rectangular
    arena [0, width] x [0, height] containing axis-aligned rectangular obstacles.
    A kinematic state is (x, y, heading) with x, y real-valued coordinates and
    heading an angle in radians, so the robot is no longer snapped to a grid.
    Range sensors cast rays from the robot to the nearest wall, returning
    continuous distances rather than the integer step counts of the discrete
    MCLmap. It exposes the same sample()/ray_cast(sensor_num, kin_state) interface
    as MCLmap, so it plugs straight into monte_carlo_localization."""

    def __init__(self, width, height, obstacles=(),
                 sensors=(0, math.pi / 2, math.pi, 3 * math.pi / 2)):
        self.width = width
        self.height = height
        # each obstacle is a rectangle given as (x0, y0, x1, y1) with x0 <= x1, y0 <= y1
        self.obstacles = [tuple(o) for o in obstacles]
        # sensor beam angles (radians) measured relative to the robot's heading
        self.sensors = list(sensors)
        self.segments = self._wall_segments()

    def _wall_segments(self):
        """The arena boundary plus the four edges of every obstacle, each as a
        ((x0, y0), (x1, y1)) line segment."""
        w, h = self.width, self.height
        segments = [((0, 0), (w, 0)), ((w, 0), (w, h)),
                    ((w, h), (0, h)), ((0, h), (0, 0))]
        for x0, y0, x1, y1 in self.obstacles:
            segments += [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                         ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
        return segments

    def in_free_space(self, x, y):
        """True if (x, y) lies inside the arena and outside every obstacle."""
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            return False
        return not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in self.obstacles)

    def sample(self):
        """Return a random kinematic state (x, y, heading) in free space."""
        while True:
            x = random.uniform(0, self.width)
            y = random.uniform(0, self.height)
            if self.in_free_space(x, y):
                return x, y, random.uniform(0, 2 * math.pi)

    def ray_cast(self, sensor_num, kin_state):
        """Distance from the robot to the nearest wall along the given sensor.
        Casts the ray (x, y) + t * (cos a, sin a), with a = heading + sensor
        offset, and returns the smallest positive intersection with any wall
        segment (infinity if the ray escapes the arena, which cannot happen for
        a robot inside a closed arena)."""
        x, y, heading = kin_state
        angle = heading + self.sensors[sensor_num]
        dx, dy = math.cos(angle), math.sin(angle)
        nearest = math.inf
        for (ax, ay), (bx, by) in self.segments:
            ex, ey = bx - ax, by - ay
            # ray-segment intersection: dot of segment with the ray normal (-dy, dx)
            denom = ex * (-dy) + ey * dx
            if abs(denom) < 1e-12:
                continue  # ray parallel to this wall segment
            t = (ex * (y - ay) - ey * (x - ax)) / denom  # distance along the ray
            u = ((x - ax) * (-dy) + (y - ay) * dx) / denom  # position along the segment
            if t >= 0 and 0 <= u <= 1:
                nearest = min(nearest, t)
        return nearest
