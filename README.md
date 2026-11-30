# aima-python [![tests](https://github.com/aimacode/aima-python/actions/workflows/tests.yml/badge.svg)](https://github.com/aimacode/aima-python/actions/workflows/tests.yml) [![license](https://img.shields.io/github/license/aimacode/aima-python)](LICENSE) [![docs](https://github.com/aimacode/aima-python/actions/workflows/docs.yml/badge.svg)](https://aimacode.github.io/aima-python/) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/aimacode/aima-python/master) [![lite-badge](https://jupyterlite.rtfd.io/en/latest/_static/badge.svg)](https://aimacode.github.io/aima-python/lite/)

Python code for the book *[Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu)*.

## Installation

The code targets the 4th edition of the book and runs on Python 3.11 and up; the CI runs the tests on 3.11 and 3.12, since some optional dependencies (`tensorflow`, `keras`, `opencv-python`) do not yet ship wheels for 3.13+. Clone the repository together with the [`aima-data`](https://github.com/aimacode/aima-data) submodule (the datasets), install the package `aima` and its dependencies, and run the tests:

```
git clone --recursive https://github.com/aimacode/aima-python.git
cd aima-python
pip install -e .
pip install pytest
pytest
```

In an existing clone, `git submodule update --init` fetches the datasets. The algorithms are then imported from the package, e.g., `from aima.search import astar_search`, and `python -i -m aima.search` opens an interactive session on one module. A couple of notebooks also need the [Graphviz](https://graphviz.org/download/) binary `dot` (e.g., `apt install graphviz` or `brew install graphviz`), since the `graphviz` package on PyPI is only a wrapper.

### Notebooks

The folder [`notebooks/`](notebooks) holds the Jupyter notebooks that explain and demonstrate the code, one per topic plus the per-chapter demos in `notebooks/chapterNN/`; each starts with `%run bootstrap.ipynb`, which puts the repository root on `sys.path`. The workflow [`notebooks-to-py.yml`](.github/workflows/notebooks-to-py.yml) keeps a [jupytext](https://jupytext.readthedocs.io) `.py` mirror beside every notebook: the `.ipynb` is the source, so edit the notebook and not the mirror. The notebooks also run in [Binder](https://mybinder.org/v2/gh/aimacode/aima-python/master), and those of most chapters run in the browser with no install at all through [JupyterLite](https://aimacode.github.io/aima-python/lite/) (see [`lite/README.md`](lite/README.md)).

## Index of algorithms

One row per algorithm, with the figure and the name of the 4th edition as in [aima-pseudocode](https://github.com/aimacode/aima-pseudocode); algorithms of the 3rd edition only and code that is not a figure of the book have Figure —.

| Figure | Name (in 4th edition) | Code | Tests |
|:------:|:----------------------|:-----|:------|
| 2.7 | [TABLE-DRIVEN-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Table-Driven-Agent.md) | [`TableDrivenAgentProgram`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| 2.8 | [REFLEX-VACUUM-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Reflex-Vacuum-Agent.md) | [`ReflexVacuumAgent`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| 2.10 | [SIMPLE-REFLEX-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simple-Reflex-Agent.md) | [`SimpleReflexAgentProgram`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| 2.12 | [MODEL-BASED-REFLEX-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Model-Based-Reflex-Agent.md) | [`ModelBasedReflexAgentProgram`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| 3.7 | [BEST-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-Search-and-Graph-Search.md) | [`best_first_graph_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 3.9 | [BREADTH-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Breadth-First-Search.md) | [`breadth_first_graph_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 3.9 | [UNIFORM-COST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Uniform-Cost-Search.md) | [`uniform_cost_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 3.12 | [DEPTH-LIMITED-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Depth-Limited-Search.md) | [`depth_limited_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 3.12 | [ITERATIVE-DEEPENING-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Iterative-Deepening-Search.md) | [`iterative_deepening_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 3.14 | [BIBF-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/BiBF-Search.md) | [`bidirectional_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 3.22 | [RECURSIVE-BEST-FIRST-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Recursive-Best-First-Search.md) | [`recursive_best_first_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| §3.5.5 | [SMA\*](https://github.com/aimacode/aima-pseudocode/blob/master/md/SMA-Star.md) | [`sma_star_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 4.2 | [HILL-CLIMBING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hill-Climbing.md) | [`hill_climbing`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 4.4 | [SIMULATED-ANNEALING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simulated-Annealing.md) | [`simulated_annealing`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 4.7 | [GENETIC-ALGORITHM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Genetic-Algorithm.md) | [`genetic_algorithm`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 4.10 | [AND-OR-GRAPH-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/And-Or-Graph-Search.md) | [`and_or_graph_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 4.20 | [ONLINE-DFS-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Online-DFS-Agent.md) | [`OnlineDFSAgent`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 4.23 | [LRTA\*-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/LRTAStar-Agent.md) | [`LRTAStarAgent`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| 5.3 | [MINIMAX-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Minimax-Decision.md) | [`minmax_decision`](aima/games.py) | [`test_games.py`](tests/test_games.py) |
| 5.7 | [ALPHA-BETA-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Alpha-Beta-Search.md) | [`alpha_beta_search`](aima/games.py) | [`test_games.py`](tests/test_games.py) |
| 5.11 | [MONTE-CARLO-TREE-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Monte-Carlo-Tree-Search.md) | [`monte_carlo_tree_search`](aima/games.py) | [`test_games.py`](tests/test_games.py) |
| 6.3 | [AC-3](https://github.com/aimacode/aima-pseudocode/blob/master/md/AC-3.md) | [`AC3`](aima/csp.py) | [`test_csp.py`](tests/test_csp.py) |
| 6.5 | [BACKTRACKING-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Backtracking-Search.md) | [`backtracking_search`](aima/csp.py) | [`test_csp.py`](tests/test_csp.py) |
| 6.9 | [MIN-CONFLICTS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Min-Conflicts.md) | [`min_conflicts`](aima/csp.py) | [`test_csp.py`](tests/test_csp.py) |
| 6.11 | [TREE-CSP-SOLVER](https://github.com/aimacode/aima-pseudocode/blob/master/md/Tree-CSP-Solver.md) | [`tree_csp_solver`](aima/csp.py) | [`test_csp.py`](tests/test_csp.py) |
| 7.1 | [KB-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/KB-Agent.md) | [`KBAgentProgram`](aima/logic.py) | — |
| 7.10 | [TT-ENTAILS](https://github.com/aimacode/aima-pseudocode/blob/master/md/TT-Entails.md) | [`tt_entails`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 7.13 | [PL-RESOLUTION](https://github.com/aimacode/aima-pseudocode/blob/master/md/PL-Resolution.md) | [`pl_resolution`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 7.15 | [PL-FC-ENTAILS?](https://github.com/aimacode/aima-pseudocode/blob/master/md/PL-FC-Entails.md) | [`pl_fc_entails`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 7.17 | [DPLL-SATISFIABLE?](https://github.com/aimacode/aima-pseudocode/blob/master/md/DPLL-Satisfiable.md) | [`dpll_satisfiable`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 7.18 | [WALKSAT](https://github.com/aimacode/aima-pseudocode/blob/master/md/WalkSAT.md) | [`WalkSAT`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 7.20 | [HYBRID-WUMPUS-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hybrid-Wumpus-Agent.md) | [`HybridWumpusAgent`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 7.22 | [SATPLAN](https://github.com/aimacode/aima-pseudocode/blob/master/md/SATPlan.md) | [`SAT_plan`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 9.1 | [UNIFY](https://github.com/aimacode/aima-pseudocode/blob/master/md/Unify.md) | [`unify`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 9.3 | [FOL-FC-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/FOL-FC-Ask.md) | [`fol_fc_ask`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 9.6 | [FOL-BC-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/FOL-BC-Ask.md) | [`fol_bc_ask`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| 9.8 | [APPEND](https://github.com/aimacode/aima-pseudocode/blob/master/md/Append.md) | [`append`](aima/logic.py) | [`test_knowledge.py`](tests/test_knowledge.py) |
| 11.1 | [AIR-CARGO-TRANSPORT-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Air-Cargo-Transport-Problem.md) | [`air_cargo`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 11.2 | [SPARE-TIRE-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Spare-Tire-Problem.md) | [`spare_tire`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 11.4 | [BLOCKS-WORLD](https://github.com/aimacode/aima-pseudocode/blob/master/md/Blocks-World.md) | [`blocks_world`](aima/planning.py) | [`test_graphplan.py`](tests/test_graphplan.py) |
| 11.7 | [REFINEMENT-HIGH-LEVEL-ACTIONS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Refinement-High-Level-Actions.md) | [`refinements`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 11.8 | [HIERARCHICAL-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hierarchical-Search.md) | [`hierarchical_search`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 11.11 | [ANGELIC-SEARCH](https://github.com/aimacode/aima-pseudocode/blob/master/md/Angelic-Search.md) | [`angelic_search`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 11.13 | [JOB-SHOP-SCHEDULING-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Job-Shop-Scheduling-Problem.md) | [`job_shop_problem`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 12.1 | [DT-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/DT-Agent.md) | [`DTAgentProgram`](aima/probability.py) | — |
| 13.11 | [ENUMERATION-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Enumeration-Ask.md) | [`enumeration_ask`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 13.13 | [ELIMINATION-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Elimination-Ask.md) | [`elimination_ask`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 13.16 | [PRIOR-SAMPLE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Prior-Sample.md) | [`prior_sample`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 13.17 | [REJECTION-SAMPLING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Rejection-Sampling.md) | [`rejection_sampling`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 13.18 | [LIKELIHOOD-WEIGHTING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Likelihood-Weighting.md) | [`likelihood_weighting`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 13.20 | [GIBBS-ASK](https://github.com/aimacode/aima-pseudocode/blob/master/md/Gibbs-Ask.md) | [`gibbs_ask`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 14.4 | [FORWARD-BACKWARD](https://github.com/aimacode/aima-pseudocode/blob/master/md/Forward-Backward.md) | [`forward_backward`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 14.6 | [FIXED-LAG-SMOOTHING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Fixed-Lag-Smoothing.md) | [`fixed_lag_smoothing`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 14.17 | [PARTICLE-FILTERING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Particle-Filtering.md) | [`particle_filtering`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| 15.5 | [OUPM](https://github.com/aimacode/aima-pseudocode/blob/master/md/oupm.md) | [`generate_citation_world`](aima/probabilistic_programming.py) | [`test_probabilistic_programming.py`](tests/test_probabilistic_programming.py) |
| 15.6 | [NET-VISA](https://github.com/aimacode/aima-pseudocode/blob/master/md/net-visa.md) | [`generate_seismic_world`](aima/probabilistic_programming.py) | [`test_probabilistic_programming.py`](tests/test_probabilistic_programming.py) |
| 15.9 | [RADAR](https://github.com/aimacode/aima-pseudocode/blob/master/md/radar.md) | [`generate_radar_world`](aima/probabilistic_programming.py) | [`test_probabilistic_programming.py`](tests/test_probabilistic_programming.py) |
| 15.11 | [GENERATE-IMAGE](https://github.com/aimacode/aima-pseudocode/blob/master/md/generate-image.md) | [`generate_image`](aima/probabilistic_programming.py) | [`test_probabilistic_programming.py`](tests/test_probabilistic_programming.py) |
| 15.15 | [GENERATE-MARKOV-LETTERS](https://github.com/aimacode/aima-pseudocode/blob/master/md/generate-markov-letters.md) | [`generate_markov_letters`](aima/probabilistic_programming.py) | [`test_probabilistic_programming.py`](tests/test_probabilistic_programming.py) |
| 16.9 | [INFORMATION-GATHERING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Information-Gathering-Agent.md) | [`InformationGatheringAgent`](aima/probability.py) | — |
| 17.6 | [VALUE-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Value-Iteration.md) | [`value_iteration`](aima/mdp.py) | [`test_mdp.py`](tests/test_mdp.py) |
| 17.9 | [POLICY-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Policy-Iteration.md) | [`policy_iteration`](aima/mdp.py) | [`test_mdp.py`](tests/test_mdp.py) |
| 17.16 | [POMDP-VALUE-ITERATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/POMDP-Value-Iteration.md) | [`pomdp_value_iteration`](aima/mdp.py) | [`test_mdp.py`](tests/test_mdp.py) |
| 18.1 | [DOUBLES-TENNIS-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Doubles-Tennis-Problem.md) | [`double_tennis_problem`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| 19.5 | [LEARN-DECISION-TREE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Decision-Tree-Learning.md) | [`DecisionTreeLearner`](aima/learning.py) | [`test_learning.py`](tests/test_learning.py) |
| 19.8 | [MODEL-SELECTION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Model-Selection.md) | [`cross_validation_wrapper`](aima/learning.py) | — |
| 19.11 | [DECISION-LIST-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Decision-List-Learning.md) | [`DecisionListLearner`](aima/learning.py) | [`test_learning.py`](tests/test_learning.py) |
| 19.25 | [ADABOOST](https://github.com/aimacode/aima-pseudocode/blob/master/md/AdaBoost.md) | [`ada_boost`](aima/learning.py) | [`test_learning.py`](tests/test_learning.py) |
| 22.2 | [PASSIVE-ADP-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Passive-ADP-Agent.md) | [`PassiveADPAgent`](aima/reinforcement_learning.py) | [`test_reinforcement_learning.py`](tests/test_reinforcement_learning.py) |
| 22.4 | [PASSIVE-TD-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Passive-TD-Agent.md) | [`PassiveTDAgent`](aima/reinforcement_learning.py) | [`test_reinforcement_learning.py`](tests/test_reinforcement_learning.py) |
| 22.8 | [Q-LEARNING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Q-Learning-Agent.md) | [`QLearningAgent`](aima/reinforcement_learning.py) | [`test_reinforcement_learning.py`](tests/test_reinforcement_learning.py) |
| 23.5 | [CYK-PARSE](https://github.com/aimacode/aima-pseudocode/blob/master/md/CYK-Parse.md) | [`CYK_parse`](aima/nlp.py) | [`test_nlp.py`](tests/test_nlp.py) |
| 23.8 | [SENTENCE-TREE](https://github.com/aimacode/aima-pseudocode/blob/master/md/Sentence-Tree.md) | [`sentence_tree`](aima/nlp.py) | [`test_nlp.py`](tests/test_nlp.py) |
| 26.6 | [MONTE-CARLO-LOCALIZATION](https://github.com/aimacode/aima-pseudocode/blob/master/md/Monte-Carlo-Localization.md) | [`monte_carlo_localization`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| — | [SIMPLE-PROBLEM-SOLVING-AGENT](https://github.com/aimacode/aima-pseudocode/blob/master/md/Simple-Problem-Solving-Agent.md) | [`SimpleProblemSolvingAgentProgram`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | [HAVE-CAKE-AND-EAT-CAKE-TOO-PROBLEM](https://github.com/aimacode/aima-pseudocode/blob/master/md/Have-Cake-And-Eat-Cake-Too.md) | [`have_cake_and_eat_cake_too`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| — | [GRAPHPLAN](https://github.com/aimacode/aima-pseudocode/blob/master/md/GraphPlan.md) | [`GraphPlan`](aima/planning.py) | [`test_graphplan.py`](tests/test_graphplan.py) |
| — | [CURRENT-BEST-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Current-Best-Learning.md) | [`current_best_learning`](aima/knowledge.py) | [`test_knowledge.py`](tests/test_knowledge.py) |
| — | [VERSION-SPACE-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Version-Space-Learning.md) | [`version_space_learning`](aima/knowledge.py) | [`test_knowledge.py`](tests/test_knowledge.py) |
| — | [MINIMAL-CONSISTENT-DET](https://github.com/aimacode/aima-pseudocode/blob/master/md/Minimal-Consistent-Det.md) | [`minimal_consistent_det`](aima/knowledge.py) | [`test_knowledge.py`](tests/test_knowledge.py) |
| — | [FOIL](https://github.com/aimacode/aima-pseudocode/blob/master/md/Foil.md) | [`FOILContainer`](aima/knowledge.py) | [`test_knowledge.py`](tests/test_knowledge.py) |
| — | [BACK-PROP-LEARNING](https://github.com/aimacode/aima-pseudocode/blob/master/md/Back-Prop-Learning.md) | [`BackPropagationLearner`](aima/learning.py) | — |
| — | [HITS](https://github.com/aimacode/aima-pseudocode/blob/master/md/Hits.md) | [`HITS`](aima/nlp.py) | [`test_nlp.py`](tests/test_nlp.py) |
| — | [POWERS-OF-2](https://github.com/aimacode/aima-pseudocode/blob/master/md/Powers-Of-2.md) | [`powers_of_2`](aima/utils.py) | [`test_utils.py`](tests/test_utils.py) |
| — | Random-Vacuum-Agent | [`RandomVacuumAgent`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| — | Model-Based-Vacuum-Agent | [`ModelBasedVacuumAgent`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| — | Table-Driven-Vacuum-Agent | [`TableDrivenVacuumAgent`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| — | Environment | [`Environment`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| — | Agent | [`Agent`](aima/agents.py) | [`test_agents.py`](tests/test_agents.py) |
| — | Problem | [`Problem`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | Node | [`Node`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | Tree-Search | [`depth_first_tree_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | Tree-Search | [`breadth_first_tree_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | Graph-Search | [`depth_first_graph_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | A\*-Search | [`astar_search`](aima/search.py) | [`test_search.py`](tests/test_search.py) |
| — | Expectiminimax | [`expect_minmax`](aima/games.py) | — |
| — | Iterative-Deepening-Alpha-Beta | [`iterative_deepening_alpha_beta_search`](aima/games.py) | [`test_games.py`](tests/test_games.py) |
| — | CSP | [`CSP`](aima/csp.py) | [`test_csp.py`](tests/test_csp.py) |
| — | KB | [`KB`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| — | Propositional-Logic-Sentence | [`Expr`](aima/utils.py) | [`test_utils.py`](tests/test_utils.py) |
| — | Convert-to-CNF | [`to_cnf`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| — | Subst | [`subst`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| — | FOL-Resolution | [`fol_resolution`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| — | Demodulation | [`demodulate`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| — | Paramodulation | [`paramodulate`](aima/logic.py) | [`test_logic.py`](tests/test_logic.py) |
| — | Three-Block-Tower | [`three_block_tower`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| — | Partial-Order-Planner | [`PartialOrderPlanner`](aima/planning.py) | [`test_planning.py`](tests/test_planning.py) |
| — | Discrete-Probability-Distribution | [`ProbDist`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| — | Kalman-Filter | [`KalmanFilter`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| — | Dynamic-Bayesian-Network | [`DynamicBayesNet`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| — | Baum-Welch | [`baum_welch`](aima/probability.py) | [`test_probability.py`](tests/test_probability.py) |
| — | Dynamic-Decision-Network | [`pomdp_lookahead`](aima/mdp.py) | [`test_mdp.py`](tests/test_mdp.py) |
| — | Iterated-Dominance | [`iterated_dominance`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Pure-Nash-Equilibria | [`pure_nash_equilibria`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Zero-Sum-Game (LP) | [`solve_zero_sum_game`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Shapley-Value | [`shapley_value`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Core (cooperative game) | [`is_in_core`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Voting (plurality) | [`plurality_winner`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Vickrey-Auction | [`vickrey_auction`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Contract-Net-Protocol | [`contract_net`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | Alternating-Offers-Bargaining | [`alternating_offers_bargaining`](aima/game_theory.py) | [`test_game_theory.py`](tests/test_game_theory.py) |
| — | EM (mixture of Gaussians) | [`gaussian_mixture_em`](aima/learning.py) | [`test_learning.py`](tests/test_learning.py) |
| — | EM (naive Bayes, hidden variable) | [`naive_bayes_em`](aima/learning.py) | [`test_learning.py`](tests/test_learning.py) |
| — | SARSA-Agent | [`SARSALearningAgent`](aima/reinforcement_learning.py) | [`test_reinforcement_learning.py`](tests/test_reinforcement_learning.py) |
| — | Chart-Parse | [`Chart`](aima/nlp.py) | [`test_nlp.py`](tests/test_nlp.py) |

### Data structures

| Figure (3rd edition) | Name | Code |
|:------:|:-----|:-----|
| 3.2 | Romania map | [`romania_map`](aima/search.py) |
| 4.9 | Vacuum world | [`vacuum_world`](aima/search.py) |
| 4.23 | One-dimensional state space | [`one_dim_state_space`](aima/search.py) |
| 6.1 | Australia map | [`australia_map`](aima/search.py) |
| 7.13 | Wumpus world KB | [`wumpus_world_inference`](aima/logic.py) |
| 7.16 | Horn clauses KB | [`horn_clauses_KB`](aima/logic.py) |
| 17.1 | Sequential decision environment | [`sequential_decision_environment`](aima/mdp.py) |
| 18.2 | Restaurant waiting decision tree | [`waiting_decision_tree`](aima/learning.py) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): the code follows the pseudocode of the 4th edition, every change comes with its tests and `pytest` must pass, and each pull request makes one change. Many thanks to all the [contributors](https://github.com/aimacode/aima-python/graphs/contributors), in particular to Darius Bacon, Phil Ruggera, Peng Shao, Amit Patil, Ted Nienstedt, Jim Martin, Ben Catanzariti, [@antmarakis](https://github.com/antmarakis), [@dmeoli](https://github.com/dmeoli), [@SnShine](https://github.com/SnShine), [@reachtarunhere](https://github.com/reachtarunhere), [@Chipe1](https://github.com/Chipe1), [@ad71](https://github.com/ad71) and [@MariannaSpyrakou](https://github.com/MariannaSpyrakou).

## Other aimacode projects

[`aima-java`](https://github.com/aimacode/aima-java) · [`aima-csharp`](https://github.com/aimacode/aima-csharp) · [`aima-scala`](https://github.com/aimacode/aima-scala) · [`aima-julia`](https://github.com/aimacode/aima-julia) · [`aima-lisp`](https://github.com/aimacode/aima-lisp) · [`aima-javascript`](https://github.com/aimacode/aima-javascript) · [`aima-pseudocode`](https://github.com/aimacode/aima-pseudocode) · [`aima-exercises`](https://github.com/aimacode/aima-exercises) · [`aima-data`](https://github.com/aimacode/aima-data) · [`aima-glossary`](https://github.com/aimacode/aima-glossary)
