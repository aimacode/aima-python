# aima-python in the browser

This folder builds a [JupyterLite](https://jupyterlite.readthedocs.io) site that
runs some of the `aima` notebooks in the browser through
[Pyodide](https://pyodide.org), with no server and no installation; it is a
first version of the Python web companion discussed in
[issue #1072](https://github.com/aimacode/aima-python/issues/1072). The site is
deployed on GitHub Pages at <https://aimacode.github.io/aima-python/lite/>,
next to the API documentation (<https://aimacode.github.io/aima-python/>).

## Notebooks

Pyodide provides wheels of the scientific Python packages (numpy, scipy,
matplotlib, networkx, pandas and so on), but not those of the native
dependencies in `requirements.txt` (TensorFlow and Keras, OpenCV, `cvxopt`,
`qpsolvers`); hence, the `aima` wheel is installed with `deps=False`, and the
site has one notebook for each module that imports only packages of Pyodide:

- `content/agents.ipynb`: reflex and model-based agents in the vacuum world (`aima.agents`).
- `content/search.ipynb`: BFS and A* on the Romania map, with step-through players for the search, the 8-puzzle and n-queens, and an 8-puzzle to solve by hand (`aima.search`, `aima.widgets`).
- `content/games.ipynb`: minimax and alpha-beta on Tic-Tac-Toe, with a replay of the game tree each one explores and a game of tic-tac-toe against them (`aima.games`, `aima.widgets`).
- `content/csp.ipynb`: map coloring (AC-3 and backtracking) and N-queens (min-conflicts), with step-through players of the solvers and a map to color by hand (`aima.csp`, `aima.widgets`).
- `content/logic.ipynb`: propositional model checking, DPLL and first-order forward chaining, with a replay of DPLL and a wumpus world to explore (`aima.logic`, `aima.widgets`).
- `content/planning.ipynb`: STRIPS planning (spare tire, air cargo) with GraphPlan, with a player that executes a plan and one that shows the planning graph level by level (`aima.planning`, `aima.widgets`).
- `content/probability.ipynb`: exact and approximate inference on the burglary network (`aima.probability`).
- `content/mdp.ipynb`: value and policy iteration on the 4x3 grid world (`aima.mdp`).
- `content/reinforcement_learning.ipynb`: Q-learning on the grid world (`aima.reinforcement_learning`).
- `content/learning.ipynb`: decision tree and naive Bayes on an inline dataset (`aima.learning`).
- `content/knowledge.ipynb`: current-best-hypothesis learning (`aima.knowledge`).
- `content/nlp.ipynb`: probabilistic CYK parsing (`aima.nlp`).
- `content/text.ipynb`: unigram and bigram language models (`aima.text`).
- `content/game_theory.ipynb`: Nash equilibria, zero-sum games and the Shapley value (`aima.game_theory`).

`content/Welcome.ipynb` shows the installation cell with which every notebook
starts.

Most modules need only numpy; `aima.logic` and `aima.planning` also need
`networkx`, and `aima.csp` and `aima.planning` need `sortedcontainers`, two
pure-Python packages of Pyodide that `jupyter-lite.json` preloads in the kernel.
`game_theory.ipynb` also installs scipy (with `piplite.install("scipy")`) for
its linear programs. Three parts of the library stay out of the site, since
they need native wheels that Pyodide does not provide: `deep_learning`
(TensorFlow and Keras), `perception` (OpenCV) and the SVM of `learning`
(`cvxopt`, `qpsolvers`). For the other modules to load in the browser, two
optional dependencies are imported lazily, i.e., when they are used, rather
than at the top of the module: `ipythonblocks` in `aima.agents` (so that
`logic`, `csp`, `planning` and the others import without it) and `qpsolvers` in
`aima.learning` (only needed by the SVM); also, the example datasets that
`learning` builds at import time are skipped when the files of `aima-data` are
missing.

## Widgets

The interactive views in `aima/widgets.py` use only [ipywidgets](https://ipywidgets.readthedocs.io):
the pictures are SVG inside an `HTML` widget and the animation is timed by a `Play`
widget in the browser, so they need no other widget library and work in Jupyter,
JupyterLab and JupyterLite alike. `requirements-lite.txt` puts the ipywidgets
frontend in the site, and `build.sh` bundles the matching `ipywidgets`,
`jupyterlab_widgets` and `comm` wheels, so `piplite.install("ipywidgets")` works
offline once the site has loaded.

As for the other widget libraries, ipycanvas and bqplot also work in this build,
`%matplotlib inline` gives static images, and ipympl (`%matplotlib widget`) fails
in the Pyodide kernel; the views use none of them.

## Build

```bash
cd lite
./build.sh          # builds the aima wheel and runs `jupyter lite build`
python -m http.server -d _output 8000   # then open http://localhost:8000
```

`build.sh` installs the build tools listed in `requirements-lite.txt`, builds
an `aima` wheel from the root of the repository and bundles it into the site,
so that the notebooks can run `piplite.install("aima", deps=False)` offline.

## Check in a browser

`build.sh` checks that the site builds, and `verify_browser.py` that every
notebook runs in Pyodide: it serves `_output`, loads Pyodide in a headless
Chromium, installs the wheel just built and executes the code cells of each
notebook.

```bash
pip install playwright nbformat
python -m playwright install chromium
cd lite && ./build.sh && python verify_browser.py --lab search csp games planning logic
```

It exits with a nonzero status if a notebook raises an error. With `--lab
search csp games planning logic` it also runs those notebooks in the
JupyterLite application, presses Play and Step on each player, clicks the
8-puzzle, map-coloring and tic-tac-toe games, and saves screenshots of the
widgets in `lite/_screenshots`.

## Open work

Issue #1072 stays open until the site covers the book. Two steps are left:
running `verify_browser.py` in the CI (as a separate job, since it needs a
headless browser and is slower than the build and the deployment), and turning
the site into a companion of the textbook with MyST or Jupyter Book.
