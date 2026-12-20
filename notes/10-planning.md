# Planning algorithms

Notebook: [10-Planning-Algorithms.ipynb](../10-Planning-Algorithms.ipynb)

![Planning and search](../assets/planning-flow.svg)

Search and planning procedures read a structured task. They do not call a model, and they do not receive the gold label while they search.

## A*

A* expands the open state with the smallest `f = g + h`. On a grid, `g` is the path cost so far and `h` is the Manhattan distance to the goal. The open 3 by 3 grid from `(0,0)` to `(2,2)` has cost 4. The 4 by 3 grid with walls at `(2,0)` and `(2,1)` has cost 7.

## MCTS

Monte Carlo tree search runs a fixed number of simulations. Each simulation selects with UCT, expands one untried action, rolls out, and backs up a reward of 1 when the rollout reaches the goal. The notebook then keeps the root action with the most visits. The seed is fixed so the printed visits can be checked.

## HTN and replanning

A hierarchical task network decomposes `deliver` into primitive actions. The first method whose preconditions hold is tried first. If `road(A,C)` is open, that method is `load`, `driveAC`, `unloadC`. Replanning marks `driveAC` as blocked and searches again. The remaining plan is `load`, `driveAB`, `unloadB`. The notebook then runs the plan and checks that the package is at B.

The later notebook [Efficient goal seeking](18-goal-seeking.md) compares cheaper searches on this same grid, splits the goal into subgoals, and replans after a drive fails. Notebook 20 plans in a learned latent space instead of on the named grid cells.

Papers:

- A*: https://doi.org/10.1109/TSSC.1968.300136
- MCTS: https://doi.org/10.1007/11871842_29
- HTN: https://doi.org/10.1613/jair.1141
- Replanning: https://strathprints.strath.ac.uk/2776

Next: [Generation settings and evaluation](11-evaluation.md)
