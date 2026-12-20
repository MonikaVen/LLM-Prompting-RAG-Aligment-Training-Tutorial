# Efficient goal seeking

Notebook: [18-Efficient-Goal-Seeking.ipynb](../18-Efficient-Goal-Seeking.ipynb)

![Efficient goal seeking](../assets/goal-seeking.svg)

Notebook 10 finds a shortest path with A*, chooses one action with Monte Carlo tree search, and replans a delivery after a named road is blocked. This notebook keeps the notebook 10 grid and compares cheaper ways to reach the same goal. The grid is width 4, height 3, with walls at `(2, 0)` and `(2, 1)`. The start is `(0, 0)` and the goal is `(3, 0)`. Each step costs 1. The heuristic is the Manhattan distance to the goal.

An expansion is counted when a non-goal cell is taken from the open list and its neighbors are generated.

## Search comparison

Breadth-first search expands the oldest open cell. Greedy best-first search expands the cell with the smallest Manhattan distance. A* expands the smallest `f = g + h`.

On the CPU run, all three methods reached the goal with cost `7`. Breadth-first search expanded `9` cells. Greedy search expanded `8` cells. A* expanded `9` cells. The shared path was `0,0 -> 1,0 -> 1,1 -> 1,2 -> 2,2 -> 3,2 -> 3,1 -> 3,0`. On this small grid the cheaper expansion count did not change the path cost.

## Weighted A*

Weighted A* uses `f = g + w h`. The notebook sets `w` to `2`. On the CPU run, the cost stayed `7` and the expansion count fell from `9` to `8`. The path stayed the A* path. A heavier weight can return a longer path on a larger map. This grid did not show that longer path.

## Bidirectional search

Bidirectional search grows one frontier from the start and one frontier from the goal. On the CPU run, the frontiers met at `(1, 1)` after `7` expansions. The joined path was `0,0 -> 0,1 -> 1,1 -> 1,2 -> 2,2 -> 3,2 -> 3,1 -> 3,0`. The cost was `7`.

## Subgoals

The subgoal is `(1, 2)`. A* from the start to the subgoal cost `3`. A* from the subgoal to `(3, 0)` cost `4`. The joined path cost `7`: `0,0 -> 0,1 -> 0,2 -> 1,2 -> 2,2 -> 3,2 -> 3,1 -> 3,0`.

## Plan and execute

The first plan is `load, driveAC, unloadC`. After `load`, `roadAC` closes. `driveAC` fails. The planner then writes `driveAB, unloadB` from the current facts. On the CPU run, both replanned actions ran and `goal` was `True`.

Notebook 10 replans after a named road is blocked before the plan starts. This notebook runs one action, observes the failure, and then replans.

## Tabular Q-learning

The line world has tiles `0`, `1`, and `2`. The start is tile `0`. The goal is tile `2`. Training uses 160 episodes, seed `7`, epsilon `0.25`, learning rate `0.6`, and discount `0.9`. A move onto the goal pays `1`.

On the CPU run, the Q values were tile 0 `[0.81, 0.9]`, tile 1 `[0.81, 1.0]`, and tile 2 `[0.0, 0.0]`. The greedy actions were `right, right`, and the goal was reached.

Paper: https://doi.org/10.1007/BF00992698

## Progress check

After each step, the notebook compares the remaining Manhattan distance with the previous distance. A rise requests a replan.

On the CPU run, the A* path went from remaining distance `3` to `2` at `(1, 0)`, then to `3` at `(1, 1)`. The walls force that detour, so the remaining distance rose while the agent was still on the shortest path. The replan from `(1, 1)` cost `5` and reached the goal.

The wrong step from `(0, 0)` to `(0, 1)` raised the remaining distance from `3` to `4`. The replan from `(0, 1)` cost `6` and reached the goal by `0,1 -> 1,1 -> 1,2 -> 2,2 -> 3,2 -> 3,1 -> 3,0`.

A* paper: https://doi.org/10.1109/TSSC.1968.300136

Next: [Contemporary LLM clone](19-contemporary-clone.md)
