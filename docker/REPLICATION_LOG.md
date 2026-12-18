---
venue: RAL
year: 2022
repo: sundw2014__STLPlanning
url: https://github.com/sundw2014/STLPlanning
commit: 23f9551
paper: Multi-Agent Motion Planning From Signal Temporal Logic Specifications
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/shim/gurobipy.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (benchmark scripts)
demo: runs the unchanged run_stlcg-1/2.py benchmarks with a gurobipy shim on HiGHS (Gurobi is licensed) and checks the plans independently (start, speed, tmax, STL spec on a 5 ms grid, tasks, inter-agent distance)
run_command: docker build -t osrr/sundw2014__stlplanning:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/sundw2014__stlplanning:demo
result: partial
result_detail: "HiGHS instead of Gurobi: 4/8 paper benchmarks give verified plans (stlcg-1 1.0 s, stlcg-2 0.09 s optimal, paper 0.855/0.175 s; wall-1 and rover-2 only time-limit incumbents after 600 s, paper 20.8/101.6 s); wall-2, rover-1, doorpuzzle-1/2 no feasible plan in 600 s (paper 49.5-180.5 s); default demo stlcg-1/2 PASS"
fixes: "Gurobi (licensed, not used) replaced by an open gurobipy shim on HiGHS 1.7.2 (highspy); abs_ linearised with binary+big-M only where needed, exact one-sided relaxation elsewhere; headless runner (plt.show -> PNG, test.lp not written) and independent plan checker; versions pinned (numpy 1.26.4, matplotlib 3.8.4, pycddlib 2.1.7, pypoman 1.1.0)"
image_size: 815 MB
build_minutes: 2
work_minutes: 100
date: "2026-12-18"
---

## Summary

STLPlanning encodes STL specifications for one or more agents as a MILP over time-stamped
piecewise-linear paths and solves it with Gurobi. Gurobi is licensed, so it was not used (not even
the PyPI size-limited licence). I wrote a small `gurobipy` stand-in (`docker/shim/gurobipy.py`, unofficial and not affiliated with Gurobi) that
builds the same MILP from the unchanged upstream code and solves it with the open-source HiGHS
solver. The default container runs the paper's stlcg-1 and stlcg-2 benchmarks. An independent
checker samples the returned paths and checks the STL specification, the speed limit and the other
constraints. It prints `[demo] RESULT: PASS`. Both are solved to optimality in about 1 s, close to the
paper's Gurobi times.

Of the paper's 8 benchmarks (Table I), 4 give verified plans with HiGHS. The 4-agent wall-1 and
2-agent rover-2 plans are only time-limit incumbents after 600 s, where Gurobi needed 20.8 s and
101.6 s. The other 4 (wall-2, rover-1, doorpuzzle-1, doorpuzzle-2) found no feasible solution in
600 s, where the paper reports 49.5 to 180.5 s. So the method works and its plans are correct where
found, but the paper's run times depend on Gurobi and could not be reproduced. Result: partial.

## Repository

- Pure Python: `PWLPlan.py` (the method: STL tree `Node`, AND-OR constraint tree with big-M
  binaries, velocity/time/clearance constraints, `plan()`), `vis.py` (pypoman + matplotlib plot),
  and one `run_<benchmark>.py` per Table I benchmark (stlcg-1/2, wall-1/2, rover-1/2, doorpuzzle-1/2).
- Requirements in the README: Gurobi (licence), numpy, matplotlib, pypoman (needs libgmp-dev).
- No Docker files, no tests, no data beyond the benchmark definitions in the scripts.

## Steps

1. Read the README and code. The gurobipy API used is small: `Model`, `addVar(s)` (continuous with
   `lb=-GRB.INFINITY`, binary), `addConstr(s)` with linear `==`/`<=`/`>=`, the general constraint
   `abs_x == abs_(x)` (L1 norms), `setParam(IntFeasTol, MIPGap)`, `setObjective`, `optimize`,
   `getAttr('NumBinVars')`, `write('test.lp')`, `dispose`, `Var.X`. Infeasible or failed solves are
   detected by the exception raised by `.X`.
2. Wrote `docker/shim/gurobipy.py`, which is on `PYTHONPATH` so `from gurobipy import *` loads it.
   It provides linear expressions (numpy scalars defer through `__array_ufunc__ = None`) and builds a
   column-wise HiGHS model through highspy. `IntFeasTol` maps to `mip_feasibility_tolerance` (1e-6
   here), `MIPGap` to `mip_rel_gap`, 3 threads, and `STL_TIME_LIMIT` (600 s) per solve. On a time-out
   it returns the incumbent (as Gurobi does) or no solution, and upstream then returns `[None]`.
   `m.write("test.lp")` is skipped unless `STL_WRITE_LP=1`.
3. `abs_` was first linearised exactly everywhere (one binary + big-M 1e3 per abs). stlcg-1/2 were
   solved optimally (13.21 / 8.42, 1.7 / 0.25 s). wall-1 had no incumbent for several minutes, then
   reached the 600 s limit with a 20% gap. wall-2 found no feasible point in 600 s.
4. Added an exact presolve to the shim. When the abs variable appears only on the side where a
   larger value can only hurt (`<=` rows with positive coefficient, `>=` rows with negative one, no
   objective), the upper half (binary) is dropped. This holds for the L1 speed bound and the two
   segment-length terms of the clearance constraint. The positive midpoint term keeps its binary.
   Same optima on stlcg-1/2 (13.21 / 8.42), now 1.0 / 0.09 s. On wall-1/2 this removed 912 of 1344
   abs binaries.
5. Ran all 8 benchmarks (`--cpus=3`, 3 HiGHS threads, up to two containers at a time) with a 600 s
   limit per solve. wall-2 and doorpuzzle-1 were also tried with `STL_HEURISTIC_EFFORT=0.5`
   (HiGHS `mip_heuristic_effort`, default 0.05). Still no feasible solution.
6. Wrote `docker/run_demo.py`. It runs each upstream script with `runpy` (`plt.show` saves a PNG),
   wraps `PWLPlan.plan` to capture the arguments and result, and checks independently: start state,
   increasing times, `tmax`, the L1 speed limit, hard goals, and Boolean STL semantics of the
   script's own `Node` tree on a 5 ms grid of the PWL trajectory. For rover-2 it checks that each
   task is done by some agent, and for multi-agent plans the minimum inter-agent distance. A
   negative test moved single waypoints of the stlcg-1 plan into the obstacle. All 8 mutations were
   flagged (spec violated, plus speed in 7).
7. The default `CMD` (non-root user `planner`) runs stlcg-1 and stlcg-2. Outputs go to
   `$STL_OUTPUT_DIR` or a `tempfile` directory. pyflakes on `docker/` is clean.

All builds used `MAKEFLAGS=-j3` (pycddlib is a wheel; nothing large compiled). All runs used
`--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` (CPU only; the host GPU had failed, and none is needed).

## Result

Default demo:
```
[gurobipy-shim] abs_: 0 exact (binary), 18 relaxed exactly (no binary needed)
[gurobipy-shim] HiGHS 804 vars (738 binary), 2179 rows, MIPGap=0.0001, IntFeasTol=1e-06, time limit 600s
[gurobipy-shim] status: Optimal, objective 13.21000000000067
sovling it takes 1.039 s
...
[demo] stlcg-1       PASS  {"agents": 1, "makespan": 13.21000000000067, "solve_s": 1.1}  ok
[demo] stlcg-2       PASS  {"agents": 1, "makespan": 8.420000000000488, "solve_s": 0.1}  ok
[demo] 2/2 examples planned and verified
[demo] RESULT: PASS
```

All benchmarks (HiGHS 1.7.2, 3 threads, 600 s limit; paper: Gurobi on Xeon Silver 4110):

| benchmark | agents | binaries (shim) | MIPGap | HiGHS result | check | paper (s) |
|---|---|---|---|---|---|---|
| stlcg-1 | 1 | 738 | 1e-4 | optimal 13.21 in 1.0 s | PASS | 0.855 |
| stlcg-2 | 1 | 315 | 1e-4 | optimal 8.42 in 0.09 s | PASS | 0.175 |
| wall-1 | 4 | 2280 | 0.05 | incumbent 9.89 at 600 s (gap ~20%) | PASS (min dist 1.11) | 20.8 |
| wall-2 | 4 | 1992 | 0.3 | no feasible in 600 s (also with heuristic effort 0.5) | FAIL | 172.9 |
| rover-1 | 1 | 2480 | 0.85 | no feasible in 600 s | FAIL | 180.5 |
| rover-2 | 2 | 2688 | 0.7 | incumbent 11.42 at 600 s | PASS (4 tasks, min dist 2.0) | 101.6 |
| doorpuzzle-1 | 1 | 8736 | 0.99 | no feasible in 600 s (heuristic effort 0.5) | FAIL | 49.5 |
| doorpuzzle-2 | 1 | 12516 | 0.99 | no feasible in 600 s | FAIL | 175.6 |

Logs (kept locally, not in this repository): `build*.log`, `run1.log`, `run2.log`, `run_rover.log`, `run3.log`, `run_dp2.log`, `run_default.log`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sundw2014__STLPlanning.git
cd sundw2014__STLPlanning
docker build -t osrr/sundw2014__stlplanning:demo .
docker run --rm --cpus=3 osrr/sundw2014__stlplanning:demo                    # stlcg-1/2, ~10 s
# other benchmarks (each up to STL_TIME_LIMIT seconds with HiGHS):
docker run --rm --cpus=3 osrr/sundw2014__stlplanning:demo python3 docker/run_demo.py wall-1 rover-2
# keep plots and plans:
mkdir -p out && docker run --rm --cpus=3 -e STL_OUTPUT_DIR=/out -v "$PWD/out:/out" \
  --user "$(id -u):$(id -g)" osrr/sundw2014__stlplanning:demo
```
With a Gurobi licence of your own, you can run the upstream scripts against real gurobipy by leaving
`docker/shim` off `PYTHONPATH`. This was not done here.

## Limitations / notes

- Gurobi was not used, by the rules of this replication (no licence of any kind, including the PyPI restricted one). The
  paper's run times are Gurobi times. HiGHS matches them on the two small benchmarks but is one to
  two orders of magnitude slower, or finds nothing in 600 s, on the larger ones. The failures come
  from the solver, not from the planner code. Longer limits were not tried within the time box.
- wall-1 and rover-2 plans are time-limit incumbents. They satisfy all checked constraints but are
  not proven within the requested MIPGap.
- Binary counts differ from what Gurobi would report. The shim adds one binary per abs that needs
  it, while Gurobi handles `abs_` internally. `NumBinVars` printed by upstream excludes them.
- The checker uses Boolean semantics on a 5 ms grid with the raw (unbloated) regions. It confirms
  correctness of the returned plans, not the robustness margins (bloat/size) of the encoding.
- Upstream writes `test.lp` into the working directory on every solve. The shim skips it unless
  `STL_WRITE_LP=1`. In `run_rover-2.py`, the hard-coded 4 start positions are cut to N=2 agents.

## Reviewer note (2026-12-18)

Checked in the source and logs:
- PWLPlan.py and vis.py import gurobipy, and there is no free-solver option.
- The Dockerfile pip-installs only numpy, matplotlib, scipy, pycddlib, pypoman and highspy 1.7.2. gurobipy appears only in a comment, so no Gurobi package or licence (not even the size-limited PyPI one) was used.
- The local docker/shim/gurobipy.py maps the calls to HiGHS.
- run_default.log reports `2/2 examples planned and verified` and `[demo] RESULT: PASS`; the full-benchmark logs end in FAIL for the four benchmarks with no plan.
- Only new files were added to the repository; no upstream file was changed.

The result stays partial: stlcg-1/2 solve to optimality with HiGHS, but 4 of the 8 paper benchmarks find no feasible plan within 600 s and 2 only reach time-limit incumbents. The paper's Gurobi run times are not comparable.
