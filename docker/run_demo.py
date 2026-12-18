"""Headless runner and independent checker for the STLPlanning examples.

For every selected example script (run_<name>.py) it
  1. runs the unmodified upstream script with runpy (plt.show() saves a PNG),
  2. captures the arguments and the result of PWLPlan.plan(),
  3. checks the returned piecewise-linear plans independently of the MILP:
     start state, time ordering, tmax, the L1 speed bound, optional hard goals,
     the STL specification (Boolean semantics on a dense time grid of the
     piecewise-linear trajectory), the "tasks" (rover-2), and the pairwise
     distance between agents,
and prints one line per example plus "[demo] RESULT: PASS|FAIL".

Usage: python3 docker/run_demo.py [example ...]   (default: STL_EXAMPLES or all)
Outputs (PNG plots, JSON plans) go to $STL_OUTPUT_DIR or a fresh temp dir.
"""
import json
import os
import runpy
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import PWLPlan  # noqa: E402

ALL = ["stlcg-1", "stlcg-2", "wall-1", "wall-2", "rover-1", "rover-2",
       "doorpuzzle-1", "doorpuzzle-2"]
DT = 0.005
TOL = 1e-6


def sample(pwl, dt=DT):
    """Positions of a piecewise-linear plan on a uniform time grid over [0, T]."""
    ts = np.array([p[1] for p in pwl])
    xs = np.array([p[0] for p in pwl])
    grid = np.arange(0.0, ts[-1] + 1e-9, dt)
    pos = np.stack([np.interp(grid, ts, xs[:, d]) for d in range(xs.shape[1])], axis=1)
    return grid, pos


def window_any(sig, lo, hi):
    """out[k] = any(sig[k+lo : k+hi+1]) (indices clipped to the signal)."""
    n = len(sig)
    c = np.concatenate([[0], np.cumsum(sig.astype(np.int64))])
    k = np.arange(n)
    a = np.clip(k + lo, 0, n)
    b = np.clip(k + hi + 1, 0, n)
    return (c[b] - c[a]) > 0


def window_all(sig, lo, hi):
    return ~window_any(~sig, lo, hi)


def evaluate(node, pos, dt):
    """Boolean signal of a PWLPlan.Node spec over the sampled trajectory."""
    op = node.op
    if op in ("mu", "negmu"):
        A, b = node.info["A"], np.asarray(node.info["b"]).reshape(-1)
        inside = np.all(pos @ A.T <= b[None, :] + TOL, axis=1)
        return inside if op == "mu" else ~np.all(pos @ A.T < b[None, :] - TOL, axis=1)
    subs = [evaluate(d, pos, dt) for d in node.deps]
    if op == "and":
        return np.all(subs, axis=0)
    if op == "or":
        return np.any(subs, axis=0)
    a, b = node.info["int"]
    lo, hi = int(np.floor(a / dt + 1e-9)), int(np.floor(b / dt + 1e-9))
    if op == "F":
        return window_any(subs[0], lo, hi)
    if op == "A":
        return window_all(subs[0], lo, hi)
    if op == "U":
        p, q = subs
        n = len(p)
        # first index >= k where p is false (n if none)
        nf = np.full(n + 1, n)
        for k in range(n - 1, -1, -1):
            nf[k] = k if not p[k] else nf[k + 1]
        nf = nf[:n]
        out = np.zeros(n, dtype=bool)
        qi = np.flatnonzero(q)
        for k in range(n):
            s0, s1 = k + lo, min(k + hi, nf[k], n - 1)
            if s1 < s0:
                continue
            j = np.searchsorted(qi, s0)
            out[k] = j < len(qi) and qi[j] <= s1
        return out
    raise ValueError("operator %s not supported by the checker" % op)


def check(captured):
    args, kw, plans = captured["args"], captured["kwargs"], captured["result"]
    x0s, specs = args[0], args[1]
    issues = []
    if plans is None or len(plans) == 0 or plans[0] is None:
        return ["no plan returned"], {}
    vmax = kw.get("vmax", 3.0)
    tmax = kw.get("tmax")
    stats = {"agents": len(plans), "makespan": max(p[-1][1] for p in plans)}
    sampled = []
    for i, (pwl, x0, spec) in enumerate(zip(plans, x0s, specs)):
        ts = np.array([p[1] for p in pwl])
        xs = np.array([p[0] for p in pwl])
        if np.abs(xs[0] - np.asarray(x0, dtype=float).reshape(-1)).max() > 1e-4 or abs(ts[0]) > 1e-4:
            issues.append("agent %d: wrong start" % i)
        if np.any(np.diff(ts) <= 0):
            issues.append("agent %d: times not increasing" % i)
        if tmax is not None and ts[-1] > tmax + 1e-4:
            issues.append("agent %d: T=%.3f > tmax" % (i, ts[-1]))
        speed = np.abs(np.diff(xs, axis=0)).sum(axis=1) / np.diff(ts)
        if speed.max() > vmax * (1 + 1e-4):
            issues.append("agent %d: L1 speed %.3f > vmax %.3f" % (i, speed.max(), vmax))
        if kw.get("hard_goals") is not None:
            if np.abs(xs[-1] - np.asarray(kw["hard_goals"][i], dtype=float)).max() > 1e-4:
                issues.append("agent %d: hard goal missed" % i)
        grid, pos = sample(pwl)
        sampled.append((grid, pos))
        if not evaluate(spec, pos, DT)[0]:
            issues.append("agent %d: STL spec violated on the sampled trajectory" % i)
    tasks = kw.get("tasks")
    if tasks:
        for t in range(len(tasks[0])):
            if not any(evaluate(tasks[a][t], sampled[a][1], DT)[0] for a in range(len(tasks))):
                issues.append("task %d done by no agent" % t)
        stats["tasks"] = len(tasks[0])
    if len(plans) > 1:
        dmin = np.inf
        for i in range(len(plans)):
            for j in range(i + 1, len(plans)):
                gi, pi = sampled[i]
                gj, pj = sampled[j]
                n = min(len(gi), len(gj))
                if n:
                    dmin = min(dmin, np.linalg.norm(pi[:n] - pj[:n], axis=1).min())
        stats["min_inter_agent_dist"] = round(float(dmin), 3)
        if not dmin > 0:
            issues.append("agents collide (min distance %.3f)" % dmin)
    return issues, stats


def run_one(name, outdir):
    path = os.path.join(REPO, "run_%s.py" % name)
    captured = {}
    orig_plan = PWLPlan.plan

    def plan_wrapper(*args, **kwargs):
        t0 = time.time()
        res = orig_plan(*args, **kwargs)
        captured.update(args=args, kwargs=kwargs, result=res, seconds=time.time() - t0)
        return res

    PWLPlan.plan = plan_wrapper
    plt.show = lambda *a, **k: plt.savefig(os.path.join(outdir, "%s.png" % name), dpi=80)
    print("\n========== %s ==========" % name, flush=True)
    try:
        runpy.run_path(path, run_name="__main__")
    finally:
        PWLPlan.plan = orig_plan
        plt.close("all")
    if not captured:
        return False, "plan() was not called", {}
    issues, stats = check(captured)
    stats["solve_s"] = round(captured["seconds"], 1)
    with open(os.path.join(outdir, "%s.json" % name), "w") as f:
        json.dump(captured["result"], f)
    return not issues, "; ".join(issues) if issues else "ok", stats


def main():
    names = sys.argv[1:] or os.environ.get("STL_EXAMPLES", " ".join(ALL)).split()
    outdir = os.environ.get("STL_OUTPUT_DIR") or tempfile.mkdtemp(prefix="stlplanning_")
    os.makedirs(outdir, exist_ok=True)
    os.chdir(outdir)
    results = []
    for name in names:
        ok, msg, stats = run_one(name, outdir)
        results.append((name, ok, msg, stats))
    print("\n========== summary ==========")
    for name, ok, msg, stats in results:
        print("[demo] %-13s %s  %s  %s" % (name, "PASS" if ok else "FAIL", json.dumps(stats), msg))
    print("[demo] outputs in %s" % outdir)
    passed = sum(ok for _, ok, _, _ in results)
    print("[demo] %d/%d examples planned and verified" % (passed, len(results)))
    print("[demo] RESULT: %s" % ("PASS" if passed == len(results) else "FAIL"))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
