"""Unofficial, minimal stand-in for the subset of `gurobipy` used by STLPlanning.

This is NOT Gurobi and is not affiliated with or endorsed by Gurobi Optimization.
It is a small HiGHS-based alternative for users without a Gurobi licence. It is
only importable inside the Docker image, whose Dockerfile puts docker/shim on
PYTHONPATH; the repository scripts run outside the image never see it and keep
using the real gurobipy. Run times differ from Gurobi (see docker/REPLICATION_LOG.md).

Gurobi is a licensed solver. This module implements only the API surface that
PWLPlan.py and vis.py touch (Model, addVar/addVars/addConstr/addConstrs,
abs_ general constraints, setParam, setObjective, optimize, getAttr,
write, dispose, Var.X and the GRB constants) and solves the resulting MILP
with the open-source HiGHS solver through `highspy`.

`abs_x == abs_(x)` is linearised exactly with one binary and a big-M
(STL_ABS_BIGM, default 1e3, the same magnitude as PWLPlan.M); the binary is
left out where the abs value is only ever bounded from above (see _abs_rows).
Gurobi's IntFeasTol and MIPGap map to HiGHS mip_feasibility_tolerance and
mip_rel_gap; STL_HEURISTIC_EFFORT sets HiGHS mip_heuristic_effort (default
0.05). STL_TIME_LIMIT (seconds, default 600) bounds each solve; if the limit
is hit with a feasible incumbent, that incumbent is returned, as Gurobi does.
"""
import os

import highspy
import numpy as np

SHIM = True
TIME_LIMIT = float(os.environ.get("STL_TIME_LIMIT", "600"))
ABS_BIGM = float(os.environ.get("STL_ABS_BIGM", "1e3"))
THREADS = int(os.environ.get("STL_THREADS", "3"))
HEURISTIC_EFFORT = float(os.environ.get("STL_HEURISTIC_EFFORT", "0.05"))  # HiGHS default

__all__ = ["GRB", "GurobiError", "Model", "LinExpr", "Var", "abs_", "quicksum"]

_NUM = (int, float, np.integer, np.floating)


class GRB:
    CONTINUOUS = "C"
    BINARY = "B"
    INTEGER = "I"
    MINIMIZE = 1
    MAXIMIZE = -1
    INFINITY = 1e100
    OPTIMAL = 2
    INFEASIBLE = 3
    TIME_LIMIT = 9

    class Param:
        IntFeasTol = "IntFeasTol"
        MIPGap = "MIPGap"
        OutputFlag = "OutputFlag"
        NonConvex = "NonConvex"
        TimeLimit = "TimeLimit"


class GurobiError(Exception):
    pass


class LinExpr:
    __slots__ = ("terms", "const")
    __array_ufunc__ = None  # make numpy scalars defer to our reflected operators

    def __init__(self, terms=None, const=0.0):
        self.terms = terms if terms is not None else {}
        self.const = float(const)

    @staticmethod
    def of(x):
        if isinstance(x, LinExpr):
            return x
        if isinstance(x, Var):
            return LinExpr({x.idx: 1.0})
        if isinstance(x, _NUM):
            return LinExpr(const=x)
        raise TypeError("unsupported operand %r" % (x,))

    def __add__(self, o):
        o = LinExpr.of(o)
        terms = dict(self.terms)
        for k, c in o.terms.items():
            terms[k] = terms.get(k, 0.0) + c
        return LinExpr(terms, self.const + o.const)

    __radd__ = __add__

    def __neg__(self):
        return LinExpr({k: -c for k, c in self.terms.items()}, -self.const)

    def __sub__(self, o):
        return self + (-LinExpr.of(o))

    def __rsub__(self, o):
        return LinExpr.of(o) + (-self)

    def __mul__(self, k):
        if not isinstance(k, _NUM):
            raise GurobiError("only linear expressions are supported")
        k = float(k)
        return LinExpr({v: c * k for v, c in self.terms.items()}, self.const * k)

    __rmul__ = __mul__

    def __truediv__(self, k):
        return self * (1.0 / float(k))

    def __le__(self, o):
        return TempConstr(self - o, "<")

    def __ge__(self, o):
        return TempConstr(self - o, ">")

    def __eq__(self, o):
        if isinstance(o, GenAbs):
            return TempConstr(None, "abs", (self, o.arg))
        return TempConstr(self - o, "=")

    __hash__ = None


class Var(LinExpr):
    __slots__ = ("idx", "model")

    def __init__(self, model, idx):
        LinExpr.__init__(self, {idx: 1.0}, 0.0)
        self.idx = idx
        self.model = model

    def __hash__(self):
        return hash((id(self.model), self.idx))

    @property
    def X(self):
        sol = self.model._solution
        if sol is None:
            raise GurobiError("Unable to retrieve attribute 'X'")
        return float(sol[self.idx])


class GenAbs:
    def __init__(self, arg):
        self.arg = arg


def abs_(x):
    return GenAbs(x)


def quicksum(it):
    r = LinExpr()
    for x in it:
        r = r + x
    return r


class TempConstr:
    def __init__(self, expr, sense, extra=None):
        self.expr = expr
        self.sense = sense
        self.extra = extra


class tupledict(dict):
    pass


class Model:
    def __init__(self, name=""):
        self.name = name
        self.lb, self.ub, self.vtype = [], [], []
        self.rows = []  # (terms dict, lo, hi)
        self.obj = LinExpr()
        self.sense = GRB.MINIMIZE
        self.params = {"MIPGap": 1e-4, "IntFeasTol": 1e-5, "OutputFlag": 1,
                       "TimeLimit": TIME_LIMIT}
        self._solution = None
        self.status = None
        self.abs_defs = []  # (res, arg) of abs_ general constraints
        self._abs_def_row_ids = set()

    # variables -----------------------------------------------------------
    def addVar(self, lb=0.0, ub=GRB.INFINITY, obj=0.0, vtype=GRB.CONTINUOUS, name=""):
        idx = len(self.lb)
        if vtype == GRB.BINARY:
            lb, ub = max(lb, 0.0), min(ub, 1.0)
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.vtype.append(vtype)
        return Var(self, idx)

    def addVars(self, n, lb=0.0, ub=GRB.INFINITY, vtype=GRB.CONTINUOUS, name=""):
        return tupledict((i, self.addVar(lb=lb, ub=ub, vtype=vtype)) for i in range(n))

    def update(self):
        pass

    # constraints ---------------------------------------------------------
    def _row(self, expr, lo, hi):
        terms = {k: c for k, c in expr.terms.items() if c != 0.0}
        self.rows.append((terms, lo - expr.const, hi - expr.const))

    def addConstr(self, tc, name=""):
        inf = np.inf
        if tc.sense == "<":
            self._row(tc.expr, -inf, 0.0)
        elif tc.sense == ">":
            self._row(tc.expr, 0.0, inf)
        elif tc.sense == "=":
            self._row(tc.expr, 0.0, 0.0)
        elif tc.sense == "abs":
            res, arg = (LinExpr.of(e) for e in tc.extra)
            # res >= |arg| always; the upper side (one binary + big-M) is added in
            # _build() only where it is needed (see _abs_rows).
            self._abs_def_row_ids.add(len(self.rows))
            self._row(res - arg, 0.0, inf)
            self._abs_def_row_ids.add(len(self.rows))
            self._row(res + arg, 0.0, inf)
            self.abs_defs.append((res, arg))
        else:
            raise GurobiError("unsupported constraint")

    def addConstrs(self, gen, name=""):
        for tc in gen:
            self.addConstr(tc)

    # parameters / attributes ---------------------------------------------
    def _abs_rows(self):
        """Upper side of res == |arg|: res <= arg + M b, res <= -arg + M (1 - b).

        Skipped (exact presolve) when res is a single variable that appears in every
        other row and in the objective only on the side where a larger value can only
        hurt (<= rows with positive coefficient, >= rows with negative coefficient,
        non-negative minimised cost): any solution of the relaxed model then stays
        feasible and equally good with res lowered to |arg|. This is what keeps the
        L1 speed bound and the segment-length terms of the clearance constraint free
        of binaries; the positive term of the clearance constraint keeps its binary.
        """
        users = {}
        for res, _ in self.abs_defs:
            if len(res.terms) == 1 and res.const == 0.0:
                users[next(iter(res.terms))] = []
        for i, (terms, _, _) in enumerate(self.rows):
            if i in self._abs_def_row_ids:
                continue
            for k in terms:
                if k in users:
                    users[k].append(i)
        need = []
        skipped = 0
        for res, arg in self.abs_defs:
            relax = False
            if len(res.terms) == 1 and res.const == 0.0:
                k, c = next(iter(res.terms.items()))
                if c > 0 and k in users:
                    relax = self.obj.terms.get(k, 0.0) * self.sense >= 0
                    for i in users[k]:
                        terms, lo, hi = self.rows[i]
                        ck = terms[k]
                        if (ck > 0 and lo != -np.inf) or (ck < 0 and hi != np.inf):
                            relax = False
                            break
            if relax:
                skipped += 1
            else:
                need.append((res, arg))
        return need, skipped

    def setParam(self, key, value):
        self.params[key] = value

    def getAttr(self, attr):
        if attr == "NumBinVars":
            return sum(1 for t in self.vtype if t == GRB.BINARY)
        if attr == "NumVars":
            return len(self.lb)
        if attr == "NumConstrs":
            return len(self.rows)
        raise GurobiError("unknown attribute %s" % attr)

    def getEnv(self):
        return self

    def setObjective(self, expr, sense=GRB.MINIMIZE):
        self.obj = LinExpr.of(expr)
        self.sense = sense

    def write(self, filename):
        # Upstream writes the model to ./test.lp for debugging; only honour it when asked.
        if os.environ.get("STL_WRITE_LP"):
            self._build().writeModel(filename)

    def dispose(self):
        self.rows = []

    # solve ---------------------------------------------------------------
    def _build(self):
        if not getattr(self, "_abs_done", False):
            self._abs_done = True
            need, skipped = self._abs_rows()
            big = ABS_BIGM
            for res, arg in need:
                b = self.addVar(vtype=GRB.BINARY)
                self._row(res - arg - big * LinExpr.of(b), -np.inf, 0.0)   # b=0: res <= arg
                self._row(res + arg + big * LinExpr.of(b), -np.inf, big)   # b=1: res <= -arg
            self.abs_stats = (len(need), skipped)
            print("[gurobipy-shim] abs_: %d exact (binary), %d relaxed exactly (no binary needed)"
                  % (len(need), skipped), flush=True)
        h = highspy.Highs()
        h.setOptionValue("output_flag", bool(self.params.get("OutputFlag", 1)))
        h.setOptionValue("mip_rel_gap", float(self.params["MIPGap"]))
        h.setOptionValue("mip_feasibility_tolerance", float(self.params["IntFeasTol"]))
        h.setOptionValue("time_limit", float(self.params["TimeLimit"]))
        h.setOptionValue("threads", THREADS)
        h.setOptionValue("mip_heuristic_effort", HEURISTIC_EFFORT)
        n = len(self.lb)
        inf = highspy.kHighsInf
        lp = highspy.HighsLp()
        lp.num_col_ = n
        lp.num_row_ = len(self.rows)
        cost = np.zeros(n)
        for k, c in self.obj.terms.items():
            cost[k] = c * self.sense
        lp.col_cost_ = cost
        lp.offset_ = self.obj.const * self.sense
        lp.col_lower_ = np.array([-inf if v <= -1e99 else v for v in self.lb])
        lp.col_upper_ = np.array([inf if v >= 1e99 else v for v in self.ub])
        lp.row_lower_ = np.array([-inf if r[1] == -np.inf else r[1] for r in self.rows])
        lp.row_upper_ = np.array([inf if r[2] == np.inf else r[2] for r in self.rows])
        # column-wise sparse matrix
        cols = [[] for _ in range(n)]
        for i, (terms, _, _) in enumerate(self.rows):
            for k, c in terms.items():
                cols[k].append((i, c))
        start, index, value = [0], [], []
        for col in cols:
            for i, c in col:
                index.append(i)
                value.append(c)
            start.append(len(index))
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
        lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
        lp.a_matrix_.value_ = np.array(value, dtype=np.float64)
        lp.integrality_ = [highspy.HighsVarType.kInteger if t != GRB.CONTINUOUS
                           else highspy.HighsVarType.kContinuous for t in self.vtype]
        h.passModel(lp)
        return h

    def optimize(self):
        h = self._build()
        print("[gurobipy-shim] HiGHS %d vars (%d binary), %d rows, MIPGap=%g, IntFeasTol=%g, time limit %gs"
              % (len(self.lb), self.getAttr("NumBinVars"), len(self.rows),
                 self.params["MIPGap"], self.params["IntFeasTol"], self.params["TimeLimit"]),
              flush=True)
        h.run()
        status = h.getModelStatus()
        info = h.getInfo()
        has_sol = info.primal_solution_status == 2  # kSolutionStatusFeasible
        self.status = h.modelStatusToString(status)
        print("[gurobipy-shim] status: %s, objective %s" %
              (self.status, info.objective_function_value if has_sol else "-"), flush=True)
        self._solution = np.array(h.getSolution().col_value) if has_sol else None
