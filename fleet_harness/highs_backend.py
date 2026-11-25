"""A drop-in for the slice of gurobipy that Julian's MPC uses, solved with HiGHS.

Why: on CÉCI Lyra the Gurobi academic WLS licence allows 2 machines at once, which caps
the fleet (Julian, meeting 19 Nov: run the MPC without Gurobi). This module copies only
what `belgian_dwellings/simulation/mpc_ems.py` calls, so his code runs unchanged:

    gp.Env(empty=True), env.setParam, env.start            no-ops (no licence session)
    gp.Model(name, env=), model.Params.<name> = value      TimeLimit used; Threads must be 1
    model.addVars(*ranges, lb, ub, vtype, name)            scalar, nested-list or flat-list bounds
    model.addVar(lb, ub, vtype, name)
    model.addConstr(lhs <=|>=|== rhs, name=)               constants on either side
    model.setObjective(expr, GRB.MINIMIZE)
    model.getConstrs(), model.getVars(), model.remove(x)
    model.optimize(), model.status / .Status, model.Runtime, model.write(path), model.close()
    var.x
    GRB.CONTINUOUS, BINARY, INFINITY, MINIMIZE, OPTIMAL, TIME_LIMIT, MEM_LIMIT, ...

Expressions are a coefficient dict + constant. Constraints are stored in Python lists and
the whole model is passed to HiGHS once per optimize() (the realistic MPC rebuilds the model
every 15-min step), which avoids highspy's per-call modelling overhead.

Use `use_highs()` to swap it into mpc_ems for the duration of a run (see mpc_runner).
"""

import contextlib
import time
import types

import numpy as np

import highspy

# ---------------------------------------------------------------------------
# Constants (Gurobi's numeric values, so saved status codes stay comparable)
# ---------------------------------------------------------------------------

GRB = types.SimpleNamespace(
    CONTINUOUS="C",
    BINARY="B",
    INTEGER="I",
    INFINITY=1e100,
    MINIMIZE=1,
    MAXIMIZE=-1,
    LOADED=1,
    OPTIMAL=2,
    INFEASIBLE=3,
    INF_OR_UNBD=4,
    UNBOUNDED=5,
    ITERATION_LIMIT=7,
    TIME_LIMIT=9,
    SOLUTION_LIMIT=10,
    INTERRUPTED=11,
    NUMERIC=12,
    MEM_LIMIT=17,
)

# Anything at or above this is treated as infinite (Gurobi itself uses 1e100; >= 1e30 is
# infinite in HiGHS too).
_INF_CUTOFF = 1e30

_MS = highspy.HighsModelStatus
_STATUS = {
    _MS.kOptimal: GRB.OPTIMAL,
    _MS.kModelEmpty: GRB.OPTIMAL,
    _MS.kInfeasible: GRB.INFEASIBLE,
    _MS.kUnboundedOrInfeasible: GRB.INF_OR_UNBD,
    _MS.kUnbounded: GRB.UNBOUNDED,
    _MS.kTimeLimit: GRB.TIME_LIMIT,
    _MS.kIterationLimit: GRB.ITERATION_LIMIT,
    _MS.kSolutionLimit: GRB.SOLUTION_LIMIT,
    _MS.kInterrupt: GRB.INTERRUPTED,
    _MS.kHighsInterrupt: GRB.INTERRUPTED,
    _MS.kMemoryLimit: GRB.MEM_LIMIT,
}
# Any other HiGHS status (solve/model/presolve errors, unknown) -> NUMERIC (12): not in
# Julian's accepted set {2, 9, 17}, so his retry loop handles it like any failure.

_SOLUTION_FEASIBLE = 2  # HighsInfo.primal_solution_status: kSolutionStatusFeasible


class HighsBackendError(Exception):
    """Raised where gurobipy raises GurobiError (e.g. reading .x without a solution)."""


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------

def _is_number(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


class _ExprOps:
    """Arithmetic and comparisons shared by Var and LinExpr.

    __array_ufunc__ = None makes numpy hand `np.float64 * expr` back to our __rmul__
    instead of building an object array (simugrid's WaterHeater.calc_end_temp multiplies
    a variable by np.exp(...)).
    """

    __array_ufunc__ = None

    def _expr(self):
        raise NotImplementedError

    def __add__(self, other):
        return self._expr()._add(other, 1.0)

    def __radd__(self, other):
        return self._expr()._add(other, 1.0)

    def __sub__(self, other):
        return self._expr()._add(other, -1.0)

    def __rsub__(self, other):
        return (-self._expr())._add(other, 1.0)

    def __neg__(self):
        return self._expr()._scale(-1.0)

    def __pos__(self):
        return self._expr()

    def __mul__(self, other):
        if not _is_number(other):
            raise HighsBackendError("only linear expressions are supported")
        return self._expr()._scale(float(other))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if not _is_number(other):
            raise HighsBackendError("only linear expressions are supported")
        return self._expr()._scale(1.0 / float(other))

    def __le__(self, other):
        return TempConstr(self._expr()._add(other, -1.0), "<")

    def __ge__(self, other):
        return TempConstr(self._expr()._add(other, -1.0), ">")

    def __eq__(self, other):
        return TempConstr(self._expr()._add(other, -1.0), "=")

    __hash__ = object.__hash__  # Vars are dict keys; keep identity hashing


class Var(_ExprOps):
    __slots__ = ("model", "lb", "ub", "vtype", "VarName", "_col", "_alive")

    def __init__(self, model, lb, ub, vtype, name):
        self.model = model
        self.lb = float(lb)
        self.ub = float(ub)
        self.vtype = vtype
        self.VarName = name
        self._col = None
        self._alive = True

    def _expr(self):
        return LinExpr({self: 1.0}, 0.0)

    @property
    def x(self):
        sol = self.model._x
        if sol is None or self._col is None:
            raise HighsBackendError(f"Unable to retrieve attribute 'x' of {self.VarName}")
        return float(sol[self._col])

    X = x
    LB = property(lambda self: self.lb)
    UB = property(lambda self: self.ub)

    def __repr__(self):
        return f"<highs Var {self.VarName}>"


class LinExpr(_ExprOps):
    __slots__ = ("coefs", "const")

    def __init__(self, coefs=None, const=0.0):
        self.coefs = coefs if coefs is not None else {}
        self.const = const

    def _expr(self):
        return self

    def _add(self, other, sign):
        """A new expression: self + sign * other."""
        coefs = dict(self.coefs)
        const = self.const
        if _is_number(other):
            const += sign * float(other)
        elif isinstance(other, Var):
            coefs[other] = coefs.get(other, 0.0) + sign
        elif isinstance(other, LinExpr):
            for v, c in other.coefs.items():
                coefs[v] = coefs.get(v, 0.0) + sign * c
            const += sign * other.const
        else:
            return NotImplemented
        return LinExpr(coefs, const)

    def _scale(self, k):
        return LinExpr({v: c * k for v, c in self.coefs.items()}, self.const * k)

    def __repr__(self):
        terms = " + ".join(f"{c:g} {v.VarName}" for v, c in self.coefs.items())
        return f"<highs LinExpr {terms} + {self.const:g}>"


class TempConstr:
    """`expr sense 0`, from a comparison; sense is '<', '>' or '='."""

    __slots__ = ("expr", "sense")

    def __init__(self, expr, sense):
        self.expr = expr
        self.sense = sense

    def __bool__(self):
        # Guards against `if a == b:` on expressions silently being True.
        raise HighsBackendError("a constraint has no truth value")


class Constr:
    __slots__ = ("expr", "sense", "ConstrName", "_alive")

    def __init__(self, expr, sense, name):
        self.expr = expr
        self.sense = sense
        self.ConstrName = name
        self._alive = True


# ---------------------------------------------------------------------------
# Environment, parameters, model
# ---------------------------------------------------------------------------

class Env:
    """No-op stand-in for gp.Env: nothing to license."""

    def __init__(self, *args, empty=False, params=None, **kwargs):
        pass

    def setParam(self, name, value):
        pass

    def start(self):
        return self

    def dispose(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Params:
    """model.Params: TimeLimit (s) is passed to HiGHS; Threads must be 1 at solve time.

    SoftMemLimit has no HiGHS counterpart and is accepted and ignored (Phase 2 measured
    ~0.6 GB per worker, far below Julian's 2 GB soft limit). Logging is always off.
    """

    def __init__(self):
        self.TimeLimit = float("inf")
        self.Threads = 1
        self.SoftMemLimit = None
        self.LogToConsole = 0
        self.OutputFlag = 0
        self.MIPGap = 1e-4  # Gurobi's default relative gap
        self.MIPGapAbs = 1e-10  # Gurobi's default absolute gap


def _expand_bound(bound, keys, multi, what):
    """Per-variable values from a scalar, a nested list ([i][j]) or a flat list (one per var)."""
    if _is_number(bound):
        return [float(bound)] * len(keys)
    bound = list(bound)
    if multi and bound and isinstance(bound[0], (list, tuple, np.ndarray)):
        out = []
        for k in keys:
            v = bound
            for i in k:
                v = v[i]
            out.append(float(v))
        return out
    if len(bound) != len(keys):
        # gurobipy asserts here too (checked 19 Nov: flat list of 2 for 2 x 3 variables)
        raise HighsBackendError(f"{what}: {len(bound)} values for {len(keys)} variables")
    return [float(v) for v in bound]


class Model:
    def __init__(self, name="", env=None):
        self.ModelName = name
        self.Params = Params()
        self._vars = []
        self._constrs = []
        self._obj = LinExpr()
        self._sense = GRB.MINIMIZE
        self._x = None
        self.status = GRB.LOADED
        self.Runtime = 0.0
        self.ObjVal = None
        self._highs = None

    # --- building ---------------------------------------------------------

    def addVar(self, lb=0.0, ub=GRB.INFINITY, obj=0.0, vtype=GRB.CONTINUOUS, name=""):
        if vtype == GRB.BINARY:
            lb, ub = max(lb, 0.0), min(ub, 1.0)
        v = Var(self, lb, ub, vtype, name)
        self._vars.append(v)
        return v

    def addVars(self, *indices, lb=0.0, ub=GRB.INFINITY, obj=0.0, vtype=GRB.CONTINUOUS, name=""):
        ranges = [list(r) if not isinstance(r, int) else list(range(r)) for r in indices]
        multi = len(ranges) > 1
        keys = [()]
        for r in ranges:
            keys = [k + (i,) for k in keys for i in r]
        lbs = _expand_bound(lb, keys, multi, "lb")
        ubs = _expand_bound(ub, keys, multi, "ub")
        out = {}
        for k, l, u in zip(keys, lbs, ubs):
            key = k if multi else k[0]
            out[key] = self.addVar(l, u, vtype=vtype, name=f"{name}[{','.join(map(str, k))}]")
        return out

    def addConstr(self, constr, name=""):
        if not isinstance(constr, TempConstr):
            raise HighsBackendError(f"addConstr expects a comparison, got {type(constr).__name__}")
        c = Constr(constr.expr, constr.sense, name)
        self._constrs.append(c)
        return c

    def setObjective(self, expr, sense=GRB.MINIMIZE):
        self._obj = expr._expr() if isinstance(expr, (Var, LinExpr)) else LinExpr({}, float(expr))
        self._sense = sense

    def getConstrs(self):
        return [c for c in self._constrs if c._alive]

    def getVars(self):
        return [v for v in self._vars if v._alive]

    def remove(self, item):
        items = item if isinstance(item, (list, tuple)) else [item]
        if not items:
            return
        for it in items:
            it._alive = False
        # compact now and then, so repeated remove/rebuild doesn't grow the lists
        if isinstance(items[0], Constr) and len(self._constrs) > 2 * len(self.getConstrs()) + 64:
            self._constrs = self.getConstrs()
        if isinstance(items[0], Var) and len(self._vars) > 2 * len(self.getVars()) + 64:
            self._vars = self.getVars()

    def update(self):
        pass

    # --- solving ----------------------------------------------------------

    def _build_lp(self):
        vars_ = self.getVars()
        for col, v in enumerate(vars_):
            v._col = col
        for v in self._vars:
            if not v._alive:
                v._col = None
        inf = highspy.kHighsInf

        def bound(x):
            return inf if x >= _INF_CUTOFF else (-inf if x <= -_INF_CUTOFF else x)

        lp = highspy.HighsLp()
        lp.num_col_ = len(vars_)
        cost = np.zeros(len(vars_))
        for v, c in self._obj.coefs.items():
            if not v._alive:
                raise HighsBackendError(f"objective uses removed variable {v.VarName}")
            cost[v._col] += c
        lp.col_cost_ = cost
        lp.offset_ = self._obj.const
        lp.sense_ = highspy.ObjSense.kMaximize if self._sense == GRB.MAXIMIZE else highspy.ObjSense.kMinimize
        lp.col_lower_ = np.array([bound(v.lb) for v in vars_], dtype=float)
        lp.col_upper_ = np.array([bound(v.ub) for v in vars_], dtype=float)
        if any(v.vtype != GRB.CONTINUOUS for v in vars_):
            lp.integrality_ = [
                highspy.HighsVarType.kContinuous if v.vtype == GRB.CONTINUOUS
                else highspy.HighsVarType.kInteger
                for v in vars_
            ]

        constrs = self.getConstrs()
        start, index, value = [0], [], []
        lower = np.empty(len(constrs))
        upper = np.empty(len(constrs))
        for r, c in enumerate(constrs):
            for v, a in c.expr.coefs.items():
                if not v._alive:
                    raise HighsBackendError(f"constraint {c.ConstrName} uses removed variable {v.VarName}")
                if a != 0.0:
                    index.append(v._col)
                    value.append(a)
            start.append(len(index))
            rhs = -c.expr.const  # expr <=/>=/== 0  ->  sum a x  <=/>=/==  -const
            lower[r] = -inf if c.sense == "<" else rhs
            upper[r] = inf if c.sense == ">" else rhs
        lp.num_row_ = len(constrs)
        lp.row_lower_ = lower
        lp.row_upper_ = upper
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.num_col_ = len(vars_)
        lp.a_matrix_.num_row_ = len(constrs)
        lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
        lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
        lp.a_matrix_.value_ = np.array(value, dtype=float)
        return lp

    def _solver(self):
        # A new Highs instance for every solve. HiGHS's time_limit counts the TOTAL run time
        # of one instance over all its run() calls, and clear()/clearSolver() do not reset
        # that clock. Julian's MPC builds one model and re-solves it every step, so a reused
        # instance hits TimeLimit (10 s) after 10 s of total solving and then returns "time
        # limit" with no solution at 0.00 s on every step (Lyra job 2076102: 5 no-heating
        # houses crashed around step 14,700; temp_phase5_log.md §1.8). Overhead ~0.3 ms/step.
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        self._highs = h
        return h

    def optimize(self):
        if self.Params.Threads not in (1, None):
            raise HighsBackendError(
                f"Threads = {self.Params.Threads}: the HiGHS backend runs with 1 thread only "
                "(HiGHS fixes the thread count per process; the thesis uses 1 Gurobi thread)"
            )
        t0 = time.perf_counter()
        lp = self._build_lp()
        h = self._solver()
        h.setOptionValue("time_limit", float(self.Params.TimeLimit))
        h.setOptionValue("mip_rel_gap", float(self.Params.MIPGap))
        h.setOptionValue("mip_abs_gap", float(self.Params.MIPGapAbs))
        h.passModel(lp)
        h.run()
        self.Runtime = time.perf_counter() - t0

        ms = h.getModelStatus()
        self.status = _STATUS.get(ms, GRB.NUMERIC)
        info = h.getInfo()
        if info.primal_solution_status == _SOLUTION_FEASIBLE or ms == _MS.kModelEmpty:
            self._x = np.array(h.getSolution().col_value, dtype=float)
            self.ObjVal = float(info.objective_function_value)
        else:
            self._x = None
            self.ObjVal = None

    @property
    def Status(self):
        return self.status

    def write(self, path):
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.passModel(self._build_lp())
        h.writeModel(str(path))

    def close(self):
        self._highs = None
        self._x = None

    dispose = close


@contextlib.contextmanager
def use_highs():
    """Run Julian's MPC on this backend inside the block (process-wide module patch).

    Swaps `gp` and `GRB` in belgian_dwellings.simulation.mpc_ems, and its cached Gurobi
    environment, then restores them. Models built inside the block are HiGHS models and
    keep working after it. One house per process (run_isolated), so the patch is not shared.
    """
    import sys

    from belgian_dwellings.simulation import mpc_ems

    saved = (mpc_ems.gp, mpc_ems.GRB, mpc_ems._silent_env)
    mpc_ems.gp = sys.modules[__name__]
    mpc_ems.GRB = GRB
    mpc_ems._silent_env = None
    try:
        yield
    finally:
        mpc_ems.gp, mpc_ems.GRB, mpc_ems._silent_env = saved


def version():
    """HiGHS version string, e.g. '1.16.0' (stored with every fleet result)."""
    return highspy.Highs().version()
