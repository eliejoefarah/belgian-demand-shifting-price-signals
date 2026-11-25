"""fleet_harness.highs_backend: the gurobipy look-alike that runs Julian's MPC on HiGHS.

Fast tests check the API slice mpc_ems.py uses on small models. The slow test runs house 0
for 3 days on both solvers (needs the Zenodo data, EnergyPlus and a Gurobi licence):

    python -m pytest tests/test_highs_backend.py -m slow -v
"""
from pathlib import Path

import numpy as np
import pytest

from fleet_harness import highs_backend as hb
from fleet_harness.highs_backend import GRB, HighsBackendError, Model


def solved(m):
    m.Params.TimeLimit = 10
    m.optimize()
    return m


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def test_addvars_bounds_scalar_nested_flat():
    m = Model()
    a = m.addVars(range(2), range(3), lb=0, ub=[[1, 2, 3], [4, 5, 6]], name="a")
    assert a[1, 2].ub == 6 and a[0, 0].ub == 1 and a[0, 1].lb == 0
    assert a[1, 0].VarName == "a[1,0]"
    b = m.addVars(range(3), lb=-GRB.INFINITY, ub=[7, 8, 9], name="b")
    assert list(b) == [0, 1, 2] and b[2].ub == 9 and b[0].lb == -GRB.INFINITY
    c = m.addVars(range(2), range(2), lb=[1, 2, 3, 4], name="c")  # flat: one per variable
    assert c[1, 1].lb == 4


def test_addvars_bound_length_mismatch_raises():
    # gurobipy asserts on this too (a flat list of 2 for 2 x 3 variables)
    with pytest.raises(HighsBackendError):
        Model().addVars(range(2), range(3), ub=[1, 2])


def test_empty_index_gives_no_variables():
    m = Model()
    assert m.addVars(range(0), range(5), ub=[], name="none") == {}


def test_expression_arithmetic():
    m = Model()
    x, y = m.addVar(name="x"), m.addVar(name="y")
    e = sum(2 * x + y for _ in range(3))  # sum() starts from int 0
    assert e.coefs == {x: 6.0, y: 3.0} and e.const == 0
    e = np.float64(0.5) * x  # numpy scalar on the left (WaterHeater.calc_end_temp)
    assert isinstance(e, hb.LinExpr) and e.coefs == {x: 0.5}
    e = (x - y) / 4 - 1
    assert e.coefs == {x: 0.25, y: -0.25} and e.const == -1
    e = 3 - x
    assert e.coefs == {x: -1.0} and e.const == 3
    with pytest.raises(HighsBackendError):
        x * y


def test_constraint_has_no_truth_value():
    x = Model().addVar()
    with pytest.raises(HighsBackendError):
        bool(x == 1)


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------

def test_lp_with_constant_on_left_and_equality():
    m = Model()
    x = m.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name="x")
    y = m.addVar(lb=0, ub=10, name="y")
    m.addConstr(4.0 >= x)  # float on the left -> x <= 4
    m.addConstr(y == 2 * x + 1)
    m.setObjective(-y, GRB.MINIMIZE)
    solved(m)
    assert m.status == m.Status == GRB.OPTIMAL
    assert x.x == pytest.approx(4) and y.x == pytest.approx(9)
    assert m.ObjVal == pytest.approx(-9) and m.Runtime >= 0


def test_big_m_binary_like_water_heater():
    """The water heater's conditional: power = full when the tank is below its setpoint."""
    m = Model()
    low, eps, M, pmax = 50.0, 1e-10, 100 + 1e-10, 2.0
    for t_tank, expected in [(45.0, pmax), (55.0, 0.0)]:
        m.remove(m.getConstrs())
        m.remove(m.getVars())
        p = m.addVar(lb=0, ub=pmax, name="p")
        b = m.addVar(vtype=GRB.BINARY, name="b")
        m.addConstr(t_tank >= low + eps - M * (1 - b))
        m.addConstr(t_tank <= low + M * b)
        m.addConstr(p >= pmax * (1 - b))
        m.setObjective(p, GRB.MINIMIZE)
        solved(m)
        assert m.status == GRB.OPTIMAL
        assert p.x == pytest.approx(expected)


def test_infeasible_status_and_x_raises():
    m = Model()
    x = m.addVar(lb=0, ub=1, name="x")
    m.addConstr(x >= 2)
    m.setObjective(x)
    solved(m)
    assert m.status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD)
    with pytest.raises(HighsBackendError):
        x.x


def test_remove_constraints_keep_vars_then_resolve():
    """PerfectMPC (fixed horizon) removes only the constraints and rebuilds them."""
    m = Model()
    x = m.addVars(range(3), ub=10, name="x")
    m.addConstr(x[0] + x[1] + x[2] >= 6)
    m.setObjective(sum(x.values()))
    solved(m)
    assert m.ObjVal == pytest.approx(6)
    for c in m.getConstrs():
        m.remove(c)
    assert m.getConstrs() == []
    m.addConstr(x[0] + x[1] + x[2] >= 9)
    solved(m)
    assert m.ObjVal == pytest.approx(9)


def test_removed_variable_in_constraint_raises():
    m = Model()
    x, y = m.addVar(name="x"), m.addVar(name="y")
    m.addConstr(x + y >= 1)
    m.remove(y)
    m.setObjective(x)
    with pytest.raises(HighsBackendError, match="removed variable"):
        m.optimize()


def test_rebuild_many_times_does_not_grow():
    m = Model()
    for _ in range(50):
        m.remove(m.getConstrs())
        m.remove(m.getVars())
        x = m.addVars(range(20), ub=1, name="x")
        for v in x.values():
            m.addConstr(v >= 0.5)
        m.setObjective(sum(x.values()))
    assert len(m._vars) <= 2 * 20 + 64 + 20 and len(m._constrs) <= 2 * 20 + 64 + 20
    solved(m)
    assert m.ObjVal == pytest.approx(10)


def test_time_limit_is_per_solve_not_cumulative():
    """Re-solving one model for longer than TimeLimit in total must keep solving to optimal.

    HiGHS's time_limit counts an instance's total run time over all run() calls, so a reused
    Highs object stopped at "time limit" with no solution once the total passed TimeLimit
    (Lyra job 2076102, temp_phase5_log.md §1.8). The model is re-solved like the MPC's, one
    solve per step.
    """
    import time

    m = Model()
    x = m.addVars(range(200), ub=2, name="x")
    for i in range(199):
        m.addConstr(x[i] + x[i + 1] >= 1)
    m.setObjective(sum(x.values()))
    m.Params.TimeLimit = 0.05
    t0, n = time.perf_counter(), 0
    while time.perf_counter() - t0 < 4 * m.Params.TimeLimit or n < 20:
        m.optimize()
        n += 1
        assert m.status == GRB.OPTIMAL, f"solve {n}: status {m.status}"
        assert x[0].x is not None


def test_time_limit_status():
    """A hard knapsack with a tiny time limit stops at TIME_LIMIT (9), like Gurobi."""
    rng = np.random.default_rng(0)
    n = 300
    w = rng.integers(1000, 2000, n)
    v = w + rng.integers(0, 50, n)
    m = Model()
    x = m.addVars(range(n), vtype=GRB.BINARY, name="x")
    m.addConstr(sum(int(w[i]) * x[i] for i in range(n)) <= int(w.sum() // 2) + 1)
    m.setObjective(-sum(int(v[i]) * x[i] for i in range(n)))
    m.Params.TimeLimit = 0.01
    m.optimize()
    assert m.status in (GRB.TIME_LIMIT, GRB.OPTIMAL)  # optimal only if HiGHS is very lucky


def test_threads_other_than_one_rejected():
    m = Model()
    m.addVar()
    m.Params.Threads = 4  # Julian's default, overridden to 1 by mpc_runner
    with pytest.raises(HighsBackendError, match="1 thread"):
        m.optimize()


def test_write_lp(tmp_path):
    m = Model()
    x = m.addVar(ub=3, name="x")
    m.addConstr(x >= 1)
    m.setObjective(x)
    m.write(tmp_path / "m.lp")
    assert (tmp_path / "m.lp").stat().st_size > 0


def test_use_highs_patches_and_restores_mpc_ems():
    mpc_ems = pytest.importorskip("belgian_dwellings.simulation.mpc_ems")
    before = mpc_ems.gp, mpc_ems.GRB
    with hb.use_highs():
        assert mpc_ems.gp is hb and mpc_ems.GRB is hb.GRB
        model = mpc_ems.gp.Model("mpc", env=mpc_ems.get_silent_env())
        assert isinstance(model, hb.Model)
    assert (mpc_ems.gp, mpc_ems.GRB) == before


def test_solver_argument_validation():
    mpc_runner = pytest.importorskip("fleet_harness.mpc_runner")
    with pytest.raises(ValueError, match="unknown solver"):
        mpc_runner.solver_context("cplex")
    with pytest.raises(ValueError, match="1 thread"):
        mpc_runner.run_one_house_mpc(0, solver="highs", gurobi_threads=4)


# ---------------------------------------------------------------------------
# Slow: house 0, 3 days, Gurobi vs HiGHS
# ---------------------------------------------------------------------------

DAYS = 3
HOUSE = 0


def _has_paper_data():
    try:
        from fleet_harness.mpc_runner import house_config_path

        return Path(house_config_path(HOUSE, 2022)).exists()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _has_paper_data(), reason="needs the paper's Zenodo data")
def test_house0_highs_matches_gurobi():
    from fleet_harness.mpc_runner import run_isolated

    g = run_isolated(HOUSE, days=DAYS, solver="gurobi")
    h = run_isolated(HOUSE, days=DAYS, solver="highs")
    assert set(h["solves"]["status"]) <= {GRB.OPTIMAL, GRB.TIME_LIMIT}
    assert h["kpis"]["opex"] == pytest.approx(g["kpis"]["opex"], rel=1e-3)
    assert h["kpis"]["discomfort"] == pytest.approx(g["kpis"]["discomfort"], abs=0.05)
    assert h["kpis"]["forced_charged_energy"] == pytest.approx(
        g["kpis"]["forced_charged_energy"], rel=1e-2, abs=0.5
    )
