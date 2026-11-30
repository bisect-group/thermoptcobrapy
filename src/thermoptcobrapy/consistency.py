"""The thermodynamically constrained consistency check, ThermOptCC.

Flux consistency asks whether a reaction can carry flux at steady state.
That is a weaker question than it looks, because a reaction can be flux
consistent only with support from a TIC. ThermOptCC asks the stronger
question: can the reaction carry flux in a distribution that is also
thermodynamically feasible?

Reactions are categorised into four groups -- Forward, Reverse, Reversible
and Blocked -- because a reversible reaction may be thermodynamically
feasible in one direction and not the other.
"""

import multiprocessing as mp
import os
from logging import getLogger
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

import numpy as np

from ._milp import (
    BIG_M,
    BOUND_NORM,
    MIN_FEASIBILITY,
    _big_m_resolves,
    _can_use_direct_gurobi,
    _GurobiIndicatorSession,
    _validate_threads,
    solve_indicator_problem,
)
from ._orientation import prepare
from ._subset import subset_model
from ._tic import consistent_reaction_ids, cycle_basis, cycle_stoichiometry
from ._validation import validate_positive_finite, validate_time_limit
from .exceptions import ThermOptError, ThermOptTimeLimitError

_DEFAULT_SOLVE = solve_indicator_problem

if TYPE_CHECKING:
    from cobra.core import Model

logger = getLogger(__name__)

BLOCKED = "Blocked"
UNBLOCKED = "Unblocked"
FORWARD = "Forward"
REVERSE = "Reverse"
REVERSIBLE = "Reversible"

#: Seconds allowed for the first solve.
INITIAL_TIME_LIMIT = 120.0
#: Added to the limit each time a solve runs out of time with nothing found.
TIME_LIMIT_STEP = 60.0
#: The limit stops growing here, so an unsolvable model raises rather than
#: running indefinitely.
MAX_TIME_LIMIT = 3600.0
#: Minimum subnetwork size for multi-worker Gordan-LP + sparse-cycle scaling.
SCALED_SUBNET_THRESHOLD = 200
#: Free-energy potential bound in Gordan LP certificates.
_GORDAN_BOUND = 1000.0

# Worker-process globals for parallel single-target MILP endgame.
_TM_MODEL = None
_TM_V = None
_TM_ZP = None
_TM_ZM = None
_TM_TIC_POS = None
_TM_LB = None
_TM_UB = None
_TM_TOL = 1e-4
_TM_GET_DIR = False
_TM_SHARED_FWD = None
_TM_SHARED_REV = None


def _add_stic_potential_constraints(g_model, g_vars, s_tic_csc, grb_mod) -> None:
    """Attach exact sparse cycle-orthogonality ``G - S_tic^T mu = 0``."""
    import gurobipy as gp

    m_mets, m_tic = s_tic_csc.shape
    mu_vars = g_model.addVars(
        m_mets, lb=-grb_mod.INFINITY, ub=grb_mod.INFINITY, obj=0.0, name="mu"
    )
    mu_list = [mu_vars[i] for i in range(m_mets)]
    for j in range(m_tic):
        st, en = s_tic_csc.indptr[j], s_tic_csc.indptr[j + 1]
        rows = s_tic_csc.indices[st:en]
        vals = s_tic_csc.data[st:en]
        if rows.size:
            expr = gp.LinExpr(
                [1.0] + (-vals).astype(float).tolist(),
                [g_vars[j]] + [mu_list[int(r)] for r in rows],
            )
            g_model.addLConstr(expr, grb_mod.EQUAL, 0.0)
        else:
            g_model.addLConstr(g_vars[j], grb_mod.EQUAL, 0.0)


def _tocc_lp_witness_chunk(
    args: tuple,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Certify thermodynamically feasible directions via LP + Gordan witnesses."""
    import gurobipy as gp
    from gurobipy import GRB

    (
        s_csr,
        lb,
        ub,
        tic_indices,
        s_tic_csc,
        chunk_indices,
        tol,
        get_direction,
    ) = args
    n_rxns = len(lb)
    m_tic = len(tic_indices)
    has_loops = m_tic > 0 and s_tic_csc is not None

    lp = gp.Model("tocc_lp_witness")
    lp.Params.OutputFlag = 0
    lp.Params.FeasibilityTol = 1e-9
    lp.Params.OptimalityTol = 1e-9
    lp.Params.Threads = 1
    gv = lp.addVars(n_rxns, lb=lb.tolist(), ub=ub.tolist(), obj=0.0, name="v")
    v_list = [gv[i] for i in range(n_rxns)]
    for row in range(s_csr.shape[0]):
        st, en = s_csr.indptr[row], s_csr.indptr[row + 1]
        if st < en:
            lp.addLConstr(
                gp.LinExpr(
                    s_csr.data[st:en].tolist(),
                    [v_list[int(c)] for c in s_csr.indices[st:en]],
                ),
                GRB.EQUAL,
                0.0,
            )
    lp.update()

    g_lp = None
    g_vars = []
    if has_loops:
        g_lp = gp.Model("tocc_gordan_cert")
        g_lp.Params.OutputFlag = 0
        g_lp.Params.FeasibilityTol = 1e-8
        g_lp.Params.OptimalityTol = 1e-8
        g_lp.Params.Threads = 1
        gg = g_lp.addVars(m_tic, lb=-_GORDAN_BOUND, ub=_GORDAN_BOUND, obj=0.0)
        g_vars = [gg[j] for j in range(m_tic)]
        _add_stic_potential_constraints(g_lp, g_vars, s_tic_csc, GRB)
        g_lp.update()

    def _certify(vec: np.ndarray) -> bool:
        if not has_loops or g_lp is None:
            return True
        v_tic = vec[tic_indices]
        if np.all(np.abs(v_tic) <= 1e-9):
            return True
        for j in range(m_tic):
            gv_j = g_vars[j]
            val_j = float(v_tic[j])
            if val_j > 1e-9:
                gv_j.LB = -_GORDAN_BOUND
                gv_j.UB = -1.0
            elif val_j < -1e-9:
                gv_j.UB = _GORDAN_BOUND
                gv_j.LB = 1.0
            else:
                gv_j.LB = -_GORDAN_BOUND
                gv_j.UB = _GORDAN_BOUND
        g_lp.optimize()
        return g_lp.Status == GRB.OPTIMAL

    fwd_ok = np.zeros(n_rxns, dtype=bool)
    rev_ok = np.zeros(n_rxns, dtype=bool)
    fwd_inf: List[int] = []
    rev_inf: List[int] = []
    lp_cut = tol * (1.0 - 1e-6)
    inf_cut = max(0.0, tol - 2.0 * MIN_FEASIBILITY)

    def _harvest(vec: np.ndarray) -> None:
        fwd_ok[vec >= lp_cut] = True
        rev_ok[vec <= -lp_cut] = True

    unsettled: List[Tuple[int, int, float]] = []
    for idx in chunk_indices:
        if ub[idx] >= tol and not fwd_ok[idx]:
            v_list[idx].Obj = 1.0
            lp.ModelSense = GRB.MAXIMIZE
            lp.optimize()
            v_list[idx].Obj = 0.0
            if lp.Status == GRB.OPTIMAL:
                val_f = float(v_list[idx].X)
                if val_f >= lp_cut:
                    vec = np.array([v.X for v in v_list], dtype=float)
                    if not has_loops or np.all(np.abs(vec[tic_indices]) <= 1e-9):
                        _harvest(vec)
                    else:
                        unsettled.append((idx, 1, float(vec[idx])))
                elif val_f < inf_cut:
                    fwd_inf.append(idx)
            elif lp.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
                fwd_inf.append(idx)

        need_r = (
            (lb[idx] <= -tol and not rev_ok[idx])
            if get_direction
            else (lb[idx] <= -tol and not fwd_ok[idx] and not rev_ok[idx])
        )
        if need_r:
            v_list[idx].Obj = 1.0
            lp.ModelSense = GRB.MINIMIZE
            lp.optimize()
            v_list[idx].Obj = 0.0
            if lp.Status == GRB.OPTIMAL:
                val_r = float(v_list[idx].X)
                if val_r <= -lp_cut:
                    vec = np.array([v.X for v in v_list], dtype=float)
                    if not has_loops or np.all(np.abs(vec[tic_indices]) <= 1e-9):
                        _harvest(vec)
                    else:
                        unsettled.append((idx, -1, float(vec[idx])))
                elif val_r > -inf_cut:
                    rev_inf.append(idx)
            elif lp.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
                rev_inf.append(idx)

    if has_loops and unsettled:
        t_ubs = [
            max(abs(float(lb[r])), abs(float(ub[r])), 1.0) for r in tic_indices
        ]
        gt = lp.addVars(m_tic, lb=0.0, ub=t_ubs, obj=1.0, name="t_tic")
        t_list = [gt[j] for j in range(m_tic)]
        for j, r_idx in enumerate(tic_indices):
            lp.addLConstr(t_list[j] - v_list[r_idx], GRB.GREATER_EQUAL, 0.0)
            lp.addLConstr(t_list[j] + v_list[r_idx], GRB.GREATER_EQUAL, 0.0)
        lp.ModelSense = GRB.MINIMIZE
        lp.update()

        for idx, dir_sign, lp_ext in unsettled:
            if get_direction:
                if dir_sign > 0 and fwd_ok[idx]:
                    continue
                if dir_sign < 0 and rev_ok[idx]:
                    continue
            else:
                if fwd_ok[idx] or rev_ok[idx]:
                    continue

            ext_abs = abs(lp_ext)
            mags = [max(tol * 1.05, ext_abs * (1.0 - 1e-5))]
            if ext_abs > 2.0 * tol:
                mags.append(tol * 1.05)

            for mag in mags:
                mag = min(mag, ext_abs * (1.0 - 1e-7))
                if dir_sign > 0:
                    v_list[idx].LB = mag
                else:
                    v_list[idx].UB = -mag
                try:
                    lp.optimize()
                    if lp.Status == GRB.OPTIMAL:
                        vec = np.array([v.X for v in v_list], dtype=float)
                        if _certify(vec):
                            _harvest(vec)
                            break
                finally:
                    v_list[idx].LB = float(lb[idx])
                    v_list[idx].UB = float(ub[idx])

    return (
        np.flatnonzero(fwd_ok).tolist(),
        np.flatnonzero(rev_ok).tolist(),
        fwd_inf,
        rev_inf,
    )


def _init_tocc_milp_worker(
    s_csr,
    lb,
    ub,
    tic_indices,
    s_tic_csc,
    tol: float,
    get_direction: bool,
    worker_threads: int,
    shared_fwd=None,
    shared_rev=None,
) -> None:
    """Initialise a persistent single-target MILP worker for ThermOptCC."""
    import gurobipy as gp
    from gurobipy import GRB

    global _TM_MODEL, _TM_V, _TM_ZP, _TM_ZM, _TM_TIC_POS
    global _TM_LB, _TM_UB, _TM_TOL, _TM_GET_DIR, _TM_SHARED_FWD, _TM_SHARED_REV

    _TM_LB = lb
    _TM_UB = ub
    _TM_TOL = tol
    _TM_GET_DIR = get_direction
    _TM_SHARED_FWD = shared_fwd
    _TM_SHARED_REV = shared_rev

    n_rxns = len(lb)
    m_tic = len(tic_indices)

    g_model = gp.Model("tocc_milp_worker")
    g_model.Params.OutputFlag = 0
    g_model.Params.FeasibilityTol = MIN_FEASIBILITY
    g_model.Params.IntFeasTol = 1e-9
    g_model.Params.OptimalityTol = 1e-9
    g_model.Params.Threads = int(worker_threads)
    g_model.Params.SolutionLimit = 1

    gv = g_model.addVars(n_rxns, lb=lb.tolist(), ub=ub.tolist(), obj=0.0, name="v")
    v_list = [gv[i] for i in range(n_rxns)]

    zp_ubs = [0.0 if ub[r] <= 0.0 else 1.0 for r in tic_indices]
    gzp = g_model.addVars(m_tic, lb=0.0, ub=zp_ubs, obj=0.0, vtype=GRB.BINARY)
    zp_list = [gzp[j] for j in range(m_tic)]
    zm_map = {}
    for j, r_idx in enumerate(tic_indices):
        if lb[r_idx] < 0.0:
            zm_map[j] = g_model.addVar(lb=0.0, ub=1.0, obj=0.0, vtype=GRB.BINARY)

    gg = g_model.addVars(m_tic, lb=-BOUND_NORM, ub=BOUND_NORM, obj=0.0)
    g_list = [gg[j] for j in range(m_tic)]

    for row in range(s_csr.shape[0]):
        st, en = s_csr.indptr[row], s_csr.indptr[row + 1]
        if st < en:
            g_model.addLConstr(
                gp.LinExpr(
                    s_csr.data[st:en].tolist(),
                    [v_list[int(c)] for c in s_csr.indices[st:en]],
                ),
                GRB.EQUAL,
                0.0,
            )

    if m_tic > 0 and s_tic_csc is not None:
        _add_stic_potential_constraints(g_model, g_list, s_tic_csc, GRB)

    tic_pos = {}
    for j, r_idx in enumerate(tic_indices):
        tic_pos[r_idx] = j
        v_var = v_list[r_idx]
        zp_var = zp_list[j]
        zm_var = zm_map.get(j)
        g_var = g_list[j]
        g_model.addLConstr(
            gp.LinExpr([1.0, -float(ub[r_idx])], [v_var, zp_var]),
            GRB.LESS_EQUAL,
            0.0,
        )
        g_model.addLConstr(
            gp.LinExpr([1.0, BIG_M], [g_var, zp_var]),
            GRB.LESS_EQUAL,
            BOUND_NORM,
        )
        if zm_var is not None:
            g_model.addLConstr(
                gp.LinExpr([1.0, -float(lb[r_idx])], [v_var, zm_var]),
                GRB.GREATER_EQUAL,
                0.0,
            )
            g_model.addLConstr(zp_var + zm_var, GRB.LESS_EQUAL, 1.0)
            g_model.addLConstr(
                gp.LinExpr([1.0, -BIG_M], [g_var, zm_var]),
                GRB.GREATER_EQUAL,
                -BOUND_NORM,
            )
        else:
            g_model.addLConstr(
                v_var, GRB.GREATER_EQUAL, max(0.0, float(lb[r_idx]))
            )

    g_model.update()
    _TM_MODEL = g_model
    _TM_V = v_list
    _TM_ZP = zp_list
    _TM_ZM = zm_map
    _TM_TIC_POS = tic_pos


def _solve_tocc_milp_target(
    args: Tuple[int, int, float]
) -> Tuple[int, int, str, List[int], List[int]]:
    """Test feasibility of a single unsettled reaction direction."""
    from gurobipy import GRB

    idx, dir_sign, limit = args
    if _TM_SHARED_FWD is not None and _TM_SHARED_REV is not None:
        if _TM_GET_DIR:
            if dir_sign > 0 and _TM_SHARED_FWD[idx]:
                return idx, dir_sign, "skipped", [], []
            if dir_sign < 0 and _TM_SHARED_REV[idx]:
                return idx, dir_sign, "skipped", [], []
        elif _TM_SHARED_FWD[idx] or _TM_SHARED_REV[idx]:
            return idx, dir_sign, "skipped", [], []

    tol = _TM_TOL
    target_cut = max(0.0, tol - MIN_FEASIBILITY)
    opp_cut = max(target_cut, tol * (1.0 - 1e-6))
    j_tic = _TM_TIC_POS.get(idx)
    _TM_MODEL.Params.TimeLimit = float(max(1, round(limit)))

    if dir_sign > 0:
        _TM_V[idx].LB = max(float(_TM_LB[idx]), tol)
        if j_tic is not None:
            _TM_ZP[j_tic].LB = 1.0
    else:
        _TM_V[idx].UB = min(float(_TM_UB[idx]), -tol)
        if j_tic is not None and j_tic in _TM_ZM:
            _TM_ZM[j_tic].LB = 1.0
    try:
        _TM_MODEL.optimize()
        if _TM_MODEL.SolCount > 0:
            vec = np.array([v.X for v in _TM_V], dtype=float)
            f_mask = vec >= opp_cut
            r_mask = vec <= -opp_cut
            if dir_sign > 0 and vec[idx] >= target_cut:
                f_mask[idx] = True
            elif dir_sign < 0 and vec[idx] <= -target_cut:
                r_mask[idx] = True
            f_hits = np.flatnonzero(f_mask).tolist()
            r_hits = np.flatnonzero(r_mask).tolist()
            if _TM_SHARED_FWD is not None and _TM_SHARED_REV is not None:
                for fi in f_hits:
                    _TM_SHARED_FWD[fi] = 1
                for ri in r_hits:
                    _TM_SHARED_REV[ri] = 1
            return idx, dir_sign, "feasible", f_hits, r_hits
        if _TM_MODEL.Status == GRB.TIME_LIMIT:
            return idx, dir_sign, "time_limit", [], []
        return idx, dir_sign, "infeasible", [], []
    finally:
        _TM_V[idx].LB = float(_TM_LB[idx])
        _TM_V[idx].UB = float(_TM_UB[idx])
        if j_tic is not None:
            _TM_ZP[j_tic].LB = 0.0
            if j_tic in _TM_ZM:
                _TM_ZM[j_tic].LB = 0.0


def _gurobi_scaled_thermopt_cc(
    working: "Model",
    sub_working: "Model",
    tol: float,
    get_direction: bool,
    seed: Optional[int],
    time_limit: float,
    max_time_limit: float,
    threads: Optional[int],
) -> Dict[str, str]:
    """Run Gordan-LP pre-certification + parallel sparse-cycle MILP ThermOptCC."""
    from cobra.util.array import create_stoichiometric_matrix

    tic_ids, s_tic_csc = cycle_stoichiometry(sub_working, tol, seed=seed)
    logger.info(
        "%d reactions can cycle (sparse S_tic orthogonality: %d nonzeros)",
        len(tic_ids),
        int(s_tic_csc.nnz) if s_tic_csc is not None else 0,
    )

    s_csr = create_stoichiometric_matrix(sub_working, array_type="dok").tocsr()
    lb = np.array(
        [float(r.lower_bound) for r in sub_working.reactions], dtype=float
    )
    ub = np.array(
        [float(r.upper_bound) for r in sub_working.reactions], dtype=float
    )
    sub_ids = [r.id for r in sub_working.reactions]
    rxn_pos = {rid: i for i, rid in enumerate(sub_ids)}
    tic_indices = [rxn_pos[rid] for rid in tic_ids]
    n_sub = len(sub_ids)

    budget = (
        threads if threads is not None else min(16, max(1, os.cpu_count() or 1))
    )
    n_lp_workers = min(budget, max(1, n_sub // 64))

    if n_lp_workers <= 1:
        lp_res = [
            _tocc_lp_witness_chunk(
                (
                    s_csr,
                    lb,
                    ub,
                    tic_indices,
                    s_tic_csc,
                    list(range(n_sub)),
                    tol,
                    get_direction,
                )
            )
        ]
    else:
        chunks = [
            arr.tolist()
            for arr in np.array_split(np.arange(n_sub), n_lp_workers)
            if arr.size
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(chunks)) as pool:
            lp_res = pool.map(
                _tocc_lp_witness_chunk,
                [
                    (
                        s_csr,
                        lb,
                        ub,
                        tic_indices,
                        s_tic_csc,
                        ch,
                        tol,
                        get_direction,
                    )
                    for ch in chunks
                ],
            )

    fwd_set: Set[int] = set()
    rev_set: Set[int] = set()
    fwd_inf_set: Set[int] = set()
    rev_inf_set: Set[int] = set()
    for f_idx, r_idx, f_inf, r_inf in lp_res:
        fwd_set.update(f_idx)
        rev_set.update(r_idx)
        fwd_inf_set.update(f_inf)
        rev_inf_set.update(r_inf)

    pending: List[Tuple[int, int]] = []
    if get_direction:
        for i in range(n_sub):
            if ub[i] >= tol and i not in fwd_set and i not in fwd_inf_set:
                pending.append((i, 1))
            if lb[i] <= -tol and i not in rev_set and i not in rev_inf_set:
                pending.append((i, -1))
    else:
        for i in range(n_sub):
            if i in fwd_set or i in rev_set:
                continue
            if ub[i] >= tol and i not in fwd_inf_set:
                pending.append((i, 1))
            if lb[i] <= -tol and i not in rev_inf_set:
                pending.append((i, -1))

    logger.info(
        "ThermOptCC LP pre-certification left %d direction(s) for MILP",
        len(pending),
    )

    current_limit = time_limit
    while pending:
        milp_threads = min(4, max(2, budget // 8)) if budget >= 4 else 1
        n_milp_workers = min(max(1, budget // milp_threads), len(pending))
        timed_out: List[Tuple[int, int]] = []

        if n_milp_workers <= 1:
            _init_tocc_milp_worker(
                s_csr,
                lb,
                ub,
                tic_indices,
                s_tic_csc,
                tol,
                get_direction,
                budget,
            )
            for idx, dir_sign in pending:
                if get_direction:
                    if dir_sign > 0 and idx in fwd_set:
                        continue
                    if dir_sign < 0 and idx in rev_set:
                        continue
                elif idx in fwd_set or idx in rev_set:
                    continue
                _, _, st, f_hits, r_hits = _solve_tocc_milp_target(
                    (idx, dir_sign, current_limit)
                )
                if st == "feasible":
                    fwd_set.update(f_hits)
                    rev_set.update(r_hits)
                elif st == "time_limit":
                    timed_out.append((idx, dir_sign))
        else:
            ctx = mp.get_context("spawn")
            sh_fwd = ctx.Array("b", n_sub, lock=False)
            sh_rev = ctx.Array("b", n_sub, lock=False)
            for fi in fwd_set:
                sh_fwd[fi] = 1
            for ri in rev_set:
                sh_rev[ri] = 1

            task_iter = [
                (idx, dir_sign, current_limit) for idx, dir_sign in pending
            ]
            with ctx.Pool(
                processes=n_milp_workers,
                initializer=_init_tocc_milp_worker,
                initargs=(
                    s_csr,
                    lb,
                    ub,
                    tic_indices,
                    s_tic_csc,
                    tol,
                    get_direction,
                    milp_threads,
                    sh_fwd,
                    sh_rev,
                ),
            ) as pool:
                for idx, dir_sign, st, f_hits, r_hits in pool.imap_unordered(
                    _solve_tocc_milp_target, task_iter, chunksize=1
                ):
                    if st == "feasible":
                        fwd_set.update(f_hits)
                        rev_set.update(r_hits)
                    elif st == "time_limit":
                        timed_out.append((idx, dir_sign))

        still_unsettled = []
        for idx, dir_sign in timed_out:
            if get_direction:
                if dir_sign > 0 and idx not in fwd_set:
                    still_unsettled.append((idx, dir_sign))
                elif dir_sign < 0 and idx not in rev_set:
                    still_unsettled.append((idx, dir_sign))
            elif idx not in fwd_set and idx not in rev_set:
                still_unsettled.append((idx, dir_sign))

        if not still_unsettled:
            break
        if current_limit < max_time_limit:
            current_limit = min(current_limit + TIME_LIMIT_STEP, max_time_limit)
            logger.info(
                "solve timed out on %d target(s); raising the limit to %gs",
                len(still_unsettled),
                current_limit,
            )
            pending = still_unsettled
            continue
        raise ThermOptTimeLimitError(
            f"the consistency solve hit the {max_time_limit:g}s time limit "
            f"ceiling with {len(still_unsettled)} target direction(s) still "
            f"unsettled. Raise max_time_limit, or loosen tol."
        )

    consistent_fwd = {sub_ids[i] for i in fwd_set}
    consistent_rev = {sub_ids[i] for i in rev_set}
    if not get_direction:
        unblocked = consistent_fwd | consistent_rev
        return {
            rxn.id: (UNBLOCKED if rxn.id in unblocked else BLOCKED)
            for rxn in working.reactions
        }

    verdicts = {}
    for rxn in working.reactions:
        fo = rxn.id in consistent_fwd
        ro = rxn.id in consistent_rev
        if fo and ro:
            verdicts[rxn.id] = REVERSIBLE
        elif not fo and not ro:
            verdicts[rxn.id] = BLOCKED
        elif fo:
            verdicts[rxn.id] = FORWARD
        else:
            verdicts[rxn.id] = REVERSE
    return verdicts


def thermopt_cc(
    model: "Model",
    tol: float = 1e-4,
    get_direction: bool = False,
    seed: Optional[int] = None,
    time_limit: float = INITIAL_TIME_LIMIT,
    max_time_limit: float = MAX_TIME_LIMIT,
    threads: Optional[int] = None,
) -> Tuple[Dict[str, str], "Model"]:
    """Detect the stoichiometrically and thermodynamically blocked reactions.

    Parameters
    ----------
    model : cobra.Model
        The model to check. It is left unchanged.
    tol : float, optional
        The flux a reaction has to reach to count as carrying flux
        (default 1e-4).
    get_direction : bool, optional
        Whether to report the thermodynamically feasible flux direction of
        each reaction rather than only whether it is blocked (default False,
        which reports ``"Blocked"``/``"Unblocked"``). Both modes first prune
        stoichiometrically blocked reactions with SPECTRA and run ThermOptCC
        on the stoichiometrically consistent subnetwork. With ``True``,
        forward and reverse indicator binaries are settled independently
        directly on the reversible program (avoiding artificial two-reaction
        split cycles and keeping ``z+ + z- <= 1`` on boundary reactions).
    seed : int, optional
        A seed for the randomisation in both the consistency pre-check
        (SPECTRA's own) and Fast-SNP's random weights (default None).
    time_limit : float, optional
        Seconds allowed for the first mixed-integer solve of each round
        (default 120).
    max_time_limit : float, optional
        The ceiling ``time_limit`` grows to, by ``TIME_LIMIT_STEP`` seconds
        each time a solve times out having settled nothing new (default 3600).
    threads : int, optional
        Number of solver threads per MILP round when supported (default None,
        the solver's own default).

    Returns
    -------
    tuple of (dict of {str: str}, cobra.Model)
        The verdict per reaction of the *returned* model, and that model: a
        copy in which the reactions irreversible in the reverse direction
        have been converted to forward irreversible reactions and extreme
        bounds clamped. Verdicts are ``"Blocked"``/``"Unblocked"``, or with
        ``get_direction=True`` one of ``"Blocked"``, ``"Forward"``,
        ``"Reverse"``, ``"Reversible"``.

    Raises
    ------
    ThermOptError
        If the consistency program is infeasible outright.
    ThermOptTimeLimitError
        If a solve is still timing out once ``time_limit`` has grown to
        ``max_time_limit``, with reactions left unsettled.

    """
    tol = validate_positive_finite(tol, "tol")
    validated_limit, validated_ceiling = validate_time_limit(
        time_limit, max_time_limit
    )
    threads = _validate_threads(threads)
    assert validated_limit is not None and validated_ceiling is not None

    working, flipped = prepare(model)
    if flipped:
        logger.info("oriented %d reverse-only reactions forward", len(flipped))

    if not working.reactions:
        return {}, working

    current_limit = validated_limit
    first_pass = True

    stoi_consistent = consistent_reaction_ids(working, tol=tol, seed=seed)
    forced_outside = any(
        (rxn.lower_bound > 0.0 or rxn.upper_bound < 0.0)
        and rxn.id not in stoi_consistent
        for rxn in working.reactions
    )
    if not stoi_consistent and not forced_outside:
        logger.info(
            "SPECTRA pre-filter found 0/%d stoichiometrically consistent "
            "reactions",
            len(working.reactions),
        )
        return {rxn.id: BLOCKED for rxn in working.reactions}, working

    if (
        not forced_outside
        and 0 < len(stoi_consistent) < len(working.reactions)
    ):
        sub_working = subset_model(working, stoi_consistent)
        logger.info(
            "SPECTRA pre-filter kept %d/%d stoichiometrically consistent "
            "reactions",
            len(sub_working.reactions),
            len(working.reactions),
        )
    else:
        sub_working = working

    own_tol = getattr(sub_working, "tolerance", MIN_FEASIBILITY)
    use_session = (
        solve_indicator_problem is _DEFAULT_SOLVE
        and _can_use_direct_gurobi(sub_working)
        and _big_m_resolves(
            sub_working, tol, 1e-9, max(MIN_FEASIBILITY, own_tol)
        )
    )
    zero_feasible = all(
        rxn.lower_bound <= 0.0 and rxn.upper_bound >= 0.0
        for rxn in sub_working.reactions
    )
    if (
        use_session
        and zero_feasible
        and len(sub_working.reactions) >= SCALED_SUBNET_THRESHOLD
    ):
        verdicts = _gurobi_scaled_thermopt_cc(
            working=working,
            sub_working=sub_working,
            tol=tol,
            get_direction=get_direction,
            seed=seed,
            time_limit=validated_limit,
            max_time_limit=validated_ceiling,
            threads=threads,
        )
        return verdicts, working

    tic_ids, basis = cycle_basis(sub_working, tol, seed=seed)
    logger.info(
        "%d reactions can cycle; Fast-SNP returned %d basis vectors",
        len(tic_ids),
        basis.shape[1] if basis.size else 0,
    )

    if not get_direction:
        core = {rxn.id for rxn in sub_working.reactions}
        consistent = set()
        session = (
            _GurobiIndicatorSession(
                sub_working,
                tol=tol,
                tic_ids=tic_ids,
                basis=basis,
                objective_ids=core,
                maximise=True,
                minimum_for=core,
                threads=threads,
            )
            if use_session
            else None
        )

        while core:
            if session is not None:
                problem = session.solve(time_limit=current_limit)
            else:
                problem = solve_indicator_problem(
                    sub_working,
                    tol=tol,
                    tic_ids=tic_ids,
                    basis=basis,
                    objective_ids=core,
                    maximise=True,
                    minimum_for=core,
                    time_limit=current_limit,
                )
            if (
                first_pass
                and problem.status in {"infeasible", "undefined"}
                and not problem.usable
            ):
                raise ThermOptError(
                    f"The consistency program is infeasible at tol={tol:.3g}, so "
                    f"no verdict can be given for any reaction. The usual cause "
                    f"is a reaction with a forced lower bound -- a biomass "
                    f"reaction pinned to a growth rate, say -- whose stoichiometry "
                    f"demands flux below tol somewhere else: every reaction has to "
                    f"be either exactly zero or at least tol, and that leaves no "
                    f"room. Lower tol, or release the forced bounds if the "
                    f"question is which reactions can carry flux at all."
                )
            first_pass = False

            found = {rxn_id for rxn_id in problem.active_ids() if rxn_id in core}
            if found:
                consistent |= found
                core -= found
                if session is not None:
                    session.relax_settled(found, found)
                logger.debug(
                    "%d newly consistent, %d still to settle", len(found), len(core)
                )
                continue

            if problem.status == "time_limit":
                if current_limit < validated_ceiling:
                    current_limit = min(
                        current_limit + TIME_LIMIT_STEP, validated_ceiling
                    )
                    logger.info(
                        "solve timed out; raising the limit to %gs", current_limit
                    )
                    continue
                raise ThermOptTimeLimitError(
                    f"the consistency solve hit the {validated_ceiling:g}s time limit "
                    f"ceiling with {len(core)} reaction(s) still unsettled. Their "
                    f"blocked/unblocked verdict was never proved, so reporting "
                    f"them either way would be unsupported by the solve. Raise "
                    f"max_time_limit, or loosen tol so each solve is cheaper."
                )
            break

        verdicts = {
            rxn.id: (UNBLOCKED if rxn.id in consistent else BLOCKED)
            for rxn in working.reactions
        }
        return verdicts, working

    core_fwd = {rxn.id for rxn in sub_working.reactions}
    core_rev = {
        rxn.id for rxn in sub_working.reactions if rxn.lower_bound < 0.0
    }
    consistent_fwd = set()
    consistent_rev = set()
    session = (
        _GurobiIndicatorSession(
            sub_working,
            tol=tol,
            tic_ids=tic_ids,
            basis=basis,
            objective_ids=core_fwd,
            objective_reverse_ids=core_rev,
            maximise=True,
            minimum_for=core_fwd,
            minimum_reverse_for=core_rev,
            threads=threads,
        )
        if use_session
        else None
    )

    while core_fwd or core_rev:
        if session is not None:
            problem = session.solve(time_limit=current_limit)
        else:
            problem = solve_indicator_problem(
                sub_working,
                tol=tol,
                tic_ids=tic_ids,
                basis=basis,
                objective_ids=core_fwd,
                objective_reverse_ids=core_rev,
                maximise=True,
                minimum_for=core_fwd,
                minimum_reverse_for=core_rev,
                time_limit=current_limit,
            )
        if (
            first_pass
            and problem.status in {"infeasible", "undefined"}
            and not problem.usable
        ):
            raise ThermOptError(
                f"The consistency program is infeasible at tol={tol:.3g}, so "
                f"no verdict can be given for any reaction. Lower tol, or "
                f"release forced positive lower bounds."
            )
        first_pass = False

        found_fwd = set(problem.active_forward_ids()) & core_fwd
        found_rev = set(problem.active_reverse_ids()) & core_rev
        if found_fwd or found_rev:
            consistent_fwd |= found_fwd
            consistent_rev |= found_rev
            core_fwd -= found_fwd
            core_rev -= found_rev
            if session is not None:
                session.relax_settled(found_fwd, found_rev)
            logger.debug(
                "%d fwd + %d rev newly consistent; %d fwd + %d rev still to settle",
                len(found_fwd),
                len(found_rev),
                len(core_fwd),
                len(core_rev),
            )
            continue

        if problem.status == "time_limit":
            if current_limit < validated_ceiling:
                current_limit = min(
                    current_limit + TIME_LIMIT_STEP, validated_ceiling
                )
                logger.info(
                    "solve timed out; raising the limit to %gs", current_limit
                )
                continue
            unsettled = len(core_fwd | core_rev)
            raise ThermOptTimeLimitError(
                f"the consistency solve hit the {validated_ceiling:g}s time limit "
                f"ceiling with {unsettled} reaction(s) still unsettled. Raise "
                f"max_time_limit, or loosen tol so each solve is cheaper."
            )
        break

    verdicts = {}
    for rxn in working.reactions:
        fwd_ok = rxn.id in consistent_fwd
        rev_ok = rxn.id in consistent_rev
        if fwd_ok and rev_ok:
            verdicts[rxn.id] = REVERSIBLE
        elif not fwd_ok and not rev_ok:
            verdicts[rxn.id] = BLOCKED
        elif fwd_ok:
            verdicts[rxn.id] = FORWARD
        else:
            verdicts[rxn.id] = REVERSE

    return verdicts, working


def thermodynamically_blocked_ids(
    model: "Model",
    tol: float = 1e-4,
    seed: Optional[int] = None,
    only_thermodynamic: bool = False,
    **kwargs,
) -> List[str]:
    """Return the reactions that cannot carry thermodynamically feasible flux.

    Parameters
    ----------
    model : cobra.Model
        The model to check. It is left unchanged.
    tol : float, optional
        The flux threshold (default 1e-4).
    seed : int, optional
        A seed for SPECTRA and Fast-SNP's random weights (default None).
    only_thermodynamic : bool, optional
        When ``False`` (default), return every reaction marked ``"Blocked"`` by
        :func:`thermopt_cc` (both stoichiometrically and thermodynamically
        blocked). When ``True``, exclude reactions already stoichiometrically
        blocked so only reactions blocked strictly by thermodynamic cycles
        are returned (matching ``therm_blkd`` in the ThermOptCOBRA tutorial).
    **kwargs
        Passed through to :func:`thermopt_cc`.

    Returns
    -------
    list of str
        The identifiers of the blocked reactions, in model order.

    """
    verdicts, working = thermopt_cc(model, tol=tol, seed=seed, **kwargs)
    all_blocked = [rxn.id for rxn in working.reactions if verdicts[rxn.id] == BLOCKED]
    if not only_thermodynamic or not all_blocked:
        return all_blocked
    stoi_consistent = consistent_reaction_ids(working, tol=tol, seed=seed)
    return [rxn_id for rxn_id in all_blocked if rxn_id in stoi_consistent]
