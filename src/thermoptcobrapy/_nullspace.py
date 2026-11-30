r"""Fast Sparse Nullspace Pursuit.

A port of ``fast_snp.m``, itself Pedro A. Saa's Fast-SNP. It returns a sparse
basis for the part of the null space that the flux bounds actually allow,
which is what the loopless constraints are written against: a thermodynamically
infeasible cycle lives in the null space of ``S`` and respects the bounds, so a
basis of that subspace is enough to exclude every cycle at once.

Each basis vector comes from a pair of LPs,

.. math::

    \min \; \|v\|_1 \quad\text{s.t.}\quad S v = 0,\;
    x^\mathsf{T} v \ge \varepsilon,\; lb \le v \le ub

and its mirror with :math:`-x`, where :math:`x` is a randomly weighted
projection away from everything found so far. Minimising the one-norm is what
makes the basis sparse; projecting is what keeps each vector independent of
its predecessors. The shorter of the two solutions is kept.
"""

import math
from logging import getLogger
from typing import TYPE_CHECKING, Dict, Optional

import numpy as np
from optlang.interface import OPTIMAL
from optlang.symbolics import Zero

from ._validation import validate_nonnegative_finite

if TYPE_CHECKING:
    from cobra.core import Model

logger = getLogger(__name__)

#: The right-hand side of the projection constraint.
EPSILON = 1e-1
#: Tight LP solver tolerance used for sparse null-space LPs.
LP_TOL = 1e-9


def _orthonormal_basis(matrix: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Return an orthonormal basis for the column space of a matrix."""
    if matrix.size == 0:
        return np.zeros((matrix.shape[0], 0))
    left, singular, _ = np.linalg.svd(matrix, full_matrices=False)
    cutoff = (
        max(matrix.shape)
        * np.finfo(float).eps
        * (singular[0] if singular.size else 0.0)
    )
    keep = singular > max(cutoff, tol)
    return left[:, keep]


def _append_orthonormal(
    orthonormal: np.ndarray, vector: np.ndarray, tol: float = 1e-9
) -> Optional[np.ndarray]:
    """Append ``vector`` via two-pass Modified Gram-Schmidt if independent."""
    q = vector.astype(float, copy=True)
    v_norm = float(np.linalg.norm(q))
    if v_norm == 0.0:
        return None
    if orthonormal.shape[1] > 0:
        # Two passes of Modified Gram-Schmidt ensure machine-precision
        # orthogonality without O(n k^2) SVD at every iteration.
        q = q - orthonormal @ (orthonormal.T @ q)
        q = q - orthonormal @ (orthonormal.T @ q)
    q_norm = float(np.linalg.norm(q))
    if q_norm <= tol * v_norm:
        return None
    q /= q_norm
    return np.column_stack([orthonormal, q]) if orthonormal.size else q[:, None]


def nullity(stoichiometry: np.ndarray) -> int:
    """Return the dimension of the null space of a stoichiometric matrix."""
    if stoichiometry.size == 0:
        return 0
    return stoichiometry.shape[1] - int(np.linalg.matrix_rank(stoichiometry))


def fast_snp(
    model: "Model",
    v_tol: float = 1e-8,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Return a sparse basis of the bounded null space of a model.

    Parameters
    ----------
    model : cobra.Model
        The model to work on, normally the cycle sub-model. It is not
        modified.
    v_tol : float, optional
        Numerical zero-flux tolerance used to discard solver noise when
        judging sparsity (default 1e-8). Truncation is only applied when it
        preserves the steady-state mass balance ``S v = 0``.
    seed : int, optional
        A seed for the random weights, making the basis reproducible
        (default None).

    Returns
    -------
    numpy.ndarray
        An ``n x K`` array whose rows follow ``model.reactions`` and whose
        columns are the basis vectors (normalised to unit infinity norm).

    """
    from cobra.util.array import create_stoichiometric_matrix

    v_tol = validate_nonnegative_finite(v_tol, "v_tol")

    n_reactions = len(model.reactions)
    if n_reactions == 0:
        return np.zeros((0, 0))

    s_sparse = create_stoichiometric_matrix(model, array_type="dok")
    s_csc = s_sparse.tocsc()
    s_dense = s_csc.toarray().astype(float)

    target = nullity(s_dense)
    if target == 0:
        return np.zeros((n_reactions, 0))

    rng = np.random.default_rng(seed)
    prob = model.problem
    is_gurobi = "gurobi" in prob.__name__.lower()

    if is_gurobi:
        import gurobipy as gp
        from gurobipy import GRB

        g_model = gp.Model("fast_snp")
        g_model.Params.OutputFlag = 0
        g_model.Params.FeasibilityTol = LP_TOL
        g_model.Params.OptimalityTol = LP_TOL
        g_model.Params.Threads = 1
        g_model.Params.Method = 0

        lbs = [float(r.lower_bound) for r in model.reactions]
        ubs = [float(r.upper_bound) for r in model.reactions]
        g_model.ModelSense = GRB.MINIMIZE

        # Split v_i = vp_i - vm_i (vp_i, vm_i >= 0, obj = +1) so ||v||_1 is
        # represented directly in variable bounds with zero t >= |v| rows.
        vp_map: Dict[int, object] = {}
        vm_map: Dict[int, object] = {}
        for i in range(n_reactions):
            lb_i, ub_i = lbs[i], ubs[i]
            if ub_i > 0.0 or lb_i >= 0.0:
                vp_lb = max(0.0, lb_i)
                vp_ub = ub_i if math.isfinite(ub_i) else GRB.INFINITY
                vp_map[i] = g_model.addVar(
                    lb=vp_lb, ub=vp_ub, obj=1.0, name=f"vp_{i}"
                )
            if lb_i < 0.0:
                vm_lb = max(0.0, -ub_i)
                vm_ub = -lb_i if math.isfinite(lb_i) else GRB.INFINITY
                vm_map[i] = g_model.addVar(
                    lb=vm_lb, ub=vm_ub, obj=1.0, name=f"vm_{i}"
                )

        s_csr = s_sparse.tocsr()
        for row in range(s_csr.shape[0]):
            start, end = s_csr.indptr[row], s_csr.indptr[row + 1]
            if start < end:
                cols = s_csr.indices[start:end]
                vals = s_csr.data[start:end]
                row_vars = []
                row_coeffs = []
                for col, val in zip(cols, vals):
                    c_idx = int(col)
                    coeff = float(val)
                    if c_idx in vp_map:
                        row_vars.append(vp_map[c_idx])
                        row_coeffs.append(coeff)
                    if c_idx in vm_map:
                        row_vars.append(vm_map[c_idx])
                        row_coeffs.append(-coeff)
                if row_vars:
                    g_model.addLConstr(
                        gp.LinExpr(row_coeffs, row_vars), GRB.EQUAL, 0.0
                    )

        vp_indices = sorted(vp_map)
        vm_indices = sorted(vm_map)
        all_proj_vars = [vp_map[i] for i in vp_indices] + [
            vm_map[i] for i in vm_indices
        ]
        g_model.update()

        basis_cols = []
        orthonormal = np.zeros((n_reactions, 0))

        for _ in range(target):
            weights = 1.0 + rng.random(n_reactions)
            if orthonormal.shape[1]:
                weights = weights - orthonormal @ (orthonormal.T @ weights)

            proj_coeffs = weights[vp_indices].tolist() + (
                -weights[vm_indices]
            ).tolist()
            expr = gp.LinExpr(proj_coeffs, all_proj_vars)
            proj_constr = g_model.addLConstr(
                expr, GRB.GREATER_EQUAL, EPSILON, name="proj"
            )
            candidates = []
            try:
                for sign in (1.0, -1.0):
                    if sign < 0.0:
                        proj_constr.Sense = GRB.LESS_EQUAL
                        proj_constr.RHS = -EPSILON
                    g_model.optimize()
                    if g_model.Status != GRB.OPTIMAL:
                        continue
                    raw = np.zeros(n_reactions, dtype=float)
                    for i in vp_indices:
                        raw[i] += float(vp_map[i].X)
                    for i in vm_indices:
                        raw[i] -= float(vm_map[i].X)
                    max_abs = float(np.abs(raw).max())
                    if max_abs <= LP_TOL:
                        continue

                    clean = raw.copy()
                    clean[np.abs(clean) <= 1e-11 * max(1.0, max_abs)] = 0.0
                    if not clean.any():
                        continue

                    vector = clean
                    if v_tol > 0.0:
                        trimmed = clean.copy()
                        trimmed[np.abs(trimmed) < v_tol] = 0.0
                        if trimmed.any():
                            res_t = float(np.abs(s_csc @ trimmed).max())
                            if res_t <= 1e-8 * float(np.abs(trimmed).max()):
                                vector = trimmed

                    scale = float(np.abs(vector).max())
                    scaled = vector / scale
                    if float(np.abs(s_csc @ scaled).max()) <= 1e-8:
                        vector = scaled

                    if orthonormal.shape[1]:
                        rem = vector - orthonormal @ (orthonormal.T @ vector)
                        if float(np.linalg.norm(rem)) <= 1e-9 * float(
                            np.linalg.norm(vector)
                        ):
                            continue

                    candidates.append((int(np.count_nonzero(vector)), vector))
            finally:
                g_model.remove(proj_constr)

            if not candidates:
                break
            chosen = min(candidates, key=lambda c: c[0])[1]
            updated_orth = _append_orthonormal(orthonormal, chosen)
            if updated_orth is None:
                break
            basis_cols.append(chosen)
            orthonormal = updated_orth

        basis = (
            np.column_stack(basis_cols)
            if basis_cols
            else np.zeros((n_reactions, 0))
        )
        logger.debug(
            "Fast-SNP found %d of at most %d basis vectors",
            basis.shape[1],
            target,
        )
        return basis

    # Generic optlang fallback for non-Gurobi solvers.
    lp = prob.Model(name="fast_snp")
    for tol_attr in ("feasibility", "optimality"):
        try:
            setattr(lp.configuration.tolerances, tol_attr, LP_TOL)
        except (AttributeError, ValueError):
            pass

    flux_vars, norm_vars = [], []
    for reaction in model.reactions:
        lb, ub = reaction.lower_bound, reaction.upper_bound
        flux_vars.append(prob.Variable(f"v_{reaction.id}", lb=lb, ub=ub))
        cap = max(abs(lb), abs(ub))
        norm_ub = max(cap, 1.0) if math.isfinite(cap) else None
        norm_vars.append(prob.Variable(f"t_{reaction.id}", lb=0.0, ub=norm_ub))
    lp.add(flux_vars + norm_vars)
    lp.update()

    met_terms: Dict[int, Dict[object, float]] = {}
    met_index = {met: idx for idx, met in enumerate(model.metabolites)}
    for col, reaction in enumerate(model.reactions):
        for met, coeff in reaction._metabolites.items():
            if coeff != 0.0:
                met_terms.setdefault(met_index[met], {})[flux_vars[col]] = float(
                    coeff
                )

    constraints = []
    for row, metabolite in enumerate(model.metabolites):
        terms = met_terms.get(row)
        if terms:
            constraints.append(
                (
                    prob.Constraint(Zero, name=f"mb_{metabolite.id}", lb=0.0, ub=0.0),
                    terms,
                )
            )
    for index, reaction in enumerate(model.reactions):
        constraints.append(
            (
                prob.Constraint(Zero, name=f"nupper_{reaction.id}", lb=0.0),
                {norm_vars[index]: 1.0, flux_vars[index]: -1.0},
            )
        )
        constraints.append(
            (
                prob.Constraint(Zero, name=f"nlower_{reaction.id}", lb=0.0),
                {norm_vars[index]: 1.0, flux_vars[index]: 1.0},
            )
        )
    projection = prob.Constraint(Zero, name="projection", lb=EPSILON)
    constraints.append((projection, {}))

    lp.add([constraint for constraint, _ in constraints])
    lp.update()
    for constraint, terms in constraints:
        if terms:
            constraint.set_linear_coefficients(terms)

    lp.objective = prob.Objective(Zero, direction="min")
    lp.objective.set_linear_coefficients({var: 1.0 for var in norm_vars})

    basis_cols = []
    orthonormal = np.zeros((n_reactions, 0))

    for _ in range(target):
        weights = 1.0 + rng.random(n_reactions)
        if orthonormal.shape[1]:
            weights = weights - orthonormal @ (orthonormal.T @ weights)

        candidates = []
        for sign in (1.0, -1.0):
            projection.set_linear_coefficients(
                {flux_vars[i]: float(sign * weights[i]) for i in range(n_reactions)}
            )
            lp.optimize()
            if lp.status != OPTIMAL:
                continue
            raw = np.array([var.primal for var in flux_vars], dtype=float)
            max_abs = float(np.abs(raw).max())
            if max_abs <= LP_TOL:
                continue

            clean = raw.copy()
            clean[np.abs(clean) <= 1e-11 * max(1.0, max_abs)] = 0.0
            if not clean.any():
                continue

            vector = clean
            if v_tol > 0.0:
                trimmed = clean.copy()
                trimmed[np.abs(trimmed) < v_tol] = 0.0
                if trimmed.any():
                    res_trimmed = float(np.abs(s_csc @ trimmed).max())
                    if res_trimmed <= 1e-8 * float(np.abs(trimmed).max()):
                        vector = trimmed

            scale = float(np.abs(vector).max())
            scaled = vector / scale
            if float(np.abs(s_csc @ scaled).max()) <= 1e-8:
                vector = scaled

            if orthonormal.shape[1]:
                residual = vector - orthonormal @ (orthonormal.T @ vector)
                if np.linalg.norm(residual) <= 1e-9 * np.linalg.norm(vector):
                    continue

            candidates.append((int(np.count_nonzero(vector)), vector))

        if not candidates:
            break
        chosen = min(candidates, key=lambda c: c[0])[1]
        updated_orth = _append_orthonormal(orthonormal, chosen)
        if updated_orth is None:
            break
        basis_cols.append(chosen)
        orthonormal = updated_orth

    basis = (
        np.column_stack(basis_cols)
        if basis_cols
        else np.zeros((n_reactions, 0))
    )
    logger.debug(
        "Fast-SNP found %d of at most %d basis vectors", basis.shape[1], target
    )
    return basis
