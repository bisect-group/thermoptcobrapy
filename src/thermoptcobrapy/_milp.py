"""The mixed-integer program the three ThermOpt searches share.

All three — the consistency check, the context-specific feasibility step and
the minimal-network step — solve the same problem with a different objective.
Its variables are

====================  ==========================================
:math:`v_i`           the flux, from the reaction's own bounds
:math:`z^+_i`         binary, "carries forward flux"
:math:`z^-_i`         binary, "carries reverse flux", reversible only
:math:`G_j`           continuous, a free-energy proxy per cycling reaction
====================  ==========================================

and its constraints, besides the model's own :math:`S v = 0`, are

.. math::

    v_i - ub_i z^+_i + \\underline{r}_i z^-_i &\\le 0 \\\\
    v_i - \\underline{f}_i z^+_i - lb_i z^-_i &\\ge 0 \\\\
    z^+_i + z^-_i &\\le 1 \\\\
    N_{snp}^\\mathsf{T} G &= 0 \\\\
    1001 z^+_k + G_j &\\le 1000 \\\\
    G_j - 1001 z^-_k &\\ge -1000

The first two are what make :math:`z` mean something: with both off the
reaction is pinned to zero flux, with :math:`z^+` on it must carry at least
:math:`\\underline{f}_i`, with :math:`z^-` on it must carry at most
:math:`-\\underline{r}_i`. The third stops a reaction claiming both directions
at once.

The last three are the thermodynamics, in the Fast-SNP form. :math:`G` plays
the role of a free-energy change: it is forced negative when a cycling
reaction runs forward and positive when it runs in reverse, and it is
confined to the orthogonal complement of the bounded null space.
"""

from logging import getLogger
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from optlang.interface import FEASIBLE, OPTIMAL
from optlang.symbolics import Zero

from ._orientation import BOUND_NORM, is_reversible
from ._validation import validate_positive_finite
from .exceptions import ThermOptError, ThermOptSolverError, ThermOptValueError

if TYPE_CHECKING:
    from cobra.core import Model

logger = getLogger(__name__)

#: The big-M coefficient on the indicator in the free-energy constraints,
#: one more than the bound on G so that the constraint is slack when the
#: indicator is off.
BIG_M = BOUND_NORM + 1.0
#: The tightest feasibility tolerance the *big-M* programs may be solved at.
MIN_FEASIBILITY = 1e-6
#: Margin required between ``tol`` and Big-M / feasibility slack.
SAFETY_FACTOR = 40.0
#: Drift factor permitted when auditing indicators against reported fluxes.
AUDIT_FACTOR = 10.0
#: Statuses that come with a usable incumbent.
USABLE = frozenset({OPTIMAL, FEASIBLE, "time_limit", "aborted"})


class _Problem:
    """The assembled program, held so the caller can read its solution back.

    Attributes
    ----------
    status : str
        The solver status reached.
    fluxes : dict of {str: float}
        The flux of every reaction, empty when nothing was found.
    forward, reverse : dict of {str: float}
        The ``z+`` and ``z-`` values, empty when nothing was found.
    energy : dict of {str: float}
        The ``G`` free-energy proxy values per cycling reaction.

    """

    def __init__(self, status, fluxes, forward, reverse, energy=None):
        self.status = status
        self.fluxes = fluxes
        self.forward = forward
        self.reverse = reverse
        self.energy = energy or {}

    @property
    def usable(self) -> bool:
        """Whether a solution was found at all."""
        return bool(self.forward)

    def active_forward_ids(self, threshold: float = 0.5) -> List[str]:
        """Return reactions switched on in the forward direction."""
        return [
            rxn_id
            for rxn_id, val in self.forward.items()
            if val >= threshold
        ]

    def active_reverse_ids(self, threshold: float = 0.5) -> List[str]:
        """Return reactions switched on in the reverse direction."""
        return [
            rxn_id
            for rxn_id in self.forward
            if self.reverse.get(rxn_id, 0.0) >= threshold
        ]

    def active_ids(self, threshold: float = 0.5) -> List[str]:
        """Return the reactions switched on in either direction.

        Parameters
        ----------
        threshold : float, optional
            The value above which a binary counts as set (default 0.5).

        Returns
        -------
        list of str
            The identifiers, in the order the model had them.

        """
        return [
            rxn_id
            for rxn_id in self.forward
            if self.forward[rxn_id] >= threshold
            or self.reverse.get(rxn_id, 0.0) >= threshold
        ]


def _big_m_resolves(
    model: "Model", tol: float, integrality: float, feasibility: float
) -> bool:
    """Return whether the big-M formulation can resolve this threshold."""
    try:
        check_tolerances(model, tol, integrality, feasibility, big_m=True)
    except ThermOptError:
        return False
    return True


def supports_indicators(model: "Model") -> bool:
    """Return whether the model's solver offers native indicator constraints."""
    return "gurobi" in type(model.solver).__module__.lower()


def _can_use_direct_gurobi(model: "Model") -> bool:
    """Return whether ``model`` is pure ``S v = 0`` on Gurobi with no extras."""
    if not supports_indicators(model):
        return False
    try:
        if len(model.solver.variables) != 2 * len(model.reactions):
            return False
        solver_cons = list(model.solver.constraints)
        if len(solver_cons) != len(model.metabolites):
            return False
        met_ids = {m.id for m in model.metabolites}
        for con in solver_cons:
            if con.name not in met_ids or con.lb != 0.0 or con.ub != 0.0:
                return False
    except Exception:  # noqa: BLE001
        return False
    return True


def _validate_threads(threads: Optional[int]) -> Optional[int]:
    """Validate an optional positive integer solver thread count."""
    if threads is None:
        return None
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ThermOptValueError(
            f"threads must be a positive integer or None, got {threads!r}."
        )
    return int(threads)


class _GurobiIndicatorSession:
    """Persistent direct ``gurobipy`` big-M indicator program for large GEMs.

    Constructs the standalone Gurobi MILP directly from the sparse
    stoichiometric matrix once (bypassing per-round SymPy/optlang rebuild and
    context rollback) and supports O(k) in-place updates as reactions settle.
    """

    def __init__(
        self,
        model: "Model",
        tol: float,
        tic_ids: Sequence[str],
        basis: np.ndarray,
        objective_ids: Iterable[str],
        maximise: bool,
        minimum_for: Optional[Iterable[str]] = None,
        force_active: Optional[Iterable[str]] = None,
        integrality: float = 1e-9,
        *,
        objective_reverse_ids: Optional[Iterable[str]] = None,
        minimum_reverse_for: Optional[Iterable[str]] = None,
        warm_start: Optional[_Problem] = None,
        threads: Optional[int] = None,
    ) -> None:
        import gurobipy as gp
        from cobra.util.array import create_stoichiometric_matrix
        from gurobipy import GRB

        self._gp = gp
        self._GRB = GRB
        self._solver_mod = type(model.solver).__module__

        tol = validate_positive_finite(tol, "tol")
        integrality = validate_positive_finite(integrality, "integrality")
        threads = _validate_threads(threads)

        own_tolerance = getattr(model, "tolerance", MIN_FEASIBILITY)
        self.feasibility = max(MIN_FEASIBILITY, own_tolerance)
        check_tolerances(model, tol, integrality, self.feasibility, big_m=True)

        try:
            prev_feas = model.solver.configuration.tolerances.feasibility
            if prev_feas < MIN_FEASIBILITY:
                logger.info(
                    "raising the feasibility tolerance from %g to %g for this "
                    "mixed-integer solve; tighter than that, the solver "
                    "misreports the optimum",
                    prev_feas,
                    MIN_FEASIBILITY,
                )
        except (AttributeError, ValueError):
            pass

        reactions = list(model.reactions)
        n_rxns = len(reactions)
        self._rxn_ids = [rxn.id for rxn in reactions]
        self._rxn_pos = {rid: idx for idx, rid in enumerate(self._rxn_ids)}
        self._lbs = [float(rxn.lower_bound) for rxn in reactions]
        self._ubs = [float(rxn.upper_bound) for rxn in reactions]

        all_rxn_ids = set(self._rxn_ids)
        obj_fwd = set(objective_ids)
        obj_rev = (
            set(objective_reverse_ids)
            if objective_reverse_ids is not None
            else obj_fwd
        )
        forced = set(force_active or ())
        needs_min_fwd = (
            set(minimum_for) if minimum_for is not None else all_rxn_ids
        )
        if minimum_reverse_for is not None:
            needs_min_rev = set(minimum_reverse_for)
        elif minimum_for is not None:
            needs_min_rev = set(minimum_for)
        else:
            needs_min_rev = all_rxn_ids

        self.minima: Dict[str, Tuple[float, float]] = {}
        for idx, rid in enumerate(self._rxn_ids):
            lb_i = self._lbs[idx]
            self.minima[rid] = (
                max(tol, lb_i) if rid in needs_min_fwd else max(0.0, lb_i),
                tol if rid in needs_min_rev else 0.0,
            )

        n_basis = basis.shape[1] if basis.size else 0
        self._active_tic_ids = list(tic_ids) if n_basis > 0 else []
        n_tic = len(self._active_tic_ids)

        g_model = gp.Model("thermopt_indicator")
        g_model.Params.OutputFlag = 0
        g_model.Params.IntFeasTol = integrality
        g_model.Params.FeasibilityTol = self.feasibility
        if threads is not None:
            g_model.Params.Threads = threads
        g_model.ModelSense = GRB.MAXIMIZE if maximise else GRB.MINIMIZE
        self._g_model = g_model

        zp_ubs = [0.0 if ub <= 0.0 else 1.0 for ub in self._ubs]
        zp_objs = [1.0 if rid in obj_fwd else 0.0 for rid in self._rxn_ids]

        gv = g_model.addVars(
            n_rxns, lb=self._lbs, ub=self._ubs, obj=0.0, name="v"
        )
        gzp = g_model.addVars(
            n_rxns, lb=0.0, ub=zp_ubs, obj=zp_objs, vtype=GRB.BINARY, name="zp"
        )
        self._v = [gv[i] for i in range(n_rxns)]
        self._zp = [gzp[i] for i in range(n_rxns)]

        self._zm: Dict[int, object] = {}
        for idx, rxn in enumerate(reactions):
            if is_reversible(rxn):
                rid = self._rxn_ids[idx]
                self._zm[idx] = g_model.addVar(
                    lb=0.0,
                    ub=1.0,
                    obj=1.0 if rid in obj_rev else 0.0,
                    vtype=GRB.BINARY,
                    name=f"zm_{idx}",
                )

        ge = g_model.addVars(
            n_tic, lb=-BOUND_NORM, ub=BOUND_NORM, obj=0.0, name="g"
        )
        self._energy = [ge[j] for j in range(n_tic)]

        # 1. Steady-state mass balance: S v = 0
        s_csr = create_stoichiometric_matrix(model, array_type="dok").tocsr()
        for row in range(s_csr.shape[0]):
            start, end = s_csr.indptr[row], s_csr.indptr[row + 1]
            if start < end:
                cols = s_csr.indices[start:end]
                vals = s_csr.data[start:end]
                expr = gp.LinExpr(
                    vals.tolist(), [self._v[int(c)] for c in cols]
                )
                g_model.addLConstr(expr, GRB.EQUAL, 0.0)

        # 2. Fast-SNP orthogonality: N_snp^T G = 0
        for col in range(n_basis):
            nz_rows = np.flatnonzero(basis[:, col] != 0.0)
            if nz_rows.size:
                expr = gp.LinExpr(
                    basis[nz_rows, col].astype(float).tolist(),
                    [self._energy[int(r)] for r in nz_rows],
                )
                g_model.addLConstr(expr, GRB.EQUAL, 0.0)

        # 3. Big-M indicator coupling on fluxes
        self._c_up = []
        self._c_lo = []
        for idx, rid in enumerate(self._rxn_ids):
            lb_i = self._lbs[idx]
            ub_i = self._ubs[idx]
            min_fwd, min_rev = self.minima[rid]
            v_var = self._v[idx]
            zp_var = self._zp[idx]
            zm_var = self._zm.get(idx)

            if zm_var is not None:
                c_up = g_model.addLConstr(
                    gp.LinExpr([1.0, -ub_i, min_rev], [v_var, zp_var, zm_var]),
                    GRB.LESS_EQUAL,
                    0.0,
                )
                c_lo = g_model.addLConstr(
                    gp.LinExpr([1.0, -min_fwd, -lb_i], [v_var, zp_var, zm_var]),
                    GRB.GREATER_EQUAL,
                    0.0,
                )
                g_model.addLConstr(zp_var + zm_var, GRB.LESS_EQUAL, 1.0)
                if rid in forced:
                    g_model.addLConstr(zp_var + zm_var, GRB.GREATER_EQUAL, 1.0)
            else:
                c_up = g_model.addLConstr(
                    gp.LinExpr([1.0, -ub_i], [v_var, zp_var]),
                    GRB.LESS_EQUAL,
                    0.0,
                )
                c_lo = g_model.addLConstr(
                    gp.LinExpr([1.0, -min_fwd], [v_var, zp_var]),
                    GRB.GREATER_EQUAL,
                    0.0,
                )
                if rid in forced:
                    g_model.addLConstr(zp_var, GRB.GREATER_EQUAL, 1.0)

            self._c_up.append(c_up)
            self._c_lo.append(c_lo)

        # 4. Thermodynamic sign coupling on cycling reactions
        for j, rid in enumerate(self._active_tic_ids):
            r_idx = self._rxn_pos[rid]
            g_var = self._energy[j]
            g_model.addLConstr(
                gp.LinExpr([1.0, BIG_M], [g_var, self._zp[r_idx]]),
                GRB.LESS_EQUAL,
                BOUND_NORM,
            )
            zm_var = self._zm.get(r_idx)
            if zm_var is not None:
                g_model.addLConstr(
                    gp.LinExpr([1.0, -BIG_M], [g_var, zm_var]),
                    GRB.GREATER_EQUAL,
                    -BOUND_NORM,
                )

        if warm_start is not None and warm_start.usable:
            for idx, rid in enumerate(self._rxn_ids):
                self._v[idx].Start = float(warm_start.fluxes.get(rid, 0.0))
                if rid in warm_start.forward:
                    self._zp[idx].Start = float(round(warm_start.forward[rid]))
                zm_var = self._zm.get(idx)
                if zm_var is not None and rid in warm_start.reverse:
                    zm_var.Start = float(round(warm_start.reverse[rid]))
            for j, rid in enumerate(self._active_tic_ids):
                if rid in warm_start.energy:
                    self._energy[j].Start = float(warm_start.energy[rid])

        g_model.update()

    def relax_settled(
        self, settled_fwd: Iterable[str], settled_rev: Iterable[str]
    ) -> None:
        """Drop objective weights and ``tol`` floors on newly settled directions."""
        for rid in settled_fwd:
            idx = self._rxn_pos[rid]
            self._zp[idx].Obj = 0.0
            new_mf = max(0.0, self._lbs[idx])
            self.minima[rid] = (new_mf, self.minima[rid][1])
            self._g_model.chgCoeff(self._c_lo[idx], self._zp[idx], -new_mf)

        for rid in settled_rev:
            idx = self._rxn_pos[rid]
            zm_var = self._zm.get(idx)
            if zm_var is not None:
                zm_var.Obj = 0.0
                self.minima[rid] = (self.minima[rid][0], 0.0)
                self._g_model.chgCoeff(self._c_up[idx], zm_var, 0.0)

    def solve(self, time_limit: Optional[float] = None) -> _Problem:
        """Solve the current indicator MILP and audit any incumbent."""
        GRB = self._GRB
        g_model = self._g_model
        if time_limit is not None:
            time_limit = validate_positive_finite(time_limit, "time_limit")
            g_model.Params.TimeLimit = float(max(1, round(time_limit)))
        else:
            g_model.Params.TimeLimit = GRB.INFINITY

        g_model.optimize()
        code = g_model.Status
        if code == GRB.OPTIMAL:
            status = OPTIMAL
        elif code == GRB.SUBOPTIMAL:
            status = FEASIBLE
        elif code == GRB.TIME_LIMIT:
            status = "time_limit"
        elif code in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            status = "infeasible"
        elif code == GRB.INTERRUPTED:
            status = "aborted"
        else:
            status = "undefined"

        fluxes: Dict[str, float] = {}
        forward_values: Dict[str, float] = {}
        reverse_values: Dict[str, float] = {}
        energy_values: Dict[str, float] = {}

        if status in USABLE and g_model.SolCount > 0:
            fluxes = {
                rid: float(self._v[idx].X)
                for idx, rid in enumerate(self._rxn_ids)
            }
            forward_values = {
                rid: float(self._zp[idx].X)
                for idx, rid in enumerate(self._rxn_ids)
            }
            reverse_values = {
                self._rxn_ids[idx]: float(zm_var.X)
                for idx, zm_var in self._zm.items()
            }
            energy_values = {
                rid: float(self._energy[j].X)
                for j, rid in enumerate(self._active_tic_ids)
            }
            atol = AUDIT_FACTOR * self.feasibility
            complaint = _audit(
                fluxes, forward_values, reverse_values, self.minima, atol
            )
            if complaint is not None:
                raise ThermOptSolverError(
                    f"{self._solver_mod} returned a solution its own indicator "
                    f"constraints forbid ({complaint}).",
                    status=status,
                )

        return _Problem(
            status, fluxes, forward_values, reverse_values, energy_values
        )


def _attach_indicators(
    model: "Model",
    reactions,
    forward_z,
    reverse_z,
    either_z,
    energy,
    tic_ids,
    minima,
):
    """Attach the indicator constraints to Gurobi directly."""
    from gurobipy import GRB

    problem = model.solver.problem
    problem.update()

    def native(variable):
        found = problem.getVarByName(variable.name)
        if found is None:
            raise ThermOptError(
                f"the solver has no variable named {variable.name!r}; the "
                "problem was not updated before the indicators were attached"
            )
        return found

    added = []
    for reaction in reactions:
        rxn_id = reaction.id
        flux = native(reaction.forward_variable) - native(reaction.reverse_variable)
        min_fwd, min_rev = minima[rxn_id]
        zp = native(forward_z[rxn_id])
        added.append(
            problem.addGenConstrIndicator(
                zp, True, flux, GRB.GREATER_EQUAL, min_fwd, f"ti_f_{rxn_id}"
            )
        )
        if rxn_id in reverse_z:
            zm = native(reverse_z[rxn_id])
            added.append(
                problem.addGenConstrIndicator(
                    zm, True, flux, GRB.LESS_EQUAL, -min_rev, f"ti_r_{rxn_id}"
                )
            )
            added.append(
                problem.addGenConstrIndicator(
                    native(either_z[rxn_id]),
                    False,
                    flux,
                    GRB.EQUAL,
                    0.0,
                    f"ti_z_{rxn_id}",
                )
            )
        else:
            added.append(
                problem.addGenConstrIndicator(
                    zp, False, flux, GRB.EQUAL, 0.0, f"ti_z_{rxn_id}"
                )
            )

    for rxn_id in tic_ids:
        potential = native(energy[rxn_id])
        added.append(
            problem.addGenConstrIndicator(
                native(forward_z[rxn_id]),
                True,
                potential,
                GRB.LESS_EQUAL,
                -1.0,
                f"ti_gf_{rxn_id}",
            )
        )
        if rxn_id in reverse_z:
            added.append(
                problem.addGenConstrIndicator(
                    native(reverse_z[rxn_id]),
                    True,
                    potential,
                    GRB.GREATER_EQUAL,
                    1.0,
                    f"ti_gr_{rxn_id}",
                )
            )
    problem.update()
    return added


def _detach_indicators(model: "Model", handles) -> None:
    """Remove indicator constraints added outside optlang's bookkeeping."""
    if not handles:
        return
    problem = model.solver.problem
    problem.remove(handles)
    problem.update()


def _apply_warm_start(
    model: "Model",
    reactions,
    forward_z,
    reverse_z,
    either_z,
    energy,
    warm_start: Optional[_Problem],
) -> List[object]:
    """Supply MIP start primal values ``x0`` to Gurobi or CPLEX when available."""
    if warm_start is None or not warm_start.usable:
        return []

    solver_mod = type(model.solver).__module__.lower()
    if "gurobi" in solver_mod:
        problem = model.solver.problem
        problem.update()
        touched = []
        for reaction in reactions:
            rxn_id = reaction.id
            flux = warm_start.fluxes.get(rxn_id, 0.0)
            vf = problem.getVarByName(reaction.forward_variable.name)
            vr = problem.getVarByName(reaction.reverse_variable.name)
            if vf is not None and vr is not None:
                vf.Start = max(0.0, flux)
                vr.Start = max(0.0, -flux)
                touched.extend([vf, vr])
        for rxn_id, var in forward_z.items():
            gv = problem.getVarByName(var.name)
            if gv is not None and rxn_id in warm_start.forward:
                gv.Start = float(round(warm_start.forward[rxn_id]))
        for rxn_id, var in reverse_z.items():
            gv = problem.getVarByName(var.name)
            if gv is not None and rxn_id in warm_start.reverse:
                gv.Start = float(round(warm_start.reverse[rxn_id]))
        for rxn_id, var in either_z.items():
            gv = problem.getVarByName(var.name)
            if gv is not None:
                zf = round(warm_start.forward.get(rxn_id, 0.0))
                zr = round(warm_start.reverse.get(rxn_id, 0.0))
                gv.Start = float(min(1, zf + zr))
        for rxn_id, var in energy.items():
            gv = problem.getVarByName(var.name)
            if gv is not None and rxn_id in warm_start.energy:
                gv.Start = float(warm_start.energy[rxn_id])
        problem.update()
        return touched

    if "cplex" in solver_mod:
        try:
            problem = model.solver.problem
            names, values = [], []
            for reaction in reactions:
                rxn_id = reaction.id
                flux = warm_start.fluxes.get(rxn_id, 0.0)
                names.extend(
                    [reaction.forward_variable.name, reaction.reverse_variable.name]
                )
                values.extend([max(0.0, flux), max(0.0, -flux)])
            for rxn_id, var in forward_z.items():
                if rxn_id in warm_start.forward:
                    names.append(var.name)
                    values.append(float(round(warm_start.forward[rxn_id])))
            for rxn_id, var in reverse_z.items():
                if rxn_id in warm_start.reverse:
                    names.append(var.name)
                    values.append(float(round(warm_start.reverse[rxn_id])))
            for rxn_id, var in either_z.items():
                zf = round(warm_start.forward.get(rxn_id, 0.0))
                zr = round(warm_start.reverse.get(rxn_id, 0.0))
                names.append(var.name)
                values.append(float(min(1, zf + zr)))
            for rxn_id, var in energy.items():
                if rxn_id in warm_start.energy:
                    names.append(var.name)
                    values.append(float(warm_start.energy[rxn_id]))
            problem.MIP_starts.add(
                [names, values], problem.MIP_starts.effort_level.auto
            )
        except Exception:  # noqa: BLE001
            logger.debug("could not attach CPLEX MIP start")
    return []


def _clear_warm_start(model: "Model", touched_vars: List[object]) -> None:
    """Clear MIP start attributes placed on persistent reaction variables."""
    solver_mod = type(model.solver).__module__.lower()
    if touched_vars and "gurobi" in solver_mod:
        from gurobipy import GRB

        for gv in touched_vars:
            try:
                gv.Start = GRB.UNDEFINED
            except Exception:  # noqa: BLE001
                pass
        model.solver.problem.update()
    elif "cplex" in solver_mod:
        try:
            n_starts = model.solver.problem.MIP_starts.get_num()
            if n_starts:
                model.solver.problem.MIP_starts.delete(list(range(n_starts)))
        except Exception:  # noqa: BLE001
            pass


def check_tolerances(
    model: "Model",
    tol: float,
    integrality: float,
    feasibility: float,
    big_m: bool = True,
) -> None:
    """Raise if the flux threshold is too small for the chosen formulation."""
    tol = validate_positive_finite(tol, "tol")
    integrality = validate_positive_finite(integrality, "integrality")
    feasibility = validate_positive_finite(feasibility, "feasibility")

    largest = max(
        (max(abs(rxn.lower_bound), abs(rxn.upper_bound)) for rxn in model.reactions),
        default=0.0,
    )
    phantom = largest * integrality if big_m else 0.0
    if tol < SAFETY_FACTOR * phantom:
        raise ThermOptError(
            f"tol={tol:.3g} is too small for this model: its largest flux "
            f"bound is {largest:g}, and with an integrality tolerance of "
            f"{integrality:.3g} the solver may grant {phantom:.3g} of flux to "
            f"a reaction whose indicator is off. Raise tol to at least "
            f"{SAFETY_FACTOR * phantom:.3g}, or narrow the model's flux "
            f"bounds. Reactions that cannot carry {tol:.3g} are reported "
            f"blocked, which is the correct result at this threshold."
        )
    if tol < SAFETY_FACTOR * feasibility:
        raise ThermOptError(
            f"tol={tol:.3g} is below {SAFETY_FACTOR:g}x the solver's "
            f"feasibility tolerance ({feasibility:.3g}), so a flux of tol "
            f"cannot be told apart from zero. Raise tol to at least "
            f"{SAFETY_FACTOR * feasibility:.3g}."
        )


def _audit(
    fluxes: Dict[str, float],
    forward: Dict[str, float],
    reverse: Dict[str, float],
    minima: Dict[str, Tuple[float, float]],
    atol: float,
) -> Optional[str]:
    """Return the first indicator the solution contradicts, or None."""
    for rxn_id, flux in fluxes.items():
        min_fwd, min_rev = minima[rxn_id]
        on_forward = forward.get(rxn_id, 0.0) >= 0.5
        on_reverse = reverse.get(rxn_id, 0.0) >= 0.5
        if on_forward and on_reverse:
            return f"{rxn_id} has both forward and reverse indicators set"
        if on_forward and flux < min_fwd - atol:
            return (
                f"{rxn_id} is marked forward but carries {flux:.3g}, "
                f"under the {min_fwd:.3g} required"
            )
        if on_reverse and flux > -min_rev + atol:
            return (
                f"{rxn_id} is marked reverse but carries {flux:.3g}, "
                f"over the {-min_rev:.3g} required"
            )
        if not on_forward and not on_reverse and abs(flux) > atol:
            return f"{rxn_id} is marked inactive but carries {flux:.3g}"
    return None


def solve_indicator_problem(
    model: "Model",
    tol: float,
    tic_ids: Sequence[str],
    basis: np.ndarray,
    objective_ids: Iterable[str],
    maximise: bool,
    minimum_for: Optional[Iterable[str]] = None,
    force_active: Optional[Iterable[str]] = None,
    time_limit: Optional[float] = None,
    integrality: float = 1e-9,
    use_indicators: Optional[bool] = None,
    *,
    objective_reverse_ids: Optional[Iterable[str]] = None,
    minimum_reverse_for: Optional[Iterable[str]] = None,
    warm_start: Optional[_Problem] = None,
    threads: Optional[int] = None,
) -> _Problem:
    """Build and solve the indicator program on a model.

    Parameters
    ----------
    model : cobra.Model
        The model to operate on, already oriented. Left unchanged: everything
        is added inside a context and rolled back.
    tol : float
        The flux a reaction must reach to count as carrying flux.
    tic_ids : sequence of str
        The cycling reactions, in model order, matching the rows of ``basis``.
    basis : numpy.ndarray
        The Fast-SNP basis, ``len(tic_ids) x K``. May be empty, in which case
        no free-energy variables are added and the program is a plain
        indicator model.
    objective_ids : iterable of str
        The reactions whose forward indicators carry objective coefficient 1
        (and reverse indicators too unless ``objective_reverse_ids`` is given).
    maximise : bool
        Whether to maximise that sum rather than minimise it.
    minimum_for : iterable of str, optional
        The reactions that must reach ``tol`` when their forward indicator is
        set (and reverse indicator too unless ``minimum_reverse_for`` is
        given). ``None`` applies it to every reaction.
    force_active : iterable of str, optional
        Reactions required to carry flux in one direction or the other
        (default None).
    time_limit : float, optional
        Seconds allowed for the solve (default None, the solver's own).
    integrality : float, optional
        The integrality tolerance (default 1e-9, as the MATLAB sets).
    use_indicators : bool, optional
        Whether to express the indicators natively rather than through big-M
        coefficients (default None, choosing big-M when ``tol`` resolves it
        and native indicators otherwise when supported).
    objective_reverse_ids : iterable of str, optional
        Reactions whose reverse indicators carry objective coefficient 1 when
        directional consistency is queried separately from forward indicators.
    minimum_reverse_for : iterable of str, optional
        Reactions that must reach ``-tol`` when their reverse indicator is set.
    warm_start : _Problem, optional
        Feasible solution from a preceding ``unBlockRxns`` solve used to
        warm-start ``minNetwork`` (matching MATLAB's ``MILPproblem.x0``).

    Returns
    -------
    _Problem
        The solution, or an empty one when the solver found nothing.

    """
    tol = validate_positive_finite(tol, "tol")
    integrality = validate_positive_finite(integrality, "integrality")
    if time_limit is not None:
        time_limit = validate_positive_finite(time_limit, "time_limit")

    own_tolerance = getattr(model, "tolerance", MIN_FEASIBILITY)

    if use_indicators is None:
        native = supports_indicators(model) and not _big_m_resolves(
            model, tol, integrality, max(MIN_FEASIBILITY, own_tolerance)
        )
        if native:
            logger.info(
                "tol=%.3g is finer than big-M can resolve on this model; "
                "using native indicator constraints instead",
                tol,
            )
    else:
        native = use_indicators
        if native and not supports_indicators(model):
            raise ThermOptError(
                f"{type(model.solver).__module__} has no native indicator "
                "constraints; leave use_indicators unset to fall back to "
                "big-M."
            )

    feasibility = own_tolerance if native else max(MIN_FEASIBILITY, own_tolerance)
    check_tolerances(model, tol, integrality, feasibility, big_m=not native)
    threads = _validate_threads(threads)

    if not native and _can_use_direct_gurobi(model):
        session = _GurobiIndicatorSession(
            model,
            tol=tol,
            tic_ids=tic_ids,
            basis=basis,
            objective_ids=objective_ids,
            maximise=maximise,
            minimum_for=minimum_for,
            force_active=force_active,
            integrality=integrality,
            objective_reverse_ids=objective_reverse_ids,
            minimum_reverse_for=minimum_reverse_for,
            warm_start=warm_start,
            threads=threads,
        )
        return session.solve(time_limit=time_limit)

    prob = model.problem
    reactions = list(model.reactions)
    all_rxn_ids = {rxn.id for rxn in reactions}

    obj_fwd = set(objective_ids)
    obj_rev = (
        set(objective_reverse_ids)
        if objective_reverse_ids is not None
        else obj_fwd
    )
    forced = set(force_active or ())
    needs_min_fwd = (
        set(minimum_for) if minimum_for is not None else all_rxn_ids
    )
    if minimum_reverse_for is not None:
        needs_min_rev = set(minimum_reverse_for)
    elif minimum_for is not None:
        needs_min_rev = set(minimum_for)
    else:
        needs_min_rev = all_rxn_ids

    n_basis = basis.shape[1] if basis.size else 0
    active_tic_ids = list(tic_ids) if n_basis > 0 else []

    forward_z: Dict[str, object] = {}
    reverse_z: Dict[str, object] = {}
    either_z: Dict[str, object] = {}
    energy: Dict[str, object] = {}
    to_add = []
    coefficients: List[Tuple[object, Dict[object, float]]] = []

    for reaction in reactions:
        zp = prob.Variable(f"to_zp_{reaction.id}", type="binary")
        forward_z[reaction.id] = zp
        to_add.append(zp)
        if reaction.upper_bound <= 0.0:
            # A reaction pinned at ub <= 0 cannot carry forward flux.
            shut_f = prob.Constraint(Zero, name=f"to_zf0_{reaction.id}", ub=0.0)
            to_add.append(shut_f)
            coefficients.append((shut_f, {zp: 1.0}))
        if is_reversible(reaction):
            zm = prob.Variable(f"to_zm_{reaction.id}", type="binary")
            reverse_z[reaction.id] = zm
            to_add.append(zm)

    for rxn_id in active_tic_ids:
        variable = prob.Variable(f"to_g_{rxn_id}", lb=-BOUND_NORM, ub=BOUND_NORM)
        energy[rxn_id] = variable
        to_add.append(variable)

    minima: Dict[str, Tuple[float, float]] = {}
    for reaction in reactions:
        lower, _ = reaction.bounds
        minima[reaction.id] = (
            max(tol, lower) if reaction.id in needs_min_fwd else max(0.0, lower),
            tol if reaction.id in needs_min_rev else 0.0,
        )

    for column in range(n_basis):
        terms = {
            energy[active_tic_ids[row]]: float(basis[row, column])
            for row in range(len(active_tic_ids))
            if basis[row, column] != 0.0
        }
        if not terms:
            continue
        constraint = prob.Constraint(Zero, name=f"to_null_{column}", lb=0.0, ub=0.0)
        to_add.append(constraint)
        coefficients.append((constraint, terms))

    if native:
        for reaction in reactions:
            zm = reverse_z.get(reaction.id)
            if zm is None:
                continue
            switch = prob.Variable(f"to_zany_{reaction.id}", type="binary")
            either_z[reaction.id] = switch
            to_add.append(switch)
            constraint = prob.Constraint(
                Zero, name=f"to_any_{reaction.id}", lb=0.0, ub=0.0
            )
            to_add.append(constraint)
            coefficients.append(
                (constraint, {switch: 1.0, forward_z[reaction.id]: -1.0, zm: -1.0})
            )
        for rxn_id in forced:
            terms = {forward_z[rxn_id]: 1.0}
            if rxn_id in reverse_z:
                terms[reverse_z[rxn_id]] = 1.0
            constraint = prob.Constraint(Zero, name=f"to_core_{rxn_id}", lb=1.0)
            to_add.append(constraint)
            coefficients.append((constraint, terms))
    else:
        for reaction in reactions:
            rxn_id = reaction.id
            zp = forward_z[rxn_id]
            zm = reverse_z.get(rxn_id)
            lower, upper = reaction.bounds
            min_fwd, min_rev = minima[rxn_id]

            # v_i - ub_i z+_i + min_rev_i z-_i <= 0
            upper_terms = {
                reaction.forward_variable: 1.0,
                reaction.reverse_variable: -1.0,
                zp: -upper,
            }
            if zm is not None:
                upper_terms[zm] = min_rev
            constraint = prob.Constraint(Zero, name=f"to_up_{rxn_id}", ub=0.0)
            to_add.append(constraint)
            coefficients.append((constraint, upper_terms))

            # v_i - min_fwd_i z+_i - lb_i z-_i >= 0
            lower_terms = {
                reaction.forward_variable: 1.0,
                reaction.reverse_variable: -1.0,
                zp: -min_fwd,
            }
            if zm is not None:
                lower_terms[zm] = -lower
            constraint = prob.Constraint(Zero, name=f"to_lo_{rxn_id}", lb=0.0)
            to_add.append(constraint)
            coefficients.append((constraint, lower_terms))

            # z+_i + z-_i <= 1
            if zm is not None:
                constraint = prob.Constraint(Zero, name=f"to_one_{rxn_id}", ub=1.0)
                to_add.append(constraint)
                coefficients.append((constraint, {zp: 1.0, zm: 1.0}))

            if rxn_id in forced:
                terms = {zp: 1.0}
                if zm is not None:
                    terms[zm] = 1.0
                constraint = prob.Constraint(Zero, name=f"to_core_{rxn_id}", lb=1.0)
                to_add.append(constraint)
                coefficients.append((constraint, terms))

        for rxn_id in active_tic_ids:
            variable = energy[rxn_id]
            constraint = prob.Constraint(Zero, name=f"to_gf_{rxn_id}", ub=BOUND_NORM)
            to_add.append(constraint)
            coefficients.append(
                (constraint, {variable: 1.0, forward_z[rxn_id]: BIG_M})
            )
            zm = reverse_z.get(rxn_id)
            if zm is not None:
                constraint = prob.Constraint(
                    Zero, name=f"to_gr_{rxn_id}", lb=-BOUND_NORM
                )
                to_add.append(constraint)
                coefficients.append((constraint, {variable: 1.0, zm: -BIG_M}))

    status = None
    fluxes: Dict[str, float] = {}
    forward_values: Dict[str, float] = {}
    reverse_values: Dict[str, float] = {}
    energy_values: Dict[str, float] = {}

    with model:
        model.add_cons_vars(to_add)
        model.solver.update()
        for constraint, terms in coefficients:
            constraint.set_linear_coefficients(terms)
        to_add.reverse()

        handles = []
        if native:
            handles = _attach_indicators(
                model,
                reactions,
                forward_z,
                reverse_z,
                either_z,
                energy,
                active_tic_ids,
                minima,
            )

        objective_terms = {}
        for rxn_id in obj_fwd:
            if rxn_id in forward_z:
                objective_terms[forward_z[rxn_id]] = 1.0
        for rxn_id in obj_rev:
            if rxn_id in reverse_z:
                objective_terms[reverse_z[rxn_id]] = 1.0
        model.objective = prob.Objective(Zero, direction="max" if maximise else "min")
        if objective_terms:
            model.objective.set_linear_coefficients(objective_terms)

        touched_start_vars = _apply_warm_start(
            model,
            reactions,
            forward_z,
            reverse_z,
            either_z,
            energy,
            warm_start,
        )

        configuration = model.solver.configuration
        previous_timeout = configuration.timeout
        previous_integrality = previous_feasibility = None
        try:
            previous_integrality = configuration.tolerances.integrality
            configuration.tolerances.integrality = integrality
        except (AttributeError, ValueError):
            logger.debug("this solver does not expose an integrality tolerance")
        try:
            previous_feasibility = configuration.tolerances.feasibility
            if not native and previous_feasibility < MIN_FEASIBILITY:
                logger.info(
                    "raising the feasibility tolerance from %g to %g for this "
                    "mixed-integer solve; tighter than that, the solver "
                    "misreports the optimum",
                    previous_feasibility,
                    MIN_FEASIBILITY,
                )
                configuration.tolerances.feasibility = MIN_FEASIBILITY
        except (AttributeError, ValueError):
            logger.debug("this solver does not expose a feasibility tolerance")
        if time_limit is not None:
            configuration.timeout = int(max(1, round(time_limit)))
        try:
            model.solver.optimize()
            status = model.solver.status
            if status in USABLE:
                try:
                    forward_values = {
                        rxn_id: var.primal for rxn_id, var in forward_z.items()
                    }
                    reverse_values = {
                        rxn_id: var.primal for rxn_id, var in reverse_z.items()
                    }
                    energy_values = {
                        rxn_id: var.primal for rxn_id, var in energy.items()
                    }
                    fluxes = {rxn.id: rxn.flux for rxn in reactions}
                except Exception:  # noqa: BLE001
                    forward_values, reverse_values, energy_values, fluxes = (
                        {},
                        {},
                        {},
                        {},
                    )
                if fluxes:
                    atol = AUDIT_FACTOR * feasibility
                    complaint = _audit(
                        fluxes, forward_values, reverse_values, minima, atol
                    )
                    if complaint is not None:
                        raise ThermOptSolverError(
                            f"{type(model.solver).__module__} returned a "
                            f"solution its own indicator constraints forbid "
                            f"({complaint}). This is a solver defect, not a "
                            f"modelling one; GLPK is known to do it on these "
                            f"mixed-integer problems. Use Gurobi or CPLEX.",
                            status=status,
                        )
        finally:
            _clear_warm_start(model, touched_start_vars)
            _detach_indicators(model, handles)
            configuration.timeout = previous_timeout
            for attribute, value in (
                ("integrality", previous_integrality),
                ("feasibility", previous_feasibility),
            ):
                if value is None:
                    continue
                try:
                    setattr(configuration.tolerances, attribute, value)
                except (AttributeError, ValueError):
                    pass

    return _Problem(status, fluxes, forward_values, reverse_values, energy_values)
