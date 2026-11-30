"""Loopless flux sampling with ADSB-ThermOptFlux, ll-ACHRB, and Hit-and-Run.

A Python port of ``looplessFluxSampler`` from ``Protocol_ThermOptCOBRA``
(Saa et al., 2024, *BMC Bioinformatics*; extended with ThermOptFlux loop
checking in Kumar & Bhatt, 2025, *iScience*).

Supports three MCMC samplers on the non-convex loopless steady-state flux
space:

- ``"ADSB"``: Adaptive Direction Sampling on a Box (default)
- ``"ll_ACHRB"``: Loopless Artificial Centering Hit-and-Run on a Box
- ``"HR"``: Coordinate-kernel Hit-and-Run with loopless rejection

and three topological/optimisation loop checks:

- ``"TOF"``: ThermOptFlux matrix check against enumerated TICs (default, exact
  and vectorised)
- ``"NINT"``: Fast-SNP sparse loop-law sign check
- ``"LP"``: Gordan/free-energy LP feasibility check per candidate point
"""

import math
import time
from dataclasses import dataclass, field
from logging import getLogger
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
import scipy.sparse as sp
from cobra import Metabolite, Model, Reaction
from cobra.util.array import create_stoichiometric_matrix
from optlang.interface import FEASIBLE, OPTIMAL
from optlang.symbolics import Zero

import multiprocessing as mp

from ._milp import MIN_FEASIBILITY, _can_use_direct_gurobi
from ._nullspace import fast_snp
from ._orientation import prepare
from ._subset import subset_model
from ._tic import consistent_reaction_ids, cycle_stoichiometry
from ._validation import validate_nonnegative_finite, validate_positive_finite
from .enumeration import thermopt_enum_milp
from .exceptions import ThermOptError, ThermOptTimeLimitError, ThermOptValueError
from .localgini import _matlab_prctile_1d

if TYPE_CHECKING:
    pass

logger = getLogger(__name__)

ALGORITHMS = ("ADSB", "ll_ACHRB", "HR")
LOOPCHECKS = ("TOF", "LP", "NINT")

#: Direction magnitude threshold for step-size calculation.
U_TOL = 1e-10
#: Minimum chord length before a box interval counts as collapsed.
B_TOL = 1e-10
#: Big-M bound on loop-law potentials in loopless FVA / seed MILPs.
LOOP_K = 1000.0


@dataclass
class LooplessSampleResult:
    """Container returned by :func:`loopless_flux_sampler`.

    Attributes
    ----------
    points : numpy.ndarray
        Sampled flux matrix of shape ``(len(rxns), num_samples)`` on the
        active reduced model.
    rxns : list of str
        Active reaction IDs corresponding to the rows of ``points``.
    oriented_model : cobra.Model
        Oriented copy of the input model (``modModel``) whose reaction frame
        the samples refer to.
    loopless : bool
        Whether active internal loop constraints were needed and enforced.
    algorithm : str
        Sampling algorithm used (``"ADSB"``, ``"ll_ACHRB"``, or ``"HR"``).
    loopcheck : str
        Loop check used when ``loopless`` is True.
    num_active_loops : int
        Number of active loop laws found in the reduced internal network.
    prep_time : float
        Pre-processing and warmup duration in seconds.
    sampling_time : float
        Main sampling duration in seconds.
    rejection_rate : float
        Fraction of rejected proposals (for ``ll_ACHRB`` and ``HR``).
    r_hat : numpy.ndarray, optional
        Split-chain Potential Scale Reduction Factor per active reaction.
    r_int : numpy.ndarray, optional
        80%-interval PSRF per active reaction.
    n_eff : numpy.ndarray, optional
        Effective sample size estimate per active reaction.
    tau : numpy.ndarray, optional
        Integrated autocorrelation time per active reaction.
    thin : numpy.ndarray, optional
        Geyer initial positive sequence lag per active reaction.
    mu, sigma, median, iqr : numpy.ndarray, optional
        Summary statistics across samples per active reaction.

    """

    points: np.ndarray
    rxns: List[str]
    oriented_model: Model
    loopless: bool
    algorithm: str
    loopcheck: str
    num_active_loops: int = 0
    prep_time: float = 0.0
    sampling_time: float = 0.0
    rejection_rate: float = 0.0
    r_hat: Optional[np.ndarray] = None
    r_int: Optional[np.ndarray] = None
    n_eff: Optional[np.ndarray] = None
    tau: Optional[np.ndarray] = None
    thin: Optional[np.ndarray] = None
    mu: Optional[np.ndarray] = None
    sigma: Optional[np.ndarray] = None
    median: Optional[np.ndarray] = None
    iqr: Optional[np.ndarray] = None
    extra: Dict[str, object] = field(default_factory=dict)

    def to_frame(self, full_model: bool = True) -> pd.DataFrame:
        """Return samples as a ``num_samples x n_reactions`` ``DataFrame``.

        Parameters
        ----------
        full_model : bool, optional
            When ``True`` (default), include every reaction of
            ``oriented_model`` in model order (filling reduced blocked
            reactions with ``0.0``). When ``False``, include only ``rxns``.

        Returns
        -------
        pandas.DataFrame
            Flux samples with one row per sample and one column per reaction.

        """
        reduced_df = pd.DataFrame(self.points.T, columns=self.rxns)
        if not full_model:
            return reduced_df
        all_ids = [rxn.id for rxn in self.oriented_model.reactions]
        full = np.zeros((self.points.shape[1], len(all_ids)), dtype=float)
        pos = {r: i for i, r in enumerate(all_ids)}
        for row_idx, rxn_id in enumerate(self.rxns):
            if rxn_id in pos:
                full[:, pos[rxn_id]] = self.points[row_idx, :]
        return pd.DataFrame(full, columns=all_ids)


def _norm_matrix_entries(matrix: np.ndarray) -> np.ndarray:
    """Scale each column by its smallest non-zero magnitude (``normMatrixEntries``)."""
    if matrix.size == 0:
        return matrix.copy()
    out = matrix.astype(float, copy=True)
    for col in range(out.shape[1]):
        nz = np.abs(out[out[:, col] != 0.0, col])
        if nz.size:
            out[:, col] /= float(np.min(nz))
    return out


def _bring_to_boundary(
    points: np.ndarray, lb: np.ndarray, ub: np.ndarray
) -> np.ndarray:
    """Clamp ``points`` (1D or 2D ``n x k``) into ``[lb, ub]``."""
    if points.ndim == 1:
        return np.clip(points, lb, ub)
    return np.clip(points, lb[:, None], ub[:, None])


def _get_number_steps(n_times: int, n_dim: int, p_target: float = 0.99) -> int:
    """Compute ADSB steps needed to move a particle ``n_times`` w.p. ``p_target``."""
    if n_times <= 0:
        return 1
    if n_dim <= 1:
        return max(1, int(n_times))
    p_mov = 1.0 / float(n_dim)
    n_steps = max(int(5 * n_times), int(n_times) + 1)
    log_p = math.log(p_mov)
    log_q = math.log(1.0 - p_mov)
    log_fact = [0.0]
    for idx in range(1, n_steps + 1):
        log_fact.append(log_fact[-1] + math.log(idx))

    while True:
        log_probs = [n_steps * log_q]
        for k in range(1, int(n_times)):
            lp = (
                log_fact[n_steps]
                - log_fact[n_steps - k]
                - log_fact[k]
                + k * log_p
                + (n_steps - k) * log_q
            )
            log_probs.append(lp)
        max_lp = max(log_probs)
        cdf_below = math.exp(max_lp) * sum(math.exp(v - max_lp) for v in log_probs)
        if 1.0 - cdf_below >= p_target:
            return n_steps
        n_steps += 1
        log_fact.append(log_fact[-1] + math.log(n_steps))


def _nullspace_orthonormal(stoichiometry: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Return an ``n x d`` orthonormal basis of ``ker(S)``."""
    if stoichiometry.size == 0:
        return np.eye(stoichiometry.shape[1])
    _, singular, vt = np.linalg.svd(stoichiometry, full_matrices=True)
    cutoff = (
        max(stoichiometry.shape)
        * np.finfo(float).eps
        * (singular[0] if singular.size else 0.0)
    )
    rank = int(np.sum(singular > max(cutoff, tol)))
    return vt[rank:, :].T


def tic_matrix(
    reaction_ids: Sequence[str],
    cycles: Sequence[Sequence[str]],
    directions: Sequence[Sequence[float]],
) -> sp.csc_matrix:
    """Build the ``n_rxns x n_tics`` sign matrix (port of ``getTICmat.m``).

    Parameters
    ----------
    reaction_ids : sequence of str
        Reaction identifiers defining row order.
    cycles : sequence of sequence of str
        TIC reaction lists (e.g. from :func:`thermopt_enum_milp`).
    directions : sequence of sequence of float
        Relative flux coefficients matching ``cycles``.

    Returns
    -------
    scipy.sparse.csc_matrix
        Sparse matrix with entries in ``{-1, 0, +1}``, keeping only TICs whose
        reactions are all present in ``reaction_ids``.

    """
    if len(cycles) != len(directions):
        raise ThermOptValueError("cycles and directions must have the same length.")
    pos = {rxn_id: idx for idx, rxn_id in enumerate(reaction_ids)}
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    kept_col = 0

    for cyc, dir_vec in zip(cycles, directions):
        if len(cyc) != len(dir_vec):
            raise ThermOptValueError(
                "Each cycle and its direction vector must have matching lengths."
            )
        if not cyc or any(r not in pos for r in cyc):
            continue
        signs = [float(np.sign(d)) for d in dir_vec]
        if not any(s != 0.0 for s in signs):
            continue
        for r, s in zip(cyc, signs):
            if s != 0.0:
                rows.append(pos[r])
                cols.append(kept_col)
                vals.append(s)
        kept_col += 1

    return sp.csc_matrix(
        (vals, (rows, cols)), shape=(len(reaction_ids), kept_col), dtype=float
    )


def loopless_check_tof(
    points: np.ndarray,
    tic_mat: Union[sp.spmatrix, np.ndarray],
    int_indices: Optional[Sequence[int]] = None,
    v_tol: float = 1e-12,
) -> np.ndarray:
    """Check loopless feasibility via ThermOptFlux TIC matrix (``looplessCheckTOF``).

    Parameters
    ----------
    points : numpy.ndarray
        Flux vector ``(n_rxns,)`` or matrix ``(n_rxns, k)``.
    tic_mat : scipy.sparse.spmatrix or numpy.ndarray
        ``n_rxns x n_tics`` sign matrix from :func:`tic_matrix`.
    int_indices : sequence of int, optional
        Indices of internal reactions (default None, using all rows).
    v_tol : float, optional
        Zero-flux noise cutoff applied before taking signs (default 1e-12).

    Returns
    -------
    numpy.ndarray
        1D boolean array of length ``k`` (``True`` when loopless).

    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]

    sub_pts = pts[int_indices, :] if int_indices is not None else pts
    sub_tic = tic_mat[int_indices, :] if int_indices is not None else tic_mat
    if sub_tic.shape[1] == 0:
        return np.ones(pts.shape[1], dtype=bool)

    cleaned = np.where(np.abs(sub_pts) <= v_tol, 0.0, sub_pts)
    signs = np.sign(cleaned)

    if sp.issparse(sub_tic):
        nnz_tic = np.asarray(np.abs(sub_tic).sum(axis=0)).ravel()
        prod = np.asarray(signs.T @ sub_tic)
    else:
        sub_tic_arr = np.asarray(sub_tic, dtype=float)
        nnz_tic = np.sum(np.abs(sub_tic_arr) > 0, axis=0)
        prod = signs.T @ sub_tic_arr

    active_loops = np.any(prod == nnz_tic[None, :], axis=1)
    return ~active_loops


def loopless_check_nint(
    points: np.ndarray,
    loop_matrix: np.ndarray,
    int_indices: Optional[Sequence[int]] = None,
    v_tol: float = 1e-12,
) -> np.ndarray:
    """Check loopless feasibility via Fast-SNP loop-law signs (``looplessCheck``).

    Parameters
    ----------
    points : numpy.ndarray
        Flux vector ``(n_rxns,)`` or matrix ``(n_rxns, k)``.
    loop_matrix : numpy.ndarray
        ``n_int x p`` sign matrix ``sign(N_int)``.
    int_indices : sequence of int, optional
        Indices of internal reactions in ``points`` (default None).
    v_tol : float, optional
        Zero-flux noise cutoff applied before taking signs (default 1e-12).

    Returns
    -------
    numpy.ndarray
        1D boolean array of length ``k`` (``True`` when loopless).

    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    sub_pts = pts[int_indices, :] if int_indices is not None else pts
    lmat = np.sign(np.asarray(loop_matrix, dtype=float))
    if lmat.size == 0 or lmat.shape[1] == 0:
        return np.ones(pts.shape[1], dtype=bool)

    nnz_entries = np.sum(lmat != 0.0, axis=0)
    cleaned = np.where(np.abs(sub_pts) <= v_tol, 0.0, sub_pts)
    signs = np.sign(cleaned)
    matches = np.abs(signs.T @ lmat) == nnz_entries[None, :]
    return ~np.any(matches, axis=1)


def loopless_check_lp(
    points: np.ndarray,
    n_int: np.ndarray,
    int_indices: Optional[Sequence[int]] = None,
    solver_interface=None,
    v_tol: float = 1e-12,
) -> np.ndarray:
    """Check loopless feasibility via LP energy certificate (``looplessCheckLP``).

    Parameters
    ----------
    points : numpy.ndarray
        Flux vector ``(n_rxns,)`` or matrix ``(n_rxns, k)``.
    n_int : numpy.ndarray
        ``n_int x p`` internal null-space basis matrix.
    int_indices : sequence of int, optional
        Indices of internal reactions in ``points`` (default None).
    solver_interface : module, optional
        optlang solver interface (defaults to cobrapy's configured default).
    v_tol : float, optional
        Zero-flux noise cutoff applied before taking signs (default 1e-12).

    Returns
    -------
    numpy.ndarray
        1D boolean array of length ``k`` (``True`` when loopless).

    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    sub_pts = pts[int_indices, :] if int_indices is not None else pts
    basis = np.asarray(n_int, dtype=float)
    n_samples = pts.shape[1]
    if basis.size == 0 or basis.shape[1] == 0:
        return np.ones(n_samples, dtype=bool)

    if solver_interface is None:
        tmp = Model("lp_check_probe")
        prob = tmp.problem
    else:
        prob = solver_interface

    m_int, p_cols = basis.shape
    lp = prob.Model(name="loopless_check_lp")
    for tol_attr in ("feasibility", "optimality"):
        try:
            setattr(lp.configuration.tolerances, tol_attr, 1e-9)
        except (AttributeError, ValueError):
            pass

    g_vars = [
        prob.Variable(f"g_{j}", lb=-LOOP_K, ub=LOOP_K) for j in range(m_int)
    ]
    lp.add(g_vars)
    lp.update()

    cons_pairs = []
    for col in range(p_cols):
        terms = {
            g_vars[row]: float(basis[row, col])
            for row in range(m_int)
            if basis[row, col] != 0.0
        }
        if terms:
            c = prob.Constraint(Zero, name=f"ll_eq_{col}", lb=0.0, ub=0.0)
            cons_pairs.append((c, terms))
    lp.add([c for c, _ in cons_pairs])
    lp.update()
    for c, terms in cons_pairs:
        c.set_linear_coefficients(terms)
    lp.objective = prob.Objective(Zero, direction="min")

    feasible = np.zeros(n_samples, dtype=bool)
    for s_idx in range(n_samples):
        v_int = sub_pts[:, s_idx]
        s_vec = np.sign(np.where(np.abs(v_int) <= v_tol, 0.0, v_int))
        for j in range(m_int):
            sj = float(s_vec[j])
            lb_j = -LOOP_K * (1.0 + sj) - sj
            ub_j = LOOP_K * (1.0 - sj) - sj
            # Update in safe order so lb never exceeds ub mid-assignment.
            g_vars[j].lb = -3000.0
            g_vars[j].ub = 3000.0
            g_vars[j].lb = lb_j
            g_vars[j].ub = ub_j
        lp.optimize()
        feasible[s_idx] = lp.status == OPTIMAL
    return feasible


def psrf(
    chains: np.ndarray,
    compute_autocorr: bool = True,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Compute Brooks-Gelman Potential Scale Reduction Factor (port of ``psrf.m``).

    Parameters
    ----------
    chains : numpy.ndarray
        Array of shape ``(n_steps, n_dims, n_chains)`` (or 2D ``(n_steps, n_dims)``,
        treated as 1 chain split into two halves).
    compute_autocorr : bool, optional
        Whether to also estimate Geyer's ``n_eff``, ``tau``, and ``thin``
        (default True).

    Returns
    -------
    tuple of (r_hat, r_int, n_eff, tau, thin)
        1D arrays of length ``n_dims`` (the last three are ``None`` when
        ``compute_autocorr=False``).

    """
    arr = np.asarray(chains, dtype=float)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ThermOptValueError(
            f"chains must be 2D or 3D (n_steps, n_dims[, n_chains]), got {arr.shape}."
        )

    mid = arr.shape[0] // 2
    if mid <= 2:
        d = arr.shape[1]
        ones = np.ones(d, dtype=float)
        return (
            ones,
            ones.copy(),
            ones.copy() if compute_autocorr else None,
            ones.copy() if compute_autocorr else None,
            np.full(d, 2.0) if compute_autocorr else None,
        )

    split = np.concatenate([arr[:mid, :, :], arr[-mid:, :, :]], axis=2)
    n_len, n_dim, n_chains = split.shape

    chain_means = np.mean(split, axis=0)  # (D, M)
    centered = split - chain_means[None, :, :]
    w_var = np.sum(centered * centered, axis=(0, 2)) / float((n_len - 1) * n_chains)

    overall_mean = np.mean(chain_means, axis=1)  # (D,)
    b_pn = np.sum((chain_means - overall_mean[:, None]) ** 2, axis=1) / float(
        max(1, n_chains - 1)
    )
    v_hat = ((n_len - 1.0) / float(n_len)) * w_var + b_pn

    r_hat = np.ones(n_dim, dtype=float)
    pos_w = w_var > 0.0
    r_hat[pos_w] = np.sqrt(v_hat[pos_w] / w_var[pos_w])

    r_int = np.ones(n_dim, dtype=float)
    for d_idx in range(n_dim):
        per_chain_iqr = [
            float(
                _matlab_prctile_1d(split[:, d_idx, m], 90.0)
                - _matlab_prctile_1d(split[:, d_idx, m], 10.0)
            )
            for m in range(n_chains)
        ]
        w_int = float(np.mean(per_chain_iqr))
        pooled = split[:, d_idx, :].ravel()
        v_int = float(
            _matlab_prctile_1d(pooled, 90.0) - _matlab_prctile_1d(pooled, 10.0)
        )
        if w_int > 0.0:
            r_int[d_idx] = v_int / w_int

    if not compute_autocorr:
        return r_hat, r_int, None, None, None

    vt = np.zeros((n_len - 1, n_dim), dtype=float)
    for lag in range(1, n_len):
        diff = split[:-lag, :, :] - split[lag:, :, :]
        vt[lag - 1, :] = np.sum(diff * diff, axis=(0, 2)) / float(
            n_chains * (n_len - lag)
        )

    rho = np.ones((n_len, n_dim), dtype=float)
    pos_vh = v_hat > 0.0
    rho[1:, pos_vh] = 1.0 - (vt[:, pos_vh] * 0.5) / v_hat[None, pos_vh]

    half = n_len // 2
    n_eff = np.full(n_dim, float(n_chains * n_len), dtype=float)
    tau = np.ones(n_dim, dtype=float)
    thin = np.full(n_dim, 2.0, dtype=float)

    if half >= 1:
        for d_idx in range(n_dim):
            if not pos_vh[d_idx]:
                continue
            paired = rho[: 2 * half, d_idx].reshape(half, 2).sum(axis=1)
            neg_locs = np.flatnonzero(paired < 0.0)
            ci = int(neg_locs[0]) if neg_locs.size else half
            tau_val = max(1.0, -1.0 + 2.0 * float(np.sum(paired[:ci])))
            tau[d_idx] = tau_val
            n_eff[d_idx] = float(n_chains * n_len) / tau_val
            thin[d_idx] = float(max(1, ci) * 2)

    return r_hat, r_int, n_eff, tau, thin


@dataclass
class _ReducedModel:
    """Compact array representation of the reduced sampling model."""

    s_mat: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    rxns: List[str]
    int_rxns: List[int]
    exch_rxns: List[int]
    solver_interface: object


def _to_cobra_model(state: _ReducedModel) -> Model:
    """Build a temporary ``cobra.Model`` from ``_ReducedModel`` arrays."""
    m_mets, n_rxns = state.s_mat.shape
    built = Model("reduced_sampling_model")
    built.solver = state.solver_interface
    mets = [Metabolite(f"m_{i}") for i in range(m_mets)]
    if mets:
        built.add_metabolites(mets)
    rxn_objs = []
    for j in range(n_rxns):
        rxn = Reaction(
            state.rxns[j],
            lower_bound=float(state.lb[j]),
            upper_bound=float(state.ub[j]),
        )
        nz = np.flatnonzero(state.s_mat[:, j] != 0.0)
        if nz.size:
            rxn.add_metabolites({mets[idx]: float(state.s_mat[idx, j]) for idx in nz})
        rxn_objs.append(rxn)
    if rxn_objs:
        built.add_reactions(rxn_objs)
    return built


def _parse_internal_rxns(state: _ReducedModel) -> _ReducedModel:
    """Reorder reactions as ``[internal, exchange]`` (``parseInternalRxns.m``)."""
    if state.s_mat.shape[1] == 0:
        return state
    nnz_col = np.sum(state.s_mat != 0.0, axis=0)
    int_idx = np.flatnonzero(nnz_col > 1).tolist()
    exch_idx = np.flatnonzero(nnz_col <= 1).tolist()
    order = int_idx + exch_idx
    n_int = len(int_idx)
    n_exch = len(exch_idx)
    return _ReducedModel(
        s_mat=state.s_mat[:, order],
        lb=state.lb[order].copy(),
        ub=state.ub[order].copy(),
        rxns=[state.rxns[i] for i in order],
        int_rxns=list(range(n_int)),
        exch_rxns=list(range(n_int, n_int + n_exch)),
        solver_interface=state.solver_interface,
    )


def _remove_blocked_sets(state: _ReducedModel, v_tol: float) -> _ReducedModel:
    """Drop reactions with ``lb == 0`` and ``ub == 0`` and orphan metabolites."""
    keep_rxns = np.flatnonzero(
        ~((np.abs(state.lb) <= v_tol) & (np.abs(state.ub) <= v_tol))
    )
    s_new = state.s_mat[:, keep_rxns]
    if s_new.shape[0] > 0 and s_new.shape[1] > 0:
        keep_mets = np.flatnonzero(np.any(s_new != 0.0, axis=1))
        s_new = s_new[keep_mets, :]
    elif s_new.shape[1] == 0:
        s_new = np.zeros((0, 0), dtype=float)
    reduced = _ReducedModel(
        s_mat=s_new,
        lb=state.lb[keep_rxns].copy(),
        ub=state.ub[keep_rxns].copy(),
        rxns=[state.rxns[int(i)] for i in keep_rxns],
        int_rxns=[],
        exch_rxns=[],
        solver_interface=state.solver_interface,
    )
    return _parse_internal_rxns(reduced)


def _build_optlang_fva_model(
    state: _ReducedModel,
    n_int: Optional[np.ndarray] = None,
):
    """Build a reusable optlang LP (or loopless MILP when ``n_int`` is given)."""
    prob = state.solver_interface
    opt_model = prob.Model(name="general_fva")
    is_milp = n_int is not None and n_int.size > 0 and n_int.shape[1] > 0

    for attr in ("feasibility", "optimality", "integrality"):
        try:
            setattr(opt_model.configuration.tolerances, attr, 1e-9)
        except (AttributeError, ValueError):
            pass

    m_mets, n_rxns = state.s_mat.shape
    v_vars = [
        prob.Variable(
            f"v_{j}", lb=float(state.lb[j]), ub=float(state.ub[j])
        )
        for j in range(n_rxns)
    ]
    to_add_vars = list(v_vars)
    g_vars = []
    a_vars = []

    if is_milp:
        m_int = len(state.int_rxns)
        g_vars = [
            prob.Variable(f"g_{j}", lb=-LOOP_K, ub=LOOP_K) for j in range(m_int)
        ]
        a_vars = [prob.Variable(f"a_{j}", type="binary") for j in range(m_int)]
        to_add_vars.extend(g_vars)
        to_add_vars.extend(a_vars)

    opt_model.add(to_add_vars)
    opt_model.update()

    cons_pairs = []
    for row in range(m_mets):
        terms = {
            v_vars[col]: float(state.s_mat[row, col])
            for col in range(n_rxns)
            if state.s_mat[row, col] != 0.0
        }
        if terms:
            c = prob.Constraint(Zero, name=f"mb_{row}", lb=0.0, ub=0.0)
            cons_pairs.append((c, terms))

    if is_milp:
        assert n_int is not None
        m_int, p_cols = n_int.shape
        for col in range(p_cols):
            terms = {
                g_vars[row]: float(n_int[row, col])
                for row in range(m_int)
                if n_int[row, col] != 0.0
            }
            if terms:
                c = prob.Constraint(Zero, name=f"null_{col}", lb=0.0, ub=0.0)
                cons_pairs.append((c, terms))
        for j, rxn_idx in enumerate(state.int_rxns):
            lb_i = float(state.lb[rxn_idx])
            ub_i = float(state.ub[rxn_idx])
            # g_j + (1 + K) a_j <= K
            c_gf = prob.Constraint(Zero, name=f"gf_{j}", ub=LOOP_K)
            cons_pairs.append((c_gf, {g_vars[j]: 1.0, a_vars[j]: 1.0 + LOOP_K}))
            # -g_j - (1 + K) a_j <= -1  <=>  g_j + (1 + K) a_j >= 1
            c_gr = prob.Constraint(Zero, name=f"gr_{j}", lb=1.0)
            cons_pairs.append((c_gr, {g_vars[j]: 1.0, a_vars[j]: 1.0 + LOOP_K}))
            # v_i - ub_i a_j <= 0
            c_vu = prob.Constraint(Zero, name=f"vu_{j}", ub=0.0)
            cons_pairs.append((c_vu, {v_vars[rxn_idx]: 1.0, a_vars[j]: -ub_i}))
            # v_i + lb_i a_j >= lb_i
            c_vl = prob.Constraint(Zero, name=f"vl_{j}", lb=lb_i)
            cons_pairs.append((c_vl, {v_vars[rxn_idx]: 1.0, a_vars[j]: lb_i}))

    opt_model.add([c for c, _ in cons_pairs])
    opt_model.update()
    for c, terms in cons_pairs:
        c.set_linear_coefficients(terms)

    opt_model.objective = prob.Objective(Zero, direction="min")
    return opt_model, v_vars


def _general_fva(
    state: _ReducedModel,
    v_tol: float,
    n_int: Optional[np.ndarray] = None,
    target_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run conventional or loopless FVA across ``state`` (``generalFVA.m``)."""
    n_rxns = len(state.rxns)
    if n_rxns == 0:
        return np.zeros(0), np.zeros(0)

    indices = list(range(n_rxns)) if target_indices is None else list(target_indices)
    opt_model, v_vars = _build_optlang_fva_model(state, n_int=n_int)
    min_flux = state.lb.copy()
    max_flux = state.ub.copy()

    for j in indices:
        opt_model.objective.set_linear_coefficients({v_vars[j]: 1.0})
        opt_model.objective.direction = "min"
        opt_model.optimize()
        if opt_model.status in {OPTIMAL, FEASIBLE}:
            val = float(v_vars[j].primal)
            min_flux[j] = 0.0 if abs(val) < v_tol else val

        opt_model.objective.direction = "max"
        opt_model.optimize()
        if opt_model.status in {OPTIMAL, FEASIBLE}:
            val = float(v_vars[j].primal)
            max_flux[j] = 0.0 if abs(val) < v_tol else val

        opt_model.objective.set_linear_coefficients({v_vars[j]: 0.0})

    low = np.minimum(min_flux, max_flux)
    high = np.maximum(min_flux, max_flux)
    return low, high


_LLFVA_MODEL = None
_LLFVA_V_LIST = None
_LLFVA_LB = None
_LLFVA_UB = None
_LLFVA_VTOL = 1e-8
_LLFVA_TLIM = None


def _attach_cycle_orthogonality(g_model, g_list, cycle_rep, grb_mod) -> None:
    """Attach cycle-orthogonality via sparse ``S_tic`` or dense ``basis``."""
    import gurobipy as gp

    if cycle_rep is None:
        return
    if sp.issparse(cycle_rep):
        s_tic_csc = cycle_rep.tocsc()
        m_mets, m_tic = s_tic_csc.shape
        mu_vars = g_model.addVars(
            m_mets,
            lb=-grb_mod.INFINITY,
            ub=grb_mod.INFINITY,
            obj=0.0,
            name="mu",
        )
        mu_list = [mu_vars[i] for i in range(m_mets)]
        for j in range(m_tic):
            st, en = s_tic_csc.indptr[j], s_tic_csc.indptr[j + 1]
            rows = s_tic_csc.indices[st:en]
            vals = s_tic_csc.data[st:en]
            if rows.size:
                expr = gp.LinExpr(
                    [1.0] + (-vals).astype(float).tolist(),
                    [g_list[j]] + [mu_list[int(r)] for r in rows],
                )
                g_model.addLConstr(expr, grb_mod.EQUAL, 0.0)
            else:
                g_model.addLConstr(g_list[j], grb_mod.EQUAL, 0.0)
        return

    basis = np.asarray(cycle_rep, dtype=float)
    n_basis = basis.shape[1] if basis.size else 0
    for col in range(n_basis):
        nz = np.flatnonzero(basis[:, col] != 0.0)
        if nz.size:
            g_model.addLConstr(
                gp.LinExpr(
                    basis[nz, col].astype(float).tolist(),
                    [g_list[int(r)] for r in nz],
                ),
                grb_mod.EQUAL,
                0.0,
            )


def _build_loopless_fva_gurobi_model(
    s_csr, lb, ub, tic_indices, cycle_rep, time_limit, threads
):
    """Build a standalone Gurobi MILP for exact loopless FVA objectives."""
    import gurobipy as gp
    from gurobipy import GRB

    n_rxns = len(lb)
    m_tic = len(tic_indices)

    g_model = gp.Model("loopless_fva_milp")
    g_model.Params.OutputFlag = 0
    g_model.Params.FeasibilityTol = MIN_FEASIBILITY
    g_model.Params.IntFeasTol = 1e-9
    g_model.Params.OptimalityTol = 1e-9
    g_model.Params.Threads = int(threads)
    if time_limit is not None:
        g_model.Params.TimeLimit = float(max(1.0, time_limit))

    gv = g_model.addVars(
        n_rxns, lb=lb.tolist(), ub=ub.tolist(), obj=0.0, name="v"
    )
    v_list = [gv[i] for i in range(n_rxns)]

    zp_ubs = [0.0 if ub[r] <= 0.0 else 1.0 for r in tic_indices]
    gzp = g_model.addVars(
        m_tic, lb=0.0, ub=zp_ubs, obj=0.0, vtype=GRB.BINARY, name="zp"
    )
    zp_list = [gzp[j] for j in range(m_tic)]

    zm_map: Dict[int, object] = {}
    for j, r_idx in enumerate(tic_indices):
        if lb[r_idx] < 0.0:
            zm_map[j] = g_model.addVar(
                lb=0.0, ub=1.0, obj=0.0, vtype=GRB.BINARY, name=f"zm_{j}"
            )

    gg = g_model.addVars(m_tic, lb=-LOOP_K, ub=LOOP_K, obj=0.0, name="g")
    g_list = [gg[j] for j in range(m_tic)]

    for row in range(s_csr.shape[0]):
        start, end = s_csr.indptr[row], s_csr.indptr[row + 1]
        if start < end:
            cols = s_csr.indices[start:end]
            vals = s_csr.data[start:end]
            g_model.addLConstr(
                gp.LinExpr(vals.tolist(), [v_list[int(c)] for c in cols]),
                GRB.EQUAL,
                0.0,
            )

    if m_tic > 0:
        _attach_cycle_orthogonality(g_model, g_list, cycle_rep, GRB)

    big_m = 1.0 + LOOP_K
    for j, r_idx in enumerate(tic_indices):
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
            gp.LinExpr([1.0, big_m], [g_var, zp_var]),
            GRB.LESS_EQUAL,
            LOOP_K,
        )
        if zm_var is not None:
            g_model.addLConstr(
                gp.LinExpr([1.0, -float(lb[r_idx])], [v_var, zm_var]),
                GRB.GREATER_EQUAL,
                0.0,
            )
            g_model.addLConstr(zp_var + zm_var, GRB.LESS_EQUAL, 1.0)
            g_model.addLConstr(
                gp.LinExpr([1.0, -big_m], [g_var, zm_var]),
                GRB.GREATER_EQUAL,
                -LOOP_K,
            )

    g_model.update()
    return g_model, v_list


def _solve_one_llfva_objective(
    g_model, v_list, lb, ub, idx: int, sense_sign: int, v_tol: float, time_limit
) -> Tuple[int, int, float]:
    """Solve one min/max MILP objective on ``g_model``."""
    from gurobipy import GRB

    v_list[idx].Obj = 1.0
    g_model.ModelSense = GRB.MINIMIZE if sense_sign > 0 else GRB.MAXIMIZE
    g_model.optimize()
    status = g_model.Status
    if status == GRB.TIME_LIMIT:
        if g_model.SolCount == 0 or abs(
            g_model.ObjVal - g_model.ObjBound
        ) > max(1e-4, v_tol):
            v_list[idx].Obj = 0.0
            raise ThermOptTimeLimitError(
                f"loopless_fva hit time_limit={time_limit}s on reaction "
                f"index {idx} (sense={sense_sign})."
            )
    if status in (GRB.OPTIMAL, GRB.SUBOPTIMAL, GRB.TIME_LIMIT) and (
        g_model.SolCount > 0
    ):
        val = float(v_list[idx].X)
        out = 0.0 if abs(val) < v_tol else val
    else:
        out = float(lb[idx] if sense_sign > 0 else ub[idx])
    v_list[idx].Obj = 0.0
    return idx, sense_sign, out


def _init_llfva_pool_worker(
    s_csr, lb, ub, tic_indices, cycle_rep, v_tol, time_limit, threads
) -> None:
    """Initialise a persistent loopless FVA MILP worker process."""
    global _LLFVA_MODEL, _LLFVA_V_LIST, _LLFVA_LB, _LLFVA_UB, _LLFVA_VTOL, _LLFVA_TLIM
    _LLFVA_LB = lb
    _LLFVA_UB = ub
    _LLFVA_VTOL = v_tol
    _LLFVA_TLIM = time_limit
    _LLFVA_MODEL, _LLFVA_V_LIST = _build_loopless_fva_gurobi_model(
        s_csr, lb, ub, tic_indices, cycle_rep, time_limit, threads
    )


def _run_llfva_pool_task(task: Tuple[int, int]) -> Tuple[int, int, float]:
    """Execute a single dynamically scheduled loopless FVA MILP task."""
    idx, sense_sign = task
    return _solve_one_llfva_objective(
        _LLFVA_MODEL,
        _LLFVA_V_LIST,
        _LLFVA_LB,
        _LLFVA_UB,
        idx,
        sense_sign,
        _LLFVA_VTOL,
        _LLFVA_TLIM,
    )


def _solve_loopless_milp_chunk(args: tuple) -> List[Tuple[int, int, float]]:
    """Worker solving a chunk of exact loopless FVA MILP objectives."""
    (
        s_csr,
        lb,
        ub,
        tic_indices,
        cycle_rep,
        tasks,
        v_tol,
        time_limit,
        threads,
    ) = args
    g_model, v_list = _build_loopless_fva_gurobi_model(
        s_csr, lb, ub, tic_indices, cycle_rep, time_limit, threads
    )
    return [
        _solve_one_llfva_objective(
            g_model, v_list, lb, ub, idx, sense_sign, v_tol, time_limit
        )
        for idx, sense_sign in tasks
    ]


def _solve_lp_stage1_chunk(
    args: tuple,
) -> Tuple[Dict[int, float], Dict[int, float], np.ndarray, np.ndarray]:
    """Worker running LP FVA + TIC-parsimonious Gordan LP witness checks."""
    import gurobipy as gp
    from gurobipy import GRB

    (
        s_csr,
        lb,
        ub,
        tic_indices,
        cycle_rep,
        chunk_indices,
        v_tol,
        zero_feasible,
        has_loops,
    ) = args

    n_rxns = len(lb)
    lp = gp.Model("fva_lp")
    lp.Params.OutputFlag = 0
    lp.Params.FeasibilityTol = 1e-9
    lp.Params.OptimalityTol = 1e-9
    lp.Params.Threads = 1
    gv = lp.addVars(n_rxns, lb=lb.tolist(), ub=ub.tolist(), obj=0.0, name="v")
    v_list = [gv[i] for i in range(n_rxns)]

    for row in range(s_csr.shape[0]):
        start, end = s_csr.indptr[row], s_csr.indptr[row + 1]
        if start < end:
            cols = s_csr.indices[start:end]
            vals = s_csr.data[start:end]
            lp.addLConstr(
                gp.LinExpr(vals.tolist(), [v_list[int(c)] for c in cols]),
                GRB.EQUAL,
                0.0,
            )
    lp.update()

    g_lp = None
    g_vars_cert = []
    is_sparse_stic = sp.issparse(cycle_rep)
    if has_loops:
        m_tic = len(tic_indices)
        g_lp = gp.Model("gordan_cert")
        g_lp.Params.OutputFlag = 0
        g_lp.Params.FeasibilityTol = 1e-8
        g_lp.Params.OptimalityTol = 1e-8
        g_lp.Params.Threads = 1
        gg = g_lp.addVars(m_tic, lb=-LOOP_K, ub=LOOP_K, obj=0.0, name="g")
        g_vars_cert = [gg[j] for j in range(m_tic)]
        _attach_cycle_orthogonality(g_lp, g_vars_cert, cycle_rep, GRB)
        g_lp.update()

    def _certify_loopless(vec: np.ndarray) -> bool:
        if not has_loops or g_lp is None:
            return True
        v_tic = vec[tic_indices]
        if np.all(np.abs(v_tic) <= 1e-9):
            return True
        if not is_sparse_stic and not bool(
            loopless_check_nint(v_tic, cycle_rep, v_tol=1e-9)[0]
        ):
            return False
        for j in range(len(tic_indices)):
            gv_j = g_vars_cert[j]
            val_j = float(v_tic[j])
            if val_j > 1e-9:
                gv_j.LB = -LOOP_K
                gv_j.UB = -1.0
            elif val_j < -1e-9:
                gv_j.UB = LOOP_K
                gv_j.LB = 1.0
            else:
                gv_j.LB = -LOOP_K
                gv_j.UB = LOOP_K
        g_lp.optimize()
        return g_lp.Status == GRB.OPTIMAL

    def _gap_tol(bound_val: float) -> float:
        return max(v_tol, 1e-6 * max(1.0, abs(bound_val)))

    w_lp_min: Dict[int, float] = {}
    w_lp_max: Dict[int, float] = {}
    w_inner_min = (
        np.zeros(n_rxns, dtype=float)
        if zero_feasible
        else np.full(n_rxns, np.inf, dtype=float)
    )
    w_inner_max = (
        np.zeros(n_rxns, dtype=float)
        if zero_feasible
        else np.full(n_rxns, -np.inf, dtype=float)
    )

    # Stage 1a: Conventional LP FVA + O(m_tic) zero-support witness harvest
    for idx in chunk_indices:
        if zero_feasible and lb[idx] == 0.0:
            w_lp_min[idx] = 0.0
        else:
            v_list[idx].Obj = 1.0
            lp.ModelSense = GRB.MINIMIZE
            lp.optimize()
            if lp.Status == GRB.OPTIMAL:
                val = float(v_list[idx].X)
                lmin = 0.0 if abs(val) < v_tol else val
                w_lp_min[idx] = lmin
                if has_loops and w_inner_min[idx] > lmin + _gap_tol(lmin):
                    vec = np.array([v.X for v in v_list], dtype=float)
                    if np.all(np.abs(vec[tic_indices]) <= 1e-9):
                        clean = np.where(np.abs(vec) < v_tol, 0.0, vec)
                        w_inner_min = np.minimum(w_inner_min, clean)
                        w_inner_max = np.maximum(w_inner_max, clean)
            else:
                w_lp_min[idx] = float(lb[idx])
            v_list[idx].Obj = 0.0

        if zero_feasible and ub[idx] == 0.0:
            w_lp_max[idx] = 0.0
        else:
            v_list[idx].Obj = 1.0
            lp.ModelSense = GRB.MAXIMIZE
            lp.optimize()
            if lp.Status == GRB.OPTIMAL:
                val = float(v_list[idx].X)
                lmax = 0.0 if abs(val) < v_tol else val
                w_lp_max[idx] = lmax
                if has_loops and w_inner_max[idx] < lmax - _gap_tol(lmax):
                    vec = np.array([v.X for v in v_list], dtype=float)
                    if np.all(np.abs(vec[tic_indices]) <= 1e-9):
                        clean = np.where(np.abs(vec) < v_tol, 0.0, vec)
                        w_inner_min = np.minimum(w_inner_min, clean)
                        w_inner_max = np.maximum(w_inner_max, clean)
            else:
                w_lp_max[idx] = float(ub[idx])
            v_list[idx].Obj = 0.0

    if not has_loops:
        return w_lp_min, w_lp_max, w_inner_min, w_inner_max

    # Stage 1b: TIC-parsimonious LP + Gordan LP certificate on unsettled targets
    unsettled: List[Tuple[int, int]] = []
    for idx in chunk_indices:
        if w_inner_min[idx] > w_lp_min[idx] + _gap_tol(w_lp_min[idx]):
            unsettled.append((idx, 1))
        if w_inner_max[idx] < w_lp_max[idx] - _gap_tol(w_lp_max[idx]):
            unsettled.append((idx, -1))

    if unsettled:
        m_tic = len(tic_indices)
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

        for idx, sense_sign in unsettled:
            if sense_sign > 0:
                if w_inner_min[idx] <= w_lp_min[idx] + _gap_tol(w_lp_min[idx]):
                    continue
                target_val = w_lp_min[idx]
                slack = 1e-7 * max(1.0, abs(target_val))
                v_list[idx].UB = min(float(ub[idx]), target_val + slack)
            else:
                if w_inner_max[idx] >= w_lp_max[idx] - _gap_tol(w_lp_max[idx]):
                    continue
                target_val = w_lp_max[idx]
                slack = 1e-7 * max(1.0, abs(target_val))
                v_list[idx].LB = max(float(lb[idx]), target_val - slack)

            try:
                lp.optimize()
                if lp.Status == GRB.OPTIMAL:
                    vec = np.array([v.X for v in v_list], dtype=float)
                    if _certify_loopless(vec):
                        clean = np.where(np.abs(vec) < v_tol, 0.0, vec)
                        w_inner_min = np.minimum(w_inner_min, clean)
                        w_inner_max = np.maximum(w_inner_max, clean)
            finally:
                v_list[idx].LB = float(lb[idx])
                v_list[idx].UB = float(ub[idx])

    return w_lp_min, w_lp_max, w_inner_min, w_inner_max


def _gurobi_loopless_fva(
    working: Model,
    target_indices: Sequence[int],
    v_tol: float,
    loopless: bool,
    seed: Optional[int],
    processes: int,
    time_limit: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast exact Gurobi conventional/loopless FVA with LP pre-certification."""
    n_orig = len(working.reactions)
    orig_lb = np.array(
        [float(r.lower_bound) for r in working.reactions], dtype=float
    )
    orig_ub = np.array(
        [float(r.upper_bound) for r in working.reactions], dtype=float
    )
    zero_feasible = bool(np.all(orig_lb <= 0.0) and np.all(orig_ub >= 0.0))

    # SPECTRA pre-filter removes stoichiometrically blocked [0, 0] reactions
    # upfront (matching removeBlockedSets in looplessFluxSampler.m).
    if loopless and zero_feasible and n_orig > 0:
        stoi_ok = consistent_reaction_ids(
            working, tol=max(v_tol, 1e-7), seed=seed
        )
        if not stoi_ok:
            return np.zeros(n_orig, dtype=float), np.zeros(n_orig, dtype=float)
        if len(stoi_ok) < n_orig:
            sub_working = subset_model(working, stoi_ok)
            orig_ids = [r.id for r in working.reactions]
            sub_pos = {r.id: idx for idx, r in enumerate(sub_working.reactions)}
            sub_targets = [
                sub_pos[orig_ids[t]]
                for t in target_indices
                if orig_ids[t] in sub_pos
            ]
            full_min = np.zeros(n_orig, dtype=float)
            full_max = np.zeros(n_orig, dtype=float)
            if not sub_targets:
                return full_min, full_max
            sub_min, sub_max = _gurobi_loopless_fva_core(
                sub_working,
                target_indices=sub_targets,
                v_tol=v_tol,
                loopless=loopless,
                seed=seed,
                processes=processes,
                time_limit=time_limit,
            )
            orig_pos = {rid: idx for idx, rid in enumerate(orig_ids)}
            for s_idx, rxn in enumerate(sub_working.reactions):
                o_idx = orig_pos[rxn.id]
                full_min[o_idx] = sub_min[s_idx]
                full_max[o_idx] = sub_max[s_idx]
            return full_min, full_max

    return _gurobi_loopless_fva_core(
        working,
        target_indices=target_indices,
        v_tol=v_tol,
        loopless=loopless,
        seed=seed,
        processes=processes,
        time_limit=time_limit,
    )


def _gurobi_loopless_fva_core(
    working: Model,
    target_indices: Sequence[int],
    v_tol: float,
    loopless: bool,
    seed: Optional[int],
    processes: int,
    time_limit: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Stage 1 LP pre-certification and Stage 2 MILP on ``working``."""
    s_csr = create_stoichiometric_matrix(working, array_type="dok").tocsr()
    lb = np.array([float(r.lower_bound) for r in working.reactions], dtype=float)
    ub = np.array([float(r.upper_bound) for r in working.reactions], dtype=float)
    rxn_pos = {r.id: idx for idx, r in enumerate(working.reactions)}
    zero_feasible = bool(np.all(lb <= 0.0) and np.all(ub >= 0.0))

    tic_indices: List[int] = []
    s_tic_csc = None
    has_loops = False
    if loopless:
        tic_ids, s_tic_csc = cycle_stoichiometry(working, tol=1e-6, seed=seed)
        tic_indices = [rxn_pos[rid] for rid in tic_ids]
        has_loops = bool(
            tic_indices and s_tic_csc is not None and s_tic_csc.shape[1] > 0
        )

    target_list = list(target_indices)
    n_stage1_workers = min(processes, len(target_list)) if target_list else 1

    if n_stage1_workers <= 1 or len(target_list) < 32:
        stage1_outputs = [
            _solve_lp_stage1_chunk(
                (
                    s_csr,
                    lb,
                    ub,
                    tic_indices,
                    s_tic_csc,
                    target_list,
                    v_tol,
                    zero_feasible,
                    has_loops,
                )
            )
        ]
    else:
        chunks_s1 = [
            (
                s_csr,
                lb,
                ub,
                tic_indices,
                s_tic_csc,
                target_list[w::n_stage1_workers],
                v_tol,
                zero_feasible,
                has_loops,
            )
            for w in range(n_stage1_workers)
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_stage1_workers) as pool:
            stage1_outputs = pool.map(_solve_lp_stage1_chunk, chunks_s1)

    lp_min = lb.copy()
    lp_max = ub.copy()
    for w_min, w_max, _, _ in stage1_outputs:
        for idx, val in w_min.items():
            lp_min[idx] = val
        for idx, val in w_max.items():
            lp_max[idx] = val

    if not has_loops:
        low = np.minimum(lp_min, lp_max)
        high = np.maximum(lp_min, lp_max)
        return low, high

    inner_min = np.minimum.reduce([item[2] for item in stage1_outputs])
    inner_max = np.maximum.reduce([item[3] for item in stage1_outputs])

    def _gap_tol(bound_val: float) -> float:
        return max(v_tol, 1e-6 * max(1.0, abs(bound_val)))

    # Stage 2: Exact sparse-cycle Loopless FVA MILP on remaining unsettled pairs
    milp_tasks: List[Tuple[int, int]] = []
    out_min = lp_min.copy()
    out_max = lp_max.copy()
    for idx in target_list:
        if inner_min[idx] <= lp_min[idx] + _gap_tol(lp_min[idx]):
            out_min[idx] = 0.0 if abs(lp_min[idx]) < v_tol else lp_min[idx]
        else:
            milp_tasks.append((idx, 1))

        if inner_max[idx] >= lp_max[idx] - _gap_tol(lp_max[idx]):
            out_max[idx] = 0.0 if abs(lp_max[idx]) < v_tol else lp_max[idx]
        else:
            milp_tasks.append((idx, -1))

    logger.info(
        "loopless_fva LP pre-certification settled %d/%d directions; "
        "solving %d exact MILPs (processes=%d)",
        2 * len(target_list) - len(milp_tasks),
        2 * len(target_list),
        len(milp_tasks),
        processes,
    )

    if milp_tasks:
        milp_threads = (
            min(4, max(1, processes // 8))
            if (processes >= 8 and len(tic_indices) >= 500)
            else 1
        )
        if processes >= 4 and milp_threads == 1 and len(tic_indices) >= 500:
            milp_threads = 2
        n_workers = min(max(1, processes // milp_threads), len(milp_tasks))

        if n_workers <= 1:
            milp_results = _solve_loopless_milp_chunk(
                (
                    s_csr,
                    lb,
                    ub,
                    tic_indices,
                    s_tic_csc,
                    milp_tasks,
                    v_tol,
                    time_limit,
                    max(1, processes),
                )
            )
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=n_workers,
                initializer=_init_llfva_pool_worker,
                initargs=(
                    s_csr,
                    lb,
                    ub,
                    tic_indices,
                    s_tic_csc,
                    v_tol,
                    time_limit,
                    milp_threads,
                ),
            ) as pool:
                milp_results = list(
                    pool.imap_unordered(
                        _run_llfva_pool_task, milp_tasks, chunksize=1
                    )
                )

        for idx, sense_sign, val in milp_results:
            if sense_sign > 0:
                out_min[idx] = val
            else:
                out_max[idx] = val

    low = np.minimum(out_min, out_max)
    high = np.maximum(out_min, out_max)
    return low, high


def loopless_fva(
    model: Model,
    v_tol: float = 1e-8,
    loopless: bool = True,
    seed: Optional[int] = None,
    reaction_list: Optional[Sequence[str]] = None,
    processes: int = 1,
    time_limit: Optional[float] = None,
) -> pd.DataFrame:
    """Compute conventional or loopless Flux Variability Analysis ranges.

    Parameters
    ----------
    model : cobra.Model
        The model to analyse. Left unchanged.
    v_tol : float, optional
        Fluxes below ``v_tol`` are snapped to ``0.0`` (default 1e-8).
    loopless : bool, optional
        Whether to enforce Fast-SNP loopless MILP constraints (default True).
    seed : int, optional
        Random seed for Fast-SNP (default None).
    reaction_list : sequence of str, optional
        Subset of reaction identifiers to evaluate (default None, evaluating
        every reaction of the oriented model).
    processes : int, optional
        Number of parallel worker processes for exact MILP solves (default 1).
    time_limit : float, optional
        Per-MILP time limit in seconds (default None).

    Returns
    -------
    pandas.DataFrame
        ``minimum`` and ``maximum`` flux per requested reaction of the oriented
        model.

    """
    v_tol = validate_nonnegative_finite(v_tol, "v_tol")
    if isinstance(processes, bool) or not isinstance(processes, int) or processes < 1:
        raise ThermOptValueError(
            f"processes must be a positive integer, got {processes!r}."
        )
    if time_limit is not None:
        time_limit = validate_positive_finite(time_limit, "time_limit")

    working, _ = prepare(model)
    all_ids = [rxn.id for rxn in working.reactions]
    id_to_pos = {rid: idx for idx, rid in enumerate(all_ids)}

    if reaction_list is None:
        target_ids = all_ids
    else:
        target_ids = list(reaction_list)
        unknown = [rid for rid in target_ids if rid not in id_to_pos]
        if unknown:
            raise ThermOptValueError(
                f"Unknown reaction IDs in reaction_list: {unknown[:5]!r}"
            )

    if not all_ids or not target_ids:
        return pd.DataFrame(
            {"minimum": [], "maximum": []},
            index=pd.Index(target_ids),
            dtype=float,
        )

    if _can_use_direct_gurobi(working):
        target_indices = [id_to_pos[rid] for rid in target_ids]
        fmin, fmax = _gurobi_loopless_fva(
            working,
            target_indices=target_indices,
            v_tol=v_tol,
            loopless=loopless,
            seed=seed,
            processes=processes,
            time_limit=time_limit,
        )
        ordered_min = [float(fmin[id_to_pos[r]]) for r in target_ids]
        ordered_max = [float(fmax[id_to_pos[r]]) for r in target_ids]
        return pd.DataFrame(
            {"minimum": ordered_min, "maximum": ordered_max}, index=target_ids
        )

    s_mat = np.asarray(
        create_stoichiometric_matrix(working, array_type="dense"), dtype=float
    )
    lb = np.array([rxn.lower_bound for rxn in working.reactions], dtype=float)
    ub = np.array([rxn.upper_bound for rxn in working.reactions], dtype=float)
    state = _parse_internal_rxns(
        _ReducedModel(s_mat, lb, ub, all_ids, [], [], working.problem)
    )

    n_int = None
    if loopless and state.int_rxns:
        int_state = _ReducedModel(
            s_mat=state.s_mat[:, state.int_rxns],
            lb=-100.0 * (state.lb[state.int_rxns] < 0.0),
            ub=100.0 * (state.ub[state.int_rxns] > 0.0),
            rxns=[state.rxns[i] for i in state.int_rxns],
            int_rxns=list(range(len(state.int_rxns))),
            exch_rxns=[],
            solver_interface=working.problem,
        )
        raw_n = fast_snp(_to_cobra_model(int_state), v_tol=max(v_tol, 1e-9), seed=seed)
        if raw_n.size and raw_n.shape[1] > 0:
            n_int = _norm_matrix_entries(raw_n)

    pos = {r: idx for idx, r in enumerate(state.rxns)}
    state_targets = [pos[r] for r in target_ids]
    fmin, fmax = _general_fva(
        state, v_tol=v_tol, n_int=n_int, target_indices=state_targets
    )
    ordered_min = [float(fmin[pos[r]]) for r in target_ids]
    ordered_max = [float(fmax[pos[r]]) for r in target_ids]
    return pd.DataFrame(
        {"minimum": ordered_min, "maximum": ordered_max}, index=target_ids
    )


def _compute_internal_snp(
    state: _ReducedModel, v_tol: float, seed: Optional[int]
) -> np.ndarray:
    """Compute Fast-SNP basis on internal reactions of ``state``."""
    if not state.int_rxns:
        return np.zeros((0, 0), dtype=float)
    int_state = _ReducedModel(
        s_mat=state.s_mat[:, state.int_rxns],
        lb=-100.0 * (state.lb[state.int_rxns] < 0.0),
        ub=100.0 * (state.ub[state.int_rxns] > 0.0),
        rxns=[state.rxns[i] for i in state.int_rxns],
        int_rxns=list(range(len(state.int_rxns))),
        exch_rxns=[],
        solver_interface=state.solver_interface,
    )
    return fast_snp(_to_cobra_model(int_state), v_tol=max(v_tol, 1e-9), seed=seed)


def _generate_loopless_flux_seeds(
    state: _ReducedModel,
    loopless: bool,
    n_int: Optional[np.ndarray],
    is_feasible: Callable[[np.ndarray], np.ndarray],
    v_tol: float,
) -> np.ndarray:
    """Generate ``2 * n_rxns`` interior warmup points (``generateLooplessFluxSeeds``).
    """
    n_rxns = len(state.rxns)
    warmup = np.zeros((n_rxns, 2 * n_rxns), dtype=float)
    if n_rxns == 0:
        return warmup

    lp_model, lp_vars = _build_optlang_fva_model(state, n_int=None)
    milp_model, milp_vars = (
        _build_optlang_fva_model(state, n_int=n_int)
        if loopless and n_int is not None and n_int.size > 0
        else (None, None)
    )

    lb_ref = state.lb.copy()
    ub_ref = state.ub.copy()
    alpha = 0.95

    for idx in range(n_rxns):
        span = ub_ref[idx] - lb_ref[idx]

        # 1) Interior maximisation seed (column 2 * idx)
        lp_model.objective.set_linear_coefficients({lp_vars[idx]: 1.0})
        lp_model.objective.direction = "max"
        lp_vars[idx].ub = float(lb_ref[idx] + alpha * span)
        got_max = False
        try:
            lp_model.optimize()
            if lp_model.status in {OPTIMAL, FEASIBLE}:
                vec = np.array([float(v.primal) for v in lp_vars], dtype=float)
                vec[np.abs(vec) < v_tol] = 0.0
                if not loopless or bool(is_feasible(vec)[0]):
                    warmup[:, 2 * idx] = vec
                    got_max = True
        finally:
            lp_vars[idx].ub = float(ub_ref[idx])

        if not got_max and milp_model is not None and milp_vars is not None:
            milp_model.objective.set_linear_coefficients({milp_vars[idx]: 1.0})
            milp_model.objective.direction = "max"
            milp_vars[idx].ub = float(lb_ref[idx] + alpha * span)
            try:
                milp_model.optimize()
                if milp_model.status in {OPTIMAL, FEASIBLE}:
                    vec = np.array(
                        [float(v.primal) for v in milp_vars], dtype=float
                    )
                    vec[np.abs(vec) < v_tol] = 0.0
                    warmup[:, 2 * idx] = vec
            finally:
                milp_vars[idx].ub = float(ub_ref[idx])
                milp_model.objective.set_linear_coefficients(
                    {milp_vars[idx]: 0.0}
                )

        # 2) Interior minimisation seed (column 2 * idx + 1; fixes MATLAB bug
        # that overwrote 2*counter-1 instead of 2*counter)
        lp_model.objective.direction = "min"
        lp_vars[idx].lb = float(lb_ref[idx] + (1.0 - alpha) * span)
        got_min = False
        try:
            lp_model.optimize()
            if lp_model.status in {OPTIMAL, FEASIBLE}:
                vec = np.array([float(v.primal) for v in lp_vars], dtype=float)
                vec[np.abs(vec) < v_tol] = 0.0
                if not loopless or bool(is_feasible(vec)[0]):
                    warmup[:, 2 * idx + 1] = vec
                    got_min = True
        finally:
            lp_vars[idx].lb = float(lb_ref[idx])

        if not got_min and milp_model is not None and milp_vars is not None:
            milp_model.objective.set_linear_coefficients({milp_vars[idx]: 1.0})
            milp_model.objective.direction = "min"
            milp_vars[idx].lb = float(lb_ref[idx] + (1.0 - alpha) * span)
            try:
                milp_model.optimize()
                if milp_model.status in {OPTIMAL, FEASIBLE}:
                    vec = np.array(
                        [float(v.primal) for v in milp_vars], dtype=float
                    )
                    vec[np.abs(vec) < v_tol] = 0.0
                    warmup[:, 2 * idx + 1] = vec
            finally:
                milp_vars[idx].lb = float(lb_ref[idx])
                milp_model.objective.set_linear_coefficients(
                    {milp_vars[idx]: 0.0}
                )

        lp_model.objective.set_linear_coefficients({lp_vars[idx]: 0.0})

    return warmup


def _find_nearest_feasible_point(
    state: _ReducedModel,
    v_infeasible: np.ndarray,
    n_int: np.ndarray,
    warmup_points: np.ndarray,
    is_feasible: Callable[[np.ndarray], np.ndarray],
    v_tol: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Project an infeasible centroid onto the loopless feasible set."""
    n_rxns = len(state.rxns)
    prob = state.solver_interface
    milp, v_vars = _build_optlang_fva_model(state, n_int=n_int)

    # Minimise L1 distance ||v - v_infeasible||_1 (portable across every MILP solver).
    d_vars = [prob.Variable(f"delta_{j}", lb=0.0) for j in range(n_rxns)]
    milp.add(d_vars)
    milp.update()

    pairs = []
    for j in range(n_rxns):
        target = float(v_infeasible[j])
        # d_j >= v_j - target  <=>  d_j - v_j >= -target
        c1 = prob.Constraint(Zero, name=f"np_pos_{j}", lb=-target)
        pairs.append((c1, {d_vars[j]: 1.0, v_vars[j]: -1.0}))
        # d_j >= target - v_j  <=>  d_j + v_j >= target
        c2 = prob.Constraint(Zero, name=f"np_neg_{j}", lb=target)
        pairs.append((c2, {d_vars[j]: 1.0, v_vars[j]: 1.0}))

    milp.add([c for c, _ in pairs])
    milp.update()
    for c, terms in pairs:
        c.set_linear_coefficients(terms)

    milp.objective = prob.Objective(Zero, direction="min")
    milp.objective.set_linear_coefficients({dv: 1.0 for dv in d_vars})
    milp.optimize()

    if milp.status in {OPTIMAL, FEASIBLE}:
        vec = np.array([float(v.primal) for v in v_vars], dtype=float)
        vec[np.abs(vec) < v_tol] = 0.0
        if bool(is_feasible(vec)[0]):
            return vec

    # Fallback: pick a verified loopless warmup seed.
    feas_mask = is_feasible(warmup_points)
    feas_cols = np.flatnonzero(feas_mask)
    if feas_cols.size:
        chosen = int(rng.choice(feas_cols))
        return warmup_points[:, chosen].copy()
    return warmup_points[:, int(rng.integers(0, warmup_points.shape[1]))].copy()


def _ll_achrb(
    state: _ReducedModel,
    centroid: np.ndarray,
    warmup_points: np.ndarray,
    loopless: bool,
    is_feasible: Callable[[np.ndarray], np.ndarray],
    num_samples: int,
    num_discarded: int,
    steps_per_point: int,
    c_weight: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, np.ndarray, int, float]:
    """Run Loopless Artificial Centering Hit-and-Run on a Box (``ll_ACHRB.m``)."""
    t0 = time.perf_counter()
    n_rxns = len(state.rxns)
    points = np.zeros((n_rxns, num_samples), dtype=float)
    if num_samples == 0 or n_rxns == 0:
        return points, 0.0, centroid.copy(), c_weight, 0.0

    null_basis = _nullspace_orthonormal(state.s_mat)
    if null_basis.shape[1] == 0:
        tiled = np.tile(centroid[:, None], (1, num_samples))
        return tiled, time.perf_counter() - t0, centroid.copy(), c_weight, 0.0

    # Check whether warmup_points actually span any non-zero direction.
    diffs = warmup_points - centroid[:, None]
    if float(np.max(np.linalg.norm(diffs, axis=0))) <= U_TOL:
        tiled = np.tile(centroid[:, None], (1, num_samples))
        return tiled, time.perf_counter() - t0, centroid.copy(), c_weight, 0.0

    p_null = null_basis @ null_basis.T
    cur_centroid = centroid.copy()
    prev_point = cur_centroid.copy()
    num_warmups = warmup_points.shape[1]

    counter = 0
    sample_count = 0
    total_count = 0
    rejected_count = 0
    thin = max(1, int(steps_per_point))

    while sample_count < num_samples:
        total_count += 1
        rejection_rate = rejected_count / float(total_count)
        if rejection_rate > 0.9999 and total_count > 100000:
            raise ThermOptError(
                "ll_ACHRB dynamics froze (rejection rate > 99.99% after "
                "100,000 proposals)."
            )

        u = warmup_points[:, int(rng.integers(0, num_warmups))] - cur_centroid
        u_norm = float(np.linalg.norm(u))
        if u_norm <= U_TOL:
            rejected_count += 1
            continue
        u = u / u_norm

        dist_ub = state.ub - prev_point
        dist_lb = prev_point - state.lb
        pos_dir = u > U_TOL
        neg_dir = u < -U_TOL
        if not (np.any(pos_dir) or np.any(neg_dir)):
            rejected_count += 1
            continue

        max_candidates = np.concatenate(
            [dist_ub[pos_dir] / u[pos_dir], -dist_lb[neg_dir] / u[neg_dir]]
        )
        min_candidates = np.concatenate(
            [-dist_lb[pos_dir] / u[pos_dir], dist_ub[neg_dir] / u[neg_dir]]
        )
        max_step = float(np.min(max_candidates))
        min_step = float(np.max(min_candidates))

        if (
            (abs(min_step) < B_TOL and abs(max_step) < B_TOL)
            or (min_step > max_step)
            or (max_step < 0.0)
            or (min_step > 0.0)
        ):
            rejected_count += 1
            continue

        step_dist = float(rng.random()) * (max_step - min_step) + min_step
        next_point = prev_point + step_dist * u
        if state.s_mat.size and float(np.max(np.abs(state.s_mat @ next_point))) > B_TOL:
            next_point = p_null @ next_point
        next_point = _bring_to_boundary(next_point, state.lb, state.ub)

        ok = True if not loopless else bool(is_feasible(next_point)[0])
        if ok:
            counter += 1
            prev_point = next_point
            c_weight += 1
            cur_centroid = (c_weight * cur_centroid + next_point) / float(c_weight + 1)
            if counter > num_discarded and (counter % thin == 0):
                points[:, sample_count] = next_point
                sample_count += 1
        else:
            rejected_count += 1
            while True:
                total_count += 1
                if step_dist > 0.0:
                    max_step = step_dist
                else:
                    min_step = step_dist
                if (
                    (abs(min_step) < B_TOL and abs(max_step) < B_TOL)
                    or (min_step > max_step)
                    or (max_step < 0.0)
                    or (min_step > 0.0)
                ):
                    rejected_count += 1
                    break
                step_dist = float(rng.random()) * (max_step - min_step) + min_step
                next_point = prev_point + step_dist * u
                if (
                    state.s_mat.size
                    and float(np.max(np.abs(state.s_mat @ next_point))) > B_TOL
                ):
                    next_point = p_null @ next_point
                next_point = _bring_to_boundary(next_point, state.lb, state.ub)
                if bool(is_feasible(next_point)[0]):
                    counter += 1
                    prev_point = next_point
                    c_weight += 1
                    cur_centroid = (c_weight * cur_centroid + next_point) / float(
                        c_weight + 1
                    )
                    if counter > num_discarded and (counter % thin == 0):
                        points[:, sample_count] = next_point
                        sample_count += 1
                    break
                rejected_count += 1

    rejection_rate = rejected_count / float(max(1, total_count))
    return points, time.perf_counter() - t0, cur_centroid, c_weight, rejection_rate


def _hit_and_run(
    state: _ReducedModel,
    init_point: np.ndarray,
    loopless: bool,
    is_feasible: Callable[[np.ndarray], np.ndarray],
    num_samples: int,
    num_discarded: int,
    steps_per_point: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float, float]:
    """Run Coordinate-Kernel Hit-and-Run (``HitAndRun.m``)."""
    t0 = time.perf_counter()
    n_rxns = len(state.rxns)
    points = np.zeros((n_rxns, num_samples), dtype=float)
    if num_samples == 0 or n_rxns == 0:
        return points, 0.0, 0.0

    null_basis = _nullspace_orthonormal(state.s_mat)
    f_vars = null_basis.shape[1]
    if f_vars == 0:
        tiled = np.tile(init_point[:, None], (1, num_samples))
        return tiled, time.perf_counter() - t0, 0.0

    prev_point = init_point.copy()
    counter = 0
    sample_count = 0
    total_count = 0
    rejected_count = 0
    thin = max(1, int(steps_per_point))

    while sample_count < num_samples:
        total_count += 1
        rejection_rate = rejected_count / float(total_count)
        if rejection_rate > 0.9999 and total_count > 100000:
            raise ThermOptError(
                "Hit-and-Run dynamics froze (rejection rate > 99.99% after "
                "100,000 proposals)."
            )

        u = null_basis[:, int(rng.integers(0, f_vars))]
        dist_ub = state.ub - prev_point
        dist_lb = prev_point - state.lb
        pos_dir = u > U_TOL
        neg_dir = u < -U_TOL
        if not (np.any(pos_dir) or np.any(neg_dir)):
            rejected_count += 1
            continue

        max_candidates = np.concatenate(
            [dist_ub[pos_dir] / u[pos_dir], -dist_lb[neg_dir] / u[neg_dir]]
        )
        min_candidates = np.concatenate(
            [-dist_lb[pos_dir] / u[pos_dir], dist_ub[neg_dir] / u[neg_dir]]
        )
        max_step = float(np.min(max_candidates))
        min_step = float(np.max(min_candidates))

        if (
            (abs(min_step) < B_TOL and abs(max_step) < B_TOL)
            or (min_step > max_step)
            or (max_step < 0.0)
            or (min_step > 0.0)
        ):
            rejected_count += 1
            continue

        step_dist = float(rng.random()) * (max_step - min_step) + min_step
        next_point = _bring_to_boundary(prev_point + step_dist * u, state.lb, state.ub)
        ok = True if not loopless else bool(is_feasible(next_point)[0])
        if ok:
            counter += 1
            prev_point = next_point
            if counter > num_discarded and (counter % thin == 0):
                points[:, sample_count] = next_point
                sample_count += 1
        else:
            rejected_count += 1

    rejection_rate = rejected_count / float(max(1, total_count))
    return points, time.perf_counter() - t0, rejection_rate


def _adsb(
    state: _ReducedModel,
    chain_points: np.ndarray,
    steps_per_point: int,
    loopless: bool,
    is_feasible: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Run Adaptive Direction Sampling on a Box (``ADSB.m``)."""
    t0 = time.perf_counter()
    points = chain_points.copy()
    n_rxns, n_dim, num_chains = points.shape
    if n_rxns == 0 or num_chains == 0 or n_dim < 3:
        return points, 0.0

    # Guard degenerate zero-spread populations so ADSB never spins forever.
    spreads = [
        float(np.max(np.ptp(points[:, :, ch], axis=1))) for ch in range(num_chains)
    ]
    if max(spreads, default=0.0) <= B_TOL:
        return points, time.perf_counter() - t0

    total_steps = _get_number_steps(max(1, int(steps_per_point)), n_dim, 0.99)
    curr_point = np.zeros((n_rxns, num_chains), dtype=float)
    udir = np.zeros((n_rxns, num_chains), dtype=float)
    next_point = np.zeros((n_rxns, num_chains), dtype=float)
    pos_step = np.zeros(num_chains, dtype=float)
    neg_step = np.zeros(num_chains, dtype=float)
    l_cord = np.zeros(num_chains, dtype=float)
    steps = np.zeros(num_chains, dtype=float)
    chosen_idx = np.zeros(num_chains, dtype=int)

    for _ in range(total_steps):
        flags = np.ones(num_chains, dtype=bool)
        tries = 0
        while np.any(flags):
            tries += 1
            if tries > 10000:
                # Leave stuck chains in place for this step rather than hanging.
                for ix in np.flatnonzero(flags):
                    chosen_idx[ix] = 0
                    curr_point[:, ix] = points[:, 0, ix]
                    udir[:, ix] = 0.0
                    pos_step[ix] = 0.0
                    neg_step[ix] = 0.0
                    l_cord[ix] = 0.0
                break

            for ix in np.flatnonzero(flags):
                i_curr, i_a, i_b = rng.choice(n_dim, size=3, replace=False)
                chosen_idx[ix] = int(i_curr)
                curr_point[:, ix] = points[:, i_curr, ix]
                diff = points[:, i_a, ix] - points[:, i_b, ix]
                d_norm = float(np.linalg.norm(diff))
                if d_norm <= U_TOL:
                    pos_step[ix] = 0.0
                    neg_step[ix] = 0.0
                    continue
                d_unit = diff / d_norm
                udir[:, ix] = d_unit
                pos_dir = d_unit > U_TOL
                neg_dir = d_unit < -U_TOL
                if not (np.any(pos_dir) or np.any(neg_dir)):
                    pos_step[ix] = 0.0
                    neg_step[ix] = 0.0
                    continue
                p_cands = np.concatenate(
                    [
                        (state.ub[pos_dir] - curr_point[pos_dir, ix]) / d_unit[pos_dir],
                        (state.lb[neg_dir] - curr_point[neg_dir, ix]) / d_unit[neg_dir],
                    ]
                )
                n_cands = np.concatenate(
                    [
                        (state.lb[pos_dir] - curr_point[pos_dir, ix]) / d_unit[pos_dir],
                        (state.ub[neg_dir] - curr_point[neg_dir, ix]) / d_unit[neg_dir],
                    ]
                )
                pos_step[ix] = float(np.min(p_cands))
                neg_step[ix] = float(np.max(n_cands))

            active = np.flatnonzero(flags)
            l_cord[active] = pos_step[active] - neg_step[active]
            flags[active] = (
                (l_cord[active] < B_TOL)
                | (pos_step[active] < 0.0)
                | (neg_step[active] > 0.0)
            )

        slice_flags = l_cord >= B_TOL
        next_point[:, ~slice_flags] = curr_point[:, ~slice_flags]

        while np.any(slice_flags):
            active = np.flatnonzero(slice_flags)
            steps[active] = neg_step[active] + l_cord[active] * rng.random(active.size)
            cand = curr_point[:, active] + udir[:, active] * steps[active][None, :]
            cand = _bring_to_boundary(cand, state.lb, state.ub)
            next_point[:, active] = cand
            if not loopless:
                break

            infeasible_local = ~is_feasible(cand)
            still_bad = active[infeasible_local]
            slice_flags[active[~infeasible_local]] = False
            if still_bad.size == 0:
                break

            pos_sign = steps[still_bad] > 0.0
            pos_step[still_bad] = np.where(
                pos_sign, steps[still_bad], pos_step[still_bad]
            )
            neg_step[still_bad] = np.where(
                pos_sign, neg_step[still_bad], steps[still_bad]
            )
            l_cord[still_bad] = pos_step[still_bad] - neg_step[still_bad]
            collapsed = still_bad[l_cord[still_bad] <= B_TOL]
            if collapsed.size:
                next_point[:, collapsed] = curr_point[:, collapsed]
                slice_flags[collapsed] = False

        for ix in range(num_chains):
            points[:, chosen_idx[ix], ix] = next_point[:, ix]

    return points, time.perf_counter() - t0


def loopless_flux_sampler(
    model: Model,
    num_samples: int,
    *,
    algorithm: str = "ADSB",
    loopless: bool = True,
    loopcheck: str = "TOF",
    cycles: Optional[Sequence[Sequence[str]]] = None,
    directions: Optional[Sequence[Sequence[float]]] = None,
    num_discarded: int = 0,
    steps_per_point: int = 100,
    v_tol: float = 1e-8,
    warm_up: bool = True,
    diagnostics: bool = True,
    population_scale: int = 3,
    initial_points: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
) -> LooplessSampleResult:
    """Sample the loopless mass-balanced flux space of a metabolic model.

    A direct port of ``looplessFluxSampler.m`` from ``Protocol_ThermOptCOBRA``,
    defaulting to ADSB with ThermOptFlux (``"TOF"``) vectorised TIC checking.

    Parameters
    ----------
    model : cobra.Model
        The metabolic model to sample. Left unchanged.
    num_samples : int
        Number of flux samples to generate (positive integer).
    algorithm : {"ADSB", "ll_ACHRB", "HR"}, optional
        MCMC sampling algorithm (default ``"ADSB"``).
    loopless : bool, optional
        Whether to enforce loopless thermodynamic constraints (default True).
    loopcheck : {"TOF", "LP", "NINT"}, optional
        Method used to test candidate points for internal loops (default
        ``"TOF"``). When ``"TOF"`` is selected and ``cycles``/``directions``
        are omitted, :func:`thermopt_enum_milp` is called automatically.
    cycles, directions : sequence, optional
        Pre-enumerated TICs and direction vectors from
        :func:`thermopt_enum_milp` (default None).
    num_discarded : int, optional
        Burn-in steps discarded before recording samples in ``"ll_ACHRB"`` and
        ``"HR"`` (default 0).
    steps_per_point : int, optional
        Thinning factor (for ``ll_ACHRB``/``HR``) or expected moves per
        particle (for ``ADSB``, default 100).
    v_tol : float, optional
        Numerical zero-flux tolerance (default 1e-8).
    warm_up : bool, optional
        Whether ADSB adapts its ``ll_ACHRB`` seed warmup until PSRF converges
        (default True).
    diagnostics : bool, optional
        Whether to compute PSRF and summary statistics on the returned samples
        (default True).
    population_scale : int, optional
        ADSB population size multiplier relative to polytope dimension
        (integer >= 1, default 3).
    initial_points : numpy.ndarray, optional
        Pre-computed active-space points ``(n_active_rxns, k)`` to resume ADSB
        from (default None).
    seed : int, optional
        Random seed for full reproducibility (default None).

    Returns
    -------
    LooplessSampleResult
        Sampled loopless flux distributions, active reaction IDs, timing, and
        MCMC diagnostics.

    """
    if (
        isinstance(num_samples, bool)
        or not isinstance(num_samples, (int, np.integer))
        or num_samples <= 0
    ):
        raise ThermOptValueError(
            f"num_samples must be a positive integer, got {num_samples!r}."
        )
    if algorithm not in ALGORITHMS:
        raise ThermOptValueError(
            f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}."
        )
    loopcheck_key = loopcheck.upper()
    if loopcheck_key not in LOOPCHECKS:
        raise ThermOptValueError(
            f"loopcheck must be one of {LOOPCHECKS}, got {loopcheck!r}."
        )
    if population_scale < 1:
        raise ThermOptValueError(
            f"population_scale must be >= 1, got {population_scale!r}."
        )
    v_tol = validate_positive_finite(v_tol, "v_tol")
    validate_nonnegative_finite(num_discarded, "num_discarded")
    validate_positive_finite(steps_per_point, "steps_per_point")

    rng = np.random.default_rng(seed)
    prep_t0 = time.perf_counter()

    oriented, _ = prepare(model)
    if not oriented.reactions:
        return LooplessSampleResult(
            points=np.zeros((0, int(num_samples)), dtype=float),
            rxns=[],
            oriented_model=oriented,
            loopless=False,
            algorithm=algorithm,
            loopcheck=loopcheck_key,
        )

    # Stage I: Model reduction via conventional FVA then loopless FVA.
    s_init = np.asarray(
        create_stoichiometric_matrix(oriented, array_type="dense"), dtype=float
    )
    state = _parse_internal_rxns(
        _ReducedModel(
            s_mat=s_init,
            lb=np.array([r.lower_bound for r in oriented.reactions], dtype=float),
            ub=np.array([r.upper_bound for r in oriented.reactions], dtype=float),
            rxns=[r.id for r in oriented.reactions],
            int_rxns=[],
            exch_rxns=[],
            solver_interface=oriented.problem,
        )
    )

    state.lb, state.ub = _general_fva(state, v_tol=v_tol, n_int=None)
    state = _remove_blocked_sets(state, v_tol=v_tol)

    active_loopless = bool(loopless)
    n_int = np.zeros((len(state.int_rxns), 0), dtype=float)

    if active_loopless and len(state.rxns) > 0:
        raw_n = _compute_internal_snp(state, v_tol=v_tol, seed=seed)
        if raw_n.size and raw_n.shape[1] > 0:
            norm_n = _norm_matrix_entries(raw_n)
            state.lb, state.ub = _general_fva(state, v_tol=v_tol, n_int=norm_n)
            state = _remove_blocked_sets(state, v_tol=v_tol)
            raw_n2 = _compute_internal_snp(state, v_tol=v_tol, seed=seed)
            if raw_n2.size and raw_n2.shape[1] > 0:
                n_int = _norm_matrix_entries(raw_n2)
            else:
                active_loopless = False
        else:
            active_loopless = False

    if len(state.rxns) == 0:
        return LooplessSampleResult(
            points=np.zeros((0, int(num_samples)), dtype=float),
            rxns=[],
            oriented_model=oriented,
            loopless=False,
            algorithm=algorithm,
            loopcheck=loopcheck_key,
            prep_time=time.perf_counter() - prep_t0,
        )

    # Stage II: Build loop-check predicate, warmup seeds, and centroid.
    num_loops = int(n_int.shape[1]) if active_loopless else 0

    if active_loopless:
        if loopcheck_key == "TOF":
            if cycles is None or directions is None:
                cycles, directions, _, _ = thermopt_enum_milp(oriented, seed=seed)
            tmat = tic_matrix(state.rxns, cycles, directions)
            is_feasible: Callable[[np.ndarray], np.ndarray] = (
                lambda pts: loopless_check_tof(
                    pts, tmat, int_indices=state.int_rxns, v_tol=v_tol
                )
            )
        elif loopcheck_key == "LP":
            is_feasible = lambda pts: loopless_check_lp(
                pts,
                n_int,
                int_indices=state.int_rxns,
                solver_interface=state.solver_interface,
                v_tol=v_tol,
            )
        else:  # NINT
            loop_mat = np.sign(n_int)
            is_feasible = lambda pts: loopless_check_nint(
                pts, loop_mat, int_indices=state.int_rxns, v_tol=v_tol
            )
    else:
        is_feasible = lambda pts: np.ones(
            1 if np.ndim(pts) == 1 else pts.shape[1], dtype=bool
        )

    warmup_points = _generate_loopless_flux_seeds(
        state, active_loopless, n_int if active_loopless else None, is_feasible, v_tol
    )
    centroid = np.mean(warmup_points, axis=1)
    centroid[np.abs(centroid) < v_tol] = 0.0

    if active_loopless and not bool(is_feasible(centroid)[0]):
        centroid = _find_nearest_feasible_point(
            state, centroid, n_int, warmup_points, is_feasible, v_tol, rng
        )

    adsb_chains: Optional[np.ndarray] = None
    if algorithm == "ADSB":
        omega_size = int(np.linalg.matrix_rank(warmup_points))
        raw_dim = (
            population_scale * omega_size + 1
            if population_scale == 1
            else population_scale * omega_size
        )
        points_per_chain = max(int(raw_dim), 3)
        num_chains = int(math.ceil(float(num_samples) / float(points_per_chain)))

        if initial_points is None:
            # Scale warmup length cleanly with network dimension while matching
            # MATLAB's adaptive doubling loop.
            n_warmups = max(200, min(20000, 50 * points_per_chain))
            max_points = max(2000, 2000000 if warm_up else n_warmups + 1)
            c_weight = warmup_points.shape[1]
            c_centroid_trace = np.zeros((len(state.rxns), 0), dtype=float)
            prev_points = np.zeros((len(state.rxns), 0), dtype=float)
            running_sum = np.zeros(len(state.rxns), dtype=float)

            while n_warmups < max_points or prev_points.shape[1] < points_per_chain:
                batch_n = max(int(n_warmups), points_per_chain)
                v_pts, _, centroid, c_weight, _ = _ll_achrb(
                    state,
                    centroid,
                    warmup_points,
                    active_loopless,
                    is_feasible,
                    num_samples=batch_n,
                    num_discarded=0,
                    steps_per_point=1,
                    c_weight=c_weight,
                    rng=rng,
                )
                prev_points = (
                    np.hstack([prev_points, v_pts]) if prev_points.size else v_pts
                )
                if not warm_up:
                    break

                csum = running_sum[:, None] + np.cumsum(v_pts, axis=1)
                running_sum = csum[:, -1]
                counts = np.arange(
                    c_centroid_trace.shape[1] + 1,
                    c_centroid_trace.shape[1] + v_pts.shape[1] + 1,
                    dtype=float,
                )
                new_trace = csum / counts[None, :]
                c_centroid_trace = (
                    np.hstack([c_centroid_trace, new_trace])
                    if c_centroid_trace.size
                    else new_trace
                )
                r_fac, _, _, _, _ = psrf(
                    c_centroid_trace.T, compute_autocorr=False
                )
                finite_r = r_fac[np.isfinite(r_fac)]
                if finite_r.size and abs(float(np.median(finite_r)) - 1.0) <= 0.1:
                    break
                if n_warmups >= max_points:
                    break
                n_warmups *= 2

            adsb_chains = np.zeros(
                (len(state.rxns), points_per_chain, num_chains), dtype=float
            )
            pool_size = prev_points.shape[1]
            replace = pool_size < points_per_chain
            for ch in range(num_chains):
                sel = rng.choice(pool_size, size=points_per_chain, replace=replace)
                adsb_chains[:, :, ch] = prev_points[:, sel]
        else:
            prev_pts = np.asarray(initial_points, dtype=float)
            needed = points_per_chain * num_chains - prev_pts.shape[1]
            if needed > 0:
                extra = prev_pts[
                    :,
                    rng.choice(
                        prev_pts.shape[1],
                        size=needed,
                        replace=prev_pts.shape[1] < needed,
                    ),
                ]
                prev_pts = np.hstack([prev_pts, extra])
            adsb_chains = prev_pts[:, : points_per_chain * num_chains].reshape(
                len(state.rxns), points_per_chain, num_chains
            )

    prep_time = time.perf_counter() - prep_t0

    # Stage III: Execute sampler.
    rejection_rate = 0.0
    if algorithm == "ADSB":
        assert adsb_chains is not None
        sampled_3d, sampling_time = _adsb(
            state,
            adsb_chains,
            steps_per_point=int(steps_per_point),
            loopless=active_loopless,
            is_feasible=is_feasible,
            rng=rng,
        )
        flat = sampled_3d.reshape(len(state.rxns), -1)
        final_points = flat[:, : int(num_samples)]
    elif algorithm == "ll_ACHRB":
        final_points, sampling_time, centroid, _, rejection_rate = _ll_achrb(
            state,
            centroid,
            warmup_points,
            active_loopless,
            is_feasible,
            num_samples=int(num_samples),
            num_discarded=int(num_discarded),
            steps_per_point=int(steps_per_point),
            c_weight=warmup_points.shape[1],
            rng=rng,
        )
    else:  # HR
        final_points, sampling_time, rejection_rate = _hit_and_run(
            state,
            centroid,
            active_loopless,
            is_feasible,
            num_samples=int(num_samples),
            num_discarded=int(num_discarded),
            steps_per_point=int(steps_per_point),
            rng=rng,
        )

    result = LooplessSampleResult(
        points=final_points,
        rxns=list(state.rxns),
        oriented_model=oriented,
        loopless=active_loopless,
        algorithm=algorithm,
        loopcheck=loopcheck_key,
        num_active_loops=num_loops,
        prep_time=prep_time,
        sampling_time=sampling_time,
        rejection_rate=rejection_rate,
    )

    # Stage IV: MCMC diagnostics and sample moments.
    if diagnostics and final_points.shape[1] > 0:
        result.mu = np.mean(final_points, axis=1)
        ddof = 1 if final_points.shape[1] > 1 else 0
        result.sigma = np.std(final_points, axis=1, ddof=ddof)
        result.median = np.median(final_points, axis=1)
        result.iqr = np.array(
            [
                float(
                    _matlab_prctile_1d(final_points[i, :], 75.0)
                    - _matlab_prctile_1d(final_points[i, :], 25.0)
                )
                for i in range(final_points.shape[0])
            ],
            dtype=float,
        )
        n_diag_chains = 10
        pts_per_seg = final_points.shape[1] // n_diag_chains
        if pts_per_seg >= 6:
            trimmed = final_points[:, : pts_per_seg * n_diag_chains]
            reshaped = trimmed.reshape(
                final_points.shape[0], pts_per_seg, n_diag_chains
            ).transpose(1, 0, 2)
            r_h, r_i, ne, tau_v, thin_v = psrf(reshaped, compute_autocorr=True)
            result.r_hat = r_h
            result.r_int = r_i
            result.n_eff = ne
            result.tau = tau_v
            result.thin = thin_v

    return result
