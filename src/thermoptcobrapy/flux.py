"""Detecting and removing loops from a flux distribution, ThermOptFlux.

A flux distribution from FBA or from flux sampling satisfies the mass
balance, but may carry any amount of flux through a thermodynamically
infeasible cycle (TIC), because nothing in the problem penalises it. Given
the TICs of the model, this removes active TIC loops without reversing any
reaction.

A TIC is only subtracted when the distribution runs *every* one of its
reactions in the TIC's own direction. The amount removed is set by
``min_i (|v_i| / |d_i|)``, so the bottleneck reaction lands cleanly on zero
and no reaction is pushed through zero into the opposite direction (even when
cycle stoichiometries are not 1:1).
"""

from logging import getLogger
from typing import Dict, Mapping, Sequence, Tuple, Union

import numpy as np

from .exceptions import ThermOptValueError

logger = getLogger(__name__)

FluxLike = Union[Mapping[str, float], "object"]

#: Relative tolerance below which IEEE-754 subtraction residue snaps to 0.0.
CANCEL_REL_TOL = 1e-12


def _as_dict(fluxes: FluxLike) -> Dict[str, float]:
    """Return a plain dict of fluxes from a mapping or a pandas Series."""
    if hasattr(fluxes, "to_dict") and not hasattr(fluxes, "columns"):
        return {k: float(v) for k, v in fluxes.to_dict().items()}
    return {k: float(v) for k, v in dict(fluxes).items()}


def _validate_cycles_and_directions(
    cycles: Sequence[Sequence[str]],
    directions: Sequence[Sequence[float]],
) -> Sequence[Tuple[Tuple[str, ...], Tuple[float, ...]]]:
    """Validate and pair ``cycles`` with ``directions``."""
    if len(cycles) != len(directions):
        raise ThermOptValueError(
            f"received {len(cycles)} cycle(s) for {len(directions)} direction "
            "vector(s); they have to correspond element for element"
        )
    paired = []
    for cycle, direction in zip(cycles, directions):
        cyc = tuple(cycle)
        dir_vec = tuple(float(d) for d in direction)
        if len(cyc) != len(dir_vec):
            raise ThermOptValueError(
                f"cycle of {len(cyc)} reactions carries {len(dir_vec)} "
                "coefficients; they have to correspond element for element"
            )
        if any(d == 0.0 or not np.isfinite(d) for d in dir_vec):
            raise ThermOptValueError(
                "cycle direction coefficients must be finite and non-zero"
            )
        if cyc:
            paired.append((cyc, dir_vec))
    return paired


def _thermopt_flux_dataframe(
    frame,
    paired: Sequence[Tuple[Tuple[str, ...], Tuple[float, ...]]],
):
    """Vectorised loop removal over a ``samples x reactions`` DataFrame."""
    out = frame.copy()
    col_index = {col: idx for idx, col in enumerate(out.columns)}
    values = out.to_numpy(dtype=float, copy=True)

    for cyc, dir_vec in paired:
        if any(rxn_id not in col_index for rxn_id in cyc):
            continue
        cols = np.array([col_index[rxn_id] for rxn_id in cyc], dtype=int)
        d = np.asarray(dir_vec, dtype=float)
        sub = values[:, cols]
        same_sign = np.all(
            ((sub > 0.0) & (d > 0.0)) | ((sub < 0.0) & (d < 0.0)), axis=1
        )
        if not np.any(same_sign):
            continue
        active_sub = sub[same_sign]
        ratios = np.abs(active_sub) / np.abs(d)[None, :]
        bottleneck = np.argmin(ratios, axis=1)
        scales = ratios[np.arange(active_sub.shape[0]), bottleneck]
        updated = active_sub - scales[:, None] * d[None, :]
        # Snap exact cancellation & floating-point dust to 0.0.
        updated[np.arange(updated.shape[0]), bottleneck] = 0.0
        dust = np.abs(updated) <= CANCEL_REL_TOL * np.abs(active_sub)
        updated[dust] = 0.0
        values[np.ix_(np.flatnonzero(same_sign), cols)] = updated

    out.iloc[:, :] = values
    return out


def thermopt_flux(
    fluxes: FluxLike,
    cycles: Sequence[Sequence[str]],
    directions: Sequence[Sequence[float]],
):
    """Return the flux distribution (or sample table) with TIC loops removed.

    Parameters
    ----------
    fluxes : mapping of {str: float}, pandas.Series, or pandas.DataFrame
         Either a single flux distribution (mapping or ``Series``) or a
        ``samples x reactions`` ``DataFrame`` from flux sampling.
    cycles : sequence of sequence of str
        The TICs, each a list of reaction identifiers from
        :func:`~thermoptcobrapy.enumeration.thermopt_enum_milp`.
    directions : sequence of sequence of float
        The relative flux coefficient of each reaction in the matching TIC,
        element for element with ``cycles``.

    Returns
    -------
    dict of {str: float} or pandas.DataFrame
        A new distribution (``dict`` for single flux input, ``DataFrame`` for
        ``DataFrame`` input). The input is not modified.

    """
    paired = _validate_cycles_and_directions(cycles, directions)

    if hasattr(fluxes, "columns") and hasattr(fluxes, "iloc"):
        return _thermopt_flux_dataframe(fluxes, paired)

    corrected = _as_dict(fluxes)

    for cycle, direction in paired:
        if any(rxn_id not in corrected for rxn_id in cycle):
            logger.debug("skipping a cycle whose reactions are not all present")
            continue

        present = [corrected[rxn_id] for rxn_id in cycle]
        running = sum(
            1
            for value, coefficient in zip(present, direction)
            if (value > 0.0 and coefficient > 0.0)
            or (value < 0.0 and coefficient < 0.0)
        )
        if running != len(cycle):
            continue

        # Scale by min_i (|v_i| / |d_i|) so the bottleneck reaction lands on
        # zero and no reaction with |d_j| > |d_i| is pushed past zero.
        smallest = min(
            range(len(cycle)),
            key=lambda i: abs(present[i]) / abs(direction[i]),
        )
        scale = abs(present[smallest]) / abs(direction[smallest])
        for idx, (rxn_id, coefficient) in enumerate(zip(cycle, direction)):
            if idx == smallest:
                corrected[rxn_id] = 0.0
            else:
                old_val = corrected[rxn_id]
                new_val = old_val - coefficient * scale
                if abs(new_val) <= CANCEL_REL_TOL * abs(old_val):
                    new_val = 0.0
                corrected[rxn_id] = new_val

    return corrected


def cycling_removed(before: FluxLike, after: FluxLike):
    """Return how much flux each reaction lost to loop removal.

    Parameters
    ----------
    before : mapping of {str: float}, pandas.Series, or pandas.DataFrame
        The distribution (or sample table) before correction.
    after : mapping of {str: float}, pandas.Series, or pandas.DataFrame
        The distribution (or sample table) after correction.

    Returns
    -------
    dict of {str: float} or pandas.DataFrame
        For single-distribution inputs, the difference per reaction for
        reactions that changed; for ``DataFrame`` inputs, ``before - after``
        restricted to columns that changed.

    """
    if hasattr(before, "columns") and hasattr(after, "columns"):
        diff = before - after
        changed = [col for col in diff.columns if (diff[col].abs() > 0.0).any()]
        return diff[changed]

    original = _as_dict(before)
    updated = _as_dict(after)
    return {
        rxn_id: original[rxn_id] - updated[rxn_id]
        for rxn_id in original
        if abs(original[rxn_id] - updated.get(rxn_id, 0.0)) > 0.0
    }
