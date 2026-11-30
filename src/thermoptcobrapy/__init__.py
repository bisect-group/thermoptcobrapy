"""ThermOpt for cobrapy.

A Python replica of the ``Protocol_ThermOptCOBRA`` MATLAB suite built on
cobrapy:

1. :func:`thermopt_cc` detects stoichiometrically and thermodynamically
   blocked reactions (and, with ``get_direction=True``, the thermodynamically
   feasible flux direction of every reaction).
2. :func:`thermopt_enum_milp` enumerates all thermodynamically infeasible
   cycles (TICs) of a model and the relative flux coefficients of their
   reactions.
3. :func:`thermopt_flux` removes active TIC loops from single flux
   distributions or flux sample tables.
4. :func:`thermoptics` constructs thermodynamically consistent
   context-specific models (CSMs).
5. :func:`gini_reaction_importance` and :func:`localgini_core_reactions`
   compute LocalGini reaction importance and core reaction sets from
   transcriptomics across contexts.
6. :func:`loopless_flux_sampler` samples the non-convex loopless flux space
   via ADSB-ThermOptFlux, ll-ACHRB, or Hit-and-Run, with Brooks-Gelman PSRF
   diagnostics and :func:`loopless_fva`.

References
----------
- Pavan Kumar S. and Nirav Pravinbhai Bhatt (2025). ThermOptCobra:
  Thermodynamically optimal construction and analysis of metabolic networks
  for reliable phenotype predictions. *iScience* 28(8), 113005.
  https://doi.org/10.1016/j.isci.2025.113005
- Pavan Kumar S. and Nirav Pravinbhai Bhatt (2026). Protocol for
  thermodynamically optimal construction and analysis of metabolic networks
  using ThermOptCOBRA. *STAR Protocols*.
"""

from ._copy import copy_model
from ._irreversible import convert_to_irreversible
from ._nullspace import fast_snp
from ._orientation import flip_reverse_only, normalise_bounds, prepare
from ._subset import subset_model
from ._tic import cycle_basis, cycle_reaction_ids, cycle_submodel
from .consistency import (
    BLOCKED,
    FORWARD,
    REVERSE,
    REVERSIBLE,
    UNBLOCKED,
    thermodynamically_blocked_ids,
    thermopt_cc,
)
from .context import thermoptics
from .enumeration import reaction_order, thermopt_enum_milp
from .exceptions import (
    ThermOptError,
    ThermOptInfeasibleCoreError,
    ThermOptSolverError,
    ThermOptTimeLimitError,
    ThermOptValueError,
)
from .flux import cycling_removed, thermopt_flux
from .localgini import (
    METHODS as LOCALGINI_METHODS,
    gini_reaction_importance,
    gini_threshold,
    localgini_core_reactions,
)
from .sampling import (
    ALGORITHMS as SAMPLING_ALGORITHMS,
    LOOPCHECKS as SAMPLING_LOOPCHECKS,
    LooplessSampleResult,
    loopless_check_lp,
    loopless_check_nint,
    loopless_check_tof,
    loopless_flux_sampler,
    loopless_fva,
    psrf,
    tic_matrix,
)

__version__ = "0.2.0"

__all__ = (
    # Consistency.
    "thermopt_cc",
    "thermodynamically_blocked_ids",
    "BLOCKED",
    "UNBLOCKED",
    "FORWARD",
    "REVERSE",
    "REVERSIBLE",
    # Cycle enumeration.
    "thermopt_enum_milp",
    "reaction_order",
    # Flux correction.
    "thermopt_flux",
    "cycling_removed",
    # Context-specific extraction & LocalGini omics preprocessing.
    "thermoptics",
    "gini_reaction_importance",
    "localgini_core_reactions",
    "gini_threshold",
    "LOCALGINI_METHODS",
    # Loopless flux sampling & FVA.
    "loopless_flux_sampler",
    "LooplessSampleResult",
    "loopless_fva",
    "tic_matrix",
    "loopless_check_tof",
    "loopless_check_nint",
    "loopless_check_lp",
    "psrf",
    "SAMPLING_ALGORITHMS",
    "SAMPLING_LOOPCHECKS",
    # Shared machinery, useful on its own.
    "fast_snp",
    "cycle_basis",
    "cycle_reaction_ids",
    "cycle_submodel",
    "prepare",
    "flip_reverse_only",
    "normalise_bounds",
    "convert_to_irreversible",
    "subset_model",
    "copy_model",
    # Errors.
    "ThermOptError",
    "ThermOptValueError",
    "ThermOptSolverError",
    "ThermOptInfeasibleCoreError",
    "ThermOptTimeLimitError",
)
