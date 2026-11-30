API reference
=============

A flat index of everything the package exports.

Consistency
-----------

.. autofunction:: thermoptcobrapy.thermopt_cc
   :no-index:
.. autofunction:: thermoptcobrapy.thermodynamically_blocked_ids
   :no-index:

Cycle enumeration
-----------------

.. autofunction:: thermoptcobrapy.thermopt_enum_milp
   :no-index:
.. autofunction:: thermoptcobrapy.reaction_order
   :no-index:

Flux correction
---------------

.. autofunction:: thermoptcobrapy.thermopt_flux
   :no-index:
.. autofunction:: thermoptcobrapy.cycling_removed
   :no-index:

Context-specific extraction & LocalGini
---------------------------------------

.. autofunction:: thermoptcobrapy.thermoptics
   :no-index:
.. autofunction:: thermoptcobrapy.gini_reaction_importance
   :no-index:
.. autofunction:: thermoptcobrapy.localgini_core_reactions
   :no-index:
.. autofunction:: thermoptcobrapy.gini_threshold
   :no-index:

Loopless flux sampling & FVA
----------------------------

.. autofunction:: thermoptcobrapy.loopless_flux_sampler
   :no-index:
.. autoclass:: thermoptcobrapy.LooplessSampleResult
   :members:
   :no-index:
.. autofunction:: thermoptcobrapy.loopless_fva
   :no-index:
.. autofunction:: thermoptcobrapy.tic_matrix
   :no-index:
.. autofunction:: thermoptcobrapy.loopless_check_tof
   :no-index:
.. autofunction:: thermoptcobrapy.loopless_check_nint
   :no-index:
.. autofunction:: thermoptcobrapy.loopless_check_lp
   :no-index:
.. autofunction:: thermoptcobrapy.psrf
   :no-index:

Shared machinery
----------------

.. autofunction:: thermoptcobrapy.fast_snp
   :no-index:
.. autofunction:: thermoptcobrapy.cycle_basis
   :no-index:
.. autofunction:: thermoptcobrapy.cycle_reaction_ids
   :no-index:
.. autofunction:: thermoptcobrapy.cycle_submodel
   :no-index:
.. autofunction:: thermoptcobrapy.prepare
   :no-index:
.. autofunction:: thermoptcobrapy.flip_reverse_only
   :no-index:
.. autofunction:: thermoptcobrapy.normalise_bounds
   :no-index:
.. autofunction:: thermoptcobrapy.convert_to_irreversible
   :no-index:
.. autofunction:: thermoptcobrapy.subset_model
   :no-index:
.. autofunction:: thermoptcobrapy.copy_model
   :no-index:

Errors
------

.. autoclass:: thermoptcobrapy.ThermOptError
   :no-index:
.. autoclass:: thermoptcobrapy.ThermOptValueError
   :no-index:
.. autoclass:: thermoptcobrapy.ThermOptSolverError
   :no-index:
.. autoclass:: thermoptcobrapy.ThermOptInfeasibleCoreError
   :no-index:
.. autoclass:: thermoptcobrapy.ThermOptTimeLimitError
   :no-index:
