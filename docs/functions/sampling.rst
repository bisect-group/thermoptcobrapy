Loopless flux sampling
======================

Samples the non-convex loopless mass-balanced flux space of a metabolic model
using Adaptive Direction Sampling on a Box (``ADSB``), ``ll_ACHRB``, or
coordinate-kernel Hit-and-Run (``HR``), with ThermOptFlux (``TOF``) vectorised
loop checking (port of ``looplessFluxSampler`` in ``Protocol_ThermOptCOBRA``).

Usage
-----

.. code-block:: python

   from thermoptcobrapy import loopless_flux_sampler, thermopt_enum_milp

   cycles, directions, _, oriented = thermopt_enum_milp(model)
   result = loopless_flux_sampler(
       oriented,
       num_samples=1000,
       algorithm="ADSB",
       loopcheck="TOF",
       cycles=cycles,
       directions=directions,
       seed=42,
   )
   samples_df = result.to_frame()

Reference
---------

.. autofunction:: thermoptcobrapy.loopless_flux_sampler

.. autoclass:: thermoptcobrapy.LooplessSampleResult
   :members:

.. autofunction:: thermoptcobrapy.loopless_fva

.. autofunction:: thermoptcobrapy.tic_matrix

.. autofunction:: thermoptcobrapy.loopless_check_tof

.. autofunction:: thermoptcobrapy.loopless_check_nint

.. autofunction:: thermoptcobrapy.loopless_check_lp

.. autofunction:: thermoptcobrapy.psrf
