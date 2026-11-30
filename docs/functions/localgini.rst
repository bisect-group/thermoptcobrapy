LocalGini reaction importance
=============================

Computes context-specific reaction importance scores and core reaction sets
from multi-sample gene-expression matrices using LocalGini thresholding
(port of ``Localgini/GiniReactionImportance.m``).

Usage
-----

.. code-block:: python

   import pandas as pd
   from thermoptcobrapy import (
       gini_reaction_importance,
       localgini_core_reactions,
       thermoptics,
   )

   # expression: DataFrame with gene IDs as index and context names as columns
   importance = gini_reaction_importance(expression, model, method="FASTCORE")

   # Or extract core reaction IDs directly for a context and build a CSM:
   core = localgini_core_reactions(expression, model, context="condition_A")
   csm, blocked_core = thermoptics(model, core=core, tol=1e-4)

Reference
---------

.. autofunction:: thermoptcobrapy.gini_reaction_importance

.. autofunction:: thermoptcobrapy.localgini_core_reactions

.. autofunction:: thermoptcobrapy.gini_threshold
