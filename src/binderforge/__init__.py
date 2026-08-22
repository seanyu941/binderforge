"""binderforge: de novo binder generation, triage, folding and scoring.

Two halves that never import each other:

  design/   ESMFold2/ESMC generation and cheap triage      (needs torch)
  fold/     AF3 MSA, complex folding and scoring           (needs a module)

They meet at one directory of FASTA files inside a run directory, and at one
``target.json`` record. Everything else -- runs, ledgers, schedulers, settings
-- is shared core that imports neither.
"""

__version__ = "0.1.0"
