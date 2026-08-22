"""Target resolution: PDB id, FASTA, raw sequence, or alias -> one Target."""

from binderforge.targets.resolver import Target, resolve, resolve_many

__all__ = ["Target", "resolve", "resolve_many"]
