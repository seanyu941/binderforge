"""Adapter between the ESMFold2 design engine and the binderforge worker.

``design/esmfold2.py`` ships with binderforge -- it is the vendored reference
implementation, used under the MIT licence. Nothing needs copying in. This
file translates between its shape and the worker's; if you replace it with
your own optimisation loop, see docs/porting.md for the interface it must
present.

What it reconciles:

* Your ``ESMFold2Design.design()`` takes ``target_name``/``binder_name`` and
  returns ``(sequences, trajectory, critic_results)`` -- a tuple with one
  entry per (design x critic) pair, plus ``complex`` objects and ``logits``
  tensors.
* The worker wants one dict per *design*, with its critics nested, no tensors,
  and structures as text in whichever format the engine can serialise -- mmCIF
  for preference, PDB if that is all it has.

Regrouping happens here, on the GPU node, so the large objects are converted
once and never travel further.

Module-scope ``import torch`` is permitted only in
``src/binderforge/design/esmfold2.py``; imports inside functions are
unrestricted.
This module touches torch only inside functions, so importing it on a login
node is safe.
"""

from __future__ import annotations

from typing import Any


class DesignEngineNotInstalled(ImportError):
    """Raised with instructions rather than a bare ModuleNotFoundError."""
class DesignEngine:
    """Wraps ``esmfold2.ESMFold2Design`` behind the worker's interface."""
    def __init__(self, *, steps: int = 150, learning_rate: float = 0.1,
                 compile_model: bool = False, use_scaling_critics: bool = True,
                 epitope_contact_distance: float = 12.0):
        self.steps = steps
        self.learning_rate = learning_rate
        self.compile_model = compile_model
        self.use_scaling_critics = use_scaling_critics
        self.epitope_contact_distance = epitope_contact_distance
        self._impl = None

    # ------------------------------------------------------------------ load
    def load(self) -> DesignEngine:
        try:
            from binderforge.design import esmfold2
        except ImportError as e:
            raise DesignEngineNotInstalled(
                "binderforge/design/esmfold2.py is missing.\n\n"
                "That file is the vendored design engine and normally ships with "
                "binderforge, so a checkout missing it is either incomplete or "
                "predates the vendoring.\n\n"
                "  git checkout -- src/binderforge/design/esmfold2.py\n\n"
                "If you are supplying your own optimisation loop instead, see "
                "docs/porting.md for the interface and the required patches "
                "(the autocast wrapper is the one without which the run dies in "
                "confidence_head)."
            ) from e

        # These were module-level constants in the original file. Setting them
        # here keeps your code unedited while still honouring design.env.
        for name, value in (
            ("STEPS", self.steps),
            ("LEARNING_RATE", self.learning_rate),
            ("COMPILE", self.compile_model),
        ):
            if hasattr(esmfold2, name):
                setattr(esmfold2, name, value)

        # Before any model runs: if xformers is installed but its CUDA
        # operators cannot dispatch on this torch, route attention through
        # torch SDPA. ESMC calls memory_efficient_attention unconditionally, so
        # leaving it would raise mid-design after minutes of model loading.
        from binderforge.design.attention import ensure_attention_backend

        ensure_attention_backend(log=lambda m: print(m, flush=True))

        self._impl = esmfold2.ESMFold2Design()
        self._impl.load(self.use_scaling_critics)
        self._report_backend(esmfold2)
        return self

    @staticmethod
    def _report_backend(mod) -> None:
        """Print the resolved kernel backend and the ABI it is running on.

        Worth seeing every run, because it is otherwise a silent choice with
        large consequences:

        * ``TRITON_KERNELS_AVAILABLE`` False means the pure-PyTorch
          fallback -- the path where the autocast dtype bug lives (BINDERFORGE
          PATCH 3 in esmfold2.py). In esm 3.5.1 those kernels ship inside the
          package and their import is guarded by ``torch.cuda.is_available()``,
          so this is False on a login node BY DESIGN and should be True in a
          GPU job. False in a GPU job means the kernels failed to import, which
          is worth reading the rest of the log for.
        * The cuequivariance backend is gone: esm 3.5.1 dropped the dependency
          and the design script no longer selects it. Older environments may
          still have ``CUE_AVAILABLE``, which is why the flags are reported by
          whatever the module actually defines rather than a fixed list.
        * A flash-attn or transformer-engine built against a different torch
          imports cleanly on the login node and dies here. Reporting the torch
          version next to the backend makes that diagnosable from one log line.
        """
        try:
            import torch

            print(f"[engine] torch={torch.__version__}", flush=True)
        except ImportError:
            # Reporting is diagnostics, never a hard dependency: it must not be
            # the reason a load fails, and the tests exercise this path with a
            # stub module and no torch present.
            pass
        for flag in ("TRITON_KERNELS_AVAILABLE", "CUE_AVAILABLE"):
            if hasattr(mod, flag):
                print(f"[engine] {flag}={getattr(mod, flag)}", flush=True)
        for name in ("flash_attn", "transformer_engine"):
            try:
                __import__(name)
                print(f"[engine] {name}=ok", flush=True)
            except ImportError as e:
                print(f"[engine] {name}=unavailable ({str(e)[:80]})", flush=True)
        # Both of these have pure-PyTorch fallbacks inside ESMC and only cost
        # speed; they are reported so a slow run is explicable, not alarming.

    # ---------------------------------------------------------------- design
    def design(self, *, target_sequence: str, binder_prompt: str, is_antibody: bool,
               seed: int, batch_size: int,
               hotspots: list[str] | None = None) -> list[dict]:
        if self._impl is None:
            raise RuntimeError("call load() before design()")

        sequences, _trajectory, critic_results = self._impl.design(
            # Names are for provenance only; binderforge tracks identity by
            # candidate id, so anything stable will do.
            target_name="target",
            binder_name="binder",
            target_sequence=target_sequence,
            binder_sequence=binder_prompt,
            is_antibody=is_antibody,
            seed=seed,
            batch_size=batch_size,
            target_hotspot_ids=hotspots,
            epitope_contact_distance=self.epitope_contact_distance,
        )
        return regroup(sequences, critic_results, target_sequence)


def regroup(sequences: list[str], critic_results: list[dict],
            target_sequence: str) -> list[dict]:
    """(design x critic) rows -> one dict per design, critics nested.

    Kept module-level and torch-free so it can be tested without a GPU.
    """
    designs: list[dict] = []
    for _index, full in enumerate(sequences):
        designs.append({
            "binder_sequence": full.split("|")[-1],
            "designed_sequence": full,
            "target_sequence": target_sequence,
            "structure": None,
            "structure_format": None,
            "critics": [],
        })

    for row in critic_results:
        idx = int(row.get("batch_idx", 0))
        if not 0 <= idx < len(designs):
            continue
        design = designs[idx]

        # Structures: convert once here, then drop the object. A ProteinComplex
        # pickled back to the caller would be tens of MB per design.
        complex_obj = row.get("complex")
        if complex_obj is not None and design["structure"] is None:
            text, fmt = _serialise(complex_obj)
            design["structure"], design["structure_format"] = text, fmt

        critic = {
            k: v for k, v in row.items()
            # logits and complex are large and not tabular; batch_idx and
            # designed_sequence are already on the parent.
            if k not in ("logits", "complex", "batch_idx", "designed_sequence")
        }
        design["critics"].append(critic)

    return designs


#: Serialisers to try, best format first, as ``(attribute, format)``.
#:
#: mmCIF before PDB because mmCIF is what the rest of the run is already in:
#: AlphaFold 3 writes its models as mmCIF, so a design stage emitting PDB
#: leaves one run carrying two formats and the reader converting one of them.
#: PDB is also not a format a prediction should be pinned to -- its ATOM
#: records are fixed-column, which caps a file at 99,999 atoms and chain ids
#: at one character, and the wwPDB has treated it as legacy since 2014.
#:
#: Probed by attribute rather than assumed, because which of these exists
#: depends on the installed ``esm`` version, and the engine may not be esm at
#: all. Whatever is found is *reported* as ``structure_format`` rather than
#: inferred downstream, so a run says which format it actually wrote.
_SERIALISERS = (("to_mmcif_string", "mmcif"), ("to_pdb_string", "pdb"),
                ("to_pdb", "pdb"))


def _serialise(complex_obj: Any) -> tuple[str | None, str | None]:
    """The best serialisation this object offers, and what format it is."""
    for attr, fmt in _SERIALISERS:
        fn = getattr(complex_obj, attr, None)
        if not callable(fn):
            continue
        try:
            text = fn()
        except Exception:
            continue
        if text:
            return text, fmt
    return None, None
