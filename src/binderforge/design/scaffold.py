"""The ``--scaffold`` flag: plain language in, canonical form recorded.

Design position: accept a **small controlled vocabulary** with friendly
phrasing, not free-form natural language. ``"90aa minibinder"`` and
``"nanobody"`` are pleasant to type and unambiguous to resolve. Free-text
parsing is delightful right up until "like trastuzumab but shorter" resolves
two different ways on two different days and a hit cannot be reproduced.

So every input resolves to a canonical string that is echoed back to the user
and written into ``design.env`` and ``manifest.json``. The plain language is
an input convenience; the canonical form is the record.

Grammar (case-insensitive, word order flexible for the size token)::

    [<size>] <kind> [from <framework>]

    size       90aa | 60-120aa | 90 | 60-120
    kind       minibinder | nanobody | vhh | scfv | antibody | peptide
    framework  trastuzumab | atezolizumab | ocankitug        (scfv only)

Canonical form::

    minibinder:len=90
    minibinder:len=60-120
    vhh:cdr=default
    scfv:framework=trastuzumab
    peptide:len=15

Escape hatches for anything the vocabulary cannot express::

    template=EVQLV###...      an explicit template, # marks designable
    @scaffold.txt             the same, read from a file
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from binderforge import seqio
from binderforge.errors import UserError
from binderforge.seqio import MUTABLE_TOKEN

# --------------------------------------------------------------- frameworks

#: scFv frameworks: VH and VL joined by a (G4S)x4 linker, CDR loops variable.
#: fmt: off
SCFV_FRAMEWORKS: dict[str, tuple[str, dict[str, tuple[int, int]]]] = {
    "trastuzumab": (
        "EVQLVESGGGLVQPGGSLRLSCAAS{hcdr1}YIHWVRQAPGKGLEWVARI{hcdr2}TRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSR{hcdr3}WGQGTLVTVSSGGGSGGGSGGGSGGGSDIQMTQSPSSLSASVGDRVTITC{lcdr1}WYQQKPGKAPKLLIY{lcdr2}GVPSRFSGSRSGTDFTLTISSLQPEDFATYYC{lcdr3}FGQGTKVEIK",
        {"hcdr1": (7, 9), "hcdr2": (5, 6), "hcdr3": (9, 15),
         "lcdr1": (11, 16), "lcdr2": (7, 7), "lcdr3": (9, 9)},
    ),
    "atezolizumab": (
        "EVQLVESGGGLVQPGGSLRLSCAAS{hcdr1}WIHWVRQAPGKGLEWVAWI{hcdr2}TYYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCAR{hcdr3}WGQGTLVTVSSGGGSGGGSGGGSGGGSDIQMTQSPSSLSASVGDRVTITC{lcdr1}WYQQKPGKAPKLLIY{lcdr2}GVPSRFSGSGSGTDFTLTISSLQPEDFATYYC{lcdr3}FGQGTKVEIK",
        {"hcdr1": (7, 9), "hcdr2": (5, 6), "hcdr3": (9, 15),
         "lcdr1": (11, 16), "lcdr2": (7, 7), "lcdr3": (9, 9)},
    ),
    "ocankitug": (
        "QVQLVQSGAEVKKPGSSVKVSCKAS{hcdr1}WMHWVRQAPGQGLEWMGII{hcdr2}TSLNQKFQGRVTITADTSTSTAYMELSSLRSEDTAVYYCAR{hcdr3}WGQGTLVTVSSGGGSGGGSGGGSGGGSDIQMTQSPSSLSASVGDRVTITC{lcdr1}WYQQKPGKAPKLLIY{lcdr2}GVPSRFSGSGSGTDFTLTISSLQPEDFATYYC{lcdr3}FGQGTKVEIK",
        {"hcdr1": (7, 9), "hcdr2": (5, 6), "hcdr3": (8, 14),
         "lcdr1": (11, 16), "lcdr2": (7, 7), "lcdr3": (9, 9)},
    ),
}

#: VHH / nanobody: a single domain, no light chain, no linker. Framework is a
#: humanised consensus (hallmark residues at 42/49/50/52 give the extended
#: CDR3 its solubility without a VL partner). CDR3 runs longer than in a
#: conventional VH, which is where a nanobody's paratope comes from.
VHH_FRAMEWORK = (
    "QVQLVESGGGLVQAGGSLRLSCAAS{hcdr1}MGWFRQAPGKEREFVAAI{hcdr2}TYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAA{hcdr3}WGQGTQVTVSS",
    {"hcdr1": (7, 9), "hcdr2": (6, 8), "hcdr3": (9, 20)},
)
# fmt: on

DEFAULT_LENGTHS: dict[str, tuple[int, int]] = {
    "minibinder": (60, 200),
    "peptide": (10, 25),
}

KIND_ALIASES = {
    "minibinder": "minibinder", "mini": "minibinder", "denovo": "minibinder",
    "de-novo": "minibinder", "binder": "minibinder",
    "nanobody": "vhh", "vhh": "vhh", "sdab": "vhh", "single-domain": "vhh",
    "scfv": "scfv", "antibody": "scfv", "ab": "scfv", "fv": "scfv",
    "peptide": "peptide", "pep": "peptide",
}

_SIZE_RE = re.compile(r"^(\d+)(?:\s*-\s*(\d+))?\s*(?:aa|a\.a\.|residues?)?$", re.I)

MIN_LEN, MAX_LEN = 8, 400


@dataclass(frozen=True)
class Scaffold:
    """A resolved binder scaffold. ``canonical`` is what gets recorded."""
    kind: str
    canonical: str
    template: str
    is_antibody: bool
    length_ranges: dict[str, tuple[int, int]] = field(default_factory=dict)
    framework: str | None = None

    def sample(self, seed: int) -> str:
        """Concrete prompt for one seed. Variable regions resolve here.

        Called on the *login node* at plan time, not on the GPU, so the exact
        prompt for every task lands in the ledger and the run is reproducible.
        """
        if not self.length_ranges:
            return self.template
        rng = random.Random(f"{self.canonical}:{seed}")
        return self.template.format(
            **{k: MUTABLE_TOKEN * rng.randint(lo, hi)
               for k, (lo, hi) in self.length_ranges.items()}
        )

    def describe(self) -> str:
        if self.length_ranges:
            spans = ", ".join(f"{k} {lo}-{hi}" for k, (lo, hi) in self.length_ranges.items())
            return f"{self.canonical}  ({spans})"
        n = self.template.count(MUTABLE_TOKEN)
        return f"{self.canonical}  ({len(self.template)} aa, {n} designable)"


def _parse_size(token: str) -> tuple[int, int] | None:
    m = _SIZE_RE.match(token.strip())
    if not m:
        return None
    lo = int(m.group(1))
    hi = int(m.group(2)) if m.group(2) else lo
    if lo > hi:
        lo, hi = hi, lo
    if not (MIN_LEN <= lo <= hi <= MAX_LEN):
        raise UserError(
            f"length {lo}-{hi} is outside the supported range {MIN_LEN}-{MAX_LEN} aa."
        )
    return lo, hi


def _make_variable(kind: str, template: str, ranges: dict[str, tuple[int, int]],
                   canonical: str, framework: str | None, is_antibody: bool) -> Scaffold:
    return Scaffold(kind=kind, canonical=canonical, template=template,
                    is_antibody=is_antibody, length_ranges=dict(ranges),
                    framework=framework)


def parse(spec: str) -> Scaffold:
    """Resolve a ``--scaffold`` value. Raises ``UserError`` with guidance."""
    if not spec or not spec.strip():
        raise UserError("empty scaffold specification")
    raw = spec.strip()

    # --- escape hatches -------------------------------------------------
    if raw.startswith("@"):
        path = Path(raw[1:])
        if not path.exists():
            raise UserError(f"no scaffold file at {path}")
        return from_template(path.read_text(), name="file")
    if raw.lower().startswith("template="):
        return from_template(raw.split("=", 1)[1], name="template")

    # --- canonical form fed back in (idempotent) ------------------------
    if ":" in raw and " " not in raw:
        return _parse_canonical(raw)

    # --- plain language --------------------------------------------------
    # Glue apart-spaced size expressions back together before tokenising, so
    # "60 - 120 aa" and "60-120aa" are the same input. Done here rather than in
    # the token loop because a range split across three tokens is otherwise
    # indistinguishable from two separate sizes.
    text = raw.lower()
    text = re.sub(r"(\d)\s*-\s*(\d)", r"\1-\2", text)            # 60 - 120 -> 60-120
    text = re.sub(r"(\d)\s+(aa|a\.a\.|residues?)\b", r"\1\2", text)  # 90 aa -> 90aa
    tokens = [t for t in re.split(r"[\s,]+", text) if t]
    if "from" in tokens:
        i = tokens.index("from")
        framework_tokens = tokens[i + 1:]
        tokens = tokens[:i]
    else:
        framework_tokens = []

    size: tuple[int, int] | None = None
    kind: str | None = None
    leftover: list[str] = []
    for t in tokens:
        maybe = None
        try:
            maybe = _parse_size(t)
        except UserError:
            raise
        if maybe:
            if size is not None:
                raise UserError(f"{raw!r}: two sizes given")
            size = maybe
            continue
        k = KIND_ALIASES.get(t)
        if k:
            if kind is not None and kind != k:
                raise UserError(f"{raw!r}: two binder kinds given ({kind} and {k})")
            kind = k
            continue
        leftover.append(t)

    if kind is None:
        raise UserError(
            f"could not read scaffold {raw!r}. Say what kind of binder the intent is: "
            f"{', '.join(sorted(set(KIND_ALIASES.values())))}. "
            "Examples: '90aa minibinder', 'nanobody', 'scfv from trastuzumab'."
        )
    if leftover:
        raise UserError(
            f"{raw!r}: did not understand {' '.join(leftover)!r}. Supported form is "
            "'[size] <kind> [from <framework>]', e.g. '90aa minibinder'."
        )

    framework = framework_tokens[0] if framework_tokens else None
    return build(kind, size=size, framework=framework)


def build(kind: str, *, size: tuple[int, int] | None = None,
          framework: str | None = None) -> Scaffold:
    """Construct a scaffold from already-parsed pieces."""
    kind = KIND_ALIASES.get(kind.lower(), kind.lower())

    if kind in ("minibinder", "peptide"):
        if framework:
            raise UserError(f"a {kind} has no framework; drop 'from {framework}'.")
        lo, hi = size or DEFAULT_LENGTHS[kind]
        canonical = f"{kind}:len={lo}" if lo == hi else f"{kind}:len={lo}-{hi}"
        return _make_variable(kind, "{seq}", {"seq": (lo, hi)}, canonical, None, False)

    if kind == "vhh":
        if framework:
            raise UserError(
                "custom VHH frameworks are not built in. Use "
                "'template=<sequence with #>' to supply your own."
            )
        tmpl, ranges = VHH_FRAMEWORK
        if size:
            ranges = dict(ranges)
            ranges["hcdr3"] = size  # sizing a nanobody means sizing its CDR3
            canonical = f"vhh:cdr3={size[0]}-{size[1]}"
        else:
            canonical = "vhh:cdr=default"
        return _make_variable("vhh", tmpl, ranges, canonical, None, True)

    if kind == "scfv":
        name = (framework or "trastuzumab").lower()
        if name not in SCFV_FRAMEWORKS:
            raise UserError(
                f"unknown scFv framework {name!r}. Available: "
                f"{', '.join(sorted(SCFV_FRAMEWORKS))}."
            )
        tmpl, ranges = SCFV_FRAMEWORKS[name]
        if size:
            ranges = dict(ranges)
            ranges["hcdr3"] = size
            canonical = f"scfv:framework={name},cdr3={size[0]}-{size[1]}"
        else:
            canonical = f"scfv:framework={name}"
        return _make_variable("scfv", tmpl, ranges, canonical, name, True)

    raise UserError(
        f"unknown binder kind {kind!r}. Choose from "
        f"{', '.join(sorted(set(KIND_ALIASES.values())))}."
    )


def from_template(text: str, *, name: str = "template",
                  is_antibody: bool | None = None) -> Scaffold:
    """An explicit template: canonical residues plus ``#`` at design positions."""
    tmpl = seqio.validate_template(text, label=name)
    if is_antibody is None:
        is_antibody = looks_like_antibody(tmpl)
    return Scaffold(
        kind="custom",
        canonical=f"custom:sha={_short_hash(tmpl)}",
        template=tmpl, is_antibody=is_antibody,
    )


_MOTIFS = ("WGQGT", "FGQGTK", "WGKGT", "FGGGTK", "QVQLV", "EVQLV", "DIQMTQ")


def looks_like_antibody(template: str) -> bool:
    """Two or more framework motifs. Only a fallback -- prefer being told."""
    fixed = template.replace(MUTABLE_TOKEN, "")
    return sum(m in fixed for m in _MOTIFS) >= 2


def _short_hash(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _parse_canonical(canonical: str) -> Scaffold:
    kind, _, rest = canonical.partition(":")
    kind = KIND_ALIASES.get(kind.lower(), kind.lower())
    params = dict(
        (k.strip(), v.strip())
        for k, _, v in (p.partition("=") for p in rest.split(",") if p)
    )
    if kind in ("minibinder", "peptide"):
        length = _parse_size(params["len"]) if params.get("len") else None
        return build(kind, size=length)
    if kind == "vhh":
        size = _parse_size(params["cdr3"]) if "cdr3" in params else None
        return build("vhh", size=size)
    if kind == "scfv":
        size = _parse_size(params["cdr3"]) if "cdr3" in params else None
        return build("scfv", size=size, framework=params.get("framework"))
    raise UserError(f"cannot re-read canonical scaffold {canonical!r}")


def vocabulary() -> dict[str, list[str]]:
    return {
        "kinds": sorted(set(KIND_ALIASES.values())),
        "aliases": sorted(KIND_ALIASES),
        "scfv_frameworks": sorted(SCFV_FRAMEWORKS),
    }
