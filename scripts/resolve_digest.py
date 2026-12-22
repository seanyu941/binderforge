#!/usr/bin/env python3
"""Resolve a container image tag to the digest the registry serves right now.

    python scripts/resolve_digest.py python:3.12-slim-bookworm

Used by `bash scripts/containers.sh --digests` when a base image is bumped. It
prints what to paste into containers/images.lock.json and the Dockerfile's FROM
line; it edits nothing, because bumping a base is a decision that belongs in a
commit message.

Standard library only, so it runs on a login node with just the core
environment, and needs no container runtime -- `docker manifest inspect` would
need a daemon and a login.

Docker Hub only (that is where both bases live). Another registry needs its own
token endpoint; add it here rather than hand-copying a digest from a browser.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

# The manifest list first: a multi-architecture tag resolves to an index, and
# the index digest is the one a FROM line should name, so that the same
# reference works on arm64 and amd64.
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])

TIMEOUT = 30


def _get(url: str, headers: dict[str, str]) -> urllib.response.addinfourl:
    return urllib.request.urlopen(  # noqa: S310 - https, fixed hosts below
        urllib.request.Request(url, headers=headers), timeout=TIMEOUT
    )


def split_ref(ref: str) -> tuple[str, str]:
    """'python:3.12-slim' -> ('library/python', '3.12-slim')."""
    if "@" in ref:
        ref = ref.split("@", 1)[0]
    repo, _, tag = ref.partition(":")
    if not tag:
        raise SystemExit(f"{ref}: name a tag, e.g. python:3.12-slim-bookworm")
    if "/" not in repo:
        repo = f"library/{repo}"       # Docker Hub official images
    return repo, tag


def anon_token(repo: str) -> str:
    url = (
        "https://auth.docker.io/token"
        f"?service=registry.docker.io&scope=repository:{repo}:pull"
    )
    with _get(url, {}) as r:
        return json.load(r)["token"]


def resolve(ref: str) -> str:
    repo, tag = split_ref(ref)
    token = anon_token(repo)
    url = f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}"
    try:
        with _get(url, {"Authorization": f"Bearer {token}", "Accept": ACCEPT}) as r:
            digest = r.headers.get("Docker-Content-Digest")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"{ref}: registry returned HTTP {exc.code}") from exc
    if not digest:
        raise SystemExit(f"{ref}: registry sent no Docker-Content-Digest header")
    return digest.strip()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        raise SystemExit(__doc__.strip().splitlines()[2].strip())
    ref = argv[1]
    digest = resolve(ref)
    print(f"  digest:   {digest}")
    print(f"  FROM:     {ref}@{digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
