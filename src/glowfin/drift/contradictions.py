"""Documentation pages that contradict each other (no LLM).

The value checks compare the docs with the code. A value the code can't settle, such as the limit
of a hosted service, is wrong on at least one page when two pages state it differently, and a
reader can't tell which. Two pages are compared only when they plainly mean the same setting,
since a wrong report costs more than a missed one:

* settings whose default the code gives are left to :mod:`glowfin.drift.values`;
* flags are left out, since two subcommands may share one, and so are one-word names (`timeout`,
  `PORT`) and dotted paths, which many parts of a project have;
* a name several places in the code define may stand for several settings;
* a name no code file defines, unless it is an environment variable of three words or more, is
  compared only when the pages that give it lie in one line of folders: `docs/router/` and
  `docs/worker/` may each have their own;
* pages in a release's folder (`v1.21-docs/`) are left out;
* a page that gives several values for a name, or a third value on another page, says that the
  name stands for several things.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath

from glowfin.drift.docset import Tree
from glowfin.drift.values import (
    ValueClaim,
    ValueIndex,
    ValueVerdict,
    agree,
    code_texts,
    is_specific,
    is_unset,
    norm,
)

_WORD = r"[A-Za-z_][\w-]*"
# Where a file defines a name or reads it by name: `name:`, `name =`, Go's `Name string`, "name".
_DEFINED_RE = re.compile(
    rf"""^[ \t]*(?:[a-z]+[ \t]+){{0,3}}(?P<bound>{_WORD})\??[ \t]*(?::|=(?!=))"""
    rf"""|^[ \t]+(?P<field>[A-Z]\w*)[ \t]+[\w.*\[\]]+[ \t]*(?:`|$)"""
    rf"""|["'`:](?P<quoted>{_WORD})["'`,]""",
    re.M,
)
_RELEASE_RE = re.compile(r"(^|/)v?\d+\.\d+[^/]*/")


@dataclass(frozen=True)
class Contradiction:
    claim: ValueClaim  # on the page that fewer pages agree with
    other: ValueClaim


def find_contradictions(
    claims: list[ValueClaim],
    verdicts: list[ValueVerdict],
    index: ValueIndex,
    root: Path,
    tree: Tree,
) -> list[Contradiction]:
    """The settings two pages give different values for, when no verdict settles the value."""
    settled = {norm(verdict.claim.name) for verdict in verdicts}
    groups: dict[tuple[str, str], list[ValueClaim]] = defaultdict(list)
    for claim in claims:
        name = norm(claim.name)
        if name in settled or len(index.by_name.get(name, ())) > 1 or not _one_setting(claim):
            continue
        if _RELEASE_RE.search(claim.statement.doc_file):
            continue
        project = index.project_of(claim.statement.doc_file)
        groups[(project, claim.key.lower())].append(claim)
    found = [(pair, group) for group in groups.values() if (pair := _two_sides(group))]
    if not found:
        return []
    files = _defining_files({norm(pair.claim.name) for pair, _ in found}, root, tree)
    return [
        pair
        for pair, group in found
        if (count := files[norm(pair.claim.name)]) == 1
        or (not count and (_long_env(pair.claim) or _in_one_line(group)))
    ]


def _one_setting(claim: ValueClaim) -> bool:
    """Whether the name alone is likely to stand for one setting in the whole project."""
    if claim.form == "url" or claim.kind in {"flag", "path"}:
        return False
    return "_" in claim.name if claim.kind == "env" else is_specific(claim)


def _long_env(claim: ValueClaim) -> bool:
    """``OAUTH_MAX_SESSIONS``, not ``LOG_LEVEL``, which each service has."""
    return claim.kind == "env" and claim.name.strip("_").count("_") >= 2


def _two_sides(claims: list[ValueClaim]) -> Contradiction | None:
    """The two claims to show when the pages split into exactly two camps."""
    pages: dict[str, list[ValueClaim]] = defaultdict(list)
    for claim in claims:
        pages[claim.statement.doc_file].append(claim)
    camps: list[list[ValueClaim]] = []
    for first, *rest in pages.values():
        if is_unset(first.value) or not all(agree(first.value, c.value) for c in rest):
            return None
        camp = next((c for c in camps if agree(c[0].value, first.value)), None)
        if camp is None:
            camps.append([first])
        else:
            camp.append(first)
    if len(camps) != 2:
        return None
    one, two = camps
    return Contradiction(one[0], two[0]) if len(one) < len(two) else Contradiction(two[0], one[0])


def _defining_files(names: set[str], root: Path, tree: Tree) -> dict[str, int]:
    """How many code files define each name, or read it by name."""
    count = dict.fromkeys(names, 0)
    for _, text in code_texts(root, tree):
        defined = {norm(m[m.lastgroup or 0]) for m in _DEFINED_RE.finditer(text)}
        for name in names & defined:
            count[name] += 1
    return count


def _in_one_line(claims: list[ValueClaim]) -> bool:
    """Whether each page's folder holds, or is inside, every other page's folder."""
    folders = {PurePosixPath(c.statement.doc_file).parent for c in claims}
    ordered = sorted(folders, key=lambda folder: len(folder.parts))
    return all(b.is_relative_to(a) for a, b in pairwise(ordered))
