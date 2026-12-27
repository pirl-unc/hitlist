"""Pair observations without depending on scan order or crossing evidence boundaries."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable, Iterator
from typing import TypeVar

_K = TypeVar("_K", bound=Hashable)


def unique_members(entries: Iterable[tuple[_K, int]]) -> dict[_K, int]:
    """Return only keys that identify exactly one observation. Never pick the first tie."""
    index: dict[_K, int] = {}
    ambiguous: set[_K] = set()
    for key, i in entries:
        if key in index:
            ambiguous.add(key)
        else:
            index[key] = i
    if ambiguous:
        warnings.warn(
            f"Excluded {len(ambiguous)} ambiguous contrast keys with multiple observations",
            RuntimeWarning,
            stacklevel=2,
        )
        for key in ambiguous:
            del index[key]
    return index


def control_pairs(
    rows: Iterable[tuple[Hashable, str, str, str]],
) -> Iterator[tuple[int, int]]:
    """Match (scope, arm, requested control, replicate) rows within one dataset.

    Scope includes the study, split, contrast group, analyte and measurement basis.
    A missing replicate can match a unique control only. Two explicit, different
    replicates are never interchangeable. Multiple observations for an exact key
    are ambiguous even if only one has a value.
    """
    candidates: dict[tuple[Hashable, str], dict[str, list[int]]] = {}
    requests = []
    for i, (scope, arm, control, replicate) in enumerate(rows):
        if arm:
            by_replicate = candidates.setdefault((scope, arm), {})
            by_replicate.setdefault(replicate, []).append(i)
        if control and control != arm:
            requests.append((i, (scope, control), replicate))

    ambiguous = 0
    for i, key, replicate in requests:
        choices = candidates.get(key)
        if not choices:
            continue
        if replicate and replicate in choices:
            matches = choices[replicate]
        elif len(choices) == 1 and (not replicate or "" in choices):
            matches = next(iter(choices.values()))
        elif not replicate or "" in choices:
            ambiguous += 1
            continue
        else:
            continue
        if len(matches) == 1:
            yield i, matches[0]
        else:
            ambiguous += 1
    if ambiguous:
        warnings.warn(
            f"Excluded {ambiguous} contrasts with ambiguous controls", RuntimeWarning, stacklevel=2
        )
