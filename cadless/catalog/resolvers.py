"""Where an item a package names by key, and does not carry, is fetched from: a seam.

A format-2 package may list an item by its key alone, with none of its files:
a thin package, which names what its publisher expects the importer to hold
or to fetch. The engine fetches from nowhere of its own. A build that knows a
source registers one resolver here, a function given a key that answers the
item's files by their names in the package's layout (the document, and a
solid's recipe), or ``None`` where the source has no such item. With none
registered, a thin package naming an item the importer does not hold is
refused, and the refusal names the keys.

What a resolver answers is never trusted for being fetched: the importer reads
it exactly as it reads an item a package carries -- its key recomputed and held
to the one asked for, the same caps, the same gate -- before anything is
written. The same shape as :mod:`cadless.catalog.origins`, one seam over.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

#: A resolver: an item's key, to its files by name, or ``None`` where it has none.
ItemResolver = Callable[[str], Mapping[str, bytes] | None]

_resolver: ItemResolver | None = None


def register_item_resolver(resolver: ItemResolver) -> None:
    """Fetch the items thin packages name through ``resolver``, in place of any before it."""
    global _resolver
    _resolver = resolver


def unregister_item_resolver() -> None:
    """Fetch from nowhere again: a thin package naming an item not held is refused."""
    global _resolver
    _resolver = None


def item_resolver() -> ItemResolver | None:
    """The resolver registered, or ``None`` where none is."""
    return _resolver
