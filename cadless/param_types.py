"""The types a recipe's params are keyed with where the recipe declares none.

Kept out of the key library, whose definitions are frozen byte for byte, and
out of every file a leaf's toolchain hashes, since a change to one of those
changes every key: how an undeclared param is typed is a caller's choice of what
to key, not a rule of the key itself.
"""

from __future__ import annotations

from collections.abc import Mapping

#: The literal's Python types, as the key library names the types it keys.
_LITERAL_TYPES = {bool: "bool", int: "int", float: "float", str: "str"}


def literal_types(params: Mapping[str, object]) -> dict[str, str]:
    """The type of each of ``params`` as its value is written, for a recipe that declares none.

    What such a recipe runs with is what its literals say, so a key taken with
    these names the solid it builds. A value of any other type is left untyped,
    for the key library to refuse the recipe rather than key a guess.
    """
    return {
        name: _LITERAL_TYPES[type(value)]
        for name, value in params.items()
        if type(value) in _LITERAL_TYPES
    }
