"""The library in which the processes of a group share a population."""
from __future__ import annotations

from ctypes import c_int32, c_uint32, c_uint64
from functools import lru_cache
from typing import TYPE_CHECKING

from ._transport_library import VIEW, checked, library_path

if TYPE_CHECKING:
    from ctypes import CDLL


@lru_cache(maxsize=1)
def population_library() -> CDLL:
    from elisa_learn.networks._dense_network import ANYWHERE, SIGNATURES

    path = library_path("_population_fit")
    if not path.is_file():
        raise ImportError(f"{path.name}, which brings the processes' networks together, is missing: build it with "
                          "`make population`")
    library = checked(path, "make population")
    group = [c_uint32, *VIEW, c_uint32, *VIEW]
    library.elisa_population_fit.argtypes = [*SIGNATURES["fit"], *group]
    library.elisa_population_fit_observed.argtypes = [*ANYWHERE, *group]
    library.elisa_population_values.argtypes = [c_uint64, c_uint64, *VIEW, c_uint32, *VIEW, *group]
    library.elisa_population_fit.restype = library.elisa_population_fit_observed.restype = c_int32
    library.elisa_population_values.restype = c_int32
    return library
