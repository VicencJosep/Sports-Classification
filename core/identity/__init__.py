"""Capa de identidad persistente: de tracklets a jugadores con nombre (docs/identidad/diseno.md §2 y §6)."""
from core.identity.dorsal import DorsalConfig, votar  # noqa: F401
from core.identity.v0 import (IdentidadConfig, apply_identity, comprobar_invariantes, enlazar,  # noqa: F401
                              indice_segmentos)
