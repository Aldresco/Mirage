"""Paquete de simulación y fuentes emisoras de luz para MIRAGE.

Exporta el motor de ejecución cinemática `run_simulation` y las clases
generadoras de haces luminosos `Source2D` y `Source3D`.
"""

from .source import Source2D, Source3D
from .engine import run_simulation

__all__ = ["Source2D", "Source3D", "run_simulation"]
