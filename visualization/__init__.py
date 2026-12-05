"""Paquete de visualización interactiva analítica para MIRAGE.

Exporta las funciones de renderizado gráfico basadas en Plotly:
`plot_scene` para coordenadas cartesianas 2D/3D, `plot_scene_polar`
para coordenadas polares $(r, \\theta)$ y `render_sandbox_view` para el
modo Sandbox interactivo de refracción con luz blanca.
"""

from .plotter import (
    plot_scene,
    plot_scene_polar,
)
from .sandbox_view import render_sandbox_view

__all__ = [
    "plot_scene",
    "plot_scene_polar",
    "render_sandbox_view",
]
