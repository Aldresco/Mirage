"""Módulo del motor de simulación cinemática y trazado de rayos para MIRAGE.

Coordina la ejecución de la propagación geométrica a partir de una fuente
emisora y un conjunto de superficies reflectantes en el dominio analítico.
"""

from typing import List, Sequence, Union
from core.intersections import trace_ray
from core.ray import Ray
from core.surfaces import Surface
from simulation.source import Source2D, Source3D


def run_simulation(
    source: Union[Source2D, Source3D],
    surfaces: Sequence[Surface],
    max_bounces: int = 50,
    epsilon: float = 1e-7,
    max_distance: float = 40.0,
) -> List[Ray]:
    """Ejecuta la simulación cinemática analítica completa de propagación de rayos.

    Instancia el haz a partir de la fuente indicada y propaga cada rayo de forma
    independiente a través del escenario geométrico hasta su resolución final.

    Ecuación de avance:
        $$\\vec{P}(t) = \\vec{P}_0 + t\\hat{d},\\quad t \\in [\\varepsilon, t^*]$$

    Args:
        source: Fuente luminosa 2D o 3D con método `generate_rays()`.
        surfaces: Colección de superficies reflectoras o absorbentes que componen la escena.
        max_bounces: Límite superior de reflexiones especulares permitidas por rayo.
        epsilon: Tolerancia numérica para descarte de auto-intersección.
        max_distance: Longitud máxima acumulada que puede recorrer cada trayectoria.

    Returns:
        Lista de instancias `Ray` tras completar su propagación con historiales cinemáticos.
    """
    rays: List[Ray] = source.generate_rays()

    for ray in rays:
        ray.max_bounces = max_bounces
        trace_ray(ray, surfaces, epsilon=epsilon, max_distance=max_distance)

    return rays
