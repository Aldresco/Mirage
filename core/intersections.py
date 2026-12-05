"""Módulo de cálculo analítico de intersecciones y cinemática de colisión.

Coordina la evaluación geométrica entre rayos activos y el conjunto de
superficies analíticas de la escena, determinando el impacto más cercano en el
parámetro $t$, la actualización del vector de dirección por reflexión especular
y la atenuación de energía según el coeficiente de reflectividad.

Fundamentos matemáticos:
    - Selección del primer impacto válido:
      $$t^* = \min_{i} \left\{ t_i \mid t_i > \varepsilon,\; \vec{P}_0 + t_i\hat{d} \in \mathcal{S}_i \right\}$$
    - Posición espacial del impacto:
      $$\vec{P}_{\text{hit}} = \vec{P}_0 + t^*\hat{d}$$
    - Vector director tras la reflexión especular:
      $$\hat{d}_{\text{ref}} = \hat{d} - 2(\hat{d} \cdot \hat{N})\hat{N}$$
    - Balance de conservación y absorción de energía:
      $$E_{k+1} = E_k \cdot \rho_{\mathcal{S}},\quad \rho_{\mathcal{S}} \in [0, 1]$$
"""

from typing import List, Optional, Sequence, Tuple
import numpy as np

from .ray import Ray, RayState
from .surfaces import Surface, SurfaceType
from .vectors import reflect


def calculate_closest_intersection(
    ray: Ray,
    surfaces: Sequence[Surface],
    epsilon: float = 1e-6,
) -> Tuple[float, Optional[Surface], Optional[np.ndarray]]:
    """Determina la superficie más cercana intersectada por un rayo activo.

    Itera sobre las geometrías de la escena evaluando la intersección analítica
    rayo-superficie y seleccionando el menor parámetro positivo $t > \varepsilon$.

    Args:
        ray: Instancia del rayo analítico que se propaga.
        surfaces: Colección de superficies geométricas que componen la escena.
        epsilon: Umbral de tolerancia numérica para evitar auto-intersecciones en el origen.

    Returns:
        Tupla `(min_t, best_surface, best_normal)`:
            - `min_t`: Menor distancia paramétrica encontrada (o infinito si no hay impacto).
            - `best_surface`: Referencia a la superficie de contacto o `None`.
            - `best_normal`: Vector normal unitario en el punto de contacto o `None`.
    """
    min_t: float = float("inf")
    best_surface: Optional[Surface] = None
    best_normal: Optional[np.ndarray] = None

    for surface in surfaces:
        result = surface.intersect(ray.origin, ray.direction, epsilon)
        if result is not None:
            t, normal = result
            if t < min_t:
                min_t = t
                best_surface = surface
                best_normal = normal

    return min_t, best_surface, best_normal


def apply_hit(
    ray: Ray,
    t: float,
    surface: Optional[Surface],
    normal: Optional[np.ndarray],
) -> None:
    """Aplica las consecuencias físicas y cinemáticas del impacto a un rayo.

    Modifica el origen, la dirección reflejada, el balance energético y el estado
    del rayo según la tipología de la superficie (pared reflectante, receptor o escape).

    Args:
        ray: Rayo óptico sobre el cual aplicar la interacción física.
        t: Distancia paramétrica recorrida hasta el punto de impacto.
        surface: Superficie geométrica colisionada (o `None` si el rayo escapó libremente).
        normal: Vector unitario normal a la superficie en el punto de incidencia.
    """
    # Simplified handling of ray‑surface interactions with clearer comments
    if surface is None or normal is None:
        # No valid surface; treat as escaped far away
        ray.record_state(ray.origin + ray.direction * 100.0, RayState.ESCAPED)
        return

    hit_point = ray.origin + t * ray.direction

    # Case 1: Escape aperture – ray leaves the domain
    if surface.type == SurfaceType.ESCAPE:
        ray.origin = hit_point
        ray.record_state(hit_point, RayState.ESCAPED)
        return

    # Case 2: Sensor / receiver – capture the ray
    if surface.type == SurfaceType.RECEIVER:
        ray.origin = hit_point
        ray.record_state(hit_point, RayState.CAPTURED)
        return

    # Case 3: Ordinary reflective surface
    ray.bounces += 1
    # Energy after reflection, respecting surface reflectivity
    new_energy = ray.energy * surface.reflectivity
    ray.origin = hit_point
    ray.direction = reflect(ray.direction, normal)
    ray.energy = new_energy

    # Consolidated termination checks
    if ray.energy < 1e-6 or surface.reflectivity == 0.0:
        ray.energy = 0.0
        ray.record_state(hit_point, RayState.ABSORBED)
    elif ray.bounces >= ray.max_bounces:
        ray.record_state(hit_point, RayState.MAX_BOUNCES)
    else:
        ray.record_state(hit_point, RayState.ACTIVE)

    # Register impact metrics for visualisation (ensure attributes exist)
    if not hasattr(ray, "impact_distances"):
        ray.impact_distances = []
    if not hasattr(ray, "impact_points"):
        ray.impact_points = []
    ray.impact_distances.append(ray.cumulative_distance)
    ray.impact_points.append(hit_point.copy())


def step_ray(
    ray: Ray,
    surfaces: Sequence[Surface],
    epsilon: float = 1e-6,
) -> None:
    """Avanza el rayo analítico exactamente un paso hasta su próximo evento cinemático.

    Args:
        ray: Rayo que se encuentra en estado activo.
        surfaces: Conjunto de superficies presentes en el espacio de simulación.
        epsilon: Tolerancia numérica frente a auto-intersecciones residuales.
    """
    if ray.state != RayState.ACTIVE:
        return
    t, surface, normal = calculate_closest_intersection(ray, surfaces, epsilon)
    apply_hit(ray, t, surface, normal)


def trace_ray(
    ray: Ray,
    surfaces: Sequence[Surface],
    epsilon: float = 1e-6,
    max_distance: float = 40.0,
) -> None:
    """Propaga el rayo de forma iterativa y analítica hasta su resolución final.

    Continúa el trazado mientras el rayo permanezca en estado `RayState.ACTIVE` y
    no supere el presupuesto de distancia máxima acumulada asignada.

    Args:
        ray: Rayo analítico a propagar.
        surfaces: Superficies reflectoras, absorbentes o sensoras en la escena.
        epsilon: Umbral numérico para descarte de impactos redundantes.
        max_distance: Longitud máxima acumulada permitida en la trayectoria del rayo.
    """
    while ray.state == RayState.ACTIVE:
        remaining = max_distance - ray.cumulative_distance
        if remaining <= epsilon:
            ray.record_state(ray.origin.copy(), RayState.ESCAPED)
            break

        t, surface, normal = calculate_closest_intersection(ray, surfaces, epsilon)
        if surface is None or t > remaining:
            endpoint = ray.origin + ray.direction * remaining
            ray.record_state(endpoint, RayState.ESCAPED)
            break

        apply_hit(ray, t, surface, normal)
