"""Paquete central de geometría analítica y trazado óptico de MIRAGE.

Exporta las estructuras vectoriales, rayos, estados cinemáticos,
superficies analíticas e interfaces de cálculo de intersección.
"""

from .vectors import norm, normalize, reflect, refract
from .ray import Ray, RayState
from .surfaces import (
    SurfaceType,
    Surface,
    Segment2D,
    Circle2D,
    Ellipse2D,
    Parabola2D,
    Hyperbola2D,
    GeneralConic2D,
    RotatedSurface2D,
    RectangularPlane3D,
    Disk3D,
    CylinderWall3D,
    Ellipsoid3D,
    Paraboloid3D,
    Hyperboloid3D,
    PolygonPlane3D,
    RotatedSurface3D,
)
from .intersections import (
    calculate_closest_intersection,
    apply_hit,
    step_ray,
    trace_ray,
)
from .refraction import (
    WHITE_LIGHT_SPECTRUM,
    SANDBOX_SHAPE_DEFAULTS,
    SANDBOX_SHAPE_LABELS,
    SpectralRayTrace,
    cauchy_refractive_index,
    default_shape_center,
    intersect_sandbox_shape,
    is_point_inside_sandbox_shape,
    trace_white_light_refraction,
)

__all__ = [
    "norm",
    "normalize",
    "reflect",
    "refract",
    "Ray",
    "RayState",
    "SurfaceType",
    "Surface",
    "Segment2D",
    "Circle2D",
    "Ellipse2D",
    "Parabola2D",
    "Hyperbola2D",
    "GeneralConic2D",
    "RotatedSurface2D",
    "RectangularPlane3D",
    "Disk3D",
    "CylinderWall3D",
    "Ellipsoid3D",
    "Paraboloid3D",
    "Hyperboloid3D",
    "PolygonPlane3D",
    "RotatedSurface3D",
    "calculate_closest_intersection",
    "apply_hit",
    "step_ray",
    "trace_ray",
    "WHITE_LIGHT_SPECTRUM",
    "SANDBOX_SHAPE_DEFAULTS",
    "SANDBOX_SHAPE_LABELS",
    "SpectralRayTrace",
    "cauchy_refractive_index",
    "default_shape_center",
    "intersect_sandbox_shape",
    "is_point_inside_sandbox_shape",
    "trace_white_light_refraction",
]
