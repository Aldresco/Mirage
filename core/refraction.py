r"""Módulo de óptica geométrica refractiva y dispersión cromática para el modo Sandbox de MIRAGE.

Implementa la Ley de Snell en forma vectorial, el modelo de dispersión de Cauchy
para luz blanca policromática y el trazado analítico a través de figuras cónicas 2D cerradas.

Fundamentos matemáticos:
    - Modelo de dispersión de Cauchy:
      $$n(\lambda) = n_0 + \frac{B}{\lambda^2}$$
    - Ley vectorial de Snell:
      $$\eta = \frac{n_1}{n_2},\quad c_1 = -(\hat{d}\cdot\hat{N}),\quad \hat{T} = \eta\hat{d} + \left(\eta c_1 - \sqrt{1 - \eta^2(1 - c_1^2)}\right)\hat{N}$$
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .vectors import normalize, reflect, refract


# Espectro visible discretizado para descomposición de luz blanca
WHITE_LIGHT_SPECTRUM: List[Dict[str, object]] = [
    {"name": "Rojo", "wavelength_nm": 650.0, "color": "#FF3B30", "rgb": (130, 0, 0)},
    {"name": "Naranja", "wavelength_nm": 610.0, "color": "#FF9500", "rgb": (125, 60, 0)},
    {"name": "Amarillo", "wavelength_nm": 575.0, "color": "#FFD60A", "rgb": (85, 105, 0)},
    {"name": "Verde", "wavelength_nm": 535.0, "color": "#30D158", "rgb": (0, 125, 0)},
    {"name": "Cian", "wavelength_nm": 490.0, "color": "#32ADE6", "rgb": (0, 105, 110)},
    {"name": "Azul", "wavelength_nm": 445.0, "color": "#3B82F6", "rgb": (0, 50, 130)},
    {"name": "Violeta", "wavelength_nm": 405.0, "color": "#BF5AF2", "rgb": (80, 0, 130)},
]

# Parámetros geométricos por defecto para cada forma en Sandbox (no configurables por defecto)
SANDBOX_SHAPE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "circunferencia": {"r": 3.5},
    "elipse": {"a": 4.5, "b": 2.8},
    "parabola": {"p": 0.9, "h_val": 5.5},
    "hiperbola": {"a": 2.2, "b": 2.2, "h_val": 4.5},
}

SANDBOX_SHAPE_LABELS: Dict[str, str] = {
    "circunferencia": "Circunferencia",
    "elipse": "Elipse",
    "parabola": "Parábola",
    "hiperbola": "Hipérbola",
}


def cauchy_refractive_index(wavelength_nm: float, n0: float = 1.339, b_um2: float = 0.0513) -> float:
    r"""Calcula el índice de refracción $n(\lambda)$ mediante la ecuación de Cauchy."""
    wl_um = max(float(wavelength_nm) / 1000.0, 0.1)
    return float(n0 + b_um2 / (wl_um ** 2))


def default_shape_center(shape_id: str) -> Tuple[float, float]:
    """Retorna el centro/vértice inicial $(h, k)$ por defecto para cada forma."""
    if shape_id == "parabola":
        return (0.0, -2.75)
    return (0.0, 0.0)


def is_point_inside_sandbox_shape(
    point: Sequence[float],
    shape_id: str,
    center: Sequence[float],
) -> bool:
    """Determina si un punto 2D se encuentra estrictamente dentro del medio refringente."""
    dx = float(point[0]) - float(center[0])
    dy = float(point[1]) - float(center[1])
    params = SANDBOX_SHAPE_DEFAULTS[shape_id]

    if shape_id == "circunferencia":
        r = params["r"]
        return (dx * dx + dy * dy) < (r * r - 1e-7)
    if shape_id == "elipse":
        a, b = params["a"], params["b"]
        return ((dx / a) ** 2 + (dy / b) ** 2) < (1.0 - 1e-7)
    if shape_id == "parabola":
        p, max_h = params["p"], params["h_val"]
        return (dx * dx < 4.0 * p * dy - 1e-7) and (0.0 < dy < max_h - 1e-7)
    if shape_id == "hiperbola":
        a, b, max_y = params["a"], params["b"], params["h_val"]
        return (((dx / a) ** 2 - (dy / b) ** 2) < (1.0 - 1e-7)) and (abs(dy) < max_y - 1e-7)
    return False


def _intersect_segment_outward(
    ro: np.ndarray,
    rd: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    outward_normal: np.ndarray,
    epsilon: float,
) -> Optional[Tuple[float, np.ndarray]]:
    """Intersección rayo-segmento con normal exterior predefinida."""
    v = p2 - p1
    cross_v_rd = v[0] * rd[1] - v[1] * rd[0]
    if abs(cross_v_rd) < 1e-11:
        return None
    w = ro - p1
    t = (w[0] * v[1] - w[1] * v[0]) / cross_v_rd
    u = (w[0] * rd[1] - w[1] * rd[0]) / cross_v_rd
    if t > epsilon and (-1e-7 <= u <= 1.0 + 1e-7):
        return float(t), normalize(outward_normal)
    return None


def intersect_sandbox_shape(
    ro: Sequence[float],
    rd: Sequence[float],
    shape_id: str,
    center: Sequence[float],
    epsilon: float = 1e-5,
) -> Optional[Tuple[float, np.ndarray]]:
    r"""Calcula el primer impacto $t > \varepsilon$ y la normal exterior unitaria en la forma cerrada."""
    ro_arr = np.asarray(ro[:2], dtype=float)
    rd_arr = normalize(np.asarray(rd[:2], dtype=float))
    cx, cy = float(center[0]), float(center[1])
    x0, y0 = ro_arr[0] - cx, ro_arr[1] - cy
    dx, dy = rd_arr[0], rd_arr[1]
    params = SANDBOX_SHAPE_DEFAULTS[shape_id]

    candidates: List[Tuple[float, np.ndarray]] = []

    if shape_id == "circunferencia":
        r = params["r"]
        a = dx * dx + dy * dy
        b = 2.0 * (x0 * dx + y0 * dy)
        c = x0 * x0 + y0 * y0 - r * r
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            s_disc = float(np.sqrt(disc))
            for t in ((-b - s_disc) / (2.0 * a), (-b + s_disc) / (2.0 * a)):
                if t > epsilon:
                    px, py = x0 + t * dx, y0 + t * dy
                    candidates.append((float(t), normalize([px, py])))

    elif shape_id == "elipse":
        rx, ry = params["a"], params["b"]
        a = (dx / rx) ** 2 + (dy / ry) ** 2
        if a > 1e-12:
            b = 2.0 * ((x0 * dx) / (rx ** 2) + (y0 * dy) / (ry ** 2))
            c = (x0 / rx) ** 2 + (y0 / ry) ** 2 - 1.0
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                s_disc = float(np.sqrt(disc))
                for t in ((-b - s_disc) / (2.0 * a), (-b + s_disc) / (2.0 * a)):
                    if t > epsilon:
                        px, py = x0 + t * dx, y0 + t * dy
                        candidates.append((float(t), normalize([px / (rx ** 2), py / (ry ** 2)])))

    elif shape_id == "parabola":
        p, max_h = params["p"], params["h_val"]
        max_x = float(np.sqrt(4.0 * p * max_h))
        a = dx * dx
        b = 2.0 * x0 * dx - 4.0 * p * dy
        c = x0 * x0 - 4.0 * p * y0
        ts: List[float] = []
        if abs(a) < 1e-12:
            if abs(b) > 1e-12:
                ts.append(-c / b)
        else:
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                s_disc = float(np.sqrt(disc))
                ts.extend([(-b - s_disc) / (2.0 * a), (-b + s_disc) / (2.0 * a)])
        for t in ts:
            if t > epsilon:
                px, py = x0 + t * dx, y0 + t * dy
                if -1e-6 <= py <= max_h + 1e-6:
                    candidates.append((float(t), normalize([2.0 * px, -4.0 * p])))

        cap_hit = _intersect_segment_outward(
            np.array([x0, y0]),
            rd_arr,
            np.array([-max_x, max_h]),
            np.array([max_x, max_h]),
            np.array([0.0, 1.0]),
            epsilon,
        )
        if cap_hit is not None:
            candidates.append(cap_hit)

    elif shape_id == "hiperbola":
        ha, hb, max_y = params["a"], params["b"], params["h_val"]
        A = (dx / ha) ** 2 - (dy / hb) ** 2
        B = 2.0 * ((x0 * dx) / (ha ** 2) - (y0 * dy) / (hb ** 2))
        C = (x0 / ha) ** 2 - (y0 / hb) ** 2 - 1.0
        ts = []
        if abs(A) < 1e-12:
            if abs(B) > 1e-12:
                ts.append(-C / B)
        else:
            disc = B * B - 4.0 * A * C
            if disc >= 0.0:
                s_disc = float(np.sqrt(disc))
                ts.extend([(-B - s_disc) / (2.0 * A), (-B + s_disc) / (2.0 * A)])
        for t in ts:
            if t > epsilon:
                px, py = x0 + t * dx, y0 + t * dy
                if abs(py) <= max_y + 1e-6:
                    candidates.append((float(t), normalize([2.0 * px / (ha ** 2), -2.0 * py / (hb ** 2)])))

        cap_x = float(ha * np.sqrt(1.0 + (max_y / hb) ** 2))
        for y_cap, n_cap in ((max_y, [0.0, 1.0]), (-max_y, [0.0, -1.0])):
            cap_hit = _intersect_segment_outward(
                np.array([x0, y0]),
                rd_arr,
                np.array([-cap_x, y_cap]),
                np.array([cap_x, y_cap]),
                np.array(n_cap),
                epsilon,
            )
            if cap_hit is not None:
                candidates.append(cap_hit)

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0]


@dataclass
class SpectralRayTrace:
    """Trayectoria trazada de una componente espectral de luz blanca."""
    wavelength_nm: float
    color: str
    refractive_index: float
    points: List[Tuple[float, float]]
    refraction_count: int
    tir_count: int


def trace_white_light_refraction(
    origin: Sequence[float],
    direction: Sequence[float],
    shape_id: str,
    center: Sequence[float],
    max_interactions: int = 16,
    far_distance: float = 40.0,
) -> List[SpectralRayTrace]:
    """Traza la descomposición y refracción analítica de un rayo de luz blanca."""
    traces: List[SpectralRayTrace] = []
    ro_init = np.asarray(origin[:2], dtype=float)
    rd_init = normalize(np.asarray(direction[:2], dtype=float))

    for band in WHITE_LIGHT_SPECTRUM:
        wl = float(band["wavelength_nm"])
        n_med = cauchy_refractive_index(wl)
        ro = ro_init.copy()
        rd = rd_init.copy()
        points: List[Tuple[float, float]] = [(float(ro[0]), float(ro[1]))]
        refraction_count = 0
        tir_count = 0

        for _ in range(max_interactions):
            hit = intersect_sandbox_shape(ro, rd, shape_id, center, epsilon=1e-4)
            if hit is None:
                end_pt = ro + far_distance * rd
                points.append((float(end_pt[0]), float(end_pt[1])))
                break

            t_hit, n_out = hit
            hit_pt = ro + t_hit * rd
            points.append((float(hit_pt[0]), float(hit_pt[1])))

            # El signo de (rd · n_out) indica si el rayo entra (< 0) o sale (> 0) del medio
            entering = float(np.dot(rd, n_out)) < 0.0
            n1 = 1.0 if entering else n_med
            n2 = n_med if entering else 1.0
            n_face = n_out if entering else -n_out

            # Aplicar Ley de Snell (o reflexión interna total si supera el ángulo crítico)
            new_dir, is_tir = refract(rd, n_face, n1, n2)
            if is_tir:
                tir_count += 1
            else:
                refraction_count += 1

            # Avanzar ligeramente tras el impacto para evitar auto-intersección numérica
            ro = hit_pt + 1e-4 * new_dir
            rd = new_dir
        else:
            end_pt = ro + far_distance * rd
            points.append((float(end_pt[0]), float(end_pt[1])))

        traces.append(
            SpectralRayTrace(
                wavelength_nm=wl,
                color=str(band["color"]),
                refractive_index=n_med,
                points=points,
                refraction_count=refraction_count,
                tir_count=tir_count,
            )
        )

    return traces
