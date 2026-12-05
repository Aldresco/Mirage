"""Módulo de visualización y renderizado analítico para MIRAGE.

Gestiona la generación de lienzos interactivos bidimensionales y tridimensionales
utilizando la biblioteca Plotly. Implementa la representación gráfica de secciones
cónicas y cuádricas analíticas en sistemas cartesianos y polares, la visualización
del frente de onda luminoso, la discriminación cromática entre rayos incidentes
y reflejados, y la parametrización de cuadrículas e indicadores polares.

Fundamentos matemáticos y de visualización:
    - Parametrización en coordenadas cartesianas 2D/3D:
      - Curvas cónicas: $\vec{r}(\theta) = (x(\theta), y(\theta))$
      - Superficies cuádricas: $\vec{r}(u, v) = (x(u, v), y(u, v), z(u, v))$
    - Transformación y visualización en coordenadas polares $(r, \theta)$:
      $$r = \sqrt{x^2 + y^2},\quad \theta = \operatorname{arctan2}(y, x) \pmod{360^\circ}$$
    - Interpolación y muestreo curvo de rayos en polar:
      Sub-muestreo paramétrico a lo largo de segmentos rectilíneos cartesianos
      para garantizar que la transformación no-lineal a $(r, \theta)$ trace
      correctamente trayectorias continuas en la cuadrícula polar.
    - Ley de reflexión y distinción espectral:
      - Rayo incidente: Segmento emitido antes del primer impacto ($\vec{P}_0 \to \vec{P}_1$).
      - Rayo reflejado: Segmentos resultantes de colisiones sucesivas ($\vec{P}_k \to \vec{P}_{k+1},\; k \ge 1$).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import plotly.graph_objects as go

from core.ray import Ray, RayState
from core.surfaces import Surface

# ==============================================================================
# Paleta luminosa MIRAGE (Tema claro de precisión analítica)
# ==============================================================================
INK: str = "#0F172A"          # Azul pizarra profundo (textos y títulos)
GRID: str = "#E2E8F0"         # Gris hielo (líneas de grilla cartesianas y polares)
BG_PAPER: str = "#F8FAFC"     # Fondo exterior del canvas Plotly
BG_PLOT: str = "#FFFFFF"      # Fondo interior del gráfico
WALL: str = "#5AC4AC"         # Aguamarina (superficie reflectante)
WALL_FILL: str = "rgba(90, 196, 172, 0.08)"
RECEIVER: str = "#5B9BD5"     # Azul cerúleo (receptores analíticos)
ESCAPE: str = "#F27868"       # Coral (aberturas / escape)
RAY_INCIDENT: str = "#F27868" # Coral (rayos incidentes)
RAY_REFLECT: str = "#5B9BD5"  # Azul cerúleo (rayos reflejados)
HIGHLIGHT: str = "#C8A258"    # Dorado (detalles destacados, polo, origen, foco)
RAY_GHOST: str = "#94A3B8"    # Gris pizarra suave (rayos no enfocados)


# ==============================================================================
# Funciones auxiliares de cálculo cromático y cinemático
# ==============================================================================

def get_color(state: RayState) -> str:
    """Mapea el estado cinemático de un rayo a su color representativo en la interfaz.

    Args:
        state: Estado cinemático del rayo (`RayState`).

    Returns:
        Cadena hexadecimal del color correspondiente.
    """
    return {
        RayState.CAPTURED: WALL,
        RayState.ABSORBED: "#E06352",
        RayState.ESCAPED: RAY_GHOST,
        RayState.MAX_BOUNCES: HIGHLIGHT,
    }.get(state, RAY_INCIDENT)


def interpolate_ray_history(
    history: Sequence[Tuple[np.ndarray, float, RayState, float]],
    max_dist: float,
) -> np.ndarray:
    """Recorta analíticamente la trayectoria de un rayo en la distancia acumulada dada.

    Calcula de forma exacta la posición interpolada del frente de onda cuando
    la distancia límite se encuentra en el interior de un segmento lineal.

    Ecuación de interpolación:
        $$\\vec{P} = \\vec{P}_{k-1} + \\frac{s_{\\max} - s_{k-1}}{s_k - s_{k-1}} (\\vec{P}_k - \\vec{P}_{k-1})$$

    Args:
        history: Registro secuencial de tuplas `(posición, energía, estado, distancia)`.
        max_dist: Longitud máxima acumulada que se desea visualizar.

    Returns:
        Arreglo bidimensional de vértices cartesianos que componen la ruta visible.
    """
    if not history:
        return np.empty((0, 2))

    pts: List[np.ndarray] = []
    for i, item in enumerate(history):
        pos, _, _, dist = item
        if dist <= max_dist:
            pts.append(pos)
            continue
        if i == 0:
            break
        prev_pos, _, _, prev_dist = history[i - 1]
        segment_dist = dist - prev_dist
        if segment_dist > 1e-12 and max_dist >= prev_dist:
            ratio = float(np.clip((max_dist - prev_dist) / segment_dist, 0.0, 1.0))
            pts.append(prev_pos + ratio * (pos - prev_pos))
        break

    if not pts:
        return np.empty((0, len(history[0][0])))
    return np.asarray(pts, dtype=float)


def _preview_distance(
    origin: Union[np.ndarray, Sequence[float]],
    direction: Union[np.ndarray, Sequence[float]],
    surfaces: Sequence[Surface],
    limit: float,
) -> float:
    """Calcula la distancia de vista previa hasta el primer impacto analítico.

    Args:
        origin: Coordenadas de inicio del rayo de prueba.
        direction: Vector director unitario.
        surfaces: Colección de superficies reflectoras de la escena.
        limit: Longitud máxima de alcance en ausencia de colisiones.

    Returns:
        Distancia escalar mínima hasta el primer punto de intersección.
    """
    nearest = float(limit)
    ro = np.asarray(origin, dtype=float)
    rd = np.asarray(direction, dtype=float)
    for surface in surfaces:
        hit = surface.intersect(ro, rd, 1e-7)
        if hit is not None and 1e-7 < hit[0] < nearest:
            nearest = float(hit[0])
    return nearest


def _surface_label(surf: Surface) -> str:
    """Genera la etiqueta descriptiva en español de una superficie analítica.

    Args:
        surf: Instancia de superficie geométrica.

    Returns:
        Cadena con el nombre legible para tooltips y leyendas.
    """
    if surf.type == "RECEPTOR":
        return "Receptor"
    if surf.type == "ABERTURA":
        return "Abertura / escape"

    sname = type(surf).__name__
    if sname in ("RotatedSurface2D", "RotatedSurface3D"):
        base_surf = getattr(surf, "base_surface", surf)
        angle = getattr(surf, "angle_deg", 0.0)
        return f"{_surface_label(base_surf)} (Rotación {angle:.0f}°)"
    if sname == "GeneralConic2D":
        return "Cónica general Ax² + Bxy + Cy² + Dx + Ey + F = 0"

    names: Dict[str, str] = {
        "Circle2D": "Circunferencia reflectora",
        "Ellipse2D": "Elipse reflectora",
        "Parabola2D": "Parábola reflectora",
        "Hyperbola2D": "Hipérbola reflectora",
        "Ellipsoid3D": "Esfera / Elipsoide",
        "Paraboloid3D": "Paraboloide reflector",
        "Hyperboloid3D": "Hiperboloide reflector",
        "Segment2D": "Segmento reflector",
        "CylinderWall3D": "Cilindro reflector",
        "Disk3D": "Disco reflector",
    }
    return names.get(sname, "Superficie reflectante")


def _surface_color(surf: Surface) -> str:
    """Determina el color asignado a una superficie según su naturaleza física.

    Args:
        surf: Instancia de la superficie geométrica.

    Returns:
        Código hexadecimal de color (`WALL`, `RECEIVER` o `ESCAPE`).
    """
    if surf.type == "RECEPTOR":
        return RECEIVER
    if surf.type == "ABERTURA":
        return ESCAPE
    sname = type(surf).__name__
    if sname in ("RotatedSurface2D", "RotatedSurface3D"):
        base_surf = getattr(surf, "base_surface", surf)
        return _surface_color(base_surf)
    return WALL


# ==============================================================================
# Renderizado de superficies geométricas (2D y 3D)
# ==============================================================================

def _add_2d_surface(fig: go.Figure, surf: Surface) -> None:
    """Incorpora una superficie analítica 2D optimizada al objeto Figure de Plotly.

    Args:
        fig: Figura de Plotly en donde se registrarán las trazas visuales.
        surf: Objeto de superficie geométrica en el plano bidimensional.
    """
    name = type(surf).__name__
    color = _surface_color(surf)
    label = _surface_label(surf)

    if name == "RotatedSurface2D":
        base = getattr(surf, "base_surface")
        bname = type(base).__name__
        c = getattr(surf, "center")
        cos_t = np.cos(getattr(surf, "angle_rad"))
        sin_t = np.sin(getattr(surf, "angle_rad"))

        def rot_pts(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            xr = c[0] + cos_t * (xs - c[0]) - sin_t * (ys - c[1])
            yr = c[1] + sin_t * (xs - c[0]) + cos_t * (ys - c[1])
            return xr, yr

        if bname == "Circle2D":
            theta = np.linspace(0.0, 2.0 * np.pi, 140)
            x = base.center[0] + base.radius * np.cos(theta)
            y = base.center[1] + base.radius * np.sin(theta)
            xr, yr = rot_pts(x, y)
            fig.add_trace(go.Scatter(
                x=xr, y=yr, mode="lines", name=label,
                line=dict(color=color, width=2.8), fill="toself",
                fillcolor=WALL_FILL, showlegend=False, hovertemplate=f"{label}<extra></extra>",
            ))
        elif bname == "Ellipse2D":
            theta = np.linspace(0.0, 2.0 * np.pi, 140)
            x = base.center[0] + base.rx * np.cos(theta)
            y = base.center[1] + base.ry * np.sin(theta)
            xr, yr = rot_pts(x, y)
            fig.add_trace(go.Scatter(
                x=xr, y=yr, mode="lines", name=label,
                line=dict(color=color, width=2.8), fill="toself",
                fillcolor=WALL_FILL, showlegend=False, hovertemplate=f"{label}<extra></extra>",
            ))
        elif bname == "Parabola2D":
            xs = np.linspace(-base.max_x, base.max_x, 140)
            x = base.center[0] + xs
            y = base.center[1] + (xs**2) / (4.0 * base.p)
            xr, yr = rot_pts(x, y)
            fig.add_trace(go.Scatter(
                x=xr, y=yr, mode="lines", name=label,
                line=dict(color=color, width=3.0), fill="toself",
                fillcolor=WALL_FILL, showlegend=False, hovertemplate=f"{label}<extra></extra>",
            ))
        elif bname == "Hyperbola2D":
            ys = np.linspace(-base.max_y, base.max_y, 100)
            x_right = base.center[0] + base.a * np.sqrt(1.0 + (ys**2) / (base.b**2))
            x_left = base.center[0] - base.a * np.sqrt(1.0 + (ys**2) / (base.b**2))
            y = base.center[1] + ys
            xr1, yr1 = rot_pts(x_right, y)
            xr2, yr2 = rot_pts(x_left, y)
            fig.add_trace(go.Scatter(
                x=xr1, y=yr1, mode="lines", name=label,
                line=dict(color=color, width=2.8), showlegend=False, hovertemplate=f"{label} (Rama derecha)<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=xr2, y=yr2, mode="lines", name=label,
                line=dict(color=color, width=2.8), showlegend=False, hovertemplate=f"{label} (Rama izquierda)<extra></extra>",
            ))
        return

    elif name == "GeneralConic2D":
        bb = getattr(surf, "bbox", 15.0)
        x_grid = np.linspace(-bb, bb, 220)
        y_grid = np.linspace(-bb, bb, 220)
        X, Y = np.meshgrid(x_grid, y_grid)
        Z = (
            getattr(surf, "A") * X**2
            + getattr(surf, "B") * X * Y
            + getattr(surf, "C") * Y**2
            + getattr(surf, "D") * X
            + getattr(surf, "E") * Y
            + getattr(surf, "F")
        )
        fig.add_trace(go.Contour(
            x=x_grid, y=y_grid, z=Z,
            contours_coloring="none",
            contours=dict(start=0, end=0, size=1, coloring="none"),
            line=dict(color=color, width=3.0),
            showscale=False,
            name=label,
            hovertemplate="Cónica general Q(x,y)=0<extra></extra>",
        ))
        return

    if name == "Circle2D":
        theta = np.linspace(0.0, 2.0 * np.pi, 140)
        center = getattr(surf, "center")
        radius = getattr(surf, "radius")
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=label,
            line=dict(color=color, width=2.8), fill="toself",
            fillcolor=WALL_FILL, showlegend=False, hovertemplate=f"{label}<extra></extra>",
        ))
    elif name == "Ellipse2D":
        theta = np.linspace(0.0, 2.0 * np.pi, 140)
        center = getattr(surf, "center")
        x = center[0] + getattr(surf, "rx") * np.cos(theta)
        y = center[1] + getattr(surf, "ry") * np.sin(theta)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=label,
            line=dict(color=color, width=2.8), fill="toself",
            fillcolor=WALL_FILL, hovertemplate=f"{label}<extra></extra>", showlegend=False,
        ))
    elif name == "Parabola2D":
        center = getattr(surf, "center")
        max_x = getattr(surf, "max_x")
        p = getattr(surf, "p")
        xs = np.linspace(-max_x, max_x, 140)
        x = center[0] + xs
        y = center[1] + (xs**2) / (4.0 * p)
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=label,
            line=dict(color=color, width=3.0), fill="toself",
            fillcolor=WALL_FILL, hovertemplate=f"{label}<extra></extra>", showlegend=False,
        ))
    elif name == "Hyperbola2D":
        center = getattr(surf, "center")
        a = getattr(surf, "a")
        b = getattr(surf, "b")
        max_y = getattr(surf, "max_y")
        ys = np.linspace(-max_y, max_y, 100)
        x_right = center[0] + a * np.sqrt(1.0 + (ys**2) / (b**2))
        x_left = center[0] - a * np.sqrt(1.0 + (ys**2) / (b**2))
        y = center[1] + ys
        fig.add_trace(go.Scatter(
            x=x_right, y=y, mode="lines", name=label,
            line=dict(color=color, width=2.8), hovertemplate=f"{label} (Rama derecha)<extra></extra>", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x_left, y=y, mode="lines", name=label,
            line=dict(color=color, width=2.8), hovertemplate=f"{label} (Rama izquierda)<extra></extra>", showlegend=False,
        ))
    elif name == "Segment2D":
        p1 = getattr(surf, "p1")
        p2 = getattr(surf, "p2")
        fig.add_trace(go.Scatter(
            x=[p1[0], p2[0]], y=[p1[1], p2[1]], mode="lines", name=label,
            line=dict(color=color, width=4 if surf.type == "RECEPTOR" else 2.5),
            hovertemplate=f"{label}<extra></extra>", showlegend=False,
        ))


def _add_3d_surface(fig: go.Figure, surf: Surface) -> None:
    """Genera la malla visual ligera en 3D para la figura de Plotly.

    Args:
        fig: Figura tridimensional de Plotly donde incorporar la superficie.
        surf: Instancia de cuádrica o plano en $\mathbb{R}^3$.
    """
    name = type(surf).__name__
    color = _surface_color(surf)
    label = _surface_label(surf)
    surf_colorscale = [[0, "#3BA98C"], [0.5, WALL], [1, "#7BC8B8"]]

    if name == "RotatedSurface3D":
        base = getattr(surf, "base_surface")
        bname = type(base).__name__
        c = getattr(surf, "center")
        cos_t = np.cos(getattr(surf, "angle_rad"))
        sin_t = np.sin(getattr(surf, "angle_rad"))

        def rot3_grid(xg: np.ndarray, yg: np.ndarray, zg: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            xr = c[0] + cos_t * (xg - c[0]) - sin_t * (yg - c[1])
            yr = c[1] + sin_t * (xg - c[0]) + cos_t * (yg - c[1])
            return xr, yr, zg

        if bname == "Ellipsoid3D":
            u = np.linspace(0.0, 2.0 * np.pi, 28)
            v = np.linspace(0.0, np.pi, 16)
            uu, vv = np.meshgrid(u, v)
            x = base.center[0] + base.rx * np.cos(uu) * np.sin(vv)
            y = base.center[1] + base.ry * np.sin(uu) * np.sin(vv)
            z = base.center[2] + base.rz * np.cos(vv)
            xr, yr, zr = rot3_grid(x, y, z)
            is_sphere = np.isclose(base.rx, base.ry) and np.isclose(base.ry, base.rz)
            fig.add_trace(go.Surface(
                x=xr, y=yr, z=zr, name="Esfera" if is_sphere else label,
                showscale=False, opacity=0.32, colorscale=surf_colorscale,
                hovertemplate=f"{label}<extra></extra>",
                lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
                showlegend=False,
            ))
        elif bname == "Paraboloid3D":
            zs = np.linspace(0.0, base.max_height, 14)
            thetas = np.linspace(0.0, 2.0 * np.pi, 28)
            zz, tt = np.meshgrid(zs, thetas)
            rr = np.sqrt(zz)
            x = base.center[0] + base.a * rr * np.cos(tt)
            y = base.center[1] + base.b * rr * np.sin(tt)
            z = base.center[2] + zz
            xr, yr, zr = rot3_grid(x, y, z)
            fig.add_trace(go.Surface(
                x=xr, y=yr, z=zr, name=label, showscale=False, opacity=0.32,
                colorscale=surf_colorscale, hovertemplate=f"{label}<extra></extra>",
                lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
                showlegend=False,
            ))
        elif bname == "Hyperboloid3D":
            zs = np.linspace(-base.max_z, base.max_z, 16)
            thetas = np.linspace(0.0, 2.0 * np.pi, 28)
            zz, tt = np.meshgrid(zs, thetas)
            rr = np.sqrt(1.0 + (zz / base.c)**2)
            x = base.center[0] + base.a * rr * np.cos(tt)
            y = base.center[1] + base.b * rr * np.sin(tt)
            z = base.center[2] + zz
            xr, yr, zr = rot3_grid(x, y, z)
            fig.add_trace(go.Surface(
                x=xr, y=yr, z=zr, name=label, showscale=False, opacity=0.32,
                colorscale=surf_colorscale, hovertemplate=f"{label}<extra></extra>",
                lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
                showlegend=False,
            ))
        return

    if name == "Ellipsoid3D":
        u = np.linspace(0.0, 2.0 * np.pi, 28)
        v = np.linspace(0.0, np.pi, 16)
        uu, vv = np.meshgrid(u, v)
        center = getattr(surf, "center")
        rx, ry, rz = getattr(surf, "rx"), getattr(surf, "ry"), getattr(surf, "rz")
        x = center[0] + rx * np.cos(uu) * np.sin(vv)
        y = center[1] + ry * np.sin(uu) * np.sin(vv)
        z = center[2] + rz * np.cos(vv)
        is_sphere = np.isclose(rx, ry) and np.isclose(ry, rz)
        fig.add_trace(go.Surface(
            x=x, y=y, z=z, name="Esfera" if is_sphere else label,
            showscale=False, opacity=0.32, colorscale=surf_colorscale,
            hovertemplate=f"{label}<extra></extra>",
            lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
            showlegend=False,
        ))
    elif name == "Paraboloid3D":
        center = getattr(surf, "center")
        a, b = getattr(surf, "a"), getattr(surf, "b")
        zs = np.linspace(0.0, getattr(surf, "max_height"), 14)
        thetas = np.linspace(0.0, 2.0 * np.pi, 28)
        zz, tt = np.meshgrid(zs, thetas)
        rr = np.sqrt(zz)
        x = center[0] + a * rr * np.cos(tt)
        y = center[1] + b * rr * np.sin(tt)
        z = center[2] + zz
        fig.add_trace(go.Surface(
            x=x, y=y, z=z, name=label, showscale=False, opacity=0.32,
            colorscale=surf_colorscale, hovertemplate=f"{label}<extra></extra>",
            lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
            showlegend=False,
        ))
    elif name == "Hyperboloid3D":
        center = getattr(surf, "center")
        a, b, c = getattr(surf, "a"), getattr(surf, "b"), getattr(surf, "c")
        zs = np.linspace(-getattr(surf, "max_z"), getattr(surf, "max_z"), 16)
        thetas = np.linspace(0.0, 2.0 * np.pi, 28)
        zz, tt = np.meshgrid(zs, thetas)
        rr = np.sqrt(1.0 + (zz / c)**2)
        x = center[0] + a * rr * np.cos(tt)
        y = center[1] + b * rr * np.sin(tt)
        z = center[2] + zz
        fig.add_trace(go.Surface(
            x=x, y=y, z=z, name=label, showscale=False, opacity=0.32,
            colorscale=surf_colorscale, hovertemplate=f"{label}<extra></extra>",
            lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
            showlegend=False,
        ))
    elif name == "CylinderWall3D":
        theta = np.linspace(0.0, 2.0 * np.pi, 36)
        cb = getattr(surf, "cb")
        r = getattr(surf, "r")
        h = getattr(surf, "h")
        z = np.linspace(cb[2], cb[2] + h, 10)
        th, zz = np.meshgrid(theta, z)
        x = cb[0] + r * np.cos(th)
        y = cb[1] + r * np.sin(th)
        fig.add_trace(go.Surface(
            x=x, y=y, z=zz, name=label, showscale=False, opacity=0.30,
            colorscale=surf_colorscale, hovertemplate=f"{label}<extra></extra>",
            lighting=dict(ambient=0.85, diffuse=0.3, specular=0.1, roughness=0.9),
            showlegend=False,
        ))
    elif name == "Disk3D":
        theta = np.linspace(0.0, 2.0 * np.pi, 24)
        radii = np.linspace(0.0, getattr(surf, "radius"), 6)
        rr, tt = np.meshgrid(radii, theta)
        normal = np.asarray(getattr(surf, "normal"), dtype=float)
        reference = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(normal, reference)
        u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(normal, u)
        center = np.asarray(getattr(surf, "center"))
        xyz = (
            center[:, None, None]
            + u[:, None, None] * (rr * np.cos(tt))[None, :, :]
            + v[:, None, None] * (rr * np.sin(tt))[None, :, :]
        )
        fig.add_trace(go.Surface(
            x=xyz[0], y=xyz[1], z=xyz[2], name=label, showscale=False,
            opacity=0.45 if surf.type == "RECEPTOR" else 0.28,
            colorscale=[[0, color], [1, color]], hovertemplate=f"{label}<extra></extra>",
            showlegend=False,
        ))


def _add_origin_indicator(fig: go.Figure, is_3d: bool = False) -> None:
    """Dibuja el origen de coordenadas analíticas con detalle dorado e indicador visual.

    Args:
        fig: Figura de Plotly receptora del marcador de origen.
        is_3d: Si es `True`, genera el trípode director en $\mathbb{R}^3$.
    """
    if is_3d:
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0], mode="markers+text", name="Origen (0, 0, 0)",
            text=["O (0, 0, 0)"], textposition="bottom center",
            textfont=dict(color=HIGHLIGHT, size=11, family="Inter, sans-serif"),
            marker=dict(size=6, color=HIGHLIGHT, symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="Origen de coordenadas: (0, 0, 0)<extra></extra>", showlegend=False,
        ))
        axis_len = 3.0
        # Eje +X (Coral)
        fig.add_trace(go.Scatter3d(
            x=[0, axis_len], y=[0, 0], z=[0, 0], mode="lines+text", text=["", "+X"],
            textposition="middle right", textfont=dict(color=RAY_INCIDENT, size=11),
            line=dict(color=RAY_INCIDENT, width=3.5), hoverinfo="skip", showlegend=False,
        ))
        # Eje +Y (Aguamarina)
        fig.add_trace(go.Scatter3d(
            x=[0, 0], y=[0, axis_len], z=[0, 0], mode="lines+text", text=["", "+Y"],
            textposition="middle right", textfont=dict(color=WALL, size=11),
            line=dict(color=WALL, width=3.5), hoverinfo="skip", showlegend=False,
        ))
        # Eje +Z (Azul Cerúleo)
        fig.add_trace(go.Scatter3d(
            x=[0, 0], y=[0, 0], z=[0, axis_len], mode="lines+text", text=["", "+Z"],
            textposition="top center", textfont=dict(color=RAY_REFLECT, size=11),
            line=dict(color=RAY_REFLECT, width=3.5), hoverinfo="skip", showlegend=False,
        ))
    else:
        fig.add_trace(go.Scatter(
            x=[0], y=[0], mode="markers+text", name="Origen (0, 0)", text=["O (0, 0)"],
            textposition="bottom right", textfont=dict(color=HIGHLIGHT, size=11, family="Inter, sans-serif"),
            marker=dict(size=10, color=HIGHLIGHT, symbol="cross", line=dict(color=INK, width=1.5)),
            hovertemplate="Origen de coordenadas: (0, 0)<extra></extra>", showlegend=False,
        ))


# ==============================================================================
# Lienzo cartesiano principal (2D y 3D)
# ==============================================================================

def plot_scene(
    surfaces: Sequence[Surface],
    rays: Sequence[Ray],
    is_3d: bool = False,
    max_time_dist: float = float("inf"),
    source_position: Optional[Union[np.ndarray, Sequence[float]]] = None,
    beam_direction: Optional[Union[np.ndarray, Sequence[float]]] = None,
    beam_direction_3d: Optional[Union[np.ndarray, Sequence[float]]] = None,
    aperture_degrees: float = 0.0,
    beam_length: float = 25.0,
    ray_count: int = 7,
    selected_ray_index: Optional[int] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Construye la escena cartesiana completa con superficies, rayos y leyendas.

    Distingue cromáticamente entre rayos incidentes (coral `#F27868`) y rayos
    reflejados (azul cerúleo `#5B9BD5`), marcadores de impacto analíticos
    (dorado `#C8A258`) y superficie reflectante (aguamarina `#5AC4AC`).

    Args:
        surfaces: Colección de superficies reflectoras de la escena.
        rays: Conjunto de rayos calculados en la simulación cinemática.
        is_3d: Indica si el renderizado debe efectuarse en espacio $\mathbb{R}^3$.
        max_time_dist: Límite de distancia visible del frente de onda temporal.
        source_position: Coordenadas espaciales del emisor luminario.
        beam_direction: Vector director 2D para visualización en modo previo.
        beam_direction_3d: Vector director 3D para visualización en modo previo.
        aperture_degrees: Apertura angular del haz en grados sexagesimales.
        beam_length: Alcance máximo para el cálculo de la vista previa.
        ray_count: Cantidad total de rayos emitidos en el haz.
        selected_ray_index: Índice del rayo con foco destacado activo (o `None`).
        title: Título descriptivo del lienzo superior.

    Returns:
        Instancia de `go.Figure` configurada con tema claro de alta fidelidad.
    """
    fig = go.Figure()

    # Indicador de origen analítico en dorado
    _add_origin_indicator(fig, is_3d=is_3d)

    # Superficies geométricas en aguamarina
    for surf in surfaces:
        is_surf_3d = type(surf).__name__.endswith("3D") or (type(surf).__name__ == "RotatedSurface3D")
        if is_3d and is_surf_3d:
            _add_3d_surface(fig, surf)
        elif not is_3d and not is_surf_3d:
            _add_2d_surface(fig, surf)

    # Renderizado de trayectorias con distinción analítica de segmentos
    has_selection = (selected_ray_index is not None and 0 <= selected_ray_index < len(rays))
    if has_selection:
        ordered_indices = [idx for idx in range(len(rays)) if idx != selected_ray_index] + [selected_ray_index]
    else:
        ordered_indices = list(range(len(rays)))

    for ray_index in ordered_indices:
        ray = rays[ray_index]
        is_selected = (has_selection and ray_index == selected_ray_index)
        pts = interpolate_ray_history(ray.history, max_time_dist)
        if len(pts) < 2:
            continue
        if is_3d and pts.shape[1] < 3:
            continue
        if not is_3d and pts.shape[1] > 2:
            pts = pts[:, :2]

        ray_bounces = len(ray.history) - 1
        ray_dist = ray.history[-1][3] if ray.history else 0.0

        # Separación: Segmento 0 es incidente; Segmentos posteriores son reflejados
        pts_inc = pts[:2]
        pts_ref = pts[1:] if len(pts) > 2 else None

        if has_selection:
            if is_selected:
                color_inc = HIGHLIGHT
                color_ref = HIGHLIGHT
                line_w = 6.0 if is_3d else 4.2
                opacity = 1.0
            else:
                color_inc = RAY_GHOST
                color_ref = RAY_GHOST
                line_w = 1.8 if is_3d else 1.5
                opacity = 0.32
        else:
            color_inc = RAY_INCIDENT
            color_ref = RAY_REFLECT
            line_w = 3.2 if is_3d else 2.4
            opacity = 0.88

        hover_text_inc = f"Rayo {ray_index + 1} (Incidente)"
        hover_text_ref = f"Rayo {ray_index + 1} (Reflejado) · {ray_bounces} imp. · {ray_dist:.1f} u"

        if is_3d:
            # Trazo incidente 3D
            fig.add_trace(go.Scatter3d(
                x=pts_inc[:, 0], y=pts_inc[:, 1], z=pts_inc[:, 2], mode="lines",
                name="Rayos incidentes" if (not has_selection and ray_index == 0) else (f"Rayo {ray_index + 1} (Foco)" if is_selected else None),
                legendgroup="incidente" if not has_selection else f"ray_{ray_index}",
                showlegend=(not has_selection and ray_index == 0) or is_selected,
                line=dict(color=color_inc, width=line_w), opacity=opacity,
                text=[hover_text_inc] * len(pts_inc),
                hoverinfo="text" if (not has_selection or is_selected) else "skip",
            ))
            # Trazo reflejado 3D
            if pts_ref is not None:
                fig.add_trace(go.Scatter3d(
                    x=pts_ref[:, 0], y=pts_ref[:, 1], z=pts_ref[:, 2], mode="lines",
                    name="Rayos reflejados" if (not has_selection and ray_index == 0) else None,
                    legendgroup="reflejado" if not has_selection else f"ray_{ray_index}",
                    showlegend=(not has_selection and ray_index == 0),
                    line=dict(color=color_ref, width=line_w), opacity=opacity,
                    text=[hover_text_ref] * len(pts_ref),
                    hoverinfo="text" if (not has_selection or is_selected) else "skip",
                ))
            # Impactos destacados 3D
            imp_pts = [pt for d, pt in zip(getattr(ray, "impact_distances", []), getattr(ray, "impact_points", [])) if d <= max_time_dist + 1e-5]
            if imp_pts:
                imp_arr = np.asarray(imp_pts, dtype=float)
                if imp_arr.shape[1] >= 3:
                    fig.add_trace(go.Scatter3d(
                        x=imp_arr[:, 0], y=imp_arr[:, 1], z=imp_arr[:, 2], mode="markers",
                        marker=dict(
                            size=6.5 if is_selected else (3.5 if has_selection else 4.5),
                            color=HIGHLIGHT if (not has_selection or is_selected) else RAY_GHOST,
                            symbol="circle", line=dict(color="#FFFFFF", width=1.5 if is_selected else 0.8),
                        ),
                        opacity=opacity, showlegend=False,
                        hoverinfo="skip" if (has_selection and not is_selected) else "text",
                        text=[f"Impacto · Rayo {ray_index + 1}"] * len(imp_pts),
                    ))
        else:
            # Trazo incidente 2D
            fig.add_trace(go.Scatter(
                x=pts_inc[:, 0], y=pts_inc[:, 1], mode="lines",
                name="Rayos incidentes" if (not has_selection and ray_index == 0) else (f"Rayo {ray_index + 1} (Foco)" if is_selected else None),
                legendgroup="incidente" if not has_selection else f"ray_{ray_index}",
                showlegend=(not has_selection and ray_index == 0) or is_selected,
                line=dict(color=color_inc, width=line_w), opacity=opacity,
                text=[hover_text_inc] * len(pts_inc),
                hoverinfo="text" if (not has_selection or is_selected) else "skip",
            ))
            # Trazo reflejado 2D
            if pts_ref is not None:
                fig.add_trace(go.Scatter(
                    x=pts_ref[:, 0], y=pts_ref[:, 1], mode="lines",
                    name="Rayos reflejados" if (not has_selection and ray_index == 0) else None,
                    legendgroup="reflejado" if not has_selection else f"ray_{ray_index}",
                    showlegend=(not has_selection and ray_index == 0),
                    line=dict(color=color_ref, width=line_w), opacity=opacity,
                    text=[hover_text_ref] * len(pts_ref),
                    hoverinfo="text" if (not has_selection or is_selected) else "skip",
                ))
            # Impactos destacados 2D
            imp_pts = [pt for d, pt in zip(getattr(ray, "impact_distances", []), getattr(ray, "impact_points", [])) if d <= max_time_dist + 1e-5]
            if imp_pts:
                imp_arr = np.asarray(imp_pts, dtype=float)
                fig.add_trace(go.Scatter(
                    x=imp_arr[:, 0], y=imp_arr[:, 1], mode="markers",
                    marker=dict(
                        size=7.5 if is_selected else (4.5 if has_selection else 5.5),
                        color=HIGHLIGHT if (not has_selection or is_selected) else RAY_GHOST,
                        symbol="circle", line=dict(color="#FFFFFF", width=1.5 if is_selected else 0.8),
                    ),
                    opacity=opacity, showlegend=False,
                    hoverinfo="skip" if (has_selection and not is_selected) else "text",
                    text=[f"Impacto · Rayo {ray_index + 1}"] * len(imp_pts),
                ))

    # Origen de emisión
    origins = [np.asarray(ray.history[0][0], dtype=float) for ray in rays if ray.history]
    origin = origins[0] if origins else (
        np.asarray(source_position, dtype=float) if source_position is not None else None
    )
    if origin is not None:
        if is_3d and len(origin) < 3:
            origin = np.array([origin[0], origin[1], 0.0])
        elif not is_3d and len(origin) > 2:
            origin = origin[:2]

    # Líneas de vista previa analítica cuando no hay simulación activa
    if origin is not None and not rays:
        if not is_3d and beam_direction is not None:
            center = np.asarray(beam_direction, dtype=float)
            center /= max(np.linalg.norm(center), 1e-12)
            center_angle = np.arctan2(center[1], center[0])
            full_circle = np.isclose(float(aperture_degrees), 360.0)
            angles = (
                [center_angle]
                if ray_count == 1
                else np.linspace(
                    center_angle - np.radians(aperture_degrees) / 2.0,
                    center_angle + np.radians(aperture_degrees) / 2.0,
                    ray_count,
                    endpoint=not full_circle,
                )
            )
            for angle in angles:
                direction = np.array([np.cos(angle), np.sin(angle)])
                distance = _preview_distance(origin[:2], direction, surfaces, float(beam_length))
                endpoint = origin[:2] + distance * direction
                fig.add_trace(go.Scatter(
                    x=[origin[0], endpoint[0]], y=[origin[1], endpoint[1]], mode="lines",
                    line=dict(color=RAY_INCIDENT, width=2.4 if ray_count > 1 else 3.2, dash="dot"),
                    name="Vista previa incidente", showlegend=False, hoverinfo="skip",
                ))
        elif is_3d and beam_direction_3d is not None:
            direction = np.asarray(beam_direction_3d, dtype=float)
            direction /= max(np.linalg.norm(direction), 1e-12)
            center_distance = _preview_distance(origin[:3], direction, surfaces, float(beam_length))
            endpoint = origin[:3] + center_distance * direction

            if ray_count == 1:
                fig.add_trace(go.Scatter3d(
                    x=[origin[0], endpoint[0]], y=[origin[1], endpoint[1]], z=[origin[2], endpoint[2]],
                    mode="lines", line=dict(color=RAY_INCIDENT, width=4.5),
                    name="Vista previa incidente", showlegend=False, hoverinfo="skip",
                ))
            else:
                if float(aperture_degrees) >= 360.0 - 1e-9:
                    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
                    for index in range(ray_count):
                        z_comp = 1.0 - 2.0 * ((index + 0.5) / ray_count)
                        radial = float(np.sqrt(max(0.0, 1.0 - z_comp * z_comp)))
                        phi = index * golden_angle
                        ray_dir = np.array([radial * np.cos(phi), radial * np.sin(phi), z_comp])
                        dist = _preview_distance(origin[:3], ray_dir, surfaces, float(beam_length))
                        ep = origin[:3] + dist * ray_dir
                        fig.add_trace(go.Scatter3d(
                            x=[origin[0], ep[0]], y=[origin[1], ep[1]], z=[origin[2], ep[2]],
                            mode="lines", line=dict(color=RAY_INCIDENT, width=2.6, dash="dot"),
                            showlegend=False, hoverinfo="skip",
                        ))
                else:
                    half_angle = np.radians(float(aperture_degrees)) / 2.0
                    ref_v = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                    u = np.cross(direction, ref_v)
                    u /= max(np.linalg.norm(u), 1e-12)
                    v = np.cross(direction, u)
                    phi_angles = np.linspace(0.0, 2.0 * np.pi, 16)
                    for angle in phi_angles:
                        edge_dir = np.cos(half_angle) * direction + np.sin(half_angle) * (np.cos(angle) * u + np.sin(angle) * v)
                        edge_dist = _preview_distance(origin[:3], edge_dir, surfaces, float(beam_length))
                        ep = origin[:3] + edge_dist * edge_dir
                        fig.add_trace(go.Scatter3d(
                            x=[origin[0], ep[0]], y=[origin[1], ep[1]], z=[origin[2], ep[2]],
                            mode="lines", line=dict(color=RAY_INCIDENT, width=1.6, dash="dot"),
                            showlegend=False, hoverinfo="skip",
                        ))
                    fig.add_trace(go.Scatter3d(
                        x=[origin[0], endpoint[0]], y=[origin[1], endpoint[1]], z=[origin[2], endpoint[2]],
                        mode="lines", line=dict(color=RAY_INCIDENT, width=3.8),
                        showlegend=False, hoverinfo="skip",
                    ))

    # Marcador distintivo del emisor
    if origin is not None:
        source_label = "Emisor"
        if is_3d and len(origin) >= 3:
            fig.add_trace(go.Scatter3d(
                x=[origin[0]], y=[origin[1]], z=[origin[2]], mode="markers+text", name=source_label,
                text=[source_label], textposition="top center",
                textfont=dict(color=INK, size=11, family="Inter, sans-serif"),
                marker=dict(size=7, color=RAY_INCIDENT, symbol="circle", line=dict(color="#FFFFFF", width=1.5)),
                hovertemplate=f"{source_label}<extra></extra>",
            ))
        elif not is_3d:
            fig.add_trace(go.Scatter(
                x=[origin[0]], y=[origin[1]], mode="markers+text", name=source_label,
                text=[source_label], textposition="top center",
                textfont=dict(color=INK, size=11, family="Inter, sans-serif"),
                marker=dict(size=11, color=RAY_INCIDENT, symbol="circle", line=dict(color="#FFFFFF", width=2.0)),
                hovertemplate=f"{source_label}<extra></extra>",
            ))

    # Leyenda semántica
    present_types = {surf.type for surf in surfaces}
    legend_items = [("PARED", WALL, "Superficie reflectante")]
    if "RECEPTOR" in present_types:
        legend_items.append(("RECEPTOR", RECEIVER, "Receptor"))
    if "ABERTURA" in present_types:
        legend_items.append(("ABERTURA", ESCAPE, "Abertura / escape"))

    for _, leg_color, legend_name in legend_items:
        if is_3d:
            fig.add_trace(go.Scatter3d(
                x=[None], y=[None], z=[None], mode="lines", name=legend_name,
                line=dict(color=leg_color, width=4), showlegend=True,
            ))
        else:
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="lines", name=legend_name,
                line=dict(color=leg_color, width=4), showlegend=True,
            ))

    # Configuración de diseño base en tema claro (plotly_white)
    base_layout: Dict[str, Any] = dict(
        template="plotly_white",
        height=620 if is_3d else 570,
        margin=dict(l=16, r=16, t=90, b=20),
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(248, 250, 252, 0.95)",
            bordercolor=GRID,
            borderwidth=1,
            font=dict(size=11, color=INK),
            itemsizing="constant",
        ),
        hoverlabel=dict(bgcolor=BG_PAPER, bordercolor=HIGHLIGHT, font_color=INK),
        uirevision=f"luxsim-view-{is_3d}",
    )

    if title:
        base_layout["title"] = dict(
            text=title,
            font=dict(size=14, color=INK, family="Inter, sans-serif"),
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="top",
        )

    if is_3d:
        axis_common_3d: Dict[str, Any] = dict(
            backgroundcolor=BG_PAPER,
            gridcolor=GRID,
            zeroline=True,
            zerolinecolor=GRID,
            zerolinewidth=1.5,
            showbackground=True,
            title_font=dict(size=12, color=INK),
            tickfont=dict(size=10, color=INK),
        )
        fig.update_layout(
            **base_layout,
            scene=dict(
                bgcolor=BG_PLOT,
                aspectmode="data",
                xaxis=dict(title="Eje X", **axis_common_3d),
                yaxis=dict(title="Eje Y", **axis_common_3d),
                zaxis=dict(title="Eje Z", **axis_common_3d),
                camera=dict(eye=dict(x=1.65, y=1.75, z=1.35)),
            ),
        )
    else:
        axis_common_2d: Dict[str, Any] = dict(
            showgrid=True,
            gridcolor=GRID,
            zeroline=True,
            zerolinecolor=GRID,
            zerolinewidth=1.5,
            showline=True,
            linecolor="#CBD5E1",
            title_font=dict(size=12, color=INK),
            tickfont=dict(size=10, color=INK),
        )
        fig.update_layout(
            **base_layout,
            xaxis=dict(title="Eje X", **axis_common_2d),
            yaxis=dict(title="Eje Y", scaleanchor="x", scaleratio=1, **axis_common_2d),
        )
    return fig


# ==============================================================================
# Lienzo polar (r, θ)
# ==============================================================================

def plot_scene_polar(
    surfaces: Sequence[Surface],
    rays: Sequence[Ray],
    max_time_dist: float = 35.0,
    source_position: Union[np.ndarray, Sequence[float]] = (0.0, 0.0),
    selected_ray_index: Optional[int] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Genera una visualización analítica completa en coordenadas polares $(r, \\theta)$.

    Configura divisiones angulares cada 30°, grillas concéntricas suaves con
    etiquetas radiales legibles, un marcador dorado en el polo $(0, 0)$, emisor
    en diamante coral y distinción de trayectorias.

    Ecuaciones de transformación:
        $$r = \sqrt{x^2 + y^2},\quad \theta = \operatorname{arctan2}(y, x) \pmod{360^\circ}$$

    Args:
        surfaces: Superficies reflectantes presentes en el plano 2D.
        rays: Rayos propagados resultantes de la simulación.
        max_time_dist: Límite actual del frente de onda observable.
        source_position: Posición cartesiana del emisor para conversión a polar.
        selected_ray_index: Índice del rayo enfocado individualmente (o `None`).
        title: Título superior del gráfico polar.

    Returns:
        Instancia de `go.Figure` con configuración polar `plotly_white`.
    """
    fig = go.Figure()

    # 1. Trazado de contornos de superficies en coordenadas polares (aguamarina #5AC4AC)
    for surf in surfaces:
        color = _surface_color(surf)
        label = _surface_label(surf)
        sname = type(surf).__name__

        curves_xy: List[Tuple[np.ndarray, np.ndarray]] = []
        if sname == "RotatedSurface2D":
            base = getattr(surf, "base_surface")
            bname = type(base).__name__
            c = getattr(surf, "center")
            cos_t = np.cos(getattr(surf, "angle_rad"))
            sin_t = np.sin(getattr(surf, "angle_rad"))

            def rot_polar_pts(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                return c[0] + cos_t * (xs - c[0]) - sin_t * (ys - c[1]), c[1] + sin_t * (xs - c[0]) + cos_t * (ys - c[1])

            if bname == "Circle2D":
                th = np.linspace(0.0, 2.0 * np.pi, 200)
                curves_xy.append(rot_polar_pts(base.center[0] + base.radius * np.cos(th), base.center[1] + base.radius * np.sin(th)))
            elif bname == "Ellipse2D":
                th = np.linspace(0.0, 2.0 * np.pi, 200)
                curves_xy.append(rot_polar_pts(base.center[0] + base.rx * np.cos(th), base.center[1] + base.ry * np.sin(th)))
            elif bname == "Parabola2D":
                xs = np.linspace(-base.max_x, base.max_x, 200)
                curves_xy.append(rot_polar_pts(base.center[0] + xs, base.center[1] + (xs**2) / (4.0 * base.p)))
            elif bname == "Hyperbola2D":
                ys = np.linspace(-base.max_y, base.max_y, 120)
                curves_xy.append(rot_polar_pts(base.center[0] + base.a * np.sqrt(1.0 + (ys**2) / (base.b**2)), base.center[1] + ys))
                curves_xy.append(rot_polar_pts(base.center[0] - base.a * np.sqrt(1.0 + (ys**2) / (base.b**2)), base.center[1] + ys))

        elif sname == "GeneralConic2D":
            th_grid = np.linspace(0.0, 2.0 * np.pi, 360)
            a_th = getattr(surf, "A") * np.cos(th_grid)**2 + getattr(surf, "B") * np.cos(th_grid) * np.sin(th_grid) + getattr(surf, "C") * np.sin(th_grid)**2
            b_th = getattr(surf, "D") * np.cos(th_grid) + getattr(surf, "E") * np.sin(th_grid)
            c_th = getattr(surf, "F")
            disc = b_th**2 - 4.0 * a_th * c_th
            valid = disc >= 0
            for sign in (+1, -1):
                r_cand = np.full_like(th_grid, np.nan)
                mask = valid & (abs(a_th) > 1e-10)
                r_cand[mask] = (-b_th[mask] + sign * np.sqrt(disc[mask])) / (2.0 * a_th[mask])
                pos_mask = (r_cand > 0) & (r_cand <= getattr(surf, "bbox", 15.0) * 1.5)
                if np.any(pos_mask):
                    r_p = r_cand[pos_mask]
                    th_p = np.degrees(th_grid[pos_mask]) % 360
                    fig.add_trace(go.Scatterpolar(
                        r=r_p, theta=th_p, mode="lines",
                        line=dict(color=color, width=2.8), name=label,
                        hovertemplate="Cónica general<br>r = %{r:.2f} u<br>θ = %{theta:.1f}°<extra></extra>",
                        showlegend=False,
                    ))

        elif sname == "Circle2D":
            th = np.linspace(0.0, 2.0 * np.pi, 200)
            center = getattr(surf, "center")
            radius = getattr(surf, "radius")
            curves_xy.append((center[0] + radius * np.cos(th), center[1] + radius * np.sin(th)))
        elif sname == "Ellipse2D":
            th = np.linspace(0.0, 2.0 * np.pi, 200)
            center = getattr(surf, "center")
            curves_xy.append((center[0] + getattr(surf, "rx") * np.cos(th), center[1] + getattr(surf, "ry") * np.sin(th)))
        elif sname == "Parabola2D":
            center = getattr(surf, "center")
            max_x = getattr(surf, "max_x")
            p = getattr(surf, "p")
            xs = np.linspace(-max_x, max_x, 200)
            curves_xy.append((center[0] + xs, center[1] + (xs**2) / (4.0 * p)))
        elif sname == "Hyperbola2D":
            center = getattr(surf, "center")
            a, b = getattr(surf, "a"), getattr(surf, "b")
            max_y = getattr(surf, "max_y")
            ys = np.linspace(-max_y, max_y, 120)
            curves_xy.append((center[0] + a * np.sqrt(1.0 + (ys**2) / (b**2)), center[1] + ys))
            curves_xy.append((center[0] - a * np.sqrt(1.0 + (ys**2) / (b**2)), center[1] + ys))

        for cx, cy in curves_xy:
            r_arr = np.sqrt(cx**2 + cy**2)
            th_arr = np.degrees(np.arctan2(cy, cx)) % 360
            fig.add_trace(go.Scatterpolar(
                r=r_arr, theta=th_arr, mode="lines",
                line=dict(color=color, width=2.8), name=label, showlegend=False,
                hovertemplate=f"{label}<br>r = %{{r:.2f}} u<br>θ = %{{theta:.1f}}°<extra></extra>",
            ))

    # 2. Marcador dorado en el polo de coordenadas (r = 0, θ = 0)
    fig.add_trace(go.Scatterpolar(
        r=[0.0], theta=[0.0], mode="markers+text",
        marker=dict(size=12, color=HIGHLIGHT, symbol="cross", line=dict(color=INK, width=1.5)),
        text=["Polo (0,0)"], textposition="top right",
        textfont=dict(color=HIGHLIGHT, size=11, family="Inter, sans-serif"),
        name="Polo (0, 0)", hovertemplate="Polo del sistema polar: r = 0<extra></extra>",
        showlegend=False,
    ))

    # 3. Marcador coral distintivo para el emisor óptico
    source_arr = np.asarray(source_position, dtype=float)
    r_src = float(np.sqrt(source_arr[0]**2 + source_arr[1]**2))
    th_src = float(np.degrees(np.arctan2(source_arr[1], source_arr[0])) % 360)
    fig.add_trace(go.Scatterpolar(
        r=[r_src], theta=[th_src], mode="markers+text",
        marker=dict(size=12, color=RAY_INCIDENT, symbol="diamond", line=dict(color="#FFFFFF", width=2.0)),
        name="Emisor", text=["Emisor"], textposition="top right",
        textfont=dict(color=RAY_INCIDENT, size=11, family="Inter, sans-serif"),
        hovertemplate=f"Emisor (Fuente)<br>r = {r_src:.2f} u<br>θ = {th_src:.1f}°<extra></extra>",
        showlegend=False,
    ))

    # 4. Trazado de rayos discretizados en polar
    if rays:
        has_selection = (selected_ray_index is not None and 0 <= selected_ray_index < len(rays))
        if has_selection:
            ordered_indices = [idx for idx in range(len(rays)) if idx != selected_ray_index] + [selected_ray_index]
        else:
            ordered_indices = list(range(len(rays)))

        for i in ordered_indices:
            r = rays[i]
            pts = interpolate_ray_history(r.history, max_time_dist)
            if len(pts) < 2:
                continue

            is_selected = (has_selection and i == selected_ray_index)
            if has_selection:
                if is_selected:
                    line_color_inc = HIGHLIGHT
                    line_color_ref = HIGHLIGHT
                    line_width = 4.0
                    opacity = 1.0
                else:
                    line_color_inc = RAY_GHOST
                    line_color_ref = RAY_GHOST
                    line_width = 1.6
                    opacity = 0.32
            else:
                line_color_inc = RAY_INCIDENT
                line_color_ref = RAY_REFLECT
                line_width = 2.4
                opacity = 0.88

            # Sub-muestreo paramétrico a lo largo de los segmentos para preservar curvatura polar
            pts_inc = pts[:2]
            pts_ref = pts[1:] if len(pts) > 2 else None

            def sample_polar(segment_pts: np.ndarray) -> Tuple[List[float], List[float]]:
                polar_r: List[float] = []
                polar_th: List[float] = []
                for s_idx in range(len(segment_pts) - 1):
                    p_start, p_end = segment_pts[s_idx], segment_pts[s_idx + 1]
                    sub_samples = np.linspace(p_start, p_end, 12)
                    r_sub = np.sqrt(sub_samples[:, 0]**2 + sub_samples[:, 1]**2)
                    th_sub = np.degrees(np.arctan2(sub_samples[:, 1], sub_samples[:, 0])) % 360
                    polar_r.extend(r_sub.tolist())
                    polar_th.extend(th_sub.tolist())
                return polar_r, polar_th

            r_inc, th_inc = sample_polar(pts_inc)
            fig.add_trace(go.Scatterpolar(
                r=r_inc, theta=th_inc, mode="lines",
                line=dict(color=line_color_inc, width=line_width), opacity=opacity,
                name=f"Rayo {i + 1} (Incidente)", showlegend=False,
                hovertemplate=f"Rayo {i + 1} (Incidente)<br>r = %{{r:.2f}} u<br>θ = %{{theta:.1f}}°<extra></extra>",
            ))

            if pts_ref is not None and len(pts_ref) >= 2:
                r_ref, th_ref = sample_polar(pts_ref)
                fig.add_trace(go.Scatterpolar(
                    r=r_ref, theta=th_ref, mode="lines",
                    line=dict(color=line_color_ref, width=line_width), opacity=opacity,
                    name=f"Rayo {i + 1} (Reflejado)", showlegend=False,
                    hovertemplate=f"Rayo {i + 1} (Reflejado)<br>r = %{{r:.2f}} u<br>θ = %{{theta:.1f}}°<extra></extra>",
                ))

            # Marcadores de impacto polar
            imp_pts = [pt for d, pt in zip(getattr(r, "impact_distances", []), getattr(r, "impact_points", [])) if d <= max_time_dist + 1e-5]
            if imp_pts:
                imp_r = [np.sqrt(p[0]**2 + p[1]**2) for p in imp_pts]
                imp_th = [np.degrees(np.arctan2(p[1], p[0])) % 360 for p in imp_pts]
                fig.add_trace(go.Scatterpolar(
                    r=imp_r, theta=imp_th, mode="markers",
                    marker=dict(
                        size=7 if is_selected else (4.5 if has_selection else 5.5),
                        color=HIGHLIGHT if (not has_selection or is_selected) else RAY_GHOST,
                        symbol="circle", line=dict(color="#FFFFFF", width=1.4 if is_selected else 0.8),
                    ),
                    opacity=opacity, showlegend=False,
                    hovertemplate=f"Impacto (Rayo {i + 1})<br>r = %{{r:.2f}} u<br>θ = %{{theta:.1f}}°<extra></extra>",
                ))

    # Configuración del diseño polar: divisiones angulares cada 30°, grillas concéntricas y etiquetas radiales
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        polar=dict(
            bgcolor=BG_PLOT,
            radialaxis=dict(
                visible=True,
                showline=True,
                linecolor="#CBD5E1",
                gridcolor=GRID,
                angle=90,
                tickfont=dict(color=INK, size=10, family="Inter, sans-serif"),
                ticksuffix=" u",
                nticks=8,
                showticklabels=True,
                tickcolor="#CBD5E1",
                linewidth=1.2,
                gridwidth=1.0,
            ),
            angularaxis=dict(
                visible=True,
                showline=True,
                linecolor="#CBD5E1",
                gridcolor=GRID,
                tickfont=dict(color=INK, size=11, family="Inter, sans-serif"),
                direction="counterclockwise",
                rotation=0,
                dtick=30,
                tickcolor="#CBD5E1",
                linewidth=1.2,
                gridwidth=1.0,
            ),
        ),
        height=590,
        margin=dict(l=24, r=24, t=75, b=24),
        font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=12),
        uirevision="luxsim-view-polar",
        legend=dict(
            bgcolor="rgba(248, 250, 252, 0.95)",
            bordercolor=GRID,
            borderwidth=1,
            font=dict(size=11, color=INK),
        ),
        hoverlabel=dict(bgcolor=BG_PAPER, bordercolor=HIGHLIGHT, font_color=INK),
    )

    if title:
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=14, color=INK, family="Inter, sans-serif"),
                x=0.5,
                xanchor="center",
                y=0.98,
                yanchor="top",
            )
        )
    return fig

