"""Módulo de modelado de superficies y geometría analítica para MIRAGE.

Define la jerarquía de superficies reflectoras, absorbentes y receptoras en 2D y 3D.
Implementa las ecuaciones canónicas, ordinarias y generales de secciones cónicas
(circunferencia, elipse, parábola, hipérbola) y superficies cuádricas analíticas
(esfera, elipsoide, paraboloide e hiperboloide), así como algoritmos analíticos
de intersección rayo-superficie mediante discriminantes cuadráticos y cálculo
exacto de vectores normales derivados del gradiente $\nabla F$.

Fundamentos matemáticos:
    - Secciones cónicas 2D ordinarias y canónicas:
      - Circunferencia: $(x-h)^2 + (y-k)^2 = r^2$
      - Elipse: $\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} = 1$
      - Parábola: $(x-h)^2 = 4p(y-k)$
      - Hipérbola: $\frac{(x-h)^2}{a^2} - \frac{(y-k)^2}{b^2} = 1$
      - Ecuación general: $Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0$
    - Superficies cuádricas 3D:
      - Elipsoide: $\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} + \frac{(z-l)^2}{c^2} = 1$
      - Paraboloide elíptico: $\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} = z-l$
      - Hiperboloide de una hoja: $\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} - \frac{(z-l)^2}{c^2} = 1$
    - Intersección analítica rayo-superficie:
      Sustituyendo $\vec{P}(t) = \vec{P}_0 + t\hat{d}$ en la ecuación implícita $F(\vec{P}) = 0$,
      se obtiene una ecuación algebraica cuadrática $a t^2 + b t + c = 0$.
      Las soluciones válidas corresponden a $t > \varepsilon$ con discriminante $\Delta = b^2 - 4ac \ge 0$.
    - Cálculo de normal unitaria:
      $$\hat{N} = \frac{\nabla F(\vec{P}_{\text{hit}})}{\|\nabla F(\vec{P}_{\text{hit}})\|}$$
      orientada de forma que $\hat{N} \cdot \hat{d} < 0$.
"""

from typing import List, Optional, Sequence, Tuple, Union
import numpy as np

from .vectors import normalize


class SurfaceType:
    """Clasificación tipológica de una superficie en el dominio de simulación."""
    WALL: str = "PARED"
    RECEIVER: str = "RECEPTOR"
    ESCAPE: str = "ABERTURA"


class Surface:
    """Clase base abstracta para toda entidad geométrica en MIRAGE.

    Attributes:
        reflectivity: Coeficiente de reflectividad energética $\rho \in [0.0, 1.0]$.
        type: Cadena identificadora del comportamiento de interacción (WALL, RECEIVER, ESCAPE).
    """

    def __init__(
        self,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa los atributos fundamentales de la superficie.

        Args:
            reflectivity: Fracción de energía conservada tras la reflexión.
            surface_type: Tipo de frontera (PARED, RECEPTOR o ABERTURA).
        """
        self.reflectivity: float = float(np.clip(reflectivity, 0.0, 1.0))
        self.type: str = surface_type

    def intersect(
        self,
        ray_origin: Union[np.ndarray, Sequence[float]],
        ray_direction: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la distancia paramétrica $t$ y el vector normal de impacto.

        Args:
            ray_origin: Coordenadas de inicio del rayo $\vec{P}_0$.
            ray_direction: Vector director unitario $\hat{d}$.
            epsilon: Tolerancia numérica frente a auto-intersección.

        Returns:
            Tupla `(t, normal)` si hay colisión válida ($t > \varepsilon$), o `None`.

        Raises:
            NotImplementedError: Si la subclase no implementa la resolución analítica.
        """
        raise NotImplementedError("Las subclases deben implementar el método analítico intersect.")


class Segment2D(Surface):
    """Segmento de recta finito en el plano bidimensional $\mathbb{R}^2$.

    Definido paramétricamente por dos puntos extremos $\vec{P}_1$ y $\vec{P}_2$:
        $$\vec{P}(u) = \vec{P}_1 + u(\vec{P}_2 - \vec{P}_1),\quad u \in [0, 1]$$
    """

    def __init__(
        self,
        p1: Union[np.ndarray, Sequence[float]],
        p2: Union[np.ndarray, Sequence[float]],
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Construye un segmento 2D rectilíneo.

        Args:
            p1: Punto inicial del segmento $[x_1, y_1]$.
            p2: Punto final del segmento $[x_2, y_2]$.
            reflectivity: Coeficiente de reflexión especular.
            surface_type: Tipo de frontera (WALL, RECEIVER, ESCAPE).
        """
        super().__init__(reflectivity, surface_type)
        self.p1: np.ndarray = np.array(p1, dtype=float)
        self.p2: np.ndarray = np.array(p2, dtype=float)
        self.v: np.ndarray = self.p2 - self.p1
        self.length: float = float(np.linalg.norm(self.v))
        self.u: np.ndarray = self.v / max(self.length, 1e-12)
        self.normal: np.ndarray = normalize(np.array([-self.v[1], self.v[0]]))

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula analíticamente la intersección de una semirrecta con el segmento 2D."""
        ro_arr = np.array(ro[:2], dtype=float)
        rd_arr = np.array(rd[:2], dtype=float)

        cross_v_rd = self.v[0] * rd_arr[1] - self.v[1] * rd_arr[0]
        if abs(cross_v_rd) < 1e-10:
            return None

        w = ro_arr - self.p1
        t = (w[0] * self.v[1] - w[1] * self.v[0]) / cross_v_rd
        u = (w[0] * rd_arr[1] - w[1] * rd_arr[0]) / cross_v_rd

        if t > epsilon and (-1e-8 <= u <= 1.0 + 1e-8):
            n = self.normal if np.dot(self.normal, rd_arr) < 0 else -self.normal
            return float(t), n
        return None


class Circle2D(Surface):
    """Circunferencia analítica bidimensional en forma canónica u ordinaria.

    Ecuación cartesiana ordinaria:
        $$(x - h)^2 + (y - k)^2 = r^2$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        radius: float,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa una circunferencia en $\mathbb{R}^2$.

        Args:
            center: Coordenadas del centro $[h, k]$.
            radius: Radio de la circunferencia $r > 0$.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:2], dtype=float)
        self.radius: float = float(radius)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula analíticamente la colisión con la circunferencia resolviendo $\Delta = b^2 - 4ac$."""
        ro_arr = np.array(ro[:2], dtype=float)
        rd_arr = np.array(rd[:2], dtype=float)

        oc = ro_arr - self.center
        a = float(np.dot(rd_arr, rd_arr))
        b = 2.0 * float(np.dot(oc, rd_arr))
        c = float(np.dot(oc, oc)) - self.radius**2
        discriminant = b**2 - 4.0 * a * c

        if discriminant < 0:
            return None

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)

        t_hit: Optional[float] = None
        if t1 > epsilon:
            t_hit = float(t1)
        elif t2 > epsilon:
            t_hit = float(t2)

        if t_hit is not None:
            point = ro_arr + t_hit * rd_arr
            normal = normalize(point - self.center)
            if np.dot(normal, rd_arr) > 0:
                normal = -normal
            return t_hit, normal
        return None


class Ellipse2D(Surface):
    """Elipse 2D analítica con semiejes orientados a lo largo de los ejes coordenados.

    Ecuación cartesiana ordinaria:
        $$\\frac{(x - h)^2}{a^2} + \\frac{(y - k)^2}{b^2} = 1$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        rx: float,
        ry: float,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa una elipse en $\mathbb{R}^2$.

        Args:
            center: Coordenadas del centro $[h, k]$.
            rx: Semieje horizontal $a > 0$.
            ry: Semieje vertical $b > 0$.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:2], dtype=float)
        self.rx: float = max(float(rx), 1e-4)
        self.ry: float = max(float(ry), 1e-4)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-elipse mediante sustitución paramétrica y gradiente analítico."""
        ro_arr = np.array(ro[:2], dtype=float)
        rd_arr = np.array(rd[:2], dtype=float)

        oc = ro_arr - self.center
        a = (rd_arr[0] / self.rx)**2 + (rd_arr[1] / self.ry)**2
        if a < 1e-12:
            return None
        b = 2.0 * ((oc[0] * rd_arr[0]) / (self.rx**2) + (oc[1] * rd_arr[1]) / (self.ry**2))
        c = (oc[0] / self.rx)**2 + (oc[1] / self.ry)**2 - 1.0

        discriminant = b**2 - 4.0 * a * c
        if discriminant < 0:
            return None

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)

        t_hit = t1 if t1 > epsilon else (t2 if t2 > epsilon else None)
        if t_hit is not None:
            pt = ro_arr + t_hit * rd_arr
            # Gradiente de F(x, y) = ((x-h)/a)^2 + ((y-k)/b)^2 - 1
            grad = np.array([
                (pt[0] - self.center[0]) / (self.rx**2),
                (pt[1] - self.center[1]) / (self.ry**2),
            ])
            normal = normalize(grad)
            if np.dot(normal, rd_arr) > 0:
                normal = -normal
            return float(t_hit), normal
        return None


class Parabola2D(Surface):
    """Parábola 2D analítica orientada verticalmente hacia $+Y$ con altura acotada.

    Ecuación cartesiana ordinaria:
        $$(x - h)^2 = 4p(y - k),\quad y \in [k,\, k + h_{\max}]$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        p: float = 1.5,
        max_height: float = 8.0,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa una parábola en $\mathbb{R}^2$.

        Args:
            center: Coordenadas del vértice $[h, k]$.
            p: Parámetro de distancia focal focal $p > 0$.
            max_height: Altura máxima de corte de las ramas parabólicas.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:2], dtype=float)
        self.p: float = max(float(p), 0.05)
        self.max_height: float = max(float(max_height), 0.5)
        self.max_x: float = float(np.sqrt(4.0 * self.p * self.max_height))

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula analíticamente la colisión rayo-parábola con gradiente $\\nabla F = [2(x-h), -4p]$."""
        ro_arr = np.array(ro[:2], dtype=float)
        rd_arr = np.array(rd[:2], dtype=float)
        x0 = ro_arr[0] - self.center[0]
        y0 = ro_arr[1] - self.center[1]
        dx, dy = rd_arr[0], rd_arr[1]

        a = dx**2
        b = 2.0 * x0 * dx - 4.0 * self.p * dy
        c = x0**2 - 4.0 * self.p * y0

        ts: List[float] = []
        if abs(a) < 1e-12:
            if abs(b) > 1e-12:
                ts.append(-c / b)
        else:
            disc = b**2 - 4.0 * a * c
            if disc >= 0:
                s_disc = np.sqrt(disc)
                ts.append((-b - s_disc) / (2.0 * a))
                ts.append((-b + s_disc) / (2.0 * a))

        ts = sorted([t for t in ts if t > epsilon])
        for t in ts:
            pt = ro_arr + t * rd_arr
            y_rel = pt[1] - self.center[1]
            if -1e-6 <= y_rel <= self.max_height + 1e-6:
                grad = np.array([2.0 * (pt[0] - self.center[0]), -4.0 * self.p])
                normal = normalize(grad)
                if np.dot(normal, rd_arr) > 0:
                    normal = -normal
                return float(t), normal
        return None


class Hyperbola2D(Surface):
    """Hipérbola 2D analítica con ramas horizontales y extensión en $Y$ acotada.

    Ecuación cartesiana ordinaria:
        $$\\frac{(x - h)^2}{a^2} - \\frac{(y - k)^2}{b^2} = 1,\quad |y - k| \le y_{\max}$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        a: float = 4.0,
        b: float = 3.0,
        max_y: float = 6.0,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa una hipérbola en $\mathbb{R}^2$.

        Args:
            center: Coordenadas del centro $[h, k]$.
            a: Semieje real/transverso $a > 0$.
            b: Semieje imaginario/conjugado $b > 0$.
            max_y: Rango de extensión vertical $[-y_{\max}, y_{\max}]$.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:2], dtype=float)
        self.a: float = max(float(a), 0.2)
        self.b: float = max(float(b), 0.2)
        self.max_y: float = max(float(max_y), 0.5)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-hipérbola y su normal gradiente."""
        ro_arr = np.array(ro[:2], dtype=float)
        rd_arr = np.array(rd[:2], dtype=float)
        x0 = ro_arr[0] - self.center[0]
        y0 = ro_arr[1] - self.center[1]
        dx, dy = rd_arr[0], rd_arr[1]

        A = (dx / self.a)**2 - (dy / self.b)**2
        B = 2.0 * ((x0 * dx) / (self.a**2) - (y0 * dy) / (self.b**2))
        C = (x0 / self.a)**2 - (y0 / self.b)**2 - 1.0

        ts: List[float] = []
        if abs(A) < 1e-12:
            if abs(B) > 1e-12:
                ts.append(-C / B)
        else:
            disc = B**2 - 4.0 * A * C
            if disc >= 0:
                s_disc = np.sqrt(disc)
                ts.append((-B - s_disc) / (2.0 * A))
                ts.append((-B + s_disc) / (2.0 * A))

        ts = sorted([t for t in ts if t > epsilon])
        for t in ts:
            pt = ro_arr + t * rd_arr
            y_rel = abs(pt[1] - self.center[1])
            if y_rel <= self.max_y + 1e-6:
                grad = np.array([
                    2.0 * (pt[0] - self.center[0]) / (self.a**2),
                    -2.0 * (pt[1] - self.center[1]) / (self.b**2),
                ])
                normal = normalize(grad)
                if np.dot(normal, rd_arr) > 0:
                    normal = -normal
                return float(t), normal
        return None


class GeneralConic2D(Surface):
    """Cónica 2D en su forma cuadrática general implícita.

    Ecuación general:
        $$A x^2 + B xy + C y^2 + D x + E y + F = 0$$
    """

    def __init__(
        self,
        A: float = 1.0,
        B: float = 0.0,
        C: float = 1.0,
        D: float = 0.0,
        E: float = 0.0,
        F: float = -25.0,
        bbox: float = 15.0,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa una cónica general en $\mathbb{R}^2$.

        Args:
            A: Coeficiente del término cuadrático $x^2$.
            B: Coeficiente del término mixto $xy$.
            C: Coeficiente del término cuadrático $y^2$.
            D: Coeficiente del término lineal $x$.
            E: Coeficiente del término lineal $y$.
            F: Término independiente constante.
            bbox: Semiancho de la caja delimitadora espacial.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.A: float = float(A)
        self.B: float = float(B)
        self.C: float = float(C)
        self.D: float = float(D)
        self.E: float = float(E)
        self.F: float = float(F)
        self.bbox: float = float(bbox)
        self.center: np.ndarray = np.array([0.0, 0.0])

        det = 4.0 * self.A * self.C - self.B**2
        if abs(det) > 1e-8:
            cx = (self.B * self.E - 2.0 * self.C * self.D) / det
            cy = (self.B * self.D - 2.0 * self.A * self.E) / det
            if abs(cx) <= self.bbox and abs(cy) <= self.bbox:
                self.center = np.array([cx, cy])

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección sustituyendo la recta en la forma bilineal general."""
        ro_arr = np.asarray(ro[:2], dtype=float)
        rd_arr = np.asarray(rd[:2], dtype=float)
        x0, y0 = ro_arr[0], ro_arr[1]
        dx, dy = rd_arr[0], rd_arr[1]

        a = self.A * dx**2 + self.B * dx * dy + self.C * dy**2
        b = (
            2.0 * self.A * x0 * dx
            + self.B * (x0 * dy + y0 * dx)
            + 2.0 * self.C * y0 * dy
            + self.D * dx
            + self.E * dy
        )
        c = (
            self.A * x0**2
            + self.B * x0 * y0
            + self.C * y0**2
            + self.D * x0
            + self.E * y0
            + self.F
        )

        ts: List[float] = []
        if abs(a) < 1e-12:
            if abs(b) > 1e-12:
                ts.append(-c / b)
        else:
            disc = b**2 - 4.0 * a * c
            if disc >= 0:
                s_disc = np.sqrt(disc)
                ts.append((-b - s_disc) / (2.0 * a))
                ts.append((-b + s_disc) / (2.0 * a))

        ts = sorted([t for t in ts if t > epsilon])
        for t in ts:
            pt = ro_arr + t * rd_arr
            if abs(pt[0]) <= self.bbox and abs(pt[1]) <= self.bbox:
                grad = np.array([
                    2.0 * self.A * pt[0] + self.B * pt[1] + self.D,
                    self.B * pt[0] + 2.0 * self.C * pt[1] + self.E,
                ])
                norm_val = np.linalg.norm(grad)
                if norm_val > 1e-9:
                    normal = grad / norm_val
                    if np.dot(normal, rd_arr) > 0:
                        normal = -normal
                    return float(t), normal
        return None


class RotatedSurface2D(Surface):
    """Aplica una transformación isométrica de rotación a una superficie 2D.

    Ecuación de rotación matricial:
        $$\\vec{x}' = \\mathbf{R}(\\theta)(\\vec{x} - \\vec{C}) + \\vec{C}$$
    """

    def __init__(
        self,
        surface: Surface,
        angle_deg: float,
        center: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ) -> None:
        """Inicializa una rotación plana sobre una superficie base.

        Args:
            surface: Superficie 2D original a rotar.
            angle_deg: Ángulo de rotación $\\theta$ en grados sexagesimales.
            center: Punto pivote de rotación (por defecto el centro de la superficie).
        """
        super().__init__(surface.reflectivity, surface.type)
        self.base_surface: Surface = surface
        self.angle_deg: float = float(angle_deg)
        self.angle_rad: float = float(np.radians(self.angle_deg))
        self.center: np.ndarray = (
            np.array(center[:2], dtype=float)
            if center is not None
            else getattr(surface, "center", np.array([0.0, 0.0]))
        )
        c, s = np.cos(self.angle_rad), np.sin(self.angle_rad)
        self.R: np.ndarray = np.array([[c, -s], [s, c]])
        self.R_inv: np.ndarray = np.array([[c, s], [-s, c]])

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Transforma el rayo al sistema coordenado local, evalúa y proyecta la normal."""
        ro_arr = np.asarray(ro[:2], dtype=float)
        rd_arr = np.asarray(rd[:2], dtype=float)
        ro_local = self.center + self.R_inv @ (ro_arr - self.center)
        rd_local = self.R_inv @ rd_arr
        hit = self.base_surface.intersect(ro_local, rd_local, epsilon)
        if hit is not None:
            t, n_local = hit
            n_world = self.R @ n_local
            norm_val = np.linalg.norm(n_world)
            if norm_val > 1e-10:
                n_world = n_world / norm_val
            return float(t), n_world
        return None


class RectangularPlane3D(Surface):
    """Plano rectangular tridimensional acotado en $\mathbb{R}^3$."""

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        u_vec: Union[np.ndarray, Sequence[float]],
        v_vec: Union[np.ndarray, Sequence[float]],
        u_size: float,
        v_size: float,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un plano rectangular 3D.

        Args:
            center: Baricentro del plano $[x_c, y_c, z_c]$.
            u_vec: Vector director longitudinal.
            v_vec: Vector director transversal.
            u_size: Longitud del lado paralelo a $\vec{u}$.
            v_size: Longitud del lado paralelo a $\vec{v}$.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:3], dtype=float)
        self.u_dir: np.ndarray = normalize(np.array(u_vec[:3], dtype=float))
        self.v_dir: np.ndarray = normalize(np.array(v_vec[:3], dtype=float))
        self.normal: np.ndarray = normalize(np.cross(self.u_dir, self.v_dir))
        self.u_size: float = float(u_size)
        self.v_size: float = float(v_size)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-plano y comprueba pertenencia al contorno rectangular."""
        ro_arr = np.array(ro[:3], dtype=float)
        rd_arr = np.array(rd[:3], dtype=float)

        denom = float(np.dot(self.normal, rd_arr))
        if abs(denom) < 1e-10:
            return None

        t = float(np.dot(self.center - ro_arr, self.normal) / denom)
        if t <= epsilon:
            return None

        point = ro_arr + t * rd_arr
        w = point - self.center
        u_proj = float(np.dot(w, self.u_dir))
        v_proj = float(np.dot(w, self.v_dir))

        if abs(u_proj) <= self.u_size / 2.0 and abs(v_proj) <= self.v_size / 2.0:
            n = self.normal if denom < 0 else -self.normal
            return t, n
        return None


class Disk3D(Surface):
    """Disco circular plano en $\mathbb{R}^3$ definido por su centro, normal y radio."""

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        normal: Union[np.ndarray, Sequence[float]],
        radius: float,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un disco circular 3D.

        Args:
            center: Centro del disco $[x_c, y_c, z_c]$.
            normal: Vector normal al plano del disco.
            radius: Radio circular exterior.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:3], dtype=float)
        self.normal: np.ndarray = normalize(np.array(normal[:3], dtype=float))
        self.radius: float = float(radius)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-plano verificando la condición radial $\|\vec{P} - \vec{C}\| \le r$."""
        ro_arr = np.array(ro[:3], dtype=float)
        rd_arr = np.array(rd[:3], dtype=float)

        denom = float(np.dot(self.normal, rd_arr))
        if abs(denom) < 1e-10:
            return None

        t = float(np.dot(self.center - ro_arr, self.normal) / denom)
        if t <= epsilon:
            return None

        point = ro_arr + t * rd_arr
        if float(np.linalg.norm(point - self.center)) <= self.radius:
            n = self.normal if denom < 0 else -self.normal
            return t, n
        return None


class CylinderWall3D(Surface):
    """Pared cilíndrica vertical en $\mathbb{R}^3$ orientada sobre el eje $Z$."""

    def __init__(
        self,
        center_base: Union[np.ndarray, Sequence[float]],
        radius: float,
        height: float,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un cilindro circular recto.

        Args:
            center_base: Centro de la base inferior $[x_b, y_b, z_b]$.
            radius: Radio del cilindro.
            height: Altura vertical del cilindro.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.cb: np.ndarray = np.array(center_base[:3], dtype=float)
        self.r: float = float(radius)
        self.h: float = float(height)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la colisión con la superficie lateral cilíndrica."""
        ro_arr = np.array(ro[:3], dtype=float)
        rd_arr = np.array(rd[:3], dtype=float)

        oc = ro_arr[:2] - self.cb[:2]
        a = rd_arr[0]**2 + rd_arr[1]**2
        if a < 1e-10:
            return None

        b = 2.0 * float(np.dot(oc, rd_arr[:2]))
        c = float(np.dot(oc, oc)) - self.r**2
        discriminant = b**2 - 4.0 * a * c
        if discriminant < 0:
            return None

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)

        for t in [t1, t2]:
            if t > epsilon:
                pz = ro_arr[2] + t * rd_arr[2]
                if self.cb[2] <= pz <= self.cb[2] + self.h:
                    point = ro_arr + t * rd_arr
                    normal = np.array([point[0] - self.cb[0], point[1] - self.cb[1], 0.0])
                    normal = normalize(normal)
                    if np.dot(normal, rd_arr) > 0:
                        normal = -normal
                    return float(t), normal
        return None


class Ellipsoid3D(Surface):
    """Elipsoide tridimensional analítico (incluye la esfera como caso canónico particular $a=b=c=r$).

    Ecuación cartesiana ordinaria:
        $$\\frac{(x - h)^2}{a^2} + \\frac{(y - k)^2}{b^2} + \\frac{(z - l)^2}{c^2} = 1$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        rx: float,
        ry: float,
        rz: float,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un elipsoide o esfera en $\mathbb{R}^3$.

        Args:
            center: Centro del elipsoide $[h, k, l]$.
            rx: Semieje longitudinal $a > 0$.
            ry: Semieje transversal $b > 0$.
            rz: Semieje vertical $c > 0$.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:3], dtype=float)
        self.rx: float = max(float(rx), 1e-4)
        self.ry: float = max(float(ry), 1e-4)
        self.rz: float = max(float(rz), 1e-4)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección con el elipsoide y su normal gradiente."""
        ro_arr = np.array(ro[:3], dtype=float)
        rd_arr = np.array(rd[:3], dtype=float)

        oc = ro_arr - self.center
        a = (rd_arr[0] / self.rx)**2 + (rd_arr[1] / self.ry)**2 + (rd_arr[2] / self.rz)**2
        if a < 1e-12:
            return None
        b = 2.0 * (
            (oc[0] * rd_arr[0]) / (self.rx**2)
            + (oc[1] * rd_arr[1]) / (self.ry**2)
            + (oc[2] * rd_arr[2]) / (self.rz**2)
        )
        c = (oc[0] / self.rx)**2 + (oc[1] / self.ry)**2 + (oc[2] / self.rz)**2 - 1.0

        discriminant = b**2 - 4.0 * a * c
        if discriminant < 0:
            return None

        sqrt_disc = np.sqrt(discriminant)
        t1, t2 = (-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)
        t_hit = t1 if t1 > epsilon else (t2 if t2 > epsilon else None)
        if t_hit is not None:
            pt = ro_arr + t_hit * rd_arr
            grad = np.array([
                (pt[0] - self.center[0]) / (self.rx**2),
                (pt[1] - self.center[1]) / (self.ry**2),
                (pt[2] - self.center[2]) / (self.rz**2),
            ])
            normal = normalize(grad)
            if np.dot(normal, rd_arr) > 0:
                normal = -normal
            return float(t_hit), normal
        return None


class Paraboloid3D(Surface):
    """Paraboloide elíptico 3D analítico con vértice en $[h, k, l]$ y eje $+Z$.

    Ecuación cartesiana ordinaria:
        $$\\frac{(x - h)^2}{a^2} + \\frac{(y - k)^2}{b^2} = z - l,\quad z \in [l,\, l + h_{\max}]$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        a: float = 3.0,
        b: float = 3.0,
        max_height: float = 8.0,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un paraboloide elíptico en $\mathbb{R}^3$.

        Args:
            center: Vértice del paraboloide $[h, k, l]$.
            a: Semieje longitudinal $a > 0$.
            b: Semieje transversal $b > 0$.
            max_height: Altura máxima de corte respecto al vértice.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:3], dtype=float)
        self.a: float = max(float(a), 0.2)
        self.b: float = max(float(b), 0.2)
        self.max_height: float = max(float(max_height), 0.5)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-paraboloide y su normal gradiente $\\nabla F = [2(x-h)/a^2, 2(y-k)/b^2, -1]$."""
        ro_arr = np.array(ro[:3], dtype=float)
        rd_arr = np.array(rd[:3], dtype=float)
        x0 = ro_arr[0] - self.center[0]
        y0 = ro_arr[1] - self.center[1]
        z0 = ro_arr[2] - self.center[2]
        dx, dy, dz = rd_arr[0], rd_arr[1], rd_arr[2]

        A = (dx / self.a)**2 + (dy / self.b)**2
        B = 2.0 * ((x0 * dx) / (self.a**2) + (y0 * dy) / (self.b**2)) - dz
        C = (x0 / self.a)**2 + (y0 / self.b)**2 - z0

        ts: List[float] = []
        if abs(A) < 1e-12:
            if abs(B) > 1e-12:
                ts.append(-C / B)
        else:
            disc = B**2 - 4.0 * A * C
            if disc >= 0:
                s_disc = np.sqrt(disc)
                ts.append((-B - s_disc) / (2.0 * A))
                ts.append((-B + s_disc) / (2.0 * A))

        ts = sorted([t for t in ts if t > epsilon])
        for t in ts:
            pt = ro_arr + t * rd_arr
            z_rel = pt[2] - self.center[2]
            if -1e-6 <= z_rel <= self.max_height + 1e-6:
                grad = np.array([
                    2.0 * (pt[0] - self.center[0]) / (self.a**2),
                    2.0 * (pt[1] - self.center[1]) / (self.b**2),
                    -1.0,
                ])
                normal = normalize(grad)
                if np.dot(normal, rd_arr) > 0:
                    normal = -normal
                return float(t), normal
        return None


class Hyperboloid3D(Surface):
    """Hiperboloide de una hoja 3D analítico con centro en $[h, k, l]$.

    Ecuación cartesiana ordinaria:
        $$\\frac{(x - h)^2}{a^2} + \\frac{(y - k)^2}{b^2} - \\frac{(z - l)^2}{c^2} = 1,\quad |z - l| \le z_{\max}$$
    """

    def __init__(
        self,
        center: Union[np.ndarray, Sequence[float]],
        a: float = 3.0,
        b: float = 3.0,
        c: float = 4.0,
        max_z: float = 6.0,
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un hiperboloide de una hoja en $\mathbb{R}^3$.

        Args:
            center: Centro de simetría $[h, k, l]$.
            a: Semieje longitudinal $a > 0$.
            b: Semieje transversal $b > 0$.
            c: Semieje vertical $c > 0$.
            max_z: Rango de corte vertical $[-z_{\max}, z_{\max}]$.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.
        """
        super().__init__(reflectivity, surface_type)
        self.center: np.ndarray = np.array(center[:3], dtype=float)
        self.a: float = max(float(a), 0.2)
        self.b: float = max(float(b), 0.2)
        self.c: float = max(float(c), 0.2)
        self.max_z: float = max(float(max_z), 0.5)

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-hiperboloide y su vector normal derivado."""
        ro_arr = np.array(ro[:3], dtype=float)
        rd_arr = np.array(rd[:3], dtype=float)
        x0 = ro_arr[0] - self.center[0]
        y0 = ro_arr[1] - self.center[1]
        z0 = ro_arr[2] - self.center[2]
        dx, dy, dz = rd_arr[0], rd_arr[1], rd_arr[2]

        A = (dx / self.a)**2 + (dy / self.b)**2 - (dz / self.c)**2
        B = 2.0 * (
            (x0 * dx) / (self.a**2)
            + (y0 * dy) / (self.b**2)
            - (z0 * dz) / (self.c**2)
        )
        C = (x0 / self.a)**2 + (y0 / self.b)**2 - (z0 / self.c)**2 - 1.0

        ts: List[float] = []
        if abs(A) < 1e-12:
            if abs(B) > 1e-12:
                ts.append(-C / B)
        else:
            disc = B**2 - 4.0 * A * C
            if disc >= 0:
                s_disc = np.sqrt(disc)
                ts.append((-B - s_disc) / (2.0 * A))
                ts.append((-B + s_disc) / (2.0 * A))

        ts = sorted([t for t in ts if t > epsilon])
        for t in ts:
            pt = ro_arr + t * rd_arr
            z_rel = abs(pt[2] - self.center[2])
            if z_rel <= self.max_z + 1e-6:
                grad = np.array([
                    2.0 * (pt[0] - self.center[0]) / (self.a**2),
                    2.0 * (pt[1] - self.center[1]) / (self.b**2),
                    -2.0 * (pt[2] - self.center[2]) / (self.c**2),
                ])
                normal = normalize(grad)
                if np.dot(normal, rd_arr) > 0:
                    normal = -normal
                return float(t), normal
        return None


class PolygonPlane3D(Surface):
    """Polígono plano convexo en $\mathbb{R}^3$ evaluado mediante test de punto en polígono 2D."""

    def __init__(
        self,
        vertices: Union[np.ndarray, Sequence[Sequence[float]]],
        reflectivity: float = 1.0,
        surface_type: str = SurfaceType.WALL,
    ) -> None:
        """Inicializa un polígono plano en $\mathbb{R}^3$.

        Args:
            vertices: Matriz $M \times 3$ de vértices ordenados secuencialmente.
            reflectivity: Coeficiente de reflexión.
            surface_type: Tipo de frontera.

        Raises:
            ValueError: Si la matriz de vértices contiene menos de 3 puntos.
        """
        super().__init__(reflectivity, surface_type)
        self.vertices: np.ndarray = np.asarray(vertices, dtype=float)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or len(self.vertices) < 3:
            raise ValueError("Un polígono 3D requiere al menos tres vértices XYZ.")
        self.center: np.ndarray = self.vertices.mean(axis=0)
        normal = np.cross(
            self.vertices[1] - self.vertices[0],
            self.vertices[2] - self.vertices[0],
        )
        self.normal: np.ndarray = normalize(normal)
        self.u: np.ndarray = normalize(self.vertices[1] - self.vertices[0])
        self.v: np.ndarray = normalize(np.cross(self.normal, self.u))
        self.poly2: np.ndarray = np.column_stack((
            (self.vertices - self.vertices[0]) @ self.u,
            (self.vertices - self.vertices[0]) @ self.v,
        ))

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Calcula la intersección rayo-plano y comprueba inclusión mediante algoritmo de cruce."""
        ro_arr = np.asarray(ro[:3], dtype=float)
        rd_arr = np.asarray(rd[:3], dtype=float)
        denom = float(np.dot(self.normal, rd_arr))
        if abs(denom) < 1e-10:
            return None

        t = float(np.dot(self.vertices[0] - ro_arr, self.normal) / denom)
        if t <= epsilon:
            return None

        point = ro_arr + t * rd_arr
        q = np.array([
            np.dot(point - self.vertices[0], self.u),
            np.dot(point - self.vertices[0], self.v),
        ])
        inside = False
        j = len(self.poly2) - 1
        for i in range(len(self.poly2)):
            xi, yi = self.poly2[i]
            xj, yj = self.poly2[j]
            if ((yi > q[1]) != (yj > q[1])) and (
                q[0] < (xj - xi) * (q[1] - yi) / ((yj - yi) or 1e-15) + xi
            ):
                inside = not inside
            j = i

        if inside:
            normal = self.normal if denom < 0 else -self.normal
            return t, normal
        return None


class RotatedSurface3D(Surface):
    """Envuelve una superficie 3D rotándola un ángulo $\\theta$ alrededor del eje $Z$ pasando por su centro."""

    def __init__(
        self,
        surface: Surface,
        angle_deg: float,
        center: Optional[Union[np.ndarray, Sequence[float]]] = None,
    ) -> None:
        """Inicializa una rotación 3D alrededor de $Z$.

        Args:
            surface: Superficie 3D base.
            angle_deg: Ángulo de rotación $\\theta$ en grados.
            center: Punto centro de giro $[h, k, l]$.
        """
        super().__init__(surface.reflectivity, surface.type)
        self.base_surface: Surface = surface
        self.angle_deg: float = float(angle_deg)
        self.angle_rad: float = float(np.radians(self.angle_deg))
        self.center: np.ndarray = (
            np.array(center[:3], dtype=float)
            if center is not None
            else getattr(surface, "center", np.array([0.0, 0.0, 0.0]))
        )
        c, s = np.cos(self.angle_rad), np.sin(self.angle_rad)
        self.R: np.ndarray = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.R_inv: np.ndarray = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def intersect(
        self,
        ro: Union[np.ndarray, Sequence[float]],
        rd: Union[np.ndarray, Sequence[float]],
        epsilon: float,
    ) -> Optional[Tuple[float, np.ndarray]]:
        """Transforma el rayo al marco local, intersecta la base y proyecta la normal resultante."""
        ro_arr = np.asarray(ro[:3], dtype=float)
        rd_arr = np.asarray(rd[:3], dtype=float)
        ro_local = self.center + self.R_inv @ (ro_arr - self.center)
        rd_local = self.R_inv @ rd_arr
        hit = self.base_surface.intersect(ro_local, rd_local, epsilon)
        if hit is not None:
            t, n_local = hit
            n_world = self.R @ n_local
            norm_val = np.linalg.norm(n_world)
            if norm_val > 1e-10:
                n_world = n_world / norm_val
            return float(t), n_world
        return None
