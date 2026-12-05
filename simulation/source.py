"""Módulo de fuentes emisoras de luz analíticas para MIRAGE.

Define las fuentes ópticas en dos y tres dimensiones encargadas de emitir
haces monocromáticos discretizados con distribución angular uniforme, ya sea
en abanicos planares en $\mathbb{R}^2$ o conos esféricos cuasi-uniformes
basados en la espiral de Fibonacci en $\mathbb{R}^3$.

Fundamentos matemáticos:
    - Distribución angular 2D:
      $$\theta_i = \theta_{\text{center}} - \frac{\Delta\theta}{2} + i \cdot \frac{\Delta\theta}{N - 1},\quad i=0,\dots,N-1$$
      Vector director: $\hat{d}_i = (\cos\theta_i, \sin\theta_i)$.
    - Distribución sobre casquete esférico 3D (Muestreo de Fibonacci):
      $$\cos\theta_i = 1 - \frac{i + 0.5}{N}\left(1 - \cos\left(\frac{\Delta\theta}{2}\right)\right)$$
      $$\phi_i = i \cdot \phi_{\text{golden}},\quad \phi_{\text{golden}} = \pi(3 - \sqrt{5})$$
      $$\hat{d}_i = \sin\theta_i \cos\phi_i \vec{u} + \sin\theta_i \sin\phi_i \vec{v} + \cos\theta_i \hat{d}_{\text{center}}$$
    - Conservación de energía inicial:
      $$E_{\text{ray}} = \frac{E_{\text{total}}}{N}$$
"""

from typing import List, Sequence, Union
import numpy as np

from core.ray import Ray
from core.vectors import normalize


class Source2D:
    """Fuente de radiación luminosa en dos dimensiones.

    Emite un abanico simétrico de rayos centrado en una dirección $\\theta$ con
    una apertura angular $\Delta\\theta$, repartiendo uniformemente la energía total.

    Attributes:
        position: Coordenadas espaciales del emisor $[x_0, y_0]$.
        angle_center: Ángulo central de emisión expresado en radianes.
        angle_spread: Apertura total del cono de emisión en radianes.
        num_rays: Cantidad entera de rayos que componen el haz emitido.
        total_energy: Magnitud de energía total a distribuir entre los rayos.
    """

    def __init__(
        self,
        position: Union[np.ndarray, Sequence[float]],
        angle_center: float,
        angle_spread: float,
        num_rays: int,
        total_energy: float,
    ) -> None:
        """Inicializa una fuente de emisión plana en $\mathbb{R}^2$.

        Args:
            position: Posición cartesiana del emisor $[x, y]$.
            angle_center: Orientación directriz central en grados sexagesimales.
            angle_spread: Apertura angular total del haz en grados sexagesimales.
            num_rays: Número de rayos a generar ($N \ge 1$).
            total_energy: Cantidad total de energía lumínica.
        """
        self.position: np.ndarray = np.array(position[:2], dtype=float)
        self.angle_center: float = float(np.radians(angle_center))
        self.angle_spread: float = float(np.radians(angle_spread))
        self.num_rays: int = max(int(num_rays), 1)
        self.total_energy: float = float(total_energy)

    def generate_rays(self) -> List[Ray]:
        """Genera y retorna la lista de rayos discretizados correspondientes al haz.

        Returns:
            Lista de instancias `Ray` con origen común, direcciones distribuidas y
            energía uniforme $E_{\text{ray}} = E_{\text{total}} / N$.
        """
        rays: List[Ray] = []
        energy_per_ray = self.total_energy / self.num_rays

        if self.num_rays == 1:
            angles = [self.angle_center]
        else:
            full_circle = np.isclose(self.angle_spread, 2.0 * np.pi)
            angles = np.linspace(
                self.angle_center - self.angle_spread / 2.0,
                self.angle_center + self.angle_spread / 2.0,
                self.num_rays,
                endpoint=not full_circle,
            )

        for ray_id, ang in enumerate(angles):
            direction = np.array([np.cos(ang), np.sin(ang)], dtype=float)
            rays.append(Ray(self.position, direction, energy=energy_per_ray, ray_id=ray_id))
        return rays


class Source3D:
    """Fuente de radiación luminosa tridimensional con apertura cónica.

    Distribuye las trayectorias sobre la superficie de un casquete esférico
    utilizando el algoritmo de la espiral áurea de Fibonacci, asegurando un
    muestreo homogéneo de direcciones volumétricas sin apiñamiento en los polos.

    Attributes:
        position: Coordenadas espaciales del emisor $[x_0, y_0, z_0]$.
        dir_vec: Vector unitario director central de la emisión.
        angle_spread: Apertura cónica total en radianes.
        num_rays: Cantidad total de rayos emitidos en el cono.
        total_energy: Energía global total a distribuir equitativamente.
    """

    def __init__(
        self,
        position: Union[np.ndarray, Sequence[float]],
        dir_vec: Union[np.ndarray, Sequence[float]],
        angle_spread: float,
        num_rays: int,
        total_energy: float,
    ) -> None:
        """Inicializa una fuente de emisión volumétrica en $\mathbb{R}^3$.

        Args:
            position: Posición tridimensional $[x, y, z]$.
            dir_vec: Vector director central de puntería del haz.
            angle_spread: Apertura cónica en grados sexagesimales ($[0^\circ, 360^\circ]$).
            num_rays: Número de rayos a generar ($N \ge 1$).
            total_energy: Cantidad total de energía distribuible.
        """
        self.position: np.ndarray = np.array(position[:3], dtype=float)
        self.dir_vec: np.ndarray = normalize(np.array(dir_vec[:3], dtype=float))
        self.angle_spread: float = float(np.radians(angle_spread))
        self.num_rays: int = max(int(num_rays), 1)
        self.total_energy: float = float(total_energy)

    def generate_rays(self) -> List[Ray]:
        """Genera el conjunto de rayos tridimensionales orientados en el cono de emisión.

        Returns:
            Lista de instancias `Ray` inicializadas con vectores directores unitarios
            repartidos homogéneamente en el ángulo sólido del haz.
        """
        rays: List[Ray] = []
        energy_per_ray = self.total_energy / self.num_rays

        # Construcción de base ortonormal local {u, v, dir_vec}
        up = np.array([0.0, 0.0, 1.0]) if abs(self.dir_vec[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        u = normalize(np.cross(up, self.dir_vec))
        v = np.cross(self.dir_vec, u)

        max_angle = self.angle_spread / 2.0
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))

        for i in range(self.num_rays):
            if self.num_rays == 1:
                d = self.dir_vec
            else:
                cos_polar = 1.0 - ((i + 0.5) / self.num_rays) * (1.0 - np.cos(max_angle))
                sin_polar = float(np.sqrt(max(0.0, 1.0 - cos_polar * cos_polar)))
                azimuth = i * golden_angle
                d = (
                    sin_polar * np.cos(azimuth) * u
                    + sin_polar * np.sin(azimuth) * v
                    + cos_polar * self.dir_vec
                )
            rays.append(Ray(self.position, d, energy=energy_per_ray, ray_id=i))
        return rays
