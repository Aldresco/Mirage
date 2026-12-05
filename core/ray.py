"""Módulo de modelado de rayos y estados energéticos para MIRAGE.

Define la entidad fundamental de rayo luminoso analítico y su máquina de
estados finitos durante la propagación geométrica a través del espacio.

Fundamentos matemáticos:
    - Ecuación vectorial paramétrica de la trayectoria:
      $$\vec{P}(t) = \vec{P}_0 + t\hat{d},\quad t \ge 0$$
      donde $\vec{P}_0$ representa el punto de partida (origen) y $\hat{d}$ es el
      vector director unitario de propagación.
    - Longitud de arco acumulada:
      $$s_k = s_{k-1} + \|\vec{P}_k - \vec{P}_{k-1}\|$$
"""

from enum import Enum
from typing import List, Optional, Sequence, Tuple, Union
import numpy as np

from .vectors import normalize


class RayState(Enum):
    """Enumeración representativa del estado físico de un rayo luminoso.

    Atributos:
        ACTIVE: El rayo continúa su propagación libre o tras un rebote.
        CAPTURED: El rayo incidió sobre un sensor o superficie receptora.
        ABSORBED: La energía residual decayó por debajo del umbral de extinción.
        ESCAPED: El rayo salió del dominio geométrico o excedió el rango máximo.
        MAX_BOUNCES: El rayo alcanzó el número límite de reflexiones especulares.
    """
    ACTIVE = "ACTIVO"
    CAPTURED = "CAPTADO"
    ABSORBED = "ABSORBIDO"
    ESCAPED = "ESCAPADO"
    MAX_BOUNCES = "LIMITE_REBOTES"


class Ray:
    """Representa un rayo analítico individual con historial cinemático y balance energético.

    Mantiene el seguimiento exacto de la posición actual, vector director,
    distancia euclidiana acumulada, colisiones registradas y estados sucesivos.

    Attributes:
        id: Identificador numérico correlativo del rayo.
        origin: Vector de coordenadas actuales $\vec{P}_0 \in \mathbb{R}^n$.
        direction: Vector director unitario $\hat{d} \in \mathbb{R}^n$.
        energy: Magnitud escalar de energía lumínica transportada.
        bounces: Conteo de colisiones reflectantes experimentadas.
        max_bounces: Límite superior permitido de impactos antes de suspender el trazo.
        state: Estado cinemático actual derivado de la enumeración `RayState`.
        cumulative_distance: Distancia geométrica total recorrida por el frente de onda.
        impact_distances: Registro secuencial de distancias acumuladas en cada colisión.
        impact_points: Puntos espaciales $\vec{P}_{\text{hit}}$ correspondientes a cada impacto.
        history: Tuplas históricas con la estructura `(posición, energía, estado, distancia_acumulada)`.
    """

    def __init__(
        self,
        origin: Union[np.ndarray, Sequence[float]],
        direction: Union[np.ndarray, Sequence[float]],
        energy: float = 100.0,
        max_bounces: int = 50,
        ray_id: int = 0,
    ) -> None:
        """Inicializa una nueva instancia de rayo óptico.

        Args:
            origin: Punto inicial de emisión $\vec{P}_0$.
            direction: Vector de orientación de propagación.
            energy: Energía inicial asignada al rayo (por defecto 100.0).
            max_bounces: Presupuesto máximo de rebotes permitidos.
            ray_id: Identificador único del rayo dentro del haz luminoso.
        """
        self.id: int = ray_id
        self.origin: np.ndarray = np.array(origin, dtype=float)
        self.direction: np.ndarray = normalize(np.array(direction, dtype=float))
        self.energy: float = float(energy)
        self.bounces: int = 0
        self.max_bounces: int = max_bounces
        self.state: RayState = RayState.ACTIVE
        self.cumulative_distance: float = 0.0
        self.impact_distances: List[float] = []
        self.impact_points: List[np.ndarray] = []

        self.history: List[Tuple[np.ndarray, float, RayState, float]] = [
            (self.origin.copy(), self.energy, self.state, self.cumulative_distance)
        ]

    def record_state(
        self,
        position: Union[np.ndarray, Sequence[float]],
        state: Optional[RayState] = None,
    ) -> None:
        """Actualiza la posición del rayo, su longitud acumulada y su estado físico.

        Args:
            position: Nuevas coordenadas alcanzadas por el rayo en $\mathbb{R}^n$.
            state: Nuevo estado a fijar en el rayo. Si es `None`, se preserva el estado previo.
        """
        pos_arr = np.array(position, dtype=float)
        if state is not None:
            self.state = state

        # Distancia euclidiana recorrida en el segmento actual
        dist = float(np.linalg.norm(pos_arr - self.history[-1][0]))
        self.cumulative_distance += dist
        self.history.append(
            (pos_arr.copy(), self.energy, self.state, self.cumulative_distance)
        )
