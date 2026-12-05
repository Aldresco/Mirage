"""Módulo de álgebra vectorial y transformaciones lineales para MIRAGE.

Este módulo proporciona las funciones vectoriales fundamentales que rigen la
cinemática de propagación de rayos de luz en $\mathbb{R}^2$ y $\mathbb{R}^3$,
incluyendo el cálculo de normas euclidianas, vectores directores unitarios y
la ley de reflexión especular analítica.

Fundamentos matemáticos:
    - Magnitud euclidiana:
      $$\|\vec{v}\| = \sqrt{\sum_{i=1}^{n} v_i^2}$$
    - Vector unitario director:
      $$\hat{v} = \frac{\vec{v}}{\|\vec{v}\|},\quad \|\vec{v}\| > 0$$
    - Ley analítica de reflexión especular:
      $$\vec{R} = \vec{I} - 2(\vec{I} \cdot \hat{N})\hat{N}$$
      donde $\vec{I}$ es el vector director del rayo incidente y $\hat{N}$ es
      el vector unitario normal a la superficie en el punto de contacto.
"""

from typing import Sequence, Tuple, Union
import numpy as np


def norm(v: Union[np.ndarray, Sequence[float]]) -> float:
    """Calcula la norma euclidiana (L2) de un vector.

    Parámetros
    ----------
    v : array_like
        Vector de dimensión 2 o 3.

    Retorna
    -------
    float
        Magnitud euclidiana del vector.
    """
    # Utiliza la rutina optimizada de NumPy para la norma L2
    return float(np.linalg.norm(v))


def normalize(v: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    """Normaliza un vector dividiéndolo por su magnitud euclidiana.

    Ecuación:
        $$\hat{v} = \frac{\vec{v}}{\|\vec{v}\|}$$

    Args:
        v: Vector a normalizar expresado como secuencia o arreglo numpy.

    Returns:
        Vector unitario con norma idéntica a 1.0 y misma orientación.

    Raises:
        ValueError: Si la norma del vector es menor a 1e-12 (vector nulo).
    """
    arr = np.asarray(v, dtype=float)
    n = norm(arr)
    if n < 1e-12:
        raise ValueError("No se puede normalizar un vector nulo con magnitud menor a 1e-12.")
    return arr / n


def reflect(
    v_in: Union[np.ndarray, Sequence[float]],
    normal: Union[np.ndarray, Sequence[float]],
) -> np.ndarray:
    """Calcula el vector de dirección reflejado bajo la ley de reflexión especular.

    Aplica la formulación analítica vectorial para determinar la dirección
    emergente tras incidir sobre una superficie con normal orientada hacia el rayo.

    Ecuación:
        $$\vec{R} = \hat{I} - 2(\hat{I} \cdot \hat{N})\hat{N}$$

    Args:
        v_in: Vector director incidente $\vec{I}$.
        normal: Vector normal $\vec{N}$ en el punto de impacto.

    Returns:
        Vector director unitario reflejado $\vec{R}$.
    """
    v_in_u = normalize(v_in)
    n_u = normalize(normal)
    return v_in_u - 2.0 * float(np.dot(v_in_u, n_u)) * n_u


def refract(
    v_in: Union[np.ndarray, Sequence[float]],
    normal: Union[np.ndarray, Sequence[float]],
    n1: float,
    n2: float,
) -> Tuple[np.ndarray, bool]:
    """Calcula el vector de dirección refractado según la Ley de Snell vectorial.

    Si el ángulo de incidencia excede el ángulo crítico (reflexión interna total
    cuando $n_1 > n_2$), retorna la dirección reflejada y el indicador `is_tir=True`.

    Ecuación vectorial de Snell:
        $$\eta = \frac{n_1}{n_2},\quad c_1 = -(\hat{I} \cdot \hat{N})$$
        $$\hat{T} = \eta \hat{I} + \left(\eta c_1 - \sqrt{1 - \eta^2(1 - c_1^2)}\right)\hat{N}$$

    Args:
        v_in: Vector director incidente $\vec{I}$.
        normal: Vector normal unitario $\hat{N}$ orientado hacia el medio incidente ($\hat{I}\cdot\hat{N} < 0$).
        n1: Índice de refracción del medio incidente.
        n2: Índice de refracción del medio transmisor.

    Returns:
        Tupla `(direction, is_tir)` con el vector unitario emergente y un booleano
        indicando si ocurrió reflexión interna total.
    """
    v_in_u = normalize(v_in)
    n_u = normalize(normal)
    if np.dot(v_in_u, n_u) > 0:
        n_u = -n_u

    eta = float(n1) / float(n2)
    c1 = -float(np.dot(v_in_u, n_u))
    sin2_t = (eta ** 2) * max(0.0, 1.0 - c1 ** 2)

    if sin2_t > 1.0:
        # Reflexión interna total (TIR)
        return normalize(v_in_u - 2.0 * float(np.dot(v_in_u, n_u)) * n_u), True

    c2 = float(np.sqrt(1.0 - sin2_t))
    t_vec = eta * v_in_u + (eta * c1 - c2) * n_u
    return normalize(t_vec), False
