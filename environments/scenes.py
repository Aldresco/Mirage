"""Módulo de biblioteca de recintos y escenas analíticas para MIRAGE.

Proporciona escenarios de prueba preconfigurados con geometrías canónicas,
obstáculos difusores, aberturas de escape y múltiples sensores receptores.
"""

from typing import List
from core.surfaces import (
    Circle2D,
    CylinderWall3D,
    Disk3D,
    Ellipse2D,
    Ellipsoid3D,
    Segment2D,
    Surface,
    SurfaceType,
)


class EnvironmentLibrary:
    """Fábrica de recintos cerrados y cámaras ópticas analíticas para 2D y 3D."""

    @staticmethod
    def get_env_A_circular(radius: float, ref: float, rec_y: float) -> List[Surface]:
        """Genera una cámara circular 2D con un receptor horizontal interno.

        Args:
            radius: Radio de la circunferencia perimetral reflectora.
            ref: Coeficiente de reflexión de la pared perimetral.
            rec_y: Posición en la ordenada $Y$ del sensor receptor.

        Returns:
            Lista de superficies que configuran el recinto circular.
        """
        return [
            Circle2D([0.0, 0.0], radius, reflectivity=ref),
            Segment2D([-radius / 2.0, rec_y], [radius / 2.0, rec_y], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_A_cylindrical(radius: float, h: float, ref: float, rec_z: float) -> List[Surface]:
        """Genera un recinto cilíndrico tridimensional con tapas y receptor circular.

        Args:
            radius: Radio del cilindro y de los discos superior/inferior.
            h: Altura vertical total del cilindro.
            ref: Reflectividad de las paredes y tapas.
            rec_z: Coordenada en $Z$ donde se suspende el disco receptor.

        Returns:
            Lista de superficies cilíndricas y planas que conforman el recinto 3D.
        """
        return [
            CylinderWall3D([0.0, 0.0, 0.0], radius, h, reflectivity=ref),
            Disk3D([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], radius, reflectivity=ref),
            Disk3D([0.0, 0.0, h], [0.0, 0.0, 1.0], radius, reflectivity=ref),
            Disk3D([0.0, 0.0, rec_z], [0.0, 0.0, 1.0], radius * 0.8, reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_B_rectangular(w: float, h: float, ref: float, rec_y: float) -> List[Surface]:
        """Genera un recinto rectangular bidimensional cerrado con receptor.

        Args:
            w: Ancho horizontal del recinto rectangular.
            h: Altura vertical del recinto.
            ref: Reflectividad de las cuatro paredes perimetrales.
            rec_y: Posición en $Y$ del receptor interno.

        Returns:
            Lista de segmentos perimetrales y receptor.
        """
        return [
            Segment2D([-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0], reflectivity=ref),
            Segment2D([w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], reflectivity=ref),
            Segment2D([w / 2.0, h / 2.0], [-w / 2.0, h / 2.0], reflectivity=ref),
            Segment2D([-w / 2.0, h / 2.0], [-w / 2.0, -h / 2.0], reflectivity=ref),
            Segment2D([-w / 4.0, rec_y], [w / 4.0, rec_y], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_C_elliptical(rx: float, ry: float, ref: float, rec_y: float) -> List[Surface]:
        """Genera una cámara reflectora elíptica 2D con receptor interno.

        Args:
            rx: Semieje horizontal $a$.
            ry: Semieje vertical $b$.
            ref: Reflectividad de la elipse perimetral.
            rec_y: Posición del sensor receptor.

        Returns:
            Lista con la elipse reflectora y el segmento receptor.
        """
        return [
            Ellipse2D([0.0, 0.0], rx, ry, reflectivity=ref),
            Segment2D([-rx / 2.0, rec_y], [rx / 2.0, rec_y], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_C_ellipsoid(rx: float, ry: float, rz: float, ref: float, rec_z: float) -> List[Surface]:
        """Genera un elipsoide tridimensional cerrado con disco receptor interno.

        Args:
            rx: Semieje longitudinal $a$.
            ry: Semieje transversal $b$.
            rz: Semieje vertical $c$.
            ref: Reflectividad de la superficie elipsoidal.
            rec_z: Altura en $Z$ del disco receptor.

        Returns:
            Lista con el elipsoide y el disco receptor.
        """
        return [
            Ellipsoid3D([0.0, 0.0, 0.0], rx, ry, rz, reflectivity=ref),
            Disk3D([0.0, 0.0, rec_z], [0.0, 0.0, 1.0], rx * 0.5, reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_D_gallery(w: float, h: float, ref: float) -> List[Surface]:
        """Genera una galería 2D con abertura superior de escape (techo abierto).

        Args:
            w: Ancho horizontal de la galería.
            h: Altura de la galería.
            ref: Reflectividad de las paredes sólidas.

        Returns:
            Lista de superficies que incluye paredes, receptor y techo de escape.
        """
        return [
            Segment2D([-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0], reflectivity=ref),
            Segment2D([w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], reflectivity=ref),
            Segment2D([-w / 2.0, h / 2.0], [-w / 2.0, -h / 2.0], reflectivity=ref),
            Segment2D([-w / 4.0, -h / 2.0 + 1.0], [w / 4.0, -h / 2.0 + 1.0], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
            Segment2D([-w / 2.0, h / 2.0], [w / 2.0, h / 2.0], reflectivity=0.0, surface_type=SurfaceType.ESCAPE),
        ]

    @staticmethod
    def get_env_E_obstacle(w: float, h: float, ref: float) -> List[Surface]:
        """Genera un recinto rectangular con un obstáculo circular absorbente en el centro.

        Args:
            w: Ancho del recinto rectangular.
            h: Altura del recinto rectangular.
            ref: Reflectividad de las paredes perimetrales.

        Returns:
            Lista de superficies perimetrales y obstáculo circular interior.
        """
        surfs = EnvironmentLibrary.get_env_B_rectangular(w, h, ref, h / 2.0 - 1.0)
        surfs.append(Circle2D([0.0, 0.0], w / 4.0, reflectivity=0.1))
        return surfs

    @staticmethod
    def get_env_F_guide(length: float, width: float, ref: float) -> List[Surface]:
        """Genera una guía de ondas óptica 2D (conducto horizontal con receptor en el extremo).

        Args:
            length: Longitud del conducto a lo largo de $+X$.
            width: Separación vertical entre las paredes superior e inferior.
            ref: Reflectividad de las paredes de la guía.

        Returns:
            Lista con las paredes de confinamiento y el receptor final.
        """
        return [
            Segment2D([0.0, -width / 2.0], [length, -width / 2.0], reflectivity=ref),
            Segment2D([0.0, width / 2.0], [length, width / 2.0], reflectivity=ref),
            Segment2D([length, -width / 2.0], [length, width / 2.0], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_G_mixed_ref(w: float, h: float) -> List[Surface]:
        """Genera una cámara 2D con paredes de reflectividades heterogéneas.

        Args:
            w: Ancho del recinto.
            h: Altura del recinto.

        Returns:
            Lista de segmentos con coeficientes de absorción diferenciados.
        """
        return [
            Segment2D([-w / 2.0, -h / 2.0], [w / 2.0, -h / 2.0], reflectivity=0.2),
            Segment2D([w / 2.0, -h / 2.0], [w / 2.0, h / 2.0], reflectivity=0.9),
            Segment2D([w / 2.0, h / 2.0], [-w / 2.0, h / 2.0], reflectivity=0.5),
            Segment2D([-w / 2.0, h / 2.0], [-w / 2.0, -h / 2.0], reflectivity=0.1),
            Segment2D([-w / 4.0, 0.0], [w / 4.0, 0.0], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]

    @staticmethod
    def get_env_H_multi_receiver(radius: float, ref: float) -> List[Surface]:
        """Genera una cámara circular 2D dotada de múltiples receptores ortogonales.

        Args:
            radius: Radio de la cámara circular.
            ref: Reflectividad de la pared circular.

        Returns:
            Lista que incluye la circunferencia reflectora y dos receptores desacoplados.
        """
        return [
            Circle2D([0.0, 0.0], radius, reflectivity=ref),
            Segment2D([-radius / 2.0, radius / 2.0], [0.0, radius / 2.0], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
            Segment2D([0.0, -radius / 2.0], [radius / 2.0, -radius / 2.0], reflectivity=1.0, surface_type=SurfaceType.RECEIVER),
        ]
