# ═══════════════════════════════════════════════════════════════════
# MIRAGE: Laboratorio Computacional de Trazado de Rayos y Geometría Analítica
# Unidad 2: Secciones cónicas y cuádricas analíticas en 2D y 3D
# ═══════════════════════════════════════════════════════════════════

import time
import numpy as np
import streamlit as st
from core.surfaces import (
    SurfaceType,
    Circle2D,
    Ellipse2D,
    Parabola2D,
    Hyperbola2D,
    Ellipsoid3D,
    Paraboloid3D,
    Hyperboloid3D,
    GeneralConic2D,
    RotatedSurface2D,
)
from simulation.engine import run_simulation
from simulation.source import Source2D, Source3D
from visualization.plotter import plot_scene
from visualization.sandbox_view import render_sandbox_view
from core.refraction import SANDBOX_SHAPE_LABELS

# ═══════════════════════════════════════════════════════════════════
# Configuración global de la página
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="MIRAGE | Propagación geométrica",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════
# Estilos CSS avanzados: micro-interacciones, efectos visuales y flechas ▲ ▼
# ═══════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    :root {
        --ink: #0F172A;
        --muted: #475569;
        --line: #E2E8F0;
        --accent: #F27868;
        --accent-hover: #E06352;
        --accent2: #5AC4AC;
        --accent3: #5B9BD5;
        --gold: #C8A258;
        --card-bg: #F1F5F9;
        --card-border: #E2E8F0;
        --radius: 12px;
    }

    /* Fondo principal blanco alabastro */
    .stApp {
        background: #F8FAFC;
        color: var(--ink);
        font-family: 'Inter', -apple-system, sans-serif;
    }
    .stApp,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp p, .stApp span, .stApp label,
    div[data-testid="stMarkdownContainer"] p,
    .katex {
        color: #0F172A;
    }
    .block-container {
        max-width: 1720px;
        padding-top: 3.5rem;
        padding-bottom: 2.5rem;
    }

    /* Ocultar barra superior de Streamlit para que no obstruya el título */
    header[data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: none !important;
    }

    /* Barra lateral gris perla suave */
    [data-testid="stSidebar"] {
        background: #F1F5F9;
        border-right: 1px solid #C8A258;
        box-shadow: 4px 0 24px rgba(200, 162, 88, 0.08);
    }
    [data-testid="stSidebar"] * {
        color: #0F172A;
    }
    [data-testid="stSidebar"] .stDivider {
        border-color: #E2E8F0 !important;
        margin: 0.6rem 0;
    }

    /* Logotipo principal */
    .lux-brand {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        padding: 0.2rem 0 0.4rem;
    }
    .lux-mark {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: linear-gradient(135deg, #F27868 0%, #C8A258 50%, #5AC4AC 100%);
        color: #ffffff;
        font-size: 24px;
        font-weight: 800;
        box-shadow: 0 0 24px rgba(242, 120, 104, 0.35);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .lux-mark:hover {
        transform: scale(1.05) rotate(3deg);
        box-shadow: 0 0 32px rgba(242, 120, 104, 0.6);
    }
    .lux-brand-text {
        display: flex;
        flex-direction: column;
    }
    .lux-brand-title {
        font-size: 1.35rem;
        font-weight: 850;
        letter-spacing: -0.02em;
        color: #0F172A;
        line-height: 1.1;
    }
    .lux-brand-subtitle {
        font-size: 0.70rem;
        font-weight: 700;
        color: #F27868;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }

    /* Encabezado principal */
    .lux-header {
        margin-bottom: 1.2rem;
        padding-bottom: 0.6rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .lux-header-eyebrow {
        color: #F27868;
        text-transform: uppercase;
        letter-spacing: 0.18em;
        font-size: 0.72rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
    }
    .lux-header-title {
        font-size: 2.1rem;
        font-weight: 850;
        letter-spacing: -0.03em;
        color: #0F172A;
        line-height: 1.15;
    }
    .lux-header-title span {
        color: #F27868;
    }
    .lux-header-desc {
        color: #475569;
        font-size: 0.88rem;
        margin-top: 0.25rem;
    }

    /* Títulos de sección en sidebar */
    .sidebar-section {
        font-size: 0.78rem;
        font-weight: 800;
        color: #5B9BD5;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin: 0.85rem 0 0.35rem;
        padding-bottom: 0.25rem;
        border-bottom: 1px solid #E2E8F0;
    }

    /* Tarjetas métricas */
    div[data-testid="stMetric"] {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-top: 2px solid #C8A258;
        border-radius: var(--radius);
        padding: 14px 18px;
        box-shadow: 0 4px 16px rgba(200, 162, 88, 0.10);
        transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.2s ease, box-shadow 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #C8A258;
        box-shadow: 0 8px 24px rgba(200, 162, 88, 0.18);
    }
    div[data-testid="stMetric"] label {
        color: #475569 !important;
        font-size: 0.74rem !important;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        font-weight: 700 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-weight: 800 !important;
        font-size: 1.55rem !important;
        font-family: 'Inter', sans-serif;
    }

    /* Forzar color de texto oscuro en etiquetas de st.radio (área principal y sidebar) */
    div[data-testid="stRadio"] label,
    div[data-testid="stRadio"] label p,
    div[data-testid="stRadio"] label span,
    div[data-testid="stRadio"] [data-testid="stWidgetLabel"] p,
    div[data-testid="stRadio"] [data-testid="stWidgetLabel"] span,
    div[data-testid="stRadio"] [data-baseweb="radio"] div,
    div[data-testid="stRadio"] [data-baseweb="radio"] p,
    div[data-testid="stRadio"] [data-baseweb="radio"] span,
    div[data-testid="stRadio"] * {
        color: #0F172A !important;
    }

    /* Etiquetas y valores de st.slider */
    div[data-testid="stSlider"] label,
    div[data-testid="stSlider"] label p,
    div[data-testid="stSlider"] [data-testid="stWidgetLabel"] p,
    div[data-testid="stSlider"] [data-testid="stWidgetLabel"] span,
    div[data-testid="stSlider"] div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"],
    div[data-testid="stSlider"] div[data-testid="stSliderTickBarMin"],
    div[data-testid="stSlider"] div[data-testid="stSliderTickBarMax"],
    div[data-testid="stSlider"] [data-baseweb="slider"] div {
        color: #0F172A !important;
        font-weight: 600 !important;
    }

    /* Botones de incremento y decremento con flechas ▲ ▼ */
    div[data-testid="stNumberInput"] button svg {
        display: none !important;
    }
    div[data-testid="stNumberInput"] button:first-of-type::after,
    div[data-testid="stNumberInput"] button[aria-label*="down"]::after,
    div[data-testid="stNumberInput"] button[aria-label*="decrementar"]::after {
        content: "▼" !important;
        font-size: 10px !important;
        color: #F27868 !important;
        font-weight: 900 !important;
        line-height: 1 !important;
    }
    div[data-testid="stNumberInput"] button:last-of-type::after,
    div[data-testid="stNumberInput"] button[aria-label*="up"]::after,
    div[data-testid="stNumberInput"] button[aria-label*="incrementar"]::after {
        content: "▲" !important;
        font-size: 10px !important;
        color: #F27868 !important;
        font-weight: 900 !important;
        line-height: 1 !important;
    }
    div[data-testid="stNumberInput"] button {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: 28px !important;
        height: 28px !important;
        border-radius: 6px !important;
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        margin: 2px !important;
        transition: all 0.15s ease !important;
        cursor: pointer !important;
    }
    div[data-testid="stNumberInput"] button:hover {
        background: rgba(242, 120, 104, 0.12) !important;
        border-color: #F27868 !important;
        transform: scale(1.08) !important;
    }
    div[data-testid="stNumberInput"] button:active {
        transform: scale(0.95) !important;
    }

    /* Cajas de entrada: st.number_input y st.selectbox (fondo blanco #FFFFFF, borde #CBD5E1, texto #0F172A) */
    div[data-testid="stNumberInput"] label,
    div[data-testid="stNumberInput"] label p,
    div[data-testid="stSelectbox"] label,
    div[data-testid="stSelectbox"] label p,
    div[data-testid="stTextInput"] label,
    div[data-testid="stTextInput"] label p {
        color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }

    div[data-testid="stNumberInput"] div[data-baseweb="input"],
    div[data-testid="stNumberInput"] div[data-baseweb="base-input"],
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] div,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"],
    div[data-baseweb="base-input"] input,
    input[type="number"],
    input[type="text"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        border-color: #CBD5E1 !important;
    }

    /* Ícono y contenedor derecho de la flecha desplegable de st.selectbox */
    div[data-testid="stSelectbox"] div[data-baseweb="select"] svg,
    div[data-baseweb="select"] svg {
        color: #0F172A !important;
        fill: #0F172A !important;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] [role="button"],
    div[data-testid="stSelectbox"] div[data-baseweb="select"] [aria-hidden="true"],
    div[data-baseweb="select"] [role="button"],
    div[data-baseweb="select"] [aria-hidden="true"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        transition: border-color 0.18s ease, box-shadow 0.18s ease;
    }
    div[data-baseweb="input"] > div:hover,
    div[data-baseweb="select"] > div:hover {
        border-color: #F27868 !important;
    }
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: #F27868 !important;
        box-shadow: 0 0 0 2px rgba(242, 120, 104, 0.20) !important;
    }

    /* Opciones desplegables de selectbox (popover) */
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] *,
    div[data-baseweb="menu"],
    ul[role="listbox"],
    li[role="option"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #F1F5F9 !important;
        color: #F27868 !important;
    }

    /* Sliders */
    div[data-baseweb="slider"] [role="slider"] {
        background: #F27868 !important;
        box-shadow: 0 0 10px rgba(242, 120, 104, 0.45) !important;
        transition: transform 0.15s ease;
    }
    div[data-baseweb="slider"] [role="slider"]:hover {
        transform: scale(1.18);
    }

    /* Insignias de estado */
    .status-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        padding: 0.45rem 0.8rem;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        text-align: center;
        margin: 0.4rem 0 0.2rem;
    }
    .status-ok {
        background: rgba(90, 196, 172, 0.12);
        border: 1px solid rgba(90, 196, 172, 0.50);
        color: #3BA98C;
    }
    .status-info {
        background: rgba(91, 155, 213, 0.12);
        border: 1px solid rgba(91, 155, 213, 0.50);
        color: #3A7CB8;
    }

    /* Pestañas: #475569 en reposo, #F27868 en hover y seleccionada */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent !important;
        border-bottom: 2px solid #E2E8F0 !important;
        padding-bottom: 4px;
        margin-bottom: 1.0rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #F1F5F9 !important;
        border-radius: 8px 8px 0 0 !important;
        border: 1px solid #E2E8F0 !important;
        border-bottom: none !important;
        padding: 8px 22px !important;
        transition: all 0.2s ease !important;
    }
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span,
    .stTabs [data-baseweb="tab"] div {
        color: #475569 !important;
        font-weight: 600 !important;
        transition: color 0.2s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #FFFFFF !important;
        border-color: #F27868 !important;
    }
    .stTabs [data-baseweb="tab"]:hover p,
    .stTabs [data-baseweb="tab"]:hover span,
    .stTabs [data-baseweb="tab"]:hover div {
        color: #F27868 !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: #FFFFFF !important;
        border-color: #E2E8F0 !important;
        border-top: 3px solid #F27868 !important;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] p,
    .stTabs [data-baseweb="tab"][aria-selected="true"] span,
    .stTabs [data-baseweb="tab"][aria-selected="true"] div {
        color: #F27868 !important;
        font-weight: 700 !important;
    }

    /* Botón primario */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #F27868 0%, #E06352 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 14px rgba(242, 120, 104, 0.35) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #E06352 0%, #C8A258 100%) !important;
        box-shadow: 0 6px 20px rgba(242, 120, 104, 0.50) !important;
        transform: translateY(-1px) !important;
    }

    /* Footer del sidebar */
    .sidebar-footer {
        padding: 0.8rem 0 0.2rem;
        font-size: 0.68rem;
        color: #94a3b8;
        text-align: center;
        letter-spacing: 0.05em;
        border-top: 1px solid #E2E8F0;
        margin-top: 1.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════
# Constantes: Figuras analíticas cónicas y cuádricas
# ═══════════════════════════════════════════════════════════════════
ENVIRONMENTS_2D = {
    "circunferencia": "Circunferencia",
    "elipse": "Elipse",
    "parabola": "Parábola",
    "hiperbola": "Hipérbola",
    "general": "Ecuación general (Ax² + Bxy + Cy² + ...)",
}

ENVIRONMENTS_3D = {
    "esfera": "Esfera",
    "elipsoide": "Elipsoide",
    "paraboloide": "Paraboloide",
    "hiperboloide": "Hiperboloide",
}

MAX_RAYS = 200

# ═══════════════════════════════════════════════════════════════════
# Fábrica geométrica analítica
# ═══════════════════════════════════════════════════════════════════
def build_environment(env_id, mode, params):
    """Construye las superficies matemáticas con parámetros canónicos, ordinarios o generales."""
    if mode == "2D":
        if env_id == "general":
            return [GeneralConic2D(
                A=params.get("A", 1.0),
                B=params.get("B", 0.0),
                C=params.get("C", 1.0),
                D=params.get("D", 0.0),
                E=params.get("E", 0.0),
                F=params.get("F", -25.0),
            )]

        h = params.get("h", 0.0)
        k = params.get("k", 0.0)
        rot_angle = params.get("rot_angle", 0.0)

        if env_id == "circunferencia":
            r = params.get("r", 5.0)
            base = Circle2D([h, k], radius=r)
        elif env_id == "elipse":
            a, b = params.get("a", 6.0), params.get("b", 4.0)
            base = Ellipse2D([h, k], rx=a, ry=b)
        elif env_id == "parabola":
            p, max_h = params.get("p", 1.5), params.get("h_val", 8.0)
            base = Parabola2D([h, k], p=p, max_height=max_h)
        elif env_id == "hiperbola":
            a, b, max_y = params.get("a", 4.0), params.get("b", 3.0), params.get("h_val", 6.0)
            base = Hyperbola2D([h, k], a=a, b=b, max_y=max_y)
        else:
            return []

        if rot_angle != 0:
            return [RotatedSurface2D(base, rot_angle, center=[h, k])]
        return [base]

    else:
        # En 3D: rotación eliminada a solicitud del usuario (directamente base)
        h = params.get("h", 0.0)
        k = params.get("k", 0.0)
        l = params.get("l", 0.0)

        if env_id == "esfera":
            r = params.get("r", 5.0)
            return [Ellipsoid3D([h, k, l], rx=r, ry=r, rz=r)]
        elif env_id == "elipsoide":
            a, b, c = params.get("a", 6.0), params.get("b", 4.0), params.get("c", 8.0)
            return [Ellipsoid3D([h, k, l], rx=a, ry=b, rz=c)]
        elif env_id == "paraboloide":
            a, b, max_h = params.get("a", 3.0), params.get("b", 3.0), params.get("h_val", 8.0)
            return [Paraboloid3D([h, k, l], a=a, b=b, max_height=max_h)]
        elif env_id == "hiperboloide":
            a, b, c, max_z = params.get("a", 3.0), params.get("b", 3.0), params.get("c", 4.0), params.get("h_val", 6.0)
            return [Hyperboloid3D([h, k, l], a=a, b=b, c=c, max_z=max_z)]
        return []


def is_inside_figure(env_id, mode, position, params):
    """Verifica si el punto de emisión se halla en la región interior del contorno."""
    if mode == "2D":
        px, py = position[0], position[1]
        if env_id == "general":
            A, B, C = params.get("A", 1.0), params.get("B", 0.0), params.get("C", 1.0)
            D, E, F = params.get("D", 0.0), params.get("E", 0.0), params.get("F", -25.0)
            val = A * px**2 + B * px * py + C * py**2 + D * px + E * py + F
            return val < -1e-7

        h = params.get("h", 0.0)
        k = params.get("k", 0.0)
        rot_angle = params.get("rot_angle", 0.0)

        rad = np.radians(rot_angle)
        cos_a, sin_a = np.cos(-rad), np.sin(-rad)
        dx, dy = px - h, py - k
        x_loc = cos_a * dx - sin_a * dy
        y_loc = sin_a * dx + cos_a * dy

        if env_id == "circunferencia":
            r = params.get("r", 5.0)
            return (x_loc**2 + y_loc**2) < (r * r - 1e-7)
        if env_id == "elipse":
            a, b = params.get("a", 6.0), params.get("b", 4.0)
            return ((x_loc / a) ** 2 + (y_loc / b) ** 2) < (1.0 - 1e-7)
        if env_id == "parabola":
            p, max_h = params.get("p", 1.5), params.get("h_val", 8.0)
            return (x_loc**2 < 4.0 * p * y_loc - 1e-7) and (0.0 <= y_loc <= max_h + 1e-7)
        if env_id == "hiperbola":
            a, b, max_y = params.get("a", 4.0), params.get("b", 3.0), params.get("h_val", 6.0)
            return ((x_loc / a) ** 2 - (y_loc / b) ** 2 < 1.0 - 1e-7) and (abs(y_loc) <= max_y + 1e-7)
        return False

    else:
        # En 3D: traslación ordinaria directa sin rotación
        h = params.get("h", 0.0)
        k = params.get("k", 0.0)
        l = params.get("l", 0.0)
        x_loc = position[0] - h
        y_loc = position[1] - k
        z_loc = position[2] - l

        if env_id == "esfera":
            r = params.get("r", 5.0)
            return (x_loc**2 + y_loc**2 + z_loc**2) < (r * r - 1e-7)
        if env_id == "elipsoide":
            a, b, c = params.get("a", 6.0), params.get("b", 4.0), params.get("c", 8.0)
            return ((x_loc / a) ** 2 + (y_loc / b) ** 2 + (z_loc / c) ** 2) < (1.0 - 1e-7)
        if env_id == "paraboloide":
            a, b, max_h = params.get("a", 3.0), params.get("b", 3.0), params.get("h_val", 8.0)
            return ((x_loc / a) ** 2 + (y_loc / b) ** 2 < z_loc - 1e-7) and (0.0 <= z_loc <= max_h + 1e-7)
        if env_id == "hiperboloide":
            a, b, c, max_z = params.get("a", 3.0), params.get("b", 3.0), params.get("c", 4.0), params.get("h_val", 6.0)
            return ((x_loc / a) ** 2 + (y_loc / b) ** 2 - (z_loc / c) ** 2 < 1.0 - 1e-7) and (abs(z_loc) <= max_z + 1e-7)
        return False


def build_source(mode, position, angle_2d, azimuth_3d, elevation_3d, aperture, ray_count):
    """Instancia la fuente luminosa 2D o 3D con distribución angular uniforme."""
    if mode == "2D":
        return Source2D(position[:2], angle_2d, aperture, ray_count, 1000.0)
    azimuth = np.radians(azimuth_3d)
    elevation = np.radians(elevation_3d)
    direction = [
        np.cos(elevation) * np.cos(azimuth),
        np.cos(elevation) * np.sin(azimuth),
        np.sin(elevation),
    ]
    return Source3D(position[:3], direction, aperture, ray_count, 1000.0)


def compute_simulation_budget(ray_count, params):
    """Calcula automáticamente el alcance y el límite de rebotes según la cantidad de rayos."""
    dim_vals = [abs(float(v)) for k, v in params.items() if k not in ("rot_angle", "h", "k", "l") and isinstance(v, (int, float))]
    scale = max(dim_vals) if dim_vals else 6.0

    if ray_count == 1:
        bounces = 60
        distance = max(80.0, scale * 7.0)
    elif ray_count <= 8:
        bounces = 35
        distance = max(55.0, scale * 5.0)
    elif ray_count <= 25:
        bounces = 24
        distance = max(40.0, scale * 3.5)
    elif ray_count <= 60:
        bounces = 16
        distance = max(30.0, scale * 2.8)
    elif ray_count <= 100:
        bounces = 10
        distance = max(20.0, scale * 2.2)
    elif ray_count <= 150:
        bounces = 8
        distance = max(18.0, scale * 2.0)
    else:
        bounces = 7
        distance = max(16.0, scale * 1.8)
    return bounces, distance


# ═══════════════════════════════════════════════════════════════════
# Inicialización del estado de sesión
# ═══════════════════════════════════════════════════════════════════
if "rays" not in st.session_state:
    st.session_state.update({
        "rays": [],
        "surfaces": [],
        "sim_mode": None,
        "sim_env_id": None,
        "max_sim_dist": 35.0,
        "config_signature": None,
        "validation_error": None,
        "has_run": False,
        "playback_distance": 35.0,
        "calculation_time_ms": 0.0,
        "selected_ray_idx": None,
    })

# ═══════════════════════════════════════════════════════════════════
# Sidebar: Configuración analítica de la simulación
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        """
        <div class="lux-brand">
            <div class="lux-mark">✦</div>
            <div class="lux-brand-text">
                <div class="lux-brand-title">MIRAGE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Sección 1: Espacio y Figura ──────────────────────────────────
    st.markdown('<div class="sidebar-section">Espacio</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Dimensión",
        ["2D", "3D"],
        horizontal=True,
        key="ui_mode",
    )

    herramienta_2d = "Simulación de Rayos"
    if mode == "2D":
        herramienta_2d = st.radio(
            "Herramienta 2D",
            ["Simulación de Rayos", "Sandbox"],
            index=0,
            key="herramienta_2d_selector",
        )

    is_sandbox = (mode == "2D" and herramienta_2d == "Sandbox")

    # Valores por defecto para evitar referencias nulas en el flujo
    env_id = "circunferencia"
    sandbox_shape = "circunferencia"
    geom_params = {}
    position = [0.0, 0.0]
    angle_2d = 90
    azimuth_3d = 30
    elevation_3d = 25
    aperture = 50
    ray_count = 7
    auto_bounces = 20
    auto_distance = 35.0
    submitted = False

    if is_sandbox:
        # ── Interfaz mínima para Sandbox (solo selección de forma y pulsar/arrastrar) ──
        sandbox_shape = st.selectbox(
            "Forma geométrica",
            list(SANDBOX_SHAPE_LABELS.keys()),
            format_func=lambda key: SANDBOX_SHAPE_LABELS[key],
            key="sandbox_shape_selector",
        )
        if st.button("Reiniciar posición", width="stretch", key="sandbox_reset_btn"):
            st.session_state["sandbox_reset_counter"] = st.session_state.get("sandbox_reset_counter", 0) + 1

    else:
        # ── Simulación principal de Trazado de Rayos ──────────────────
        options = ENVIRONMENTS_2D if mode == "2D" else ENVIRONMENTS_3D
        env_id = st.selectbox(
            "Superficie reflectante",
            list(options.keys()),
            format_func=lambda key: options[key],
            key=f"scene_{mode}_cart",
        )

        if mode == "2D" and env_id == "general":
            st.markdown('<div class="sidebar-section">Ecuación General de la Cónica</div>', unsafe_allow_html=True)
            ca1, ca2, ca3 = st.columns(3)
            A = ca1.number_input("A (x²)", value=1.0, step=0.5, format="%.1f", key="gc_A")
            B = ca2.number_input("B (xy)", value=0.0, step=0.5, format="%.1f", key="gc_B")
            C = ca3.number_input("C (y²)", value=1.0, step=0.5, format="%.1f", key="gc_C")
            cd1, cd2, cd3 = st.columns(3)
            D = cd1.number_input("D (x)", value=0.0, step=0.5, format="%.1f", key="gc_D")
            E = cd2.number_input("E (y)", value=0.0, step=0.5, format="%.1f", key="gc_E")
            F = cd3.number_input("F (cte)", value=-25.0, step=0.5, format="%.1f", key="gc_F")
            geom_params.update({"A": A, "B": B, "C": C, "D": D, "E": E, "F": F, "rot_angle": 0.0, "h": 0.0, "k": 0.0})

            delta = B**2 - 4.0 * A * C
            if delta < -1e-6:
                conic_label = "Elipse" if not (np.isclose(A, C) and abs(B) < 1e-6) else "Circunferencia"
            elif abs(delta) <= 1e-6:
                conic_label = "Parábola"
            else:
                conic_label = "Hipérbola"
            st.markdown(
                f'<div class="status-badge status-info">Δ = {delta:.2f} · Tipo: {conic_label}</div>',
                unsafe_allow_html=True,
            )
        else:
            eq_type = st.radio(
                "Forma de la ecuación",
                ["Canónica (Origen)", "Ordinaria (Desplazada)"],
                horizontal=True,
                key=f"eq_type_{mode}_{env_id}",
            )

            if eq_type == "Ordinaria (Desplazada)":
                if mode == "2D":
                    ch1, ck1 = st.columns(2)
                    h_val = ch1.number_input("Centro X (h)", value=2.0, step=0.5, format="%.1f", key="ord_h_2d")
                    k_val = ck1.number_input("Centro Y (k)", value=1.0, step=0.5, format="%.1f", key="ord_k_2d")
                    geom_params["h"] = h_val
                    geom_params["k"] = k_val
                else:
                    ch1, ck1, cl1 = st.columns(3)
                    h_val = ch1.number_input("Centro X (h)", value=0.0, step=0.5, format="%.1f", key="ord_h_3d")
                    k_val = ck1.number_input("Centro Y (k)", value=0.0, step=0.5, format="%.1f", key="ord_k_3d")
                    l_val = cl1.number_input("Centro Z (l)", value=1.0, step=0.5, format="%.1f", key="ord_l_3d")
                    geom_params["h"] = h_val
                    geom_params["k"] = k_val
                    geom_params["l"] = l_val
            else:
                geom_params["h"] = 0.0
                geom_params["k"] = 0.0
                if mode == "3D":
                    geom_params["l"] = 0.0

            st.markdown('<div class="sidebar-section">Dimensiones</div>', unsafe_allow_html=True)
            if mode == "2D":
                if env_id == "circunferencia":
                    geom_params["r"] = st.number_input("Radio r", value=5.0, min_value=1.0, step=0.5, format="%.1f")
                elif env_id == "elipse":
                    c1, c2 = st.columns(2)
                    geom_params["a"] = c1.number_input("Semieje a", value=6.0, min_value=1.0, step=0.5, format="%.1f")
                    geom_params["b"] = c2.number_input("Semieje b", value=4.0, min_value=1.0, step=0.5, format="%.1f")
                elif env_id == "parabola":
                    c1, c2 = st.columns(2)
                    geom_params["p"] = c1.number_input("Parámetro focal p", value=1.5, min_value=0.2, step=0.5, format="%.1f")
                    geom_params["h_val"] = c2.number_input("Altura máxima", value=8.0, min_value=1.0, step=0.5, format="%.1f")
                elif env_id == "hiperbola":
                    c1, c2 = st.columns(2)
                    geom_params["a"] = c1.number_input("Semieje a", value=4.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["b"] = c2.number_input("Semieje b", value=3.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["h_val"] = st.number_input("Extensión en Y", value=6.0, min_value=1.0, step=0.5, format="%.1f")

                rot_angle = st.slider("Rotación de la figura θ", 0, 360, 0, 5, key=f"rot_{mode}_{env_id}")
                geom_params["rot_angle"] = float(rot_angle)
            else:
                geom_params["rot_angle"] = 0.0
                if env_id == "esfera":
                    geom_params["r"] = st.number_input("Radio r", value=5.0, min_value=1.0, step=0.5, format="%.1f")
                elif env_id == "elipsoide":
                    c1, c2, c3 = st.columns(3)
                    geom_params["a"] = c1.number_input("Semieje a", value=6.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["b"] = c2.number_input("Semieje b", value=4.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["c"] = c3.number_input("Semieje c", value=8.0, min_value=0.5, step=0.5, format="%.1f")
                elif env_id == "paraboloide":
                    c1, c2, c3 = st.columns(3)
                    geom_params["a"] = c1.number_input("Semieje a", value=3.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["b"] = c2.number_input("Semieje b", value=3.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["h_val"] = c3.number_input("Altura máxima", value=8.0, min_value=1.0, step=0.5, format="%.1f")
                elif env_id == "hiperboloide":
                    c1, c2 = st.columns(2)
                    geom_params["a"] = c1.number_input("Semieje a", value=3.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["b"] = c2.number_input("Semieje b", value=3.0, min_value=0.5, step=0.5, format="%.1f")
                    c3, c4 = st.columns(2)
                    geom_params["c"] = c3.number_input("Semieje c", value=4.0, min_value=0.5, step=0.5, format="%.1f")
                    geom_params["h_val"] = c4.number_input("Extensión en Z", value=6.0, min_value=1.0, step=0.5, format="%.1f")

        # ── Sección 2: Fuente de Emisión (Cartesiano puro) ───────────
        st.markdown('<div class="sidebar-section">Fuente de Emisión</div>', unsafe_allow_html=True)

        if mode == "2D":
            col_x, col_y = st.columns(2)
            source_x = col_x.number_input("Coordenada X", value=0.0, step=0.5, format="%.1f", key="src_x_2d")
            source_y = col_y.number_input("Coordenada Y", value=2.0, step=0.5, format="%.1f", key="src_y_2d")
            position = [source_x, source_y]

            angle_2d = st.slider("Dirección central θ", 0, 360, 270, 5, key="angle_2d")
            aperture = st.slider("Apertura angular", 0, 360, 50, 5, key="aperture_2d")
            azimuth_3d, elevation_3d = 30, 25
        else:
            col_x, col_y, col_z = st.columns(3)
            source_x = col_x.number_input("X", value=0.0, step=0.5, format="%.1f", key="src_x_3d")
            source_y = col_y.number_input("Y", value=0.0, step=0.5, format="%.1f", key="src_y_3d")
            source_z = col_z.number_input("Z", value=1.0, step=0.5, format="%.1f", key="src_z_3d")
            position = [source_x, source_y, source_z]

            azimuth_3d = st.slider("Azimut horizontal", 0, 360, 30, 5, key="azimuth_3d")
            elevation_3d = st.slider("Elevación vertical", -90, 90, 25, 5, key="elevation_3d")
            aperture = st.slider("Apertura angular", 0, 360, 60, 5, key="aperture_3d")
            angle_2d = 90

        ray_key = "ray_count_2d" if mode == "2D" else "ray_count_3d"
        ray_count = st.slider(
            "Cantidad de rayos emitidos",
            1, MAX_RAYS, 7, 1,
            key=ray_key,
        )

        auto_bounces, auto_distance = compute_simulation_budget(ray_count, geom_params)

        inside = is_inside_figure(env_id, mode, position, geom_params)
        if inside:
            st.markdown(
                '<div class="status-badge status-ok">La fuente está dentro de la figura</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-badge status-info">La fuente está fuera de la figura</div>',
                unsafe_allow_html=True,
            )

        st.markdown("")
        submitted = st.button("Calcular simulación", type="primary", use_container_width=True)



# ═══════════════════════════════════════════════════════════════════
# Lógica de cálculo analítico de rayos (solo en modo simulación)
# ═══════════════════════════════════════════════════════════════════
if not is_sandbox:
    current_signature = (
        mode, env_id, tuple(sorted(geom_params.items())), tuple(position),
        angle_2d, azimuth_3d, elevation_3d, aperture, ray_count,
    )

    if submitted:
        try:
            scene = build_environment(env_id, mode, geom_params)
            source = build_source(mode, position, angle_2d, azimuth_3d, elevation_3d, aperture, ray_count)
            t0 = time.perf_counter()
            calculated_rays = run_simulation(source, scene, auto_bounces, max_distance=float(auto_distance))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            st.session_state.update({
                "rays": calculated_rays,
                "surfaces": scene,
                "sim_mode": mode,
                "sim_env_id": env_id,
                "max_sim_dist": float(auto_distance),
                "auto_bounces": auto_bounces,
                "config_signature": current_signature,
                "validation_error": None,
                "has_run": True,
                "playback_distance": float(auto_distance),
                "calculation_time_ms": elapsed_ms,
                "selected_ray_idx": None,
            })
        except Exception as exc:
            st.session_state.validation_error = f"Error en el cálculo analítico: {exc}"
else:
    current_signature = None

# ═══════════════════════════════════════════════════════════════════
# Módulo especializado 2D: Sandbox de Refracción con Luz Blanca
# ═══════════════════════════════════════════════════════════════════
if is_sandbox:
    # Delegar renderizado interactivo y detener flujo del simulador reflectante
    render_sandbox_view(
        sandbox_shape,
        reset_counter=st.session_state.get("sandbox_reset_counter", 0),
    )
    st.stop()

# ═══════════════════════════════════════════════════════════════════
# Encabezado principal
# ═══════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="lux-header">
        <div class="lux-header-title">✦ MIRAGE - <span>Simulador de Rayos</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Helpers de cálculo de dirección central
def _beam_dir_2d():
    return (np.cos(np.radians(angle_2d)), np.sin(np.radians(angle_2d)))

def _beam_dir_3d():
    el, az = np.radians(elevation_3d), np.radians(azimuth_3d)
    return (np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el))

_plotly_config = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

# ═══════════════════════════════════════════════════════════════════
# Determinación de vista activa
# ═══════════════════════════════════════════════════════════════════
has_active_simulation = (
    st.session_state.get("has_run", False)
    and st.session_state.get("sim_mode") == mode
    and st.session_state.get("sim_env_id") == env_id
    and len(st.session_state.get("rays", [])) > 0
    and current_signature == st.session_state.get("config_signature")
)

# ═══════════════════════════════════════════════════════════════════
# Contenedor organizado en 2 pestañas limpias
# ═══════════════════════════════════════════════════════════════════
tab_view, tab_theory = st.tabs([
    "Visualización",
    "Fundamento Analítico",
])

# ───────────────────────────────────────────────────────────────────
# PESTAÑA 1: Simulación interactiva
# ───────────────────────────────────────────────────────────────────
with tab_view:
    if st.session_state.validation_error:
        st.error(st.session_state.validation_error)

    display_distance = st.session_state.get("max_sim_dist", auto_distance) if has_active_simulation else auto_distance

    # Selector de rayos directo y preciso
    highlighted_ray_index = None
    if has_active_simulation and len(st.session_state.rays) > 1:
        num_rays = len(st.session_state.rays)
        curr_sel = st.session_state.get("selected_ray_idx", None)

        if num_rays <= 12:
            ray_options = ["Todos los rayos"] + [f"Rayo {i + 1} ({len(getattr(st.session_state.rays[i], 'impact_distances', []))} imp.)" for i in range(num_rays)]
            default_index = 0 if curr_sel is None else (curr_sel + 1)
            selected_chip = st.radio(
                "Enfoque de rayo",
                ray_options,
                index=min(default_index, len(ray_options) - 1),
                horizontal=True,
                label_visibility="collapsed",
                key="ray_chips_selector",
            )
            if selected_chip == "Todos los rayos":
                highlighted_ray_index = None
                st.session_state["selected_ray_idx"] = None
            else:
                idx = int(selected_chip.split(" ")[1]) - 1
                highlighted_ray_index = idx
                st.session_state["selected_ray_idx"] = idx
        else:
            col_sel1, col_sel2 = st.columns([1, 2])
            mode_choice = col_sel1.radio(
                "Visualización de rayos",
                ["Todos los rayos", "Enfoque individual"],
                index=0 if curr_sel is None else 1,
                horizontal=True,
                key="ray_focus_mode_selector",
            )
            if mode_choice == "Todos los rayos":
                highlighted_ray_index = None
                st.session_state["selected_ray_idx"] = None
            else:
                sel_val = col_sel2.slider(
                    "Rayo a resaltar",
                    1, num_rays,
                    value=int(curr_sel if curr_sel is not None else 0) + 1,
                    key="slider_ray_direct",
                )
                highlighted_ray_index = sel_val - 1
                st.session_state["selected_ray_idx"] = highlighted_ray_index

    # Control de avance del frente de onda
    render_dist = float(display_distance)
    if has_active_simulation:
        render_dist = st.slider(
            "Avance del frente de onda",
            min_value=0.5,
            max_value=float(display_distance),
            value=float(st.session_state.get("playback_distance", display_distance)),
            step=0.5,
            key="propagation_slider",
        )
        st.session_state["playback_distance"] = render_dist

    # Cálculo exacto de impactos sincronizados con el frente de onda visible
    if has_active_simulation:
        rays_list = st.session_state.rays
        if highlighted_ray_index is not None and highlighted_ray_index < len(rays_list):
            chosen_ray = rays_list[highlighted_ray_index]
            visible_impacts = sum(1 for d in getattr(chosen_ray, "impact_distances", []) if d <= render_dist + 1e-5)
            impact_label = f"Impactos (Rayo {highlighted_ray_index + 1})"
            impact_val = visible_impacts
        else:
            visible_impacts = sum(sum(1 for d in getattr(r, "impact_distances", []) if d <= render_dist + 1e-5) for r in rays_list)
            impact_label = "Impactos calculados"
            impact_val = visible_impacts
    else:
        impact_label = "Impactos calculados"
        impact_val = 0

    # Únicamente 2 métricas limpias y exactas
    col_m1, col_m2 = st.columns(2)
    active_ray_count = len(st.session_state.rays) if has_active_simulation else ray_count
    col_m1.metric("Rayos activos", active_ray_count)
    col_m2.metric(impact_label, impact_val)



    # Renderizado gráfico cartesiano puro
    active_surfaces = st.session_state.surfaces if has_active_simulation else build_environment(env_id, mode, geom_params)
    active_rays = st.session_state.rays if has_active_simulation else []

    if has_active_simulation:
        fig = plot_scene(
            active_surfaces,
            active_rays,
            is_3d=(mode == "3D"),
            max_time_dist=render_dist,
            source_position=position,
            beam_direction=_beam_dir_2d() if mode == "2D" else None,
            beam_direction_3d=_beam_dir_3d() if mode == "3D" else None,
            aperture_degrees=aperture,
            beam_length=float(display_distance),
            ray_count=ray_count,
            selected_ray_index=highlighted_ray_index,
            title=f"Simulación calculada · {options[env_id]} ({mode})",
        )
    else:
        fig = plot_scene(
            active_surfaces,
            [],
            is_3d=(mode == "3D"),
            source_position=position,
            beam_direction=_beam_dir_2d() if mode == "2D" else None,
            beam_direction_3d=_beam_dir_3d() if mode == "3D" else None,
            aperture_degrees=aperture,
            beam_length=float(auto_distance),
            ray_count=ray_count,
            title=f"Vista previa · {options[env_id]} ({mode})",
        )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=_plotly_config,
        key=f"luxsim_canvas_{mode}_{env_id}_cart",
    )

# ───────────────────────────────────────────────────────────────────
# PESTAÑA 2: Fundamento analítico
# ───────────────────────────────────────────────────────────────────
with tab_theory:
    st.markdown("#### Fundamento analítico del sistema")
    left_t, right_t = st.columns(2, gap="large")

    with left_t:
        st.markdown("##### Geometría del contorno reflector")

        if mode == "2D" and env_id == "general":
            A = geom_params.get("A", 1.0)
            B = geom_params.get("B", 0.0)
            C = geom_params.get("C", 1.0)
            D = geom_params.get("D", 0.0)
            E = geom_params.get("E", 0.0)
            F = geom_params.get("F", -25.0)
            delta = B**2 - 4.0 * A * C

            st.latex(r"Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0")
            st.latex(f"{A:.1f}x^2 + {B:.1f}xy + {C:.1f}y^2 + {D:.1f}x + {E:.1f}y + ({F:.1f}) = 0")
            st.markdown(f"**Discriminante:** $\\Delta = B^2 - 4AC = {delta:.2f}$")

        else:
            h = geom_params.get("h", 0.0)
            k = geom_params.get("k", 0.0)
            l = geom_params.get("l", 0.0)
            rot = geom_params.get("rot_angle", 0.0)

            if mode == "2D":
                if env_id == "circunferencia":
                    r = geom_params.get("r", 5.0)
                    formula_sym = r"(x-h)^2 + (y-k)^2 = r^2"
                    formula_num = f"(x - {h:.1f})^2 + (y - {k:.1f})^2 = {r**2:.1f}"
                elif env_id == "elipse":
                    a, b = geom_params.get("a", 6.0), geom_params.get("b", 4.0)
                    formula_sym = r"\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} = 1"
                    formula_num = rf"\frac{{(x - {h:.1f})^2}}{{{a**2:.1f}}} + \frac{{(y - {k:.1f})^2}}{{{b**2:.1f}}} = 1"
                elif env_id == "parabola":
                    p, max_h = geom_params.get("p", 1.5), geom_params.get("h_val", 8.0)
                    formula_sym = r"(x-h)^2 = 4p(y-k),\quad y\in [k,\, k+h_{\max}]"
                    formula_num = rf"(x - {h:.1f})^2 = {4*p:.1f}(y - {k:.1f}),\quad y\in [{k:.1f},\, {k+max_h:.1f}]"
                elif env_id == "hiperbola":
                    a, b, max_y = geom_params.get("a", 4.0), geom_params.get("b", 3.0), geom_params.get("h_val", 6.0)
                    formula_sym = r"\frac{(x-h)^2}{a^2} - \frac{(y-k)^2}{b^2} = 1,\quad |y-k|\le y_{\max}"
                    formula_num = rf"\frac{{(x - {h:.1f})^2}}{{{a**2:.1f}}} - \frac{{(y - {k:.1f})^2}}{{{b**2:.1f}}} = 1"
            else:
                if env_id == "esfera":
                    r = geom_params.get("r", 5.0)
                    formula_sym = r"(x-h)^2 + (y-k)^2 + (z-l)^2 = r^2"
                    formula_num = f"(x - {h:.1f})^2 + (y - {k:.1f})^2 + (z - {l:.1f})^2 = {r**2:.1f}"
                elif env_id == "elipsoide":
                    a, b, c = geom_params.get("a", 6.0), geom_params.get("b", 4.0), geom_params.get("c", 8.0)
                    formula_sym = r"\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} + \frac{(z-l)^2}{c^2} = 1"
                    formula_num = rf"\frac{{(x - {h:.1f})^2}}{{{a**2:.1f}}} + \frac{{(y - {k:.1f})^2}}{{{b**2:.1f}}} + \frac{{(z - {l:.1f})^2}}{{{c**2:.1f}}} = 1"
                elif env_id == "paraboloide":
                    a, b, max_h = geom_params.get("a", 3.0), geom_params.get("b", 3.0), geom_params.get("h_val", 8.0)
                    formula_sym = r"\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} = z-l"
                    formula_num = rf"\frac{{(x - {h:.1f})^2}}{{{a**2:.1f}}} + \frac{{(y - {k:.1f})^2}}{{{b**2:.1f}}} = z - {l:.1f}"
                elif env_id == "hiperboloide":
                    a, b, c, max_z = geom_params.get("a", 3.0), geom_params.get("b", 3.0), geom_params.get("c", 4.0), geom_params.get("h_val", 6.0)
                    formula_sym = r"\frac{(x-h)^2}{a^2} + \frac{(y-k)^2}{b^2} - \frac{(z-l)^2}{c^2} = 1"
                    formula_num = rf"\frac{{(x - {h:.1f})^2}}{{{a**2:.1f}}} + \frac{{(y - {k:.1f})^2}}{{{b**2:.1f}}} - \frac{{(z - {l:.1f})^2}}{{{c**2:.1f}}} = 1"

                st.latex(formula_sym)
                st.latex(formula_num)

                if mode == "2D" and rot != 0:
                    st.latex(r"\begin{pmatrix} x' \\ y' \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}\begin{pmatrix} x-h \\ y-k \end{pmatrix} + \begin{pmatrix} h \\ k \end{pmatrix}")

    with right_t:
        st.markdown("##### Ecuación vectorial de la trayectoria")
        st.latex(r"\mathbf{p}(t)=\mathbf{p}_0+t\mathbf{d},\quad t\geq0")
        if mode == "2D":
            st.latex(r"\mathbf{d}=(\cos\theta,\sin\theta)")
        else:
            st.latex(r"\mathbf{d}=(\cos\varphi\cos\theta,\cos\varphi\sin\theta,\sin\varphi)")
