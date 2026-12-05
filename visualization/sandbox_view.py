"""Módulo de vista interactiva Sandbox de refracción con luz blanca para MIRAGE.

Proporciona una interfaz bidimensional de pulsar y arrastrar (click-and-drag)
donde el usuario manipula únicamente la posición de las cónicas analíticas
(Circunferencia, Elipse, Parábola, Hipérbola) para observar en tiempo real la
refracción y dispersión cromática de un rayo de luz blanca según la Ley de Snell
y la ecuación de dispersión de Cauchy.
"""

from typing import Any, Dict, Tuple
import numpy as np
import streamlit as st

from core.refraction import (
    SANDBOX_SHAPE_DEFAULTS,
    SANDBOX_SHAPE_LABELS,
    WHITE_LIGHT_SPECTRUM,
    default_shape_center,
    trace_white_light_refraction,
)


_SANDBOX_HTML = """
<div class="lux-sandbox-shell">
    <div class="lux-sandbox-hud">
        <span class="hud-pill" id="hud-shape">Figura</span>
        <span class="hud-pill hud-mono" id="hud-pos">Posición: (0.00, 0.00)</span>
        <span class="hud-pill hud-mono" id="hud-hits">Refracciones: 0</span>
    </div>
    <canvas id="lux-sandbox-canvas"></canvas>
    <div class="lux-sandbox-legend">
        <span class="leg-item"><span class="leg-dot leg-white"></span>Luz blanca incidente</span>
        <span class="leg-item"><span class="leg-dot leg-glass"></span>Medio refringente (Cauchy n = 1.46–1.65)</span>
        <span class="leg-item"><span class="leg-rainbow"></span>Espectro refractado</span>
    </div>
</div>
"""

_SANDBOX_CSS = """
.lux-sandbox-shell {
    position: relative;
    width: 100%;
    background: #0B1120;
    border: 1px solid #334155;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.22);
    user-select: none;
    -webkit-user-select: none;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
#lux-sandbox-canvas {
    display: block;
    width: 100%;
    height: 560px;
    touch-action: none;
    cursor: default;
}
.lux-sandbox-hud {
    position: absolute;
    top: 12px;
    left: 14px;
    right: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    pointer-events: none;
    z-index: 2;
}
.hud-pill {
    background: rgba(15, 23, 42, 0.82);
    backdrop-filter: blur(8px);
    color: #F8FAFC;
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.01em;
}
.hud-mono {
    font-family: 'JetBrains Mono', monospace;
    color: #5AC4AC;
}
.hud-hint {
    margin-left: auto;
    background: rgba(200, 162, 88, 0.14);
    border: 1px solid rgba(200, 162, 88, 0.40);
    color: #FDE68A;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 11.5px;
    font-weight: 600;
}
.lux-sandbox-legend {
    position: absolute;
    bottom: 12px;
    left: 14px;
    right: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    pointer-events: none;
    z-index: 2;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 10px;
    padding: 6px 12px;
    width: fit-content;
}
.leg-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: #E2E8F0;
    font-size: 11.5px;
    font-weight: 500;
}
.leg-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    display: inline-block;
}
.leg-white {
    background: #FFFFFF;
    box-shadow: 0 0 8px rgba(255, 255, 255, 0.9);
}
.leg-glass {
    background: rgba(90, 196, 172, 0.45);
    border: 1.5px solid #5AC4AC;
}
.leg-rainbow {
    width: 34px;
    height: 4px;
    border-radius: 3px;
    display: inline-block;
    background: linear-gradient(90deg, #FF3B30, #FF9500, #FFD60A, #30D158, #32ADE6, #3B82F6, #BF5AF2);
}
"""

_SANDBOX_JS = """
export default function(component) {
    const { data, setStateValue, parentElement } = component;
    const canvas = parentElement.querySelector('#lux-sandbox-canvas');
    const hudShape = parentElement.querySelector('#hud-shape');
    const hudPos = parentElement.querySelector('#hud-pos');
    const hudHits = parentElement.querySelector('#hud-hits');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const shapeId = data.shapeId || 'circunferencia';
    const shapeLabel = data.shapeLabel || 'Circunferencia';
    const defaults = data.defaults || {};
    const params = defaults[shapeId] || { r: 3.5 };
    const spectrum = data.spectrum || [];

    let shapeCenter = [Number(data.center[0]), Number(data.center[1])];
    let emitterPos = [Number(data.emitter[0]), Number(data.emitter[1])];
    const rayDir = [1.0, 0.0];

    let dragTarget = null; // 'shape' | 'emitter' | null
    let dragOffset = [0.0, 0.0];
    let hoverTarget = null;

    const VIEW_HALF_Y = 7.5;

    function getMetrics() {
        const rect = canvas.getBoundingClientRect();
        const w = Math.max(rect.width, 320);
        const h = Math.max(rect.height, 320);
        const scale = h / (2.0 * VIEW_HALF_Y);
        const halfX = (w / scale) / 2.0;
        return { w, h, scale, halfX };
    }

    function worldToScreen(wx, wy, m) {
        return [
            m.w * 0.5 + wx * m.scale,
            m.h * 0.5 - wy * m.scale,
        ];
    }

    function screenToWorld(sx, sy, m) {
        return [
            (sx - m.w * 0.5) / m.scale,
            (m.h * 0.5 - sy) / m.scale,
        ];
    }

    function normalize(vx, vy) {
        const len = Math.hypot(vx, vy);
        if (len < 1e-12) return [1.0, 0.0];
        return [vx / len, vy / len];
    }

    function cauchyIndex(wlNm) {
        const wlUm = Math.max(wlNm / 1000.0, 0.1);
        return 1.339 + 0.0513 / (wlUm * wlUm);
    }

    function isInsideShape(wx, wy) {
        const dx = wx - shapeCenter[0];
        const dy = wy - shapeCenter[1];
        if (shapeId === 'circunferencia') {
            const r = params.r;
            return (dx * dx + dy * dy) <= r * r + 0.08;
        }
        if (shapeId === 'elipse') {
            const a = params.a, b = params.b;
            return ((dx / a) ** 2 + (dy / b) ** 2) <= 1.05;
        }
        if (shapeId === 'parabola') {
            const p = params.p, maxH = params.h_val;
            return (dx * dx <= 4.0 * p * dy + 0.2) && (dy >= -0.25 && dy <= maxH + 0.25);
        }
        if (shapeId === 'hiperbola') {
            const a = params.a, b = params.b, maxY = params.h_val;
            return (((dx / a) ** 2 - (dy / b) ** 2) <= 1.05) && (Math.abs(dy) <= maxY + 0.25);
        }
        return false;
    }

    function intersectSegmentOutward(x0, y0, dx, dy, x1, y1, x2, y2, nx, ny, eps) {
        const vx = x2 - x1;
        const vy = y2 - y1;
        const cross = vx * dy - vy * dx;
        if (Math.abs(cross) < 1e-11) return null;
        const wx = x0 - x1;
        const wy = y0 - y1;
        const t = (wx * vy - wy * vx) / cross;
        const u = (wx * dy - wy * dx) / cross;
        if (t > eps && u >= -1e-6 && u <= 1.0 + 1e-6) {
            return { t, n: normalize(nx, ny) };
        }
        return null;
    }

    function intersectShape(rox, roy, dx, dy, eps) {
        const x0 = rox - shapeCenter[0];
        const y0 = roy - shapeCenter[1];
        const hits = [];

        if (shapeId === 'circunferencia') {
            const r = params.r;
            const a = dx * dx + dy * dy;
            const b = 2.0 * (x0 * dx + y0 * dy);
            const c = x0 * x0 + y0 * y0 - r * r;
            const disc = b * b - 4.0 * a * c;
            if (disc >= 0) {
                const sd = Math.sqrt(disc);
                const t1 = (-b - sd) / (2.0 * a);
                const t2 = (-b + sd) / (2.0 * a);
                if (t1 > eps) {
                    const px = x0 + t1 * dx, py = y0 + t1 * dy;
                    hits.push({ t: t1, n: normalize(px, py) });
                }
                if (t2 > eps) {
                    const px = x0 + t2 * dx, py = y0 + t2 * dy;
                    hits.push({ t: t2, n: normalize(px, py) });
                }
            }
        } else if (shapeId === 'elipse') {
            const rx = params.a, ry = params.b;
            const a = (dx / rx) ** 2 + (dy / ry) ** 2;
            if (a > 1e-12) {
                const b = 2.0 * ((x0 * dx) / (rx * rx) + (y0 * dy) / (ry * ry));
                const c = (x0 / rx) ** 2 + (y0 / ry) ** 2 - 1.0;
                const disc = b * b - 4.0 * a * c;
                if (disc >= 0) {
                    const sd = Math.sqrt(disc);
                    for (const t of [(-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a)]) {
                        if (t > eps) {
                            const px = x0 + t * dx, py = y0 + t * dy;
                            hits.push({ t, n: normalize(px / (rx * rx), py / (ry * ry)) });
                        }
                    }
                }
            }
        } else if (shapeId === 'parabola') {
            const p = params.p, maxH = params.h_val;
            const maxX = Math.sqrt(4.0 * p * maxH);
            const a = dx * dx;
            const b = 2.0 * x0 * dx - 4.0 * p * dy;
            const c = x0 * x0 - 4.0 * p * y0;
            const ts = [];
            if (Math.abs(a) < 1e-12) {
                if (Math.abs(b) > 1e-12) ts.push(-c / b);
            } else {
                const disc = b * b - 4.0 * a * c;
                if (disc >= 0) {
                    const sd = Math.sqrt(disc);
                    ts.push((-b - sd) / (2.0 * a), (-b + sd) / (2.0 * a));
                }
            }
            for (const t of ts) {
                if (t > eps) {
                    const px = x0 + t * dx, py = y0 + t * dy;
                    if (py >= -1e-5 && py <= maxH + 1e-5) {
                        hits.push({ t, n: normalize(2.0 * px, -4.0 * p) });
                    }
                }
            }
            const cap = intersectSegmentOutward(x0, y0, dx, dy, -maxX, maxH, maxX, maxH, 0.0, 1.0, eps);
            if (cap) hits.push(cap);
        } else if (shapeId === 'hiperbola') {
            const ha = params.a, hb = params.b, maxY = params.h_val;
            const A = (dx / ha) ** 2 - (dy / hb) ** 2;
            const B = 2.0 * ((x0 * dx) / (ha * ha) - (y0 * dy) / (hb * hb));
            const C = (x0 / ha) ** 2 - (y0 / hb) ** 2 - 1.0;
            const ts = [];
            if (Math.abs(A) < 1e-12) {
                if (Math.abs(B) > 1e-12) ts.push(-C / B);
            } else {
                const disc = B * B - 4.0 * A * C;
                if (disc >= 0) {
                    const sd = Math.sqrt(disc);
                    ts.push((-B - sd) / (2.0 * A), (-B + sd) / (2.0 * A));
                }
            }
            for (const t of ts) {
                if (t > eps) {
                    const px = x0 + t * dx, py = y0 + t * dy;
                    if (Math.abs(py) <= maxY + 1e-5) {
                        hits.push({ t, n: normalize(2.0 * px / (ha * ha), -2.0 * py / (hb * hb)) });
                    }
                }
            }
            const capX = ha * Math.sqrt(1.0 + (maxY / hb) ** 2);
            const capTop = intersectSegmentOutward(x0, y0, dx, dy, -capX, maxY, capX, maxY, 0.0, 1.0, eps);
            const capBot = intersectSegmentOutward(x0, y0, dx, dy, -capX, -maxY, capX, -maxY, 0.0, -1.0, eps);
            if (capTop) hits.push(capTop);
            if (capBot) hits.push(capBot);
        }

        if (hits.length === 0) return null;
        hits.sort((u, v) => u.t - v.t);
        return hits[0];
    }

    function snellRefract(dx, dy, nx, ny, n1, n2) {
        // Orientar la normal hacia el lado incidente del rayo
        let fnx = nx, fny = ny;
        if (dx * fnx + dy * fny > 0) {
            fnx = -fnx;
            fny = -fny;
        }
        const eta = n1 / n2;
        const c1 = -(dx * fnx + dy * fny);
        const sin2t = eta * eta * Math.max(0.0, 1.0 - c1 * c1);
        // Reflexión interna total (TIR) cuando sin²(θ_t) > 1
        if (sin2t > 1.0) {
            const dot = dx * fnx + dy * fny;
            const rx = dx - 2.0 * dot * fnx;
            const ry = dy - 2.0 * dot * fny;
            const rn = normalize(rx, ry);
            return { dir: rn, tir: true, normal: [fnx, fny] };
        }
        // Dirección refractada según Snell vectorial
        const c2 = Math.sqrt(1.0 - sin2t);
        const tx = eta * dx + (eta * c1 - c2) * fnx;
        const ty = eta * dy + (eta * c1 - c2) * fny;
        return { dir: normalize(tx, ty), tir: false, normal: [fnx, fny] };
    }

    function traceSpectrum() {
        const results = [];
        for (const band of spectrum) {
            const nMed = cauchyIndex(band.wavelength_nm);
            let rox = emitterPos[0], roy = emitterPos[1];
            let rdx = rayDir[0], rdy = rayDir[1];
            const pts = [[rox, roy]];
            const events = [];
            let refrCount = 0;
            let tirCount = 0;

            for (let step = 0; step < 16; step++) {
                const hit = intersectShape(rox, roy, rdx, rdy, 1e-4);
                if (!hit) {
                    pts.push([rox + 45.0 * rdx, roy + 45.0 * rdy]);
                    break;
                }
                const hx = rox + hit.t * rdx;
                const hy = roy + hit.t * rdy;
                pts.push([hx, hy]);

                const dot = rdx * hit.n[0] + rdy * hit.n[1];
                const entering = dot < 0.0;
                const n1 = entering ? 1.0 : nMed;
                const n2 = entering ? nMed : 1.0;

                const res = snellRefract(rdx, rdy, hit.n[0], hit.n[1], n1, n2);
                events.push({ x: hx, y: hy, normal: hit.n, tir: res.tir });
                if (res.tir) tirCount++;
                else refrCount++;

                rox = hx + 1e-4 * res.dir[0];
                roy = hy + 1e-4 * res.dir[1];
                rdx = res.dir[0];
                rdy = res.dir[1];
            }
            if (pts.length < 2) {
                pts.push([rox + 45.0 * rdx, roy + 45.0 * rdy]);
            }
            results.push({ band, pts, events, refrCount, tirCount });
        }
        return results;
    }

    function drawGrid(m) {
        ctx.fillStyle = '#0B1120';
        ctx.fillRect(0, 0, m.w, m.h);

        const step = 1.0;
        const maxX = Math.ceil(m.halfX);
        const maxY = Math.ceil(VIEW_HALF_Y);

        ctx.lineWidth = 1;
        for (let x = -maxX; x <= maxX; x += step) {
            const [sx] = worldToScreen(x, 0, m);
            ctx.strokeStyle = (x === 0) ? 'rgba(148, 163, 184, 0.36)' : 'rgba(148, 163, 184, 0.10)';
            ctx.beginPath();
            ctx.moveTo(sx, 0);
            ctx.lineTo(sx, m.h);
            ctx.stroke();
        }
        for (let y = -maxY; y <= maxY; y += step) {
            const [, sy] = worldToScreen(0, y, m);
            ctx.strokeStyle = (y === 0) ? 'rgba(148, 163, 184, 0.36)' : 'rgba(148, 163, 184, 0.10)';
            ctx.beginPath();
            ctx.moveTo(0, sy);
            ctx.lineTo(m.w, sy);
            ctx.stroke();
        }

        // Origin marker (0, 0)
        const [ox, oy] = worldToScreen(0, 0, m);
        ctx.strokeStyle = '#C8A258';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(ox - 5, oy);
        ctx.lineTo(ox + 5, oy);
        ctx.moveTo(ox, oy - 5);
        ctx.lineTo(ox, oy + 5);
        ctx.stroke();

        ctx.fillStyle = 'rgba(200, 162, 88, 0.75)';
        ctx.font = '600 10px Inter, sans-serif';
        ctx.fillText('O (0, 0)', ox + 7, oy + 12);
    }

    function buildShapePath(m) {
        ctx.beginPath();
        const cx = shapeCenter[0], cy = shapeCenter[1];
        if (shapeId === 'circunferencia') {
            const [sx, sy] = worldToScreen(cx, cy, m);
            ctx.arc(sx, sy, params.r * m.scale, 0, Math.PI * 2);
        } else if (shapeId === 'elipse') {
            const [sx, sy] = worldToScreen(cx, cy, m);
            ctx.ellipse(sx, sy, params.a * m.scale, params.b * m.scale, 0, 0, Math.PI * 2);
        } else if (shapeId === 'parabola') {
            const p = params.p, maxH = params.h_val;
            const maxX = Math.sqrt(4.0 * p * maxH);
            const steps = 90;
            for (let i = 0; i <= steps; i++) {
                const lx = -maxX + (2.0 * maxX * i) / steps;
                const ly = (lx * lx) / (4.0 * p);
                const [sx, sy] = worldToScreen(cx + lx, cy + ly, m);
                if (i === 0) ctx.moveTo(sx, sy);
                else ctx.lineTo(sx, sy);
            }
            ctx.closePath();
        } else if (shapeId === 'hiperbola') {
            const ha = params.a, hb = params.b, maxY = params.h_val;
            const steps = 60;
            for (let i = 0; i <= steps; i++) {
                const ly = -maxY + (2.0 * maxY * i) / steps;
                const lx = ha * Math.sqrt(1.0 + (ly * ly) / (hb * hb));
                const [sx, sy] = worldToScreen(cx + lx, cy + ly, m);
                if (i === 0) ctx.moveTo(sx, sy);
                else ctx.lineTo(sx, sy);
            }
            for (let i = steps; i >= 0; i--) {
                const ly = -maxY + (2.0 * maxY * i) / steps;
                const lx = -ha * Math.sqrt(1.0 + (ly * ly) / (hb * hb));
                const [sx, sy] = worldToScreen(cx + lx, cy + ly, m);
                ctx.lineTo(sx, sy);
            }
            ctx.closePath();
        }
    }

    function drawShape(m) {
        const active = (dragTarget === 'shape' || hoverTarget === 'shape');
        buildShapePath(m);

        const [sx, sy] = worldToScreen(shapeCenter[0], shapeCenter[1], m);
        const grad = ctx.createRadialGradient(sx, sy, 10, sx, sy, 180);
        grad.addColorStop(0, active ? 'rgba(90, 196, 172, 0.24)' : 'rgba(90, 196, 172, 0.16)');
        grad.addColorStop(1, active ? 'rgba(91, 155, 213, 0.16)' : 'rgba(91, 155, 213, 0.09)');
        ctx.fillStyle = grad;
        ctx.fill();

        ctx.lineWidth = active ? 3.0 : 2.2;
        ctx.strokeStyle = active ? '#7CE2CC' : '#5AC4AC';
        if (active) {
            ctx.shadowColor = 'rgba(90, 196, 172, 0.55)';
            ctx.shadowBlur = 14;
        }
        ctx.stroke();
        ctx.shadowBlur = 0;

        // Visual drag anchor at shape center (or centroid for parabola)
        const handleY = (shapeId === 'parabola') ? shapeCenter[1] + params.h_val * 0.5 : shapeCenter[1];
        const [hx, hy] = worldToScreen(shapeCenter[0], handleY, m);
        ctx.fillStyle = active ? '#FDE68A' : 'rgba(90, 196, 172, 0.9)';
        ctx.beginPath();
        ctx.arc(hx, hy, active ? 5.5 : 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#0B1120';
        ctx.lineWidth = 1.5;
        ctx.stroke();
    }

    function drawRays(m, traces) {
        if (!traces.length) return;

        // Segmento incidente antes del primer choque: luz blanca pura
        const refPts = traces[0].pts;
        const hasHit = refPts.length > 2 || (traces[0].events && traces[0].events.length > 0);
        const firstEnd = refPts[1];
        const [x0, y0] = worldToScreen(refPts[0][0], refPts[0][1], m);
        const [x1, y1] = worldToScreen(firstEnd[0], firstEnd[1], m);

        ctx.save();
        ctx.lineCap = 'round';
        // Soft white glow for incident ray
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
        ctx.lineWidth = 9.0;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();

        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 3.0;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        ctx.restore();

        // Segmentos tras el choque: dispersión espectral aditiva
        if (hasHit) {
            ctx.save();
            ctx.globalCompositeOperation = 'lighter';
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';

            for (const tr of traces) {
                if (tr.pts.length < 3) continue;
                const [r, g, b] = tr.band.rgb || [255, 255, 255];

                ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.25)`;
                ctx.lineWidth = 5.5;
                ctx.beginPath();
                for (let i = 1; i < tr.pts.length; i++) {
                    const [sx, sy] = worldToScreen(tr.pts[i][0], tr.pts[i][1], m);
                    if (i === 1) ctx.moveTo(sx, sy);
                    else ctx.lineTo(sx, sy);
                }
                ctx.stroke();

                ctx.strokeStyle = tr.band.color;
                ctx.lineWidth = 2.1;
                ctx.beginPath();
                for (let i = 1; i < tr.pts.length; i++) {
                    const [sx, sy] = worldToScreen(tr.pts[i][0], tr.pts[i][1], m);
                    if (i === 1) ctx.moveTo(sx, sy);
                    else ctx.lineTo(sx, sy);
                }
                ctx.stroke();
            }
            ctx.restore();

            // Puntos de refracción y normales guía sutiles (banda central verde)
            const midTrace = traces[Math.floor(traces.length / 2)];
            for (const ev of midTrace.events) {
                const [ex, ey] = worldToScreen(ev.x, ev.y, m);
                // Normal discontinua sutil
                ctx.save();
                ctx.setLineDash([4, 4]);
                ctx.strokeStyle = 'rgba(200, 162, 88, 0.48)';
                ctx.lineWidth = 1.2;
                ctx.beginPath();
                ctx.moveTo(ex - ev.normal[0] * 26, ey + ev.normal[1] * 26);
                ctx.lineTo(ex + ev.normal[0] * 26, ey - ev.normal[1] * 26);
                ctx.stroke();
                ctx.restore();

                // Punto de impacto
                ctx.fillStyle = ev.tir ? '#F27868' : '#FDE68A';
                ctx.beginPath();
                ctx.arc(ex, ey, 3.6, 0, Math.PI * 2);
                ctx.fill();
            }
        }
    }

    function drawEmitter(m) {
        const [ex, ey] = worldToScreen(emitterPos[0], emitterPos[1], m);
        const active = (dragTarget === 'emitter' || hoverTarget === 'emitter');

        ctx.save();
        ctx.fillStyle = 'rgba(255, 255, 255, 0.16)';
        ctx.beginPath();
        ctx.arc(ex, ey, active ? 15 : 12, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#FFFFFF';
        ctx.strokeStyle = active ? '#FDE68A' : '#F27868';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(ex, ey, 6.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#E2E8F0';
        ctx.font = '600 11px Inter, sans-serif';
        ctx.fillText('Luz blanca', ex - 22, ey - 14);
        ctx.restore();
    }

    function render() {
        const m = getMetrics();
        const dpr = window.devicePixelRatio || 1;
        const targetW = Math.round(m.w * dpr);
        const targetH = Math.round(m.h * dpr);
        if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
        }
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        drawGrid(m);
        drawShape(m);
        const traces = traceSpectrum();
        drawRays(m, traces);
        drawEmitter(m);

        const mid = traces[Math.floor(traces.length / 2)];
        const refrCount = mid ? mid.refrCount : 0;
        const tirCount = mid ? mid.tirCount : 0;
        if (hudShape) hudShape.textContent = shapeLabel;
        if (hudPos) {
            const posLabel = shapeId === 'parabola' ? 'Vértice (h, k)' : 'Centro (h, k)';
            hudPos.textContent = `${posLabel}: (${shapeCenter[0].toFixed(2)}, ${shapeCenter[1].toFixed(2)})`;
        }
        if (hudHits) {
            hudHits.textContent = tirCount > 0
                ? `Refracciones: ${refrCount} · TIR: ${tirCount}`
                : `Refracciones: ${refrCount}`;
        }
    }

    function hitTest(sx, sy, m) {
        const [ex, ey] = worldToScreen(emitterPos[0], emitterPos[1], m);
        if (Math.hypot(sx - ex, sy - ey) <= 18) return 'emitter';
        const [wx, wy] = screenToWorld(sx, sy, m);
        if (isInsideShape(wx, wy)) return 'shape';
        return null;
    }

    function onPointerDown(e) {
        const rect = canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const m = getMetrics();
        const target = hitTest(sx, sy, m);
        if (!target) return;

        dragTarget = target;
        const [wx, wy] = screenToWorld(sx, sy, m);
        if (target === 'shape') {
            dragOffset = [shapeCenter[0] - wx, shapeCenter[1] - wy];
        } else {
            dragOffset = [emitterPos[0] - wx, emitterPos[1] - wy];
        }
        canvas.setPointerCapture(e.pointerId);
        canvas.style.cursor = 'grabbing';
        render();
    }

    function onPointerMove(e) {
        const rect = canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const m = getMetrics();

        if (dragTarget) {
            const [wx, wy] = screenToWorld(sx, sy, m);
            const clampX = Math.max(-m.halfX + 0.5, Math.min(m.halfX - 0.5, wx + dragOffset[0]));
            const clampY = Math.max(-VIEW_HALF_Y + 0.5, Math.min(VIEW_HALF_Y - 0.5, wy + dragOffset[1]));
            if (dragTarget === 'shape') {
                shapeCenter = [clampX, clampY];
            } else {
                emitterPos = [clampX, clampY];
            }
            render();
        } else {
            const h = hitTest(sx, sy, m);
            if (h !== hoverTarget) {
                hoverTarget = h;
                canvas.style.cursor = h ? 'grab' : 'default';
                render();
            }
        }
    }

    function onPointerUp(e) {
        if (!dragTarget) return;
        const wasTarget = dragTarget;
        dragTarget = null;
        canvas.style.cursor = hoverTarget ? 'grab' : 'default';
        try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
        render();
        if (wasTarget) {
            setStateValue('pos', {
                h: Number(shapeCenter[0].toFixed(2)),
                k: Number(shapeCenter[1].toFixed(2)),
                ex: Number(emitterPos[0].toFixed(2)),
                ey: Number(emitterPos[1].toFixed(2)),
            });
        }
    }

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);

    const ro = new ResizeObserver(() => render());
    ro.observe(canvas);
    render();

    return () => {
        canvas.removeEventListener('pointerdown', onPointerDown);
        canvas.removeEventListener('pointermove', onPointerMove);
        canvas.removeEventListener('pointerup', onPointerUp);
        canvas.removeEventListener('pointercancel', onPointerUp);
        ro.disconnect();
    };
}
"""

_SANDBOX_CANVAS = st.components.v2.component(
    "luxsim_refraction_sandbox",
    html=_SANDBOX_HTML,
    css=_SANDBOX_CSS,
    js=_SANDBOX_JS,
)


def _render_shape_equation(shape_id: str, h: float, k: float) -> None:
    """Muestra la ecuación ordinaria y gradiente de la figura posicionada en (h, k)."""
    params = SANDBOX_SHAPE_DEFAULTS[shape_id]
    if shape_id == "circunferencia":
        r = params["r"]
        st.latex(r"(x - h)^2 + (y - k)^2 = r^2")
        st.latex(rf"(x - ({h:.2f}))^2 + (y - ({k:.2f}))^2 = {r**2:.2f}")
        st.latex(r"\nabla F(x, y) = \big(2(x - h),\; 2(y - k)\big)")
    elif shape_id == "elipse":
        a, b = params["a"], params["b"]
        st.latex(r"\frac{(x - h)^2}{a^2} + \frac{(y - k)^2}{b^2} = 1")
        st.latex(
            rf"\frac{{(x - ({h:.2f}))^2}}{{{a**2:.2f}}} + \frac{{(y - ({k:.2f}))^2}}{{{b**2:.2f}}} = 1"
        )
        st.latex(r"\nabla F(x, y) = \left(\frac{2(x - h)}{a^2},\; \frac{2(y - k)}{b^2}\right)")
    elif shape_id == "parabola":
        p, max_h = params["p"], params["h_val"]
        st.latex(r"(x - h)^2 = 4p(y - k),\quad y \in [k,\; k + h_{\max}]")
        st.latex(
            rf"(x - ({h:.2f}))^2 = {4*p:.2f}(y - ({k:.2f})),\quad y \in [{k:.2f},\; {k + max_h:.2f}]"
        )
        st.latex(r"\nabla F(x, y) = \big(2(x - h),\; -4p\big)")
    elif shape_id == "hiperbola":
        a, b, max_y = params["a"], params["b"], params["h_val"]
        st.latex(r"\frac{(x - h)^2}{a^2} - \frac{(y - k)^2}{b^2} = 1,\quad |y - k| \le y_{\max}")
        st.latex(
            rf"\frac{{(x - ({h:.2f}))^2}}{{{a**2:.2f}}} - \frac{{(y - ({k:.2f}))^2}}{{{b**2:.2f}}} = 1"
        )
        st.latex(r"\nabla F(x, y) = \left(\frac{2(x - h)}{a^2},\; -\frac{2(y - k)}{b^2}\right)")


def render_sandbox_view(shape_id: str, reset_counter: int = 0) -> None:
    """Renderiza el entorno interactivo Sandbox de refracción con luz blanca."""
    st.markdown(
        """
        <div class="lux-header">
            <div class="lux-header-title">✦ MIRAGE - <span>Sandbox</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    def_h, def_k = default_shape_center(shape_id)
    def_ex, def_ey = -10.5, 1.4

    comp_key = f"luxsim_sandbox_{shape_id}_{reset_counter}"
    existing_state = st.session_state.get(comp_key)
    if isinstance(existing_state, dict) and "pos" in existing_state and isinstance(existing_state["pos"], dict):
        pos_state = existing_state["pos"]
        cur_h = float(pos_state.get("h", def_h))
        cur_k = float(pos_state.get("k", def_k))
        cur_ex = float(pos_state.get("ex", def_ex))
        cur_ey = float(pos_state.get("ey", def_ey))
    else:
        cur_h, cur_k = def_h, def_k
        cur_ex, cur_ey = def_ex, def_ey

    tab_view, tab_theory = st.tabs(["Visualización", "Fundamento Analítico"])

    with tab_view:
        traces = trace_white_light_refraction(
            origin=(cur_ex, cur_ey),
            direction=(1.0, 0.0),
            shape_id=shape_id,
            center=(cur_h, cur_k),
        )
        mid_trace = traces[len(traces) // 2]

        c1, c2, c3 = st.columns(3)
        c1.metric("Forma refringente", SANDBOX_SHAPE_LABELS[shape_id])
        c2.metric("Posición (h, k)", f"({cur_h:.2f}, {cur_k:.2f})")
        c3.metric("Refracciones del haz", mid_trace.refraction_count)

        result = _SANDBOX_CANVAS(
            key=comp_key,
            data={
                "shapeId": shape_id,
                "shapeLabel": SANDBOX_SHAPE_LABELS[shape_id],
                "center": [cur_h, cur_k],
                "emitter": [cur_ex, cur_ey],
                "defaults": SANDBOX_SHAPE_DEFAULTS,
                "spectrum": WHITE_LIGHT_SPECTRUM,
            },
            default={
                "pos": {"h": cur_h, "k": cur_k, "ex": cur_ex, "ey": cur_ey},
            },
            on_pos_change=lambda: None,
        )

        # Sincronizar inmediatamente si acaba de ocurrir un cambio en el frame actual
        if hasattr(result, "pos") and isinstance(result.pos, dict):
            cur_h = float(result.pos.get("h", cur_h))
            cur_k = float(result.pos.get("k", cur_k))
            cur_ex = float(result.pos.get("ex", cur_ex))
            cur_ey = float(result.pos.get("ey", cur_ey))

    with tab_theory:
        st.markdown("#### Fundamento analítico de la refracción")
        left_t, right_t = st.columns(2, gap="large")

        with left_t:
            st.markdown(f"##### Medio refringente: {SANDBOX_SHAPE_LABELS[shape_id]}")
            _render_shape_equation(shape_id, cur_h, cur_k)

        with right_t:
            st.markdown("##### Ley de Snell y dispersión de Cauchy")
            st.latex(r"n_1 \sin\theta_1 = n_2 \sin\theta_2")
            st.latex(
                r"\hat{T} = \eta\hat{d} + \left(\eta c_1 - \sqrt{1 - \eta^2(1 - c_1^2)}\right)\hat{N},\quad \eta = \frac{n_1}{n_2}"
            )
            st.latex(r"n(\lambda) = n_0 + \frac{B}{\lambda^2}\quad (\text{luz blanca } \lambda \in [405, 650]\text{ nm})")
