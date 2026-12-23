#!/usr/bin/env python3
"""Diapositiva 16:9 «PAVE frente a nosotros»: qué es igual y qué es distinto entre las dos cadenas, de un vistazo.

Es una imagen para pegar en una diapositiva de PowerPoint (el título lo pone la diapositiva) y contarla de palabra a un
público que puede no ser técnico. Filas = las cinco piezas de las dos cadenas, en el mismo orden (entrada, etapa 1,
etapa 2, decisión y salida); columnas = PAVE | veredicto | NOSOTROS. Lo igual va sobre una banda azul pizarra de lado a
lado, con el mismo dibujo en el marco de cada carril y un chip «=»; lo distinto, en dos tarjetas separadas (naranja y
verde) con un chip «≠» morado en medio y dibujos que no se parecen. Sin cifras de resultados.

El SVG se escribe a mano con lo que MuPDF pinta bien (sin degradados, clipPath, pattern, marker, dasharray ni CSS; las
esquinas redondeadas van como arcos de un path, porque el rx de <rect> MuPDF lo aplana) y se pasa a PNG con PyMuPDF. Autocontenido: solo necesita PyMuPDF. Uso, en el host (no hace falta el contenedor):
    PYTHONPATH=<carpeta con pymupdf> python3 scripts/esquema_pave_diapositiva.py [--muestra RUTA.png]
Salidas en docs/estado_del_arte/pave_esquema/:
    diapositiva_pave_vs_nosotros.svg   1600 × 900, vectorial (en PowerPoint: Insertar > Imágenes)
    diapositiva_pave_vs_nosotros.png   3840 × 2160, fondo blanco
Con --muestra guarda además una copia a 1280 × 720, el tamaño al que se verá dentro de la diapositiva.

Fuentes de lo que se afirma (no se añade nada que no esté en ellas):
    docs/estado_del_arte/papers/PAVE-2606.28389v1.md   PAVE: un recorte por jugador (su caja, 2 s), contexto de 30 s
                                                       con las posiciones de los 22, 4 modelos que votan, salida con
                                                       equipo y dorsal
    docs/estado_del_arte/pave_valoracion.md §1          PAVE frente a nuestra cadena (mismos datos de entrada)
    scripts/estado_juego/modelo.py                      nuestra etapa 2: lo visto por T-DEED + posiciones de los 22
    docs/comparativa_benchmark/7.41-7.43                la etapa 2 se quedó en experimento (vía cerrada, no está en
                                                       producción)

Notas del orador (se dicen de palabra; no van en la imagen):
    = Lo común: dos etapas, primero ver la acción y después entender la jugada.
    ≠ La diferencia: PAVE va jugador a jugador y dice quién; nosotros miramos la imagen entera y decimos qué y cuándo.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # versiones antiguas de PyMuPDF
    import fitz

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "docs/estado_del_arte/pave_esquema"
NOMBRE = "diapositiva_pave_vs_nosotros"
W, H = 1600, 900
PNG_ANCHO = 3840
FONT = "Helvetica, Arial, sans-serif"   # MuPDF pinta Helvetica; PowerPoint, Helvetica o Arial (mismas medidas)

# ---- paleta ----------------------------------------------------------------------------------------------------------
NAR, NAR_PILDORA, NAR_BG, NAR_BORDE, NAR_PISTA = "#d7822a", "#b5621a", "#fff4e8", "#e3a868", "#f5d9b9"
VER, VER_BG, VER_BORDE, VER_AREA = "#2e7d4f", "#eef7f1", "#7fb894", "#cfe8d9"
IGU, IGU_BG, IGU_BORDE = "#4f6484", "#d6dfeb", "#9fb0c6"      # «=»
DIS = "#8e44ad"                                                 # «≠»
TXT, GRIS, GRIS_CLARO, NOMBRE_ETAPA = "#1c2a3a", "#56616e", "#aab2bc", "#3d4b5c"
CESPED, CESPED_OSC, GRADA = "#5f9e5a", "#579453", "#3f4c5f"
ROJO, AZUL = "#d64541", "#2f6fb5"
PIEL, OSCURO, BARRA = "#e8b58c", "#2b3440", "#c9d1db"
AMARILLO = "#ffd84d"

# ---- rejilla ---------------------------------------------------------------------------------------------------------
M = 16                                       # margen lateral
CENT_W = 344                                 # columna central: nombre de la pieza y veredicto
LANE_W = (W - 2 * M - CENT_W) // 2           # 612: tarjeta de cada carril
X_PAVE, X_NOS = M, W - M - LANE_W
CX = W / 2
PAD_OUT, TXT_W, GAP_TXT, PIC_W, PAD_IN = 18, 292, 16, 272, 14
assert PAD_OUT + TXT_W + GAP_TXT + PIC_W + PAD_IN == LANE_W
PAVE_PIC = X_PAVE + LANE_W - PAD_IN - PIC_W / 2      # centro del dibujo de PAVE (hacia el centro de la diapositiva)
NOS_PIC = X_NOS + PAD_IN + PIC_W / 2
PAVE_TXT = PAVE_PIC - PIC_W / 2 - GAP_TXT             # el texto de PAVE acaba aquí (alineado a la derecha)
NOS_TXT = NOS_PIC + PIC_W / 2 + GAP_TXT               # el de NOSOTROS empieza aquí (alineado a la izquierda)
Y_CAB, H_CAB = 12, 42                        # cabecera: PAVE · leyenda · NOSOTROS
Y0, FILA_H, HUECO = 74, 146, 20              # cinco filas
HALO_X, HALO_Y = 8, 7                        # lo que la banda de las filas iguales sobresale de las tarjetas
PILL_H, CHIP_TAM = 58, 18
T_PRINC, T_SEC, T_ETAPA, T_PEQ, T_TABLA = 22, 19, 21, 17, 18   # rótulo, secundaria, pieza, mínimos, tarjeta
PILL_W = 0                                   # sale de la frase más larga (ver main)


def ancho(t: str, size: float, bold: bool = False) -> float:
    """Ancho en unidades, carácter a carácter (con tildes, la cadena entera se mide corta)."""
    fn = "hebo" if bold else "helv"
    return sum(fitz.get_text_length(ch, fontname=fn, fontsize=size) for ch in t)


class Lienzo:
    """SVG mínimo con lo que MuPDF pinta bien: sin degradados, clipPath, pattern, marker, dasharray ni CSS."""

    def __init__(self) -> None:
        self.e: list[str] = [f'<rect width="{W}" height="{H}" fill="#ffffff"/>']

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.0, rx=0.0) -> None:
        """Con rx, las esquinas van como arcos de un path: el rx de <rect> MuPDF lo aplana (píldoras en forma de limón)."""
        r = min(rx, w / 2, h / 2)
        if r <= 0:
            self.e.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{sw}"/>')
            return
        x2, y2, a = x + w, y + h, f"A{r:.2f},{r:.2f} 0 0 1"
        self.path(f"M{x + r:.2f},{y:.2f} L{x2 - r:.2f},{y:.2f} {a} {x2:.2f},{y + r:.2f} L{x2:.2f},{y2 - r:.2f} "
                  f"{a} {x2 - r:.2f},{y2:.2f} L{x + r:.2f},{y2:.2f} {a} {x:.2f},{y2 - r:.2f} L{x:.2f},{y + r:.2f} "
                  f"{a} {x + r:.2f},{y:.2f} Z", fill, stroke, sw)

    def circ(self, cx, cy, r, fill="none", stroke="none", sw=0.0) -> None:
        self.e.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" '
                      f'stroke-width="{sw}"/>')

    def elipse(self, cx, cy, rx, ry, fill="none", stroke="none", sw=0.0) -> None:
        self.e.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill}" '
                      f'stroke="{stroke}" stroke-width="{sw}"/>')

    def linea(self, x1, y1, x2, y2, color, sw=1.5, cap="round") -> None:
        self.e.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                      f'stroke-width="{sw}" stroke-linecap="{cap}"/>')

    def poli(self, pts, stroke="none", sw=0.0, fill="none", cerrada=False) -> None:
        tag = "polygon" if cerrada else "polyline"
        p = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        self.e.append(f'<{tag} points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
                      f'stroke-linejoin="round" stroke-linecap="round"/>')

    def path(self, d, fill="none", stroke="none", sw=0.0) -> None:
        self.e.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>')

    def text(self, x, y, s, size, color=TXT, bold=False, anchor="start") -> None:
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        b = ' font-weight="bold"' if bold else ""
        self.e.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{color}" '
                      f'text-anchor="{anchor}"{b}>{s}</text>')

    def punta(self, x, y, dx, dy, color, largo=10.0, medio=6.0) -> None:
        """Punta de flecha (triángulo) con el vértice en (x, y) y dirección unitaria (dx, dy)."""
        px, py = -dy, dx
        bx, by = x - dx * largo, y - dy * largo
        self.poli([(x, y), (bx + px * medio, by + py * medio), (bx - px * medio, by - py * medio)],
                  fill=color, cerrada=True)

    def flecha(self, x1, y1, x2, y2, color, sw=2.6, largo=9.0, medio=5.5) -> None:
        L = math.hypot(x2 - x1, y2 - y1) or 1
        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        self.linea(x1, y1, x2 - dx * largo * 0.8, y2 - dy * largo * 0.8, color, sw, cap="butt")
        self.punta(x2, y2, dx, dy, color, largo, medio)

    def guardar(self, ruta: Path) -> None:
        ruta.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
                        + "\n".join(self.e) + "\n</svg>\n", encoding="utf-8")


# ======================================================================================================================
# Pictogramas
# ======================================================================================================================
def simbolo(c: Lienzo, cx, cy, igual: bool, color, esc=1.0) -> None:
    """«=» o «≠» dibujados con trazos (no dependen de la fuente)."""
    bw, bh, sep = 24 * esc, 5 * esc, 5.6 * esc
    c.rect(cx - bw / 2, cy - sep - bh / 2, bw, bh, fill=color, rx=bh / 2)
    c.rect(cx - bw / 2, cy + sep - bh / 2, bw, bh, fill=color, rx=bh / 2)
    if not igual:
        c.linea(cx + 7 * esc, cy - 14 * esc, cx - 7 * esc, cy + 14 * esc, color, bh * 0.95)


def balon(c: Lienzo, x, y, r) -> None:
    c.circ(x, y, r, fill="#ffffff", stroke="#111111", sw=max(0.9, r * 0.28))


def mini_jugador(c: Lienzo, x, y, s, color) -> None:
    """Jugador de la retransmisión, visto de lejos (pies en y): cabeza, camiseta y piernas."""
    c.rect(x - 2.0 * s, y - 6.5 * s, 4.0 * s, 7.5 * s, fill=color, rx=1.2 * s)
    c.circ(x, y - 8.3 * s, 1.8 * s, fill=PIEL)
    c.linea(x - 1.0 * s, y + 0.8 * s, x - 1.4 * s, y + 4.5 * s, OSCURO, 1.3 * s)
    c.linea(x + 1.0 * s, y + 0.8 * s, x + 1.4 * s, y + 4.5 * s, OSCURO, 1.3 * s)


GENTE_TV = [(0.14, 0.55, ROJO), (0.27, 0.78, AZUL), (0.33, 0.45, ROJO), (0.42, 0.62, AZUL), (0.6, 0.5, ROJO),
            (0.66, 0.8, AZUL), (0.74, 0.58, AZUL), (0.84, 0.46, ROJO), (0.88, 0.74, ROJO)]


def vista_tv(c: Lienzo, x, y, w, h, t=0.0) -> None:
    """Fotograma de retransmisión: grada con el marcador, césped a franjas en perspectiva, líneas y jugadores.
    `t` adelanta un poco a los jugadores y al balón (fotogramas sucesivos de la tira)."""
    c.rect(x, y, w, h, fill=GRADA)
    yc = y + h * 0.25
    c.rect(x, yc, w, y + h - yc, fill=CESPED)
    for i in range(1, 6, 2):
        a, b = x + w * (i / 6 - 0.05), x + w * ((i + 1) / 6 - 0.05)
        c.poli([(a + w * 0.03, yc), (b + w * 0.03, yc), (b - w * 0.02, y + h), (a - w * 0.02, y + h)],
               fill=CESPED_OSC, cerrada=True)
    lw = max(0.9, w / 110)
    c.linea(x, yc + lw, x + w, yc + lw, "#ffffff", lw, cap="butt")
    c.linea(x + w * 0.55, yc + lw, x + w * 0.47, y + h, "#ffffff", lw, cap="butt")
    c.elipse(x + w * 0.51, y + h * 0.66, w * 0.15, h * 0.13, stroke="#ffffff", sw=lw)
    s = h / 52
    for i, (u, v, col) in enumerate(GENTE_TV):
        mini_jugador(c, x + (u + t * (0.05 if i % 2 else 0.03)) * w, y + (v + t * (0.04 if i % 3 == 0 else -0.02)) * h,
                     s, col)
    balon(c, x + w * (0.54 + 0.12 * t), y + h * (0.6 - 0.05 * t), 1.8 * s)
    mw, mh, mx, my = w * 0.3, h * 0.11, x + w * 0.05, y + h * 0.065       # marcador de la tele
    c.rect(mx, my, mw, mh, fill="#ffffff", rx=1.2)
    c.rect(mx + 1.5, my + 1.5, mh - 3, mh - 3, fill=ROJO)
    c.rect(mx + mw - mh + 1.5, my + 1.5, mh - 3, mh - 3, fill=AZUL)


def televisor(c: Lienzo, x, y, w, h) -> None:
    """Televisor de w × h con la retransmisión; la peana ocupa 13 unidades por debajo."""
    c.poli([(x + w * 0.43, y + h - 1), (x + w * 0.57, y + h - 1), (x + w * 0.61, y + h + 9), (x + w * 0.39, y + h + 9)],
           fill=OSCURO, cerrada=True)
    c.rect(x + w * 0.3, y + h + 8, w * 0.4, 5, fill=OSCURO, rx=2.5)
    c.rect(x, y, w, h, fill=OSCURO, rx=8)
    vista_tv(c, x + 6, y + 6, w - 12, h - 12)


CAMISETA_LISTA = [(-0.45, -0.86), (-0.17, -0.86), (0.0, -0.66), (0.17, -0.86), (0.45, -0.86), (0.98, -0.48),
                  (0.76, -0.08), (0.52, -0.26), (0.52, 0.86), (-0.52, 0.86), (-0.52, -0.26), (-0.76, -0.08),
                  (-0.98, -0.48)]


def lista_jugadores(c: Lienzo, x, y, w, h) -> None:
    """Datos de los jugadores: una fila por jugador (camiseta del equipo + dos datos) y «⋮» = siguen más."""
    c.rect(x, y, w, h, fill="#ffffff", stroke=OSCURO, sw=2.2, rx=7)
    c.path(f"M{x},{y + 7} A7,7 0 0 1 {x + 7},{y} L{x + w - 7},{y} A7,7 0 0 1 {x + w},{y + 7} L{x + w},{y + 17} "
           f"L{x},{y + 17} Z", fill=OSCURO)
    for i, col in enumerate((ROJO, AZUL, ROJO, AZUL)):
        fy = y + 31 + i * 18
        c.poli([(x + 15 + px * 8.5, fy + py * 8.5) for px, py in CAMISETA_LISTA], fill=col, cerrada=True)
        c.rect(x + 30, fy - 3.5, (w - 42) * 0.55, 7, fill=BARRA, rx=3.5)
        c.rect(x + 30 + (w - 42) * 0.55 + 5, fy - 3.5, (w - 42) * 0.45 - 5, 7, fill=BARRA, rx=3.5)
    for k in range(3):
        c.circ(x + w / 2, y + 96 + k * 6.5, 2.1, fill=GRIS)


def figura(c: Lienzo, x, top, alto, camiseta, zancada=0.0) -> None:
    """Jugador de cuerpo entero: cabeza, brazos, camiseta del equipo, pantalón y piernas."""
    r = alto * 0.1
    c.circ(x, top + r, r, fill=PIEL)
    ty = top + 2 * r + alto * 0.02
    tw, th = alto * 0.32, alto * 0.33
    c.linea(x - tw / 2 + 1, ty + alto * 0.05, x - tw / 2 - alto * 0.09, ty + th * 0.92, PIEL, alto * 0.075)
    c.linea(x + tw / 2 - 1, ty + alto * 0.05, x + tw / 2 + alto * 0.09, ty + th * 0.92, PIEL, alto * 0.075)
    c.rect(x - tw / 2, ty, tw, th, fill=camiseta, rx=alto * 0.06)
    sy = ty + th - 1
    c.rect(x - tw / 2, sy, tw, alto * 0.13, fill=OSCURO, rx=alto * 0.03)
    ly, pie = sy + alto * 0.11, top + alto - alto * 0.04
    c.linea(x - tw * 0.24, ly, x - tw * 0.3 - zancada, pie, OSCURO, alto * 0.085)
    c.linea(x + tw * 0.24, ly, x + tw * 0.3 + zancada, pie, OSCURO, alto * 0.085)


def recorte(c: Lienzo, x, y, w, h, camiseta, zancada=0.0, con_balon=False) -> None:
    """Un jugador suelto dentro de su caja (marco naranja)."""
    c.rect(x, y, w, h, fill=CESPED, rx=5)
    c.linea(x + 2, y + h * 0.84, x + w - 2, y + h * 0.72, "#ffffff", 1.6, cap="butt")
    figura(c, x + w / 2 - (4 if con_balon else 0), y + h * 0.1, h * 0.82, camiseta, zancada)
    if con_balon:
        balon(c, x + w * 0.8, y + h * 0.87, 4.4)
    c.rect(x, y, w, h, stroke=NAR, sw=3.4, rx=5)


def tira(c: Lienzo, x, y, w, h) -> None:
    """Tira de película con tres fotogramas enteros seguidos (la imagen completa, sin cajas)."""
    c.rect(x, y, w, h, fill=OSCURO, rx=6)
    paso = 13.5
    n = int((w - 10) // paso)
    x0 = x + (w - (n - 1) * paso - 6) / 2
    for i in range(n):
        c.rect(x0 + i * paso, y + 3.5, 6, 5, fill="#ffffff", rx=1.2)
        c.rect(x0 + i * paso, y + h - 8.5, 6, 5, fill="#ffffff", rx=1.2)
    gap = 6
    fw = (w - 4 * gap) / 3
    for k in range(3):
        vista_tv(c, x + gap + k * (fw + gap), y + 12, fw, h - 24, t=0.6 * k)


def curva(c: Lienzo, x, y, w, h, color, fondo) -> None:
    """Probabilidad de acción a lo largo del tiempo: eje con flecha y dos picos marcados."""
    base = y + h

    def v(t):
        return (0.06 + 0.9 * math.exp(-((t - 0.3) / 0.055) ** 2) + 0.58 * math.exp(-((t - 0.72) / 0.05) ** 2)
                + 0.025 * math.sin(t * 37))

    n, x1 = 90, x + w - 20
    pts = [(x + 3 + (x1 - x - 3) * i / n, base - 2 - v(i / n) * (h - 6)) for i in range(n + 1)]
    c.poli(pts + [(pts[-1][0], base - 1), (pts[0][0], base - 1)], fill=fondo, cerrada=True)
    c.poli(pts, stroke=color, sw=3)
    c.flecha(x, base, x + w, base, GRIS, sw=2.4, largo=11, medio=6)
    for t in (0.3, 0.72):
        px, py = pts[round(t * n)]
        c.circ(px, py, 4.6, fill=color, stroke="#ffffff", sw=1.4)


ROJOS = [(0.04, 0.50), (0.20, 0.18), (0.17, 0.40), (0.17, 0.62), (0.21, 0.84),
         (0.38, 0.28), (0.36, 0.55), (0.42, 0.80), (0.60, 0.16), (0.63, 0.47), (0.58, 0.74)]
AZULES = [(0.96, 0.50), (0.82, 0.22), (0.79, 0.42), (0.80, 0.62), (0.83, 0.82),
          (0.70, 0.32), (0.71, 0.63), (0.67, 0.86), (0.50, 0.36), (0.47, 0.64), (0.29, 0.46)]
FOCO = 9                                     # índice en ROJOS del jugador que «atiende» a los demás
ATIENDE = [("r", 8), ("r", 10), ("r", 6), ("a", 2), ("a", 3)]
BALON_DX, BALON_DY, BALON_R = 9, 7, 3.4      # balón a los pies del jugador que atiende
CAMPO_W, CAMPO_H, CAMPO_M, PUNTO_R = 184, 118, 5, 5.4


def campo(c: Lienzo, x, y, w, h) -> None:
    """Campo visto desde arriba con los 22 jugadores (puntos) y las líneas de atención de uno de ellos."""
    c.rect(x, y, w, h, fill=CESPED, rx=4)
    m, lw, bl = CAMPO_M, 1.6, "#ffffff"
    ix, iy, iw, ih = x + m, y + m, w - 2 * m, h - 2 * m
    c.rect(ix, iy, iw, ih, stroke=bl, sw=lw)
    c.linea(x + w / 2, iy, x + w / 2, iy + ih, bl, lw, cap="butt")
    c.circ(x + w / 2, y + h / 2, ih * 0.15, stroke=bl, sw=lw)
    aw, ah, gw, gh = iw * 0.15, ih * 0.52, iw * 0.055, ih * 0.25
    for lado in (0, 1):
        c.rect(ix if lado == 0 else ix + iw - aw, y + h / 2 - ah / 2, aw, ah, stroke=bl, sw=lw)
        c.rect(ix if lado == 0 else ix + iw - gw, y + h / 2 - gh / 2, gw, gh, stroke=bl, sw=lw)

    def pos(p):
        return ix + p[0] * iw, iy + p[1] * ih

    fx, fy = pos(ROJOS[FOCO])
    for eq, i in ATIENDE:
        c.linea(fx, fy, *pos((ROJOS if eq == "r" else AZULES)[i]), AMARILLO, 2.5)
    for p in ROJOS:
        c.circ(*pos(p), PUNTO_R, fill=ROJO, stroke="#ffffff", sw=1.2)
    for p in AZULES:
        c.circ(*pos(p), PUNTO_R, fill=AZUL, stroke="#ffffff", sw=1.2)
    c.circ(fx, fy, PUNTO_R + 3.8, stroke=AMARILLO, sw=2.6)
    balon(c, fx + BALON_DX, fy + BALON_DY, BALON_R)


def cronometro(c: Lienzo, cx, cy, r, texto) -> None:
    """Cronómetro con media esfera rellena y la aguja en las 6 (medio minuto) y el rótulo debajo."""
    c.rect(cx - 5.5, cy - r - 10, 11, 8, fill=OSCURO, rx=2)
    c.linea(cx + r * 0.72, cy - r * 0.72, cx + r * 0.95, cy - r * 0.95, OSCURO, 4.8)
    c.circ(cx, cy, r, fill="#ffffff", stroke=OSCURO, sw=3.2)
    rr = r - 5.5
    c.path(f"M{cx},{cy} L{cx},{cy - rr} A{rr},{rr} 0 0 1 {cx},{cy + rr} Z", fill="#c9d4e4")
    c.linea(cx, cy, cx, cy + rr - 1, OSCURO, 2.8)
    c.circ(cx, cy, 3.2, fill=OSCURO)
    c.text(cx, cy + r + 25, texto, 20, TXT, bold=True, anchor="middle")


def modelo(c: Lienzo, cx, cy, s, color) -> None:
    """Icono de modelo: tesela con una red neuronal de tres capas (3-2-3) unidas entre sí."""
    c.rect(cx - s / 2, cy - s / 2, s, s, fill="#ffffff", stroke=color, sw=max(2.4, s * 0.055), rx=s * 0.22)
    capas = [(-0.27, (-0.24, 0.0, 0.24)), (0.0, (-0.13, 0.13)), (0.27, (-0.24, 0.0, 0.24))]
    nodos = [[(cx + dx * s, cy + dy * s) for dy in dys] for dx, dys in capas]
    for a, b in zip(nodos, nodos[1:]):
        for p in a:
            for q in b:
                c.linea(*p, *q, color, max(1.2, s * 0.03))
    for capa in nodos:
        for p in capa:
            c.circ(*p, s * 0.082, fill=color)


def reloj(c: Lienzo, cx, cy, r, color) -> None:
    c.circ(cx, cy, r, stroke=color, sw=1.8)
    c.linea(cx, cy, cx, cy - r * 0.62, color, 1.7)
    c.linea(cx, cy, cx + r * 0.5, cy, color, 1.7)


def camiseta(c: Lienzo, sx, sy, color, dorsal, k=1.0) -> None:
    """Camiseta con dorsal; `color=None` = camiseta gris vacía con «?» (no se sabe quién)."""
    def p(dx, dy):
        return f"{sx + dx * k:.1f},{sy + dy * k:.1f}"
    d = (f"M{p(-7, -13)} L{p(-14, -11)} L{p(-20, -3)} L{p(-15, 1)} L{p(-12, -2)} L{p(-12, 13)} L{p(12, 13)} "
         f"L{p(12, -2)} L{p(15, 1)} L{p(20, -3)} L{p(14, -11)} L{p(7, -13)} Q{p(0, -7)} {p(-7, -13)} Z")
    if color is None:
        c.path(d, fill="#f1f1f1", stroke="#a9a9a9", sw=1.7)
        c.text(sx, sy + 7.5 * k, "?", 17, "#8a8a8a", bold=True, anchor="middle")
    else:
        c.path(d, fill=color)
        c.text(sx, sy + 7.5 * k, dorsal, 17, "#ffffff", bold=True, anchor="middle")


EVENTOS = [("12:31", "pase", ROJO, "8"), ("12:40", "centro", AZUL, "5"), ("12:52", "tiro", ROJO, "9")]


# ---- el dibujo de cada celda, centrado en (cx, cy); cabe en PIC_W × ~124 -----------------------------------------------
def d_entrada(c: Lienzo, cx, cy) -> None:
    x0 = cx - PIC_W / 2
    tw, th = 158, 92
    televisor(c, x0, cy - (th + 13) / 2, tw, th)
    c.text(x0 + tw + 17, cy + 10, "+", 30, GRIS, bold=True, anchor="middle")
    lista_jugadores(c, x0 + tw + 34, cy - 58, 80, 116)


def d_recortes(c: Lienzo, cx, cy) -> None:
    cw, ch, gap = 72, 88, 26
    x0 = cx - (3 * cw + 2 * gap) / 2
    top = cy - 60
    for i, (col, p, zancada) in enumerate(((ROJO, 0.85, 2.5), (AZUL, 0.3, 0.0), (ROJO, 0.6, 1.5))):
        x = x0 + i * (cw + gap)
        recorte(c, x, top, cw, ch, col, zancada, con_balon=(i == 0))
        c.flecha(x + cw / 2, top + ch + 3, x + cw / 2, top + ch + 16, NAR, sw=2.6, largo=8, medio=5)
        c.rect(x, top + ch + 18, cw, 14, fill=NAR_PISTA, rx=7)
        c.rect(x, top + ch + 18, cw * p, 14, fill=NAR, rx=7)


def d_tira(c: Lienzo, cx, cy) -> None:
    w, th = PIC_W, 72
    top = cy - 62
    tira(c, cx - w / 2, top, w, th)
    c.flecha(cx, top + th + 2, cx, top + th + 16, VER, sw=3, largo=9, medio=6)
    curva(c, cx - w / 2, top + th + 17, w, 36, VER, VER_AREA)


def d_campo(c: Lienzo, cx, cy) -> None:
    x0 = cx - PIC_W / 2
    campo(c, x0, cy - CAMPO_H / 2, CAMPO_W, CAMPO_H)
    cronometro(c, x0 + CAMPO_W + (PIC_W - CAMPO_W) / 2, cy - 10, 25, "30 s")


def d_votan(c: Lienzo, cx, cy) -> None:
    """Cuatro modelos que convergen en una urna (votan)."""
    s, sep = 42, 16
    x0 = cx - (4 * s + 3 * sep) / 2 + s / 2
    fy = cy - 62 + s / 2
    uw, uh, d = 104, 30, 11
    uy = cy + 61 - uh
    ranura = uy - d / 2
    pw, ph = 28, 24
    ptop = ranura - ph
    for i in range(4):
        c.linea(x0 + i * (s + sep), fy + s / 2 + 2, cx + (i - 1.5) * 6, ptop - 3, NAR, 2.4)
    for i in range(4):
        modelo(c, x0 + i * (s + sep), fy, s, NAR)
    c.poli([(cx - uw / 2, uy), (cx + uw / 2, uy), (cx + uw / 2 - 10, uy - d), (cx - uw / 2 + 10, uy - d)],
           fill=NAR_BG, stroke=NAR, sw=2.4, cerrada=True)
    c.rect(cx - pw / 2, ptop, pw, ph, fill="#ffffff", stroke=TXT, sw=1.8, rx=2)
    c.poli([(cx - 7, ptop + 12), (cx - 2, ptop + 17), (cx + 8, ptop + 6)], stroke=NAR, sw=3)
    c.rect(cx - 24, ranura - 3, 48, 6, fill=TXT, rx=3)
    c.rect(cx - uw / 2, uy, uw, uh, fill=NAR_PISTA, stroke=NAR, sw=2.8, rx=5)


def d_uno(c: Lienzo, cx, cy) -> None:
    modelo(c, cx, cy, 60, VER)


def d_tarjeta(c: Lienzo, cx, cy, quien: bool) -> None:
    """Lista de eventos con cabecera cuándo · qué · quién; sin «quién», camisetas grises con «?»."""
    w, hh, fh = 262, 30, 29
    h = hh + len(EVENTOS) * fh + 6
    x, y = cx - w / 2, cy - h / 2
    c.rect(x, y, w, h, fill="#ffffff", stroke="#aab4c0", sw=1.8, rx=10)
    xr, xt, xa, xs = x + 20, x + 35, x + 104, x + w - 36
    c.text(x + 12, y + 21, "cuándo", T_TABLA, GRIS)
    c.text(xa, y + 21, "qué", T_TABLA, GRIS)
    c.text(xs, y + 21, "quién", T_TABLA, GRIS if quien else GRIS_CLARO, anchor="middle")
    c.linea(x + 10, y + hh, x + w - 10, y + hh, "#d5dbe3", 1.5)
    for i, (t, accion, col, dorsal) in enumerate(EVENTOS):
        fy = y + hh + 3 + i * fh + fh / 2
        reloj(c, xr, fy, 7.5, GRIS)
        c.text(xt, fy + 6.5, t, T_TABLA, TXT)
        c.text(xa, fy + 6.5, accion, T_TABLA, TXT, bold=True)
        camiseta(c, xs, fy, col if quien else None, dorsal, k=0.95)


# ======================================================================================================================
# Contenido (ficha verificada; «|» = salto de línea)
# ======================================================================================================================
FILAS = [
    dict(etapa=None, nombre="ENTRADA", igual=True, frase="Mismos partidos|y mismos datos",
         pave=("Vídeo + datos|de los 22 jugadores", "posiciones, equipos… del dataset", d_entrada),
         nos=("Vídeo + datos|de los 22 jugadores", "posiciones, equipos… del dataset", d_entrada)),
    dict(etapa="ETAPA 1", nombre="VER LA ACCIÓN", igual=False, frase="Jugador a jugador|frente a imagen completa",
         pave=("Mira a cada jugador|por separado", "usa su caja · 2 s", d_recortes),
         nos=("Mira la imagen entera", "sin cajas · 8 s · T-DEED", d_tira)),
    dict(etapa="ETAPA 2", nombre="ENTENDER LA JUGADA", igual=True, frase="Misma idea en los dos",
         pave=("Lo visto + posiciones|de los 22 durante 30 s", None, d_campo),
         nos=("Lo visto + posiciones|de los 22 durante 30 s", None, d_campo),
         etiqueta_nos="experimento · no está en producción"),
    dict(etapa=None, nombre="DECISIÓN", igual=False, frase="PAVE combina 4 modelos;|nosotros, uno",
         pave=("4 modelos votan", None, d_votan), nos=("1 solo modelo", None, d_uno)),
    dict(etapa=None, nombre="SALIDA", igual=False, frase="Solo PAVE dice quién|(equipo y dorsal)",
         pave=("Qué, cuándo y quién", None, lambda c, x, y: d_tarjeta(c, x, y, True)),
         nos=("Qué y cuándo", None, lambda c, x, y: d_tarjeta(c, x, y, False))),
]


# ======================================================================================================================
# Composición
# ======================================================================================================================
def bloque_texto(c: Lienzo, x, cy, anchor, princ, secun=None, etiqueta=None) -> None:
    """Rótulo en negrita (1-2 líneas), secundaria gris y, si hay, la etiqueta en píldora; centrado en cy."""
    lp = princ.split("|")
    ls = secun.split("|") if secun else []
    lineas = [(t, 26 * k, T_PRINC, TXT, True) for k, t in enumerate(lp)]    # (texto, línea base relativa, ...)
    b = 26 * (len(lp) - 1)
    for k, t in enumerate(ls):
        b += 25 if k == 0 else 23
        lineas.append((t, b, T_SEC, GRIS, False))
    arriba, abajo = -16, b + 4                     # caja visual: altura de mayúsculas y descendentes
    if etiqueta:
        e_top = b + 13
        abajo = e_top + 28
    b0 = cy - (arriba + abajo) / 2
    for t, dy, size, col, bold in lineas:
        c.text(x, b0 + dy, t, size, col, bold=bold, anchor=anchor)
    if etiqueta:
        ew = ancho(etiqueta, T_PEQ) + 16
        ex = x if anchor == "start" else x - ew
        c.rect(ex, b0 + e_top, ew, 28, fill="#f4f5f7", stroke="#9aa3ad", sw=1.4, rx=14)
        c.text(ex + ew / 2, b0 + e_top + 19.5, etiqueta, T_PEQ, GRIS, anchor="middle")


def chip(c: Lienzo, top, igual: bool, frase: str) -> None:
    """Píldora maciza con «=» o «≠» y la frase en blanco; en lo igual, unida a las dos tarjetas."""
    color = IGU if igual else DIS
    px, cyc = CX - PILL_W / 2, top + PILL_H / 2
    if igual:
        c.linea(X_PAVE + LANE_W, cyc, px + 4, cyc, IGU, 3.2, cap="butt")
        c.linea(px + PILL_W - 4, cyc, X_NOS, cyc, IGU, 3.2, cap="butt")
    c.rect(px, top, PILL_W, PILL_H, fill=color, rx=PILL_H / 2)
    c.circ(px + PILL_H / 2, cyc, PILL_H / 2 - 6, fill="#ffffff")
    simbolo(c, px + PILL_H / 2, cyc, igual, color)
    lineas = frase.split("|")
    y = cyc - (len(lineas) - 1) * 21 / 2 + 6.5
    for t in lineas:
        c.text(px + PILL_H + 4, y, t, CHIP_TAM, "#ffffff", bold=True)
        y += 21


def centro(c: Lienzo, y, f) -> None:
    """Columna central, centrada en la fila: «ETAPA n» pequeño y gris, el nombre de la pieza en negrita y el chip."""
    arriba = -36 if f["etapa"] else -15            # desde la línea base del nombre hasta lo más alto del grupo
    nb = y + FILA_H / 2 - (arriba + 12 + PILL_H) / 2
    if f["etapa"]:
        c.text(CX, nb - 24, f["etapa"], T_PEQ, GRIS, bold=True, anchor="middle")
    c.text(CX, nb, f["nombre"], T_ETAPA, NOMBRE_ETAPA, bold=True, anchor="middle")
    chip(c, nb + 12, f["igual"], f["frase"])


def cabecera(c: Lienzo, xc, nombre, sub, color) -> None:
    nw = ancho(nombre, 28, bold=True) + 40
    sw = ancho(sub, 20)
    x = xc - (nw + 14 + sw) / 2
    c.rect(x, Y_CAB, nw, H_CAB, fill=color, rx=H_CAB / 2)
    c.text(x + nw / 2, Y_CAB + 31, nombre, 28, "#ffffff", bold=True, anchor="middle")
    c.text(x + nw + 14, Y_CAB + 28, sub, 20, TXT)


def leyenda(c: Lienzo, cx, cy) -> None:
    items = [(True, IGU, "igual"), (False, DIS, "distinto")]
    anchos = [30 + 8 + ancho(t, 19) for _, _, t in items]
    x = cx - (sum(anchos) + 30) / 2
    for (ig, col, t), a in zip(items, anchos):
        c.circ(x + 15, cy, 15, fill=col)
        simbolo(c, x + 15, cy, ig, "#ffffff", esc=0.6)
        c.text(x + 38, cy + 7, t, 19, TXT)
        x += a + 30


def flecha_abajo(c: Lienzo, x, y1, y2, color) -> None:
    """Paso de una fila a la siguiente: flecha corta y gruesa."""
    c.linea(x, y1, x, y2 - 9, color, 4.2, cap="butt")
    c.punta(x, y2, 0, 1, color, largo=11, medio=9)


def dibujar() -> Lienzo:
    c = Lienzo()
    cabecera(c, X_PAVE + LANE_W / 2, "PAVE", "1.º en PCBAS 2026", NAR_PILDORA)
    cabecera(c, X_NOS + LANE_W / 2, "NOSOTROS", "T-DEED + estado del juego", VER)
    leyenda(c, CX, Y_CAB + H_CAB / 2)

    ys = [Y0 + i * (FILA_H + HUECO) for i in range(len(FILAS))]
    for f, y in zip(FILAS, ys):           # fondos
        if f["igual"]:                    # banda pizarra de lado a lado; cada carril conserva su marco
            c.rect(X_PAVE - HALO_X, y - HALO_Y, W - 2 * M + 2 * HALO_X, FILA_H + 2 * HALO_Y, fill=IGU_BG,
                   stroke=IGU_BORDE, sw=2, rx=20)
            c.rect(X_PAVE, y, LANE_W, FILA_H, stroke=NAR_BORDE, sw=2, rx=14)
            c.rect(X_NOS, y, LANE_W, FILA_H, stroke=VER_BORDE, sw=2, rx=14)
        else:
            c.rect(X_PAVE, y, LANE_W, FILA_H, fill=NAR_BG, stroke=NAR_BORDE, sw=2, rx=14)
            c.rect(X_NOS, y, LANE_W, FILA_H, fill=VER_BG, stroke=VER_BORDE, sw=2, rx=14)
    for y in ys[1:]:                      # flujo de arriba abajo
        flecha_abajo(c, PAVE_PIC, y - HUECO + 2, y - 1, NAR)
        flecha_abajo(c, NOS_PIC, y - HUECO + 2, y - 1, VER)
    for f, y in zip(FILAS, ys):           # contenido
        cy = y + FILA_H / 2
        tp, sp, dp = f["pave"]
        tn, sn, dn = f["nos"]
        bloque_texto(c, PAVE_TXT, cy, "end", tp, sp)
        bloque_texto(c, NOS_TXT, cy, "start", tn, sn, f.get("etiqueta_nos"))
        dp(c, PAVE_PIC, cy)
        dn(c, NOS_PIC, cy)
        centro(c, y, f)
    return c


def render(svg: Path, png: Path, ancho_px: int) -> tuple[int, int]:
    doc = fitz.open(svg)
    pdf = fitz.open("pdf", doc.convert_to_pdf())
    page = pdf[0]
    zoom = ancho_px / page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    pix.save(png)
    return pix.width, pix.height


def comprobar() -> None:
    """Que los textos quepan en su columna y que en el campo nada se pise (puntos, balón y líneas de atención)."""
    for f in FILAS:
        for princ, secun, _ in (f["pave"], f["nos"]):
            for t in princ.split("|"):
                assert ancho(t, T_PRINC, True) <= TXT_W, f"no cabe: {t}"
            for t in (secun.split("|") if secun else []):
                assert ancho(t, T_SEC) <= TXT_W, f"no cabe: {t}"
        if f.get("etiqueta_nos"):
            assert ancho(f["etiqueta_nos"], T_PEQ) + 16 <= TXT_W, "no cabe la etiqueta"
        assert ancho(f["nombre"], T_ETAPA, True) <= CENT_W - 24, f"no cabe: {f['nombre']}"
    assert X_PAVE + LANE_W + 14 <= CX - PILL_W / 2, "el chip pisa las tarjetas"
    iw, ih = CAMPO_W - 2 * CAMPO_M, CAMPO_H - 2 * CAMPO_M
    pts = [(x * iw, y * ih) for x, y in ROJOS + AZULES]
    dmin = min(math.dist(a, b) for i, a in enumerate(pts) for b in pts[i + 1:])
    assert dmin > 2 * PUNTO_R + 1.5, f"jugadores demasiado juntos: {dmin:.1f}"
    foco = pts[FOCO]
    otros = [p for p in pts if p != foco]
    assert all(math.dist((foco[0] + BALON_DX, foco[1] + BALON_DY), p) > PUNTO_R + BALON_R + 1 for p in otros), \
        "el balón pisa a un jugador"
    for eq, i in ATIENDE:                  # cada línea de atención no debe cruzar por encima de otro jugador
        q = pts[i if eq == "r" else len(ROJOS) + i]
        for p in otros:
            if p != q:
                t = max(0.0, min(1.0, ((p[0] - foco[0]) * (q[0] - foco[0]) + (p[1] - foco[1]) * (q[1] - foco[1]))
                                 / math.dist(foco, q) ** 2))
                cerca = (foco[0] + t * (q[0] - foco[0]), foco[1] + t * (q[1] - foco[1]))
                assert math.dist(p, cerca) > PUNTO_R + 2, f"la línea de atención a {eq}{i} cruza un jugador"


def main() -> None:
    global PILL_W
    ap = argparse.ArgumentParser(description="Diapositiva 16:9 PAVE frente a nosotros (SVG + PNG).")
    ap.add_argument("--muestra", type=Path, help="guarda además una copia a 1280 × 720 en esta ruta")
    args = ap.parse_args()
    largo = max(ancho(t, CHIP_TAM, True) for f in FILAS for t in f["frase"].split("|"))
    PILL_W = round(PILL_H + 4 + largo + 18)
    comprobar()
    SALIDA.mkdir(parents=True, exist_ok=True)
    svg, png = SALIDA / f"{NOMBRE}.svg", SALIDA / f"{NOMBRE}.png"
    dibujar().guardar(svg)
    print(svg.relative_to(RAIZ), f"{W} × {H}")
    print(png.relative_to(RAIZ), " × ".join(map(str, render(svg, png, PNG_ANCHO))))
    if args.muestra:
        print(args.muestra, " × ".join(map(str, render(svg, args.muestra, 1280))))


if __name__ == "__main__":
    main()
