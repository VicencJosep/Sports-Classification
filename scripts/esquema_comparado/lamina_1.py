"""Lámina 1 de 4 · Vista general: las dos cadenas, una encima de otra (PAVE arriba, NUESTRO abajo).

Cinco columnas comunes (Entrada · Etapa 1 · Etapa 2 · Decisión final · Salida) con las mismas x en las dos franjas,
una banda de chips =/≠/≈ en medio, la escalera de resultados en FOOTPASS val y el panel «En llano».

Uso (en el host, con PyMuPDF en el PYTHONPATH):
    PYTHONPATH=<pylib> python3 scripts/esquema_comparado/lamina_1.py   # → previews/lamina_1.svg y .png

Cifras: solo de HECHOS.md (la sección va en un comentario junto a cada una).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from base import *  # noqa: E402,F401,F403
from base import Lienzo, M, W, ESTILOS, TINTA, GRIS, GRIS_LINEA, FLECHA, IGUAL, DISTINTO, PARECIDO, LOCAL  # noqa: E402
from base import aclarar, oscurecer, medir, guardar  # noqa: E402

SALIDA = Path(os.environ.get(
    "ESQUEMA_PREVIEWS",
    "/tmp/claude-1000/-media-dd1-Projects-Vicen--Sports-Classification/f2947577-6ad8-4452-bf09-ec1db6f8f089/scratchpad/previews"))

NAR = ESTILOS["pave"]["stroke"]
VER = ESTILOS["nuestro"]["stroke"]
ROJO = ESTILOS["aviso"]["stroke"]
DATOS = ESTILOS["datos"]["stroke"]

# Columnas comunes (x, ancho): las mismas en la franja de PAVE y en la NUESTRA.
COLS = [(82, 290), (397, 340), (762, 350), (1137, 250), (1412, 222)]
HF = 240            # alto de cada franja
R1 = 34             # arriba de la fila 1 de pictogramas (relativo a la franja)
R2 = 132            # arriba de la fila 2
YF = 162            # línea de las flechas entre columnas
YRUTA = 226         # flecha «posiciones → etapa 2», por debajo de todo


# ---------------------------------------------------------------------------------------------------------------------
# Dibujos locales (solo primitivas del Lienzo)
def caja_chip(lz: Lienzo, x, y, w, h, signo, texto, color, tam=13.5) -> None:
    """Recuadro destacado con chip =/≠ a la izquierda y una frase (con **negrita** en el color del chip)."""
    lz.rect(x, y, w, h, aclarar(color, 0.9), color, 1.6, rx=10)
    r = 17
    lz.simbolo_chip(x + 16 + r, y + h / 2, r, signo, color)
    ancho = w - (2 * r + 32) - 16
    alto_t = lz.alto_parrafo(ancho, texto, tam, 1.3)
    lz.parrafo(x + 2 * r + 32, y + (h - alto_t) / 2, ancho, texto, tam, TINTA, 1.3, color_negrita=oscurecer(color, 0.1))


def rotulo(lz: Lienzo, cx, y, w, texto, tam=11.5, color=TINTA, borde=GRIS_LINEA) -> float:
    """Rótulo de varias líneas centrado en cx sobre fondo blanco (para poner encima de un dibujo). → alto."""
    alto_t = lz.alto_parrafo(w - 12, texto, tam, 1.25)
    lz.rect(cx - w / 2, y, w, alto_t + 8, "#ffffff", borde, 1, rx=5, opacidad=0.96)
    lz.parrafo(cx, y + 4, w - 12, texto, tam, color, 1.25, anchor="middle")
    return alto_t + 8


def pila_mapas(lz: Lienzo, x, y, w, h, color) -> None:
    """Dos hojas detrás del mapa de calor: hay una por acción (9 en total)."""
    for k in (2, 1):
        lz.rect(x + 5 * k, y - 5 * k, w, h, aclarar(color, 0.9 - 0.1 * k), aclarar(color, 0.4), 0.9)


def bloque(lz: Lienzo, x, y, w, h, texto, estilo, n_capas) -> None:
    """Bloque de red: recuadro con el nombre y n rayitas de capas abajo."""
    st = ESTILOS[estilo]
    lz.rect(x, y, w, h, st["fill"], st["stroke"], 1.3, rx=6)
    lz.text(x + w / 2, y + 15, texto, 11.5, st["texto"], negrita=True, anchor="middle")
    paso = (w - 20) / n_capas
    for k in range(n_capas):
        lz.rect(x + 10 + k * paso + 1, y + h - 12, paso - 2, 6, st["stroke"], rx=1.5, opacidad=0.55)


def hoja_tuplas(lz: Lienzo, x, y, w, h) -> None:
    """Hoja que PAVE «escribe» pieza a pieza: (fotograma, acción, rol)."""
    lz.rect(x + 3, y + 3, w, h, "#000000", rx=4, opacidad=0.08)
    lz.rect(x, y, w, h, "#ffffff", NAR, 1.3, rx=4)
    lz.text(x + 8, y + 15, "escribe:", 11, GRIS, cursiva=True)
    for k, t in enumerate(("(312,pase,rol L7)", "(355,tiro,rol V9)")):
        lz.text(x + 8, y + 32 + 15 * k, t, 11, ESTILOS["pave"]["texto"], mono=True)
    lz.rect(x + 8 + medir("(355,tiro,rol V9)", 11, mono=True) + 3, y + 37, 2, 12, NAR)  # cursor


def tira_probabilidades(lz: Lienzo, x, y, w, h) -> None:
    """Salida de NUESTRA etapa 2: 9 probabilidades en cada instante (sin jugador)."""
    lz.rect(x + 3, y + 3, w, h, "#000000", rx=4, opacidad=0.08)
    lz.rect(x, y, w, h, "#ffffff", VER, 1.3, rx=4)
    lz.text(x + 8, y + 15, "en cada instante:", 11, GRIS, cursiva=True)
    alturas = [0.12, 0.85, 0.2, 0.08, 0.1, 0.06, 0.3, 0.05, 0.14]
    bw = (w - 16) / 9
    yb = y + h - 7
    for k, a in enumerate(alturas):
        hb = (h - 30) * a
        lz.rect(x + 8 + k * bw + 1.5, yb - hb, bw - 3, hb, VER if k == 1 else aclarar(VER, 0.55), rx=1)
    lz.linea(x + 6, yb, x + w - 6, yb, GRIS, 0.8)


def decision_nuestra(lz: Lienzo, x, y, w, h) -> None:
    """Paralelo de base.votacion para NUESTRO: ventanas solapadas del mismo modelo → media → NMS suave → umbral 0,15."""
    lw = 64
    x0, x1 = x + lw, x + w
    L = x1 - x0
    top, res_h = 22, 30
    yr = y + h - res_h
    zona = yr - 8 - (y + top)
    rh = zona / 3.8
    picos = [(0.22, 0.82), (0.29, 0.5), (0.55, 0.62), (0.85, 0.06)]   # (t, alto); el 2.º es vecino del 1.º

    def f(t):
        return min(1.0, 0.04 + sum(a * math.exp(-((t - c) / 0.022) ** 2 / 2) for c, a in picos))

    # tolerancia del NMS (como la de la votación)
    t0 = picos[0][0]
    lz.flecha(x0 + (t0 - 0.06) * L, y + 9, x0 + (t0 + 0.06) * L, y + 9, GRIS, 1.1, tam_punta=5, doble=True)
    lz.text(x0 + (t0 + 0.06) * L + 6, y + 13, "NMS ±12 pasos", 11, GRIS, mono=True)
    # ventanas solapadas
    for i, (a, b) in enumerate(((0.0, 0.62), (0.38, 1.0))):
        yy = y + top + i * rh
        lz.text(x0 - 8, yy + rh / 2 + 4, f"ventana {i + 1}", 11, GRIS, anchor="end")
        lz.rect(x0 + a * L, yy + 3, (b - a) * L, rh - 6, aclarar(VER, 0.86), VER, 1, rx=4)
        pts = [(x0 + (a + (b - a) * k / 60) * L, yy + rh - 5 - (rh - 10) * f(a + (b - a) * k / 60)) for k in range(61)]
        lz.polilinea(pts, VER, 1.0, opacidad=0.6)
    # media de las ventanas + umbral
    ym, hm = y + top + 2 * rh + 4, 1.8 * rh - 4
    lz.text(x0 - 8, ym + hm / 2 + 4, "media", 11, TINTA, negrita=True, anchor="end")
    lz.rect(x0 + 0.38 * L, ym, 0.24 * L, hm, aclarar(VER, 0.82))
    yb = ym + hm

    def Y(v):
        return yb - (hm - 4) * v
    lz.linea(x0, yb, x1, yb, "#8a96a3", 1)
    pts = [(x0 + L * k / 140, Y(f(k / 140))) for k in range(141)]
    lz.poligono(pts + [(x1, yb), (x0, yb)], VER, opacidad=0.08)
    lz.polilinea(pts, VER, 1.6)
    yu = Y(0.15)
    lz.discontinua(x0, yu, x1, yu, ROJO, 1.2, d=5, g=4)
    lz.text(x1 - 2, yu - 4, "0,15", 11, ROJO, anchor="end", negrita=True)
    # picos: aceptado, rebajado por el NMS, bajo el umbral
    for k, (c, a) in enumerate(picos):
        px, py = x0 + c * L, Y(f(c))
        if k == 1:      # vecino: el NMS suave lo rebaja
            lz.circulo(px, py, 3.2, "#ffffff", GRIS, 1.2)
            lz.flecha(px + 7, py - 4, px + 7, py + 12, GRIS, 1.1, tam_punta=5)
            continue
        acept = a >= 0.15
        lz.circulo(px, py, 3.4, VER if acept else "#ffffff", VER, 1.2)
    # eventos
    lz.linea(x0, yr - 4, x1, yr - 4, GRIS_LINEA, 1)
    lz.text(x0 - 8, yr + res_h / 2 + 4, "evento", 11, TINTA, negrita=True, anchor="end")
    for c, a in (picos[0], picos[2], picos[3]):
        gx, cy, d = x0 + c * L, yr + res_h / 2, 7
        acept = a >= 0.15
        col = VER if acept else "#9aa5b1"
        lz.flecha(gx, yb + 2, gx, cy - d - 2, col, 1.2, tam_punta=6)
        lz.poligono([(gx, cy - d), (gx + d, cy), (gx, cy + d), (gx - d, cy)], col if acept else "#ffffff", col, 1.3)
        if acept:
            lz.text(gx + d + 5, cy + 4, "sí", 11, TINTA, negrita=True)
        else:
            lz.cruz(gx + d + 9, cy, 9, ROJO, 1.6)


def quien(lz: Lienzo, x, y, sabe: bool) -> None:
    """Jugador recortado con su dorsal (PAVE) o gris con «?» (NUESTRO)."""
    tam = 64
    lz.recorte_jugador(x, y, tam, LOCAL if sabe else "#9aa5b1", pose=1)
    cx = x + tam * 0.31
    lz.text(cx, y + tam * 0.47, "7" if sabe else "?", 15, "#ffffff", negrita=True, anchor="middle")
    tx = x + tam * 0.62 + 12
    if sabe:
        lz.texto_rico(tx, y + 24, "**quién:**", 13, ESTILOS["pave"]["texto"])
        lz.texto_rico(tx, y + 42, "equipo L, dorsal 7", 12.5, ESTILOS["pave"]["texto"])
    else:
        lz.texto_rico(tx, y + 24, "**quién:**", 13, ESTILOS["nuestro"]["texto"])
        lz.texto_rico(tx, y + 42, "no lo sabe", 12.5, ESTILOS["nuestro"]["texto"])


def panel_llano_2col(lz: Lienzo, x, y, w, items, corte, titulo="En llano", tam=12.5, pad=14) -> float:
    """Como base.panel_en_llano pero en dos columnas (items[:corte] y items[corte:]). → alto."""
    i0 = len(lz.e)
    lz.text(x + pad, y + pad + 12, titulo, 15, TINTA, negrita=True)
    lz.text(x + pad + medir(titulo, 15, True) + 10, y + pad + 12,
            "los números son los círculos de la lámina", 11.5, GRIS, cursiva=True)
    cy0 = y + pad + 22
    lz.linea(x + pad, cy0, x + w - pad, cy0, GRIS_LINEA, 1)
    cy0 += 8
    sep = 22
    colw = (w - 2 * pad - sep) / 2
    fin = cy0
    for c, grupo in enumerate((items[:corte], items[corte:])):
        cx, cy = x + pad + c * (colw + sep), cy0
        for n, tit, txt, color in grupo:
            lh = tam * 1.32
            lz.numero(cx + 11, cy + lh / 2 + 0.5, n, color, 10)
            cy = lz.parrafo(cx + 30, cy, colw - 30, f"**{tit}.** {txt}", tam, TINTA, 1.32) + 8
        fin = max(fin, cy)
    alto = fin - y + pad - 8
    with lz.detras(i0):
        lz.rect(x, y, w, alto, "#fbfcfd", GRIS_LINEA, 1.2, rx=10)
    return alto


def escalera(lz: Lienzo, x, y, w) -> float:
    """Cascada de NUESTROS resultados en FOOTPASS val (solo la acción) y PAVE aparte (otra prueba). → alto."""
    lz.text(x, y + 15, "Resultados en FOOTPASS val · Macro-F1@0,15", 15, TINTA, negrita=True)
    lz.texto_rico(x, y + 33, "NUESTRO acierta si da con la **acción**; PAVE, además, con el **equipo** y el **dorsal**. "
                  "Val es optimista para los dos.", 12, GRIS)
    top, alto_plot = y + 56, 156
    bot = top + alto_plot
    vmin, vmax = 50.0, 70.0

    def Y(v):
        return bot - (v - vmin) / (vmax - vmin) * alto_plot
    ex = x + 34                                   # eje vertical
    xf = x + w
    for v in (50, 55, 60, 65, 70):
        if v > vmin:
            lz.discontinua(ex, Y(v), xf, Y(v), "#e1e6ec", 0.8, d=2, g=3)
        lz.linea(ex - 4, Y(v), ex, Y(v), "#7d8a99", 1)
        lz.text(ex - 7, Y(v) + 4, str(v), 11, GRIS, anchor="end")
    lz.linea(ex, top - 4, ex, bot, "#7d8a99", 1)
    lz.linea(ex, bot, xf, bot, "#7d8a99", 1)
    for d in (-3, 3):                             # corte del eje: empieza en 50
        lz.linea(ex - 5, bot - 9 + d, ex + 5, bot - 13 + d, "#7d8a99", 1.2)

    cw, g = 118, 14
    x0 = ex + 20
    bw = 46
    # (título, sub, desde, hasta, estilo, delta)   HECHOS §3 (escalera: 54,7 → +6,6 → +1,7 → +3,7 = 66,7)
    # verde oscuro = etapa 1; verde claro = lo que añade la etapa 2, que solo sube en FOOTPASS (HECHOS §3, §5, §7.43)
    pasos = [("T-DEED SNB_tv3", "solo Etapa 1", 50.0, 54.7, "base", None),
             ("+ leer las curvas", "Etapa 2 · semillas 61,9 / 60,6", 54.7, 61.3, "claro", "+6,6"),
             ("+ posiciones sin fuga", "al borde del ruido", 61.3, 63.0, "claro", "+1,7"),
             ("+ fuga de la etiqueta", "no vale: esconde la respuesta", 63.0, 66.7, "aviso", "+3,7")]
    centros = []
    for k, (tit, sub, a, b, est, delta) in enumerate(pasos):
        cx = x0 + k * (cw + g) + cw / 2
        centros.append(cx)
        bx = cx - bw / 2
        if est == "aviso":
            lz.rect(bx, Y(b), bw, Y(a) - Y(b), ESTILOS["aviso"]["fill"])
            lz.rayado(bx, Y(b), bw, Y(a) - Y(b), ROJO, 5, 1.1, 0.6)
            lz.rect(bx, Y(b), bw, Y(a) - Y(b), "none", ROJO, 1.6)
        else:
            lz.rect(bx, Y(b), bw, Y(a) - Y(b), aclarar(VER, 0.45) if est == "claro" else VER, rx=2)
        if k:                                     # escalón desde el peldaño anterior
            lz.discontinua(centros[k - 1] + bw / 2, Y(a), bx, Y(a), "#8a96a3", 1, d=3, g=3)
        if delta:
            lz.text(bx + bw + 5, (Y(a) + Y(b)) / 2 + 4, delta, 12, ROJO if est == "aviso" else VER, negrita=True)
        valor = num(b)
        col_v = ROJO if est == "aviso" else TINTA
        lz.text(cx, Y(b) - 6, valor, 13.5, col_v, negrita=True, anchor="middle")
        if est == "aviso":                        # tachado: con fuga no cuenta (HECHOS §2)
            wv = medir(valor, 13.5, True)
            lz.linea(cx - wv / 2 - 2, Y(b) - 10.5, cx + wv / 2 + 2, Y(b) - 10.5, ROJO, 1.6)
            lz.insignia(bx - 8, Y(b) - 19, "CON FUGA", ROJO, 11, anchor="end")
            lz.numero(bx - 8 - medir("CON FUGA", 11, True) - 14 - 16, Y(b) - 9.5, 7, ROJO)
        lz.parrafo(cx, bot + 6, cw + 6, f"**{tit}**", 11.5, TINTA, 1.2, anchor="middle")
        lz.parrafo(cx, bot + 21, cw + 6, sub, 11, GRIS, 1.2, cursiva=True, anchor="middle")
    # nuestro tracking: 61,9 con 1 semilla (HECHOS §3, §7.44) → marca hueca junto al peldaño honesto
    cx2 = centros[2]
    tx, ty = cx2 + bw / 2 + 62, Y(61.9)
    lz.circulo(tx, ty, 5, "#ffffff", VER, 1.8)
    lz.text(tx, ty + 19, "61,9", 12, VER, negrita=True, anchor="middle")
    lz.parrafo(tx, ty + 24, 104, "con nuestro tracking (1 semilla): empata", 11, VER, 1.15, cursiva=True,
               anchor="middle")
    # leyenda de colores de la escalera, arriba a la izquierda (zona vacía)
    for k, (fill, txt) in enumerate(((VER, "Etapa 1"), (aclarar(VER, 0.45), "Etapa 2: solo sube en FOOTPASS"))):
        ly = Y(69.2) + k * 17
        lz.rect(x0, ly - 9, 12, 12, fill, rx=2)
        lz.text(x0 + 18, ly + 1, txt, 11, GRIS)
    # PAVE aparte: otra prueba (exige equipo y dorsal) · HECHOS §3 (P tabla 1) y §2
    xd = x0 + 4 * (cw + g) + 4
    lz.discontinua(xd, top - 6, xd, bot + 44, "#9aa5b1", 1.2, d=5, g=4)
    lz.text(xd + 6, top + 6, "otra prueba", 11, GRIS, cursiva=True)
    cxp = xd + (xf - xd) / 2 + 4
    yp, d = Y(60.9), 9
    lz.poligono([(cxp, yp - d), (cxp + d, yp), (cxp, yp + d), (cxp - d, yp)], "#ffffff", NAR, 2.2)
    lz.text(cxp + d + 6, yp + 5, "60,9", 13.5, NAR, negrita=True)
    lz.parrafo(cxp, bot + 6, xf - xd - 8, "**PAVE (4 modelos)**", 11.5, TINTA, 1.2, anchor="middle")
    lz.parrafo(cxp, bot + 21, xf - xd - 8, "+ equipo y dorsal", 11, NAR, 1.2, cursiva=True, anchor="middle")
    lz.numero(cxp - 22, yp - 18, 6, TINTA)
    return bot + 40 - y


# ---------------------------------------------------------------------------------------------------------------------
# Franjas
def col(k):
    return COLS[k]


def franja_pave(lz: Lienzo, T: float) -> None:
    st = ESTILOS["pave"]
    lz.franja(M, T, W - 2 * M, HF, "pave", "PAVE")
    nombres = ["FOOTPASS + datos tácticos", "TAAD", "DST", "4 DST + fusión", "lista con «quién»"]
    for k, t in enumerate(nombres):
        lz.insignia(col(k)[0], T + 8, t, NAR, 11, hueco=True)
    # 0 · Entrada: vídeo con cajas + tabla de datos tácticos (HECHOS §1 Entrada)
    x, w = col(0)
    r = lz.fotograma(x, T + R1, 150, 84, cajas=True, semilla=3)
    lz.tabla_posiciones(x, T + R2, w, 76, filas=2, semilla=0, columnas=("jug", "x", "y", "vx", "vy", "vis"))
    lz.numero(x + w - 6, T + R2 - 2, 1, NAR)
    # HECHOS §1 Entrada: «352×640» es el nombre del vídeo reducido del dataset (alto × ancho); se escribe ancho × alto,
    # como el 796×448 de NUESTRO, para que no parezca un vídeo vertical.
    lz.flecha(x + 156, T + R1 + 34, col(1)[0] - 6, T + R1 + 34, FLECHA, 1.8, etiqueta="640×352", etq_mono=True,
              etq_dy=-11)
    lz.parrafo((x + 156 + col(1)[0]) / 2, T + R1 + 47, 140, "(del baseline; no publicado)", 11, GRIS, 1.2,
               cursiva=True, anchor="middle")
    # 1 · Etapa 1 (TAAD): 2 s del fotograma entero → X3D-L → RoI-Align por caja → 9 puntuaciones por jugador
    x, w = col(1)
    lz.tira_fotogramas(x, T + R1, 150, 84, n=3, semilla=11, cajas=True)
    lz.flecha(x, T + R1 + 92, x + 150, T + R1 + 92, GRIS, 1.3, tam_punta=7, etiqueta="2 s · 50 f", etq_mono=True)
    lz.text(x + 75, T + R1 + 107, "(del baseline: no publicado)", 11, GRIS, cursiva=True, anchor="middle")
    lz.numero(x + 4, T + R1 + 2, 2, NAR)
    cx = x + 228
    lz.flecha(x + 156, T + R1 + 40, cx - 6, T + R1 + 40, FLECHA, 1.8)
    lz.cubo(cx, T + R1 + 6, 62, 48, prof=18, estilo="pave")
    fy = T + R1 + 6 + 18 * 0.6
    lz.text(cx + 31, fy + 16, "X3D-L", 12.5, st["texto"], negrita=True, anchor="middle")
    lz.rect(cx + 40, fy + 22, 12, 20, "none", "#c9a800", 1.8)       # la caja del jugador sobre el resumen
    xm, wm = x + w - 168, 168
    lz.flecha(cx + 31, T + R1 + 70, cx + 31, T + R2 - 8, FLECHA, 1.8, etiqueta="RoI-Align", etq_mono=True, etq_dx=44,
              etq_dy=-5)
    pila_mapas(lz, xm, T + R2, wm, 60, NAR)
    lz.mapa_calor(xm, T + R2, wm, 60, 7, 28, semilla=2, picos=[(2, 7), (5, 20)], color=NAR,
                  etiqueta_filas="jugadores", etiqueta_cols="tiempo →")
    lz.parrafo(x, T + R2 + 14, xm - x - 22, "**9 puntuaciones por jugador** y fotograma: ya sabe **quién**", 12,
               st["texto"], 1.3)
    # 2 · Etapa 2 (DST): campo con 26 huecos y atención → codificador + decodificador → escribe tuplas
    x, w = col(2)
    lz.campo_cenital(x, T + R1, 190, 140, jugadores=26, atencion_desde=9, velocidades=True,
                     color_atencion=oscurecer(NAR, 0.25), semilla=1)
    lz.parrafo(x + 120, T + R1 + 146, 200, "26 huecos × 14 rasgos", 11, GRIS, 1.25, mono=True, anchor="middle")
    lz.parrafo(x + 120, T + R1 + 160, 200, "~30 s (baseline; no publicado)", 11, GRIS, 1.25, cursiva=True, anchor="middle")
    bx, bw = x + 214, w - 214
    lz.flecha(x + 194, T + R1 + 20, bx - 4, T + R1 + 20, FLECHA, 1.6)
    bloque(lz, bx, T + R1, bw, 40, "codificador ×6", "pave", 6)
    lz.flecha(bx + bw / 2, T + R1 + 42, bx + bw / 2, T + R1 + 52, FLECHA, 1.4, tam_punta=6)
    bloque(lz, bx, T + R1 + 54, bw, 40, "decodificador ×6", "pave", 6)
    lz.flecha(bx + bw / 2, T + R1 + 96, bx + bw / 2, T + R2 - 2, FLECHA, 1.4, tam_punta=6)
    hoja_tuplas(lz, bx, T + R2, bw, 64)
    # 3 · Decisión final: votación de 4 modelos (HECHOS §1 Decisión)
    x, w = col(3)
    lz.votacion(x, T + R1, w, 158, n_modelos=4, semilla=4, color=NAR, tolerancia="±12 f")
    lz.numero(x + 8, T + R1 + 10, 5, NAR)
    lz.parrafo(x + w / 2, T + R1 + 166, w, "agrupa por equipo, dorsal y acción; con 1 voto se tira (salvo la entrada)",
               11, GRIS, 1.25, cursiva=True, anchor="middle")
    # 4 · Salida: (fotograma, acción, equipo, dorsal) [ded]
    x, w = col(4)
    quien(lz, x + 4, T + R1, True)
    lz.lista_eventos(x, T + 108, w, [("312", "pase", "L", "7"), ("318", "conducción", "L", "7"),
                                     ("355", "tiro", "V", "9")], ("fot.", "acción", "eq.", "dorsal"), tam=11.5)
    lz.text(x + w / 2, T + 214, "(deducido: el informe no lo detalla)", 11, GRIS, cursiva=True, anchor="middle")
    # flechas entre columnas
    for a, b in ((1, 2), (2, 3), (3, 4)):
        xa = col(a)[0] + col(a)[1] + 3
        lz.flecha(xa, T + YF, col(b)[0] - 3, T + YF, FLECHA, 1.8)
    # posiciones y «quién» → etapa 2
    x0 = col(0)[0] + col(0)[1] - 40
    xe = col(2)[0] + 30
    lz.flecha_codo([(x0, T + R2 + 76), (x0, T + YRUTA), (xe, T + YRUTA), (xe, T + R1 + 141)], DATOS, 1.6,
                   etiqueta="posiciones, equipo y dorsal de los 22 → Etapa 2", etq_t=0.5)


def franja_nuestra(lz: Lienzo, T: float) -> None:
    st = ESTILOS["nuestro"]
    lz.franja(M, T, W - 2 * M, HF, "nuestro", "NUESTRO")
    nombres = ["FOOTPASS: solo el vídeo", "T-DEED SNB_tv3", "estado del juego", "1 modelo", "lista sin «quién»"]
    for k, t in enumerate(nombres):
        lz.insignia(col(k)[0], T + 8, t, VER, 11, hueco=True)
    # 0 · Entrada: el fotograma entero, sin cajas; posiciones de FOOTPASS solo para medir (HECHOS §1 Entrada)
    x, w = col(0)
    lz.fotograma(x, T + R1, 150, 84, cajas=False, semilla=3)
    with lz.grupo(opacidad=0.35):
        lz.tabla_posiciones(x, T + R2, w, 76, filas=2, semilla=0, columnas=("jug", "x", "y", "vx", "vy", "vis"))
    lz.rect_discontinuo(x - 3, T + R2 - 3, w + 6, 82, DATOS, 1.3, rx=4)
    # el rótulo va por debajo de la fila de títulos de la tabla para no tapar «jug x y vx vy vis»
    rotulo(lz, x + w / 2, T + R2 + 26, 276, "**posiciones de FOOTPASS**: prestadas, solo para medir cuánto "
           "aportan · las nuestras: §7.44", 11.5, TINTA, DATOS)
    lz.flecha(x + 156, T + R1 + 34, col(1)[0] - 6, T + R1 + 34, FLECHA, 1.8, etiqueta="796×448", etq_mono=True,
              etq_dy=-11)
    lz.text((x + 156 + col(1)[0]) / 2, T + R1 + 58, "12,5 imágenes por segundo", 11, GRIS, cursiva=True, anchor="middle")
    # 1 · Etapa 1 (T-DEED SNB_tv3): 8 s de imagen entera → U temporal → 31 curvas sin «quién»
    x, w = col(1)
    lz.tira_fotogramas(x, T + R1, 176, 84, n=6, semilla=11, cajas=False)
    lz.flecha(x, T + R1 + 92, x + 176, T + R1 + 92, GRIS, 1.3, tam_punta=7, etiqueta="8 s · 100 f", etq_mono=True)
    ux = x + 196
    lz.flecha(x + 180, T + R1 + 40, ux - 2, T + R1 + 40, FLECHA, 1.8)
    lz.u_temporal(ux, T + R1 - 2, 120, 86, niveles=(100, 50, 25), estilo="nuestro", titulos=None, etiqueta_salto=None)
    xm, wm = x + w - 168, 168
    lz.flecha_codo([(ux + 120 * 0.75 + 22, T + R1 + 12), (x + w - 6, T + R1 + 12), (x + w - 6, T + R2 - 4)], FLECHA, 1.6)
    lz.curvas(xm, T + R2, wm, 60, n_series=4, semilla=7, picos=True, etiqueta_t="tiempo →", n_picos=2)
    lz.parrafo(x, T + R2 + 14, xm - x - 34, "**31 curvas**, una por acción, para todo el campo: **sin saber quién**", 12,
               st["texto"], 1.3)
    lz.numero(xm - 14, T + R2 + 30, 3, VER)
    # 2 · Etapa 2 («estado del juego»): campo con 22 + token campo y atención → entre jugadores → temporal
    x, w = col(2)
    lz.campo_cenital(x, T + R1, 190, 140, jugadores=22, token_campo=True, atencion_desde=9, velocidades=True,
                     color_atencion=oscurecer(VER, 0.2), semilla=1)
    lz.numero(x + 8, T + R1 + 8, 4, IGUAL)
    lz.parrafo(x + 120, T + R1 + 146, 200, "22 × 9 rasgos + campo", 11, GRIS, 1.25, mono=True, anchor="middle")
    lz.parrafo(x + 120, T + R1 + 160, 200, "30,7 s + las 31 curvas", 11, GRIS, 1.25, cursiva=True, anchor="middle")
    bx, bw = x + 214, w - 214
    lz.flecha(x + 194, T + R1 + 20, bx - 4, T + R1 + 20, FLECHA, 1.6)
    bloque(lz, bx, T + R1, bw, 40, "entre jugadores ×2", "nuestro", 2)
    lz.flecha(bx + bw / 2, T + R1 + 42, bx + bw / 2, T + R1 + 52, FLECHA, 1.4, tam_punta=6)
    bloque(lz, bx, T + R1 + 54, bw, 40, "temporal ×4", "nuestro", 4)
    lz.flecha(bx + bw / 2, T + R1 + 96, bx + bw / 2, T + R2 - 2, FLECHA, 1.4, tam_punta=6)
    tira_probabilidades(lz, bx, T + R2, bw, 64)
    # 3 · Decisión final: un modelo, ventanas solapadas, NMS suave y umbral (HECHOS §1 Decisión)
    x, w = col(3)
    decision_nuestra(lz, x, T + R1, w, 158)
    lz.parrafo(x + w / 2, T + R1 + 166, w, "media de ventanas solapadas, NMS suave y umbral 0,15", 11, GRIS, 1.25,
               cursiva=True, anchor="middle")
    # 4 · Salida: (instante, acción, puntuación)
    x, w = col(4)
    quien(lz, x + 4, T + R1, False)
    lz.lista_eventos(x, T + 108, w, [("00:12,4", "pase", "0,91"), ("00:12,7", "conducción", "0,84"),
                                     ("00:14,2", "tiro", "0,77")], ("instante", "acción", "nota"), tam=11.5)
    lz.text(x + w / 2, T + 214, "en producción solo va la Etapa 1", 11, GRIS, cursiva=True, anchor="middle")
    for a, b in ((1, 2), (2, 3), (3, 4)):
        xa = col(a)[0] + col(a)[1] + 3
        lz.flecha(xa, T + YF, col(b)[0] - 3, T + YF, FLECHA, 1.8)
    x0 = col(0)[0] + col(0)[1] - 40
    xe = col(2)[0] + 30
    lz.flecha_codo([(x0, T + R2 + 79), (x0, T + YRUTA), (xe, T + YRUTA), (xe, T + R1 + 141)], DATOS, 1.6, discont=True,
                   etiqueta="las mismas posiciones de FOOTPASS → Etapa 2 (para medir)", etq_t=0.5)


# ---------------------------------------------------------------------------------------------------------------------
def dibujar() -> Lienzo:
    lz = Lienzo()
    y0 = lz.cabecera(
        "Vista general: las dos cadenas, una encima de otra",
        "PAVE (ganador de PCBAS 2026) frente a NUESTRO (T-DEED SNB_tv3 + estado del juego) · FOOTPASS, 8 acciones",
        "arriba PAVE (naranja), abajo NUESTRO (verde). Cada columna es el mismo paso en las dos; la banda del medio dice "
        "si es igual (=), distinto (≠) o parecido (≈). Los círculos numerados se explican en «En llano».",
        derecha="v2 · 21-12-2026 · lámina 1/4")
    y_pie = lz.pie(
        ["Cifras: esquema_comparado/HECHOS.md", "PAVE: arXiv 2606.28389 (§2-4, tablas 1-2)",
         "métrica: arXiv 2607.07320 §3.2", "NUESTRO: comparativa_benchmark §7.33, §7.39, §7.41-7.44"],
        [("pave", "PAVE"), ("nuestro", "NUESTRO"), ("datos", "datos de FOOTPASS"), ("aviso", "fuga / aviso"),
         ("igual", "igual"), ("distinto", "distinto"), ("parecido", "parecido")])

    # La idea en una frase · por qué los dibujos son tan distintos
    yA, hA = y0 + 2, 64
    wA = (W - 2 * M - 12) / 2
    caja_chip(lz, M, yA, wA, hA, "=",
              "**La idea en una frase:** las dos cadenas trabajan en dos etapas: primero una red de vídeo puntúa cada "
              "acción en cada instante y luego un transformer que lee unos 30 s y sabe dónde está cada jugador vuelve "
              "a decidir.", IGUAL, tam=14.5)
    caja_chip(lz, M + wA + 12, yA, wA, hA, "≠",
              "**Por qué los dibujos son tan distintos:** PAVE razona jugador a jugador y sabe **quién** hace cada "
              "acción (el dataset le da quién es quién). T-DEED mira la imagen entera: sabe **qué** pasa y **cuándo**, "
              "pero no quién.", DISTINTO, tam=14.5)

    # Cabeceras comunes de columna (el esqueleto compartido)
    yH = yA + hA + 8
    hH = 58
    xi = lz.franja(M, yH, W - 2 * M, hH, "base", "IDEA")
    assert abs(xi - COLS[0][0]) < 0.5
    # sin número de paso (chocaría con los círculos de «En llano»); cada columna dice qué lámina la detalla
    cab = [("Entrada", "el vídeo del partido · **láminas 2 y 3**"),
           ("Etapa 1 · ver la acción", "red de vídeo: puntúa cada acción en cada instante · **lámina 2**"),
           ("Etapa 2 · leer la jugada (estado del juego)", "~30 s y dónde está cada jugador: vuelve a puntuar · **lámina 3**"),
           ("Decisión final", "de puntuaciones a eventos · **lámina 4**"),
           ("Salida", "la lista de eventos · **lámina 4**")]
    for k, (t, s) in enumerate(cab):
        x, w = COLS[k]
        lz.cabecera_columna(x, yH + 7, w, t, "base", sub=s)
    for k in range(4):
        xa = COLS[k][0] + COLS[k][1] + 3
        lz.flecha(xa, yH + 22, COLS[k + 1][0] - 3, yH + 22, IGUAL, 1.6, tam_punta=7)

    # Franja PAVE, banda de comparación, franja NUESTRA
    yP = yH + hH + 6
    franja_pave(lz, yP)
    yB = yP + HF + 4
    hB = 56
    lz.rect(M, yB, W - 2 * M, hB, "#fbfcfd", GRIS_LINEA, 1, rx=10)
    chips = [("≈", "**Parecido:** el mismo vídeo; PAVE recibe además **quién es quién**."),
             ("≠", "**Distinto:** PAVE mira a cada jugador 2 s; nosotros, la imagen entera 8 s."),
             ("≈", "**Parecido:** los dos leen ~30 s con atención entre jugadores; PAVE escribe quién."),
             ("≠", "**Distinto:** PAVE vota con 4 modelos; nosotros usamos 1."),
             ("≠", "**Distinto:** su lista dice quién (equipo y dorsal); la nuestra, no.")]
    for k, (s, t) in enumerate(chips):
        x, w = COLS[k]
        alto = lz.alto_parrafo(w - 38, t, 12, 1.3)
        lz.chip_comparacion(x, yB + (hB - max(28, alto)) / 2, s, t, w, tam=12)
    yN = yB + hB + 4
    franja_nuestra(lz, yN)

    # Abajo: escalera de resultados + aviso · panel «En llano»
    yb = yN + HF + 14
    we = 812
    alto_e = escalera(lz, M, yb, we)
    lz.aviso(M, yb + alto_e + 8, we,
             "Probada en Middlesbrough y en dos partidos amateur, la nota baja: aprende cómo anota FOOTPASS y eso no "
             "sirve en otros partidos. Vía cerrada el 19-12.", titulo="La Etapa 2 no viaja fuera de FOOTPASS (§7.43).")
    xl = M + we + 18
    items = [
        (1, "Le dan quién es quién", "FOOTPASS trae, fotograma a fotograma, posición, velocidad, equipo, dorsal y puesto "
         "de los 22. PAVE no detecta ni sigue a nadie: lo recibe hecho.", NAR),
        (2, "Mira jugador a jugador", "Ve unos 2 s del fotograma entero y recorta del resumen la zona de cada jugador "
         "(RoI-Align). Cada puntuación ya lleva nombre.", NAR),
        (3, "Mira la imagen entera", "T-DEED SNB_tv3 ve 8 s y da una curva por acción: sabe qué pasa y cuándo, "
         "no quién.", VER),
        (4, "La Etapa 2 es la misma idea", "Un transformer lee unos 30 s con todos los jugadores a la vista y vuelve "
         "a puntuar. PAVE escribe (fotograma, acción, rol); el nuestro, 9 probabilidades por instante.", IGUAL),
        (5, "Cuatro votan; nosotros, uno", "PAVE se queda con lo que repiten varios modelos. Copiada a lo nuestro, "
         "su votación no suma (§7.33).", NAR),
        (6, "No es la misma prueba", "PAVE solo acierta si clava acción, equipo y dorsal; nosotros, solo la acción, "
         "que es más fácil. Las cifras van juntas, pero no se restan.", TINTA),
        (7, "La fuga de la etiqueta", "Las posiciones de quien no sale en cámara están inventadas y delatan la acción. "
         "Sin esa fuga, las posiciones suman +1,7; con nuestro tracking, nada. Parte del 60,9 de PAVE sale de esos "
         "mismos datos: no sabemos cuánto.", ROJO),
    ]
    panel_llano_2col(lz, xl, yb, W - M - xl, items, 4)
    assert yb + 300 < y_pie, (yb, y_pie)
    return lz


if __name__ == "__main__":
    svg, png = guardar(dibujar(), SALIDA / "lamina_1")
    print(png)
