"""Lámina 3/4 de los esquemas comparados (v2): la etapa 2 a fondo, «leer la jugada: el estado del juego».

PAVE (DST) arriba en naranja y NUESTRO («estado del juego», scripts/estado_juego/modelo.py) abajo en verde, con las
mismas cuatro columnas: qué entra (ventana de ~30 s), atención entre jugadores en cada instante, a lo largo del tiempo y
qué sale. Entre las dos franjas, un chip por columna (= / ≠). Abajo, lo que aprendimos de las posiciones de FOOTPASS
(§7.41-7.44: la fuga de la etiqueta) y el panel «En llano» (los círculos numerados del dibujo).

Todas las cifras salen de scripts/esquema_comparado/HECHOS.md. Las filas de las tablas de salida, la trayectoria y los
mapas de calor son ilustrativos (no son datos reales).

Uso (host, PyMuPDF en el PYTHONPATH):
    PYTHONPATH=<pylib> python3 scripts/esquema_comparado/lamina_3.py   # → <scratchpad>/previews/lamina_3.svg y .png
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from base import (ESTILOS, GRIS, GRIS_LINEA, LOCAL, M, TINTA, VISITA, W, Lienzo, aclarar, guardar,  # noqa: E402
                  medir, num)

SALIDA = Path(os.environ.get(
    "LAMINAS_SALIDA",
    "/tmp/claude-1000/-media-dd1-Projects-Vicen--Sports-Classification/f2947577-6ad8-4452-bf09-ec1db6f8f089/scratchpad/"
    "previews"))

P = ESTILOS["pave"]
N = ESTILOS["nuestro"]
D = ESTILOS["datos"]
A = ESTILOS["aviso"]
OFF = ESTILOS["off"]
ROJO = A["stroke"]

# Columnas comunes a las dos franjas (x, ancho), dentro de la franja (x interior 82 → 1634)
COLS = [(82, 330), (442, 320), (792, 520), (1342, 292)]
FR_H = 286          # alto de cada franja
UP_R = 107          # carril de arriba (posiciones → atención), relativo a la franja
SUM_R = 150         # altura del nodo de suma y del bloque temporal
LANE_R = 270        # carril de abajo (lo visto en la etapa 1, sin atención entre jugadores)
SUMA_X = 966        # x del nodo de suma (columna 3)
PASO_C = 12.5       # paso vertical de la tira de canales


# ---------------------------------------------------------------------------------------------------------------------
# Dibujos locales (solo primitivas del Lienzo)
def rejilla_filas(lz: Lienzo, x, y, colores, cols, tam=4.4, sep=1.0, vacias=(), celda=None):
    """Rejilla jugadores × tiempo con un color por fila; las filas `vacias` van a trazos. `celda`=(fila, col) se resalta.
    Devuelve (ancho, alto, (x, y, lado) de la celda resaltada)."""
    paso = tam + sep
    ancho = cols * paso - sep
    for i, c in enumerate(colores):
        yy = y + i * paso
        if i in vacias:
            lz.rect_discontinuo(x, yy + 0.3, ancho, tam - 0.6, c, 0.9, d=3, g=2.5)
            continue
        for j in range(cols):
            lz.rect(x + j * paso, yy, tam, tam, aclarar(c, 0.5))
    alto = len(colores) * paso - sep
    sel = None
    if celda:
        i, j = celda
        cx, cy = x + j * paso, y + i * paso
        lz.rect(cx - 1.2, cy - 1.2, tam + 2.4, tam + 2.4, TINTA, "#ffffff", 0.8)
        sel = (cx - 1.2, cy - 1.2, tam + 2.4)
    return ancho, alto, sel


def tira_canales(lz: Lienzo, x, y, colores, etiquetas=None, tam=10.5):
    """Columna de cuadraditos (los números de una celda), con rótulo en monoespaciada a la derecha. → alto."""
    for k, (fill, stroke) in enumerate(colores):
        yy = y + k * PASO_C
        lz.rect(x, yy, tam, tam, fill, stroke, 0.9, rx=1.5)
        if etiquetas and k < len(etiquetas) and etiquetas[k]:
            lz.text(x + tam + 6, yy + tam / 2 + 3.9, etiquetas[k], 11, TINTA, mono=True)
    return len(colores) * PASO_C - (PASO_C - tam)


def lupa(lz: Lienzo, sel, x2, y2a, y2b, color=GRIS):
    """Líneas finas de una celda resaltada a la tira ampliada (zoom)."""
    cx, cy, lado = sel
    lz.linea(cx + lado, cy, x2 - 2, y2a, color, 0.8, opacidad=0.55)
    lz.linea(cx + lado, cy + lado, x2 - 2, y2b, color, 0.8, opacidad=0.55)


def suma(lz: Lienzo, cx, cy, color, r=13):
    """Nodo de suma ⊕ dibujado."""
    lz.circulo(cx, cy, r, "#ffffff", color, 2)
    lz.linea(cx - r * 0.55, cy, cx + r * 0.55, cy, color, 2.2, cap="round")
    lz.linea(cx, cy - r * 0.55, cx, cy + r * 0.55, color, 2.2, cap="round")


def fantasma(lz: Lienzo, x, y, w, h, texto, tam=11.5):
    """Hueco gris a trazos y tachado: la pieza que esta cadena no tiene."""
    lz.rect(x, y, w, h, OFF["claro"], rx=6)
    lz.rect_discontinuo(x, y, w, h, OFF["stroke"], 1.2, rx=6, d=5, g=4)
    lz.linea(x + 6, y + h - 6, x + w - 6, y + 6, aclarar(OFF["stroke"], 0.35), 1.2)
    alto_t = lz.alto_parrafo(w - 14, texto, tam, 1.2)
    lz.rect(x + 6, y + (h - alto_t) / 2 - 2, w - 12, alto_t + 4, OFF["claro"], opacidad=0.92)
    lz.parrafo(x + w / 2, y + (h - alto_t) / 2, w - 14, texto, tam, OFF["texto"], 1.2, cursiva=True, anchor="middle")


def arcos_fila(lz: Lienzo, x0, y, paso, desde, hacia, color):
    """Arcos de atención en el tiempo: desde una celda de la fila hacia otras (más gruesos cuanto más cerca)."""
    xa = x0 + desde * paso
    for j in hacia:
        xb = x0 + j * paso
        d = abs(j - desde)
        alto = 6 + d * 2.4
        peso = max(0.25, 1 - d / 9)
        lz.path(f"M{xa:.1f},{y:.1f} Q{(xa + xb) / 2:.1f},{y - alto * 2:.1f} {xb:.1f},{y:.1f}", "none", color,
                0.8 + 1.6 * peso, opacidad=0.35 + 0.6 * peso)


def mini_jugador(lz: Lienzo, cx, cy, color, r=9):
    """Silueta mínima (cabeza + hombros) para «quién»."""
    lz.circulo(cx, cy - r * 0.55, r * 0.42, color)
    lz.path(f"M{cx - r * 0.85:.1f},{cy + r * 0.75:.1f} Q{cx:.1f},{cy - r * 0.35:.1f} {cx + r * 0.85:.1f},"
            f"{cy + r * 0.75:.1f} Z", color, color, 1)


# ---------------------------------------------------------------------------------------------------------------------
# Franjas
def columnas_cabecera(lz, Y, estilo, textos):
    for (x, w), (t, sub) in zip(COLS, textos):
        lz.cabecera_columna(x, Y + 10, w, t, estilo, sub=sub)


def franja_pave(lz: Lienzo, Y):
    lz.franja(M, Y, W - 2 * M, FR_H, "pave", "PAVE")
    columnas_cabecera(lz, Y, "pave", [
        ("Qué entra (ventana de ~30 s)", "26 huecos × 14 números en cada fotograma"),
        ("Atención entre jugadores en cada instante", "«Stage 1» espacial del DST"),
        ("A lo largo del tiempo", "«Stage 2» por jugador + codificador-decodificador"),
        ("Qué sale", "una lista de tuplas, escrita una a una"),
    ])
    st = P["stroke"]
    # ① qué entra: 26 huecos × 750 fotogramas; una celda = 5 de estado + 9 logits TAAD
    x1, _ = COLS[0]
    gx, gy = x1 + 22, Y + 92
    colores = [LOCAL] * 13 + [VISITA] * 13
    ancho, alto, sel = rejilla_filas(lz, gx, gy, colores, 33, vacias=(11, 12, 24, 25), celda=(3, 23))
    lz.flecha(gx, gy - 9, gx + ancho, gy - 9, GRIS, 1.1, tam_punta=6)
    lz.text(gx, gy - 15, "750 fotogramas = 30 s (?)", 11, GRIS, cursiva=True)
    lz.text(gx - 9, gy + alto / 2, "26 huecos de rol", 11.5, GRIS, cursiva=True, anchor="middle", rot=-90)
    tx, ty = x1 + 236, Y + 76
    canales = [(D["fill"], D["stroke"])] * 5 + [(P["fill"], st)] * 9
    h_t = tira_canales(lz, tx, ty, canales, ["x", "y", "vx", "vy", "vis"])
    lupa(lz, sel, tx, ty, ty + h_t)
    y9 = ty + 5 * PASO_C
    lz.llave(tx + 15, y9, tx + 15, ty + h_t, 6, st, lado=-1)
    lz.text(tx + 28, y9 + 48, "9 logits", 11.5, P["texto"], negrita=True)
    lz.text(tx + 28, y9 + 62, "TAAD", 11.5, P["texto"], negrita=True)
    lz.text(tx + 28, y9 + 76, "(Etapa 1)", 11, GRIS, cursiva=True)
    lz.text(gx, gy + alto + 16, "26 × 14 = 364 por fotograma", 11, GRIS, mono=True)
    lz.rect_discontinuo(gx, gy + alto + 26, 22, 4.4, LOCAL, 0.9, d=3, g=2.5)
    lz.text(gx + 28, gy + alto + 32, "hueco vacío (siempre hay 4)", 11, GRIS, cursiva=True)

    # ② atención entre jugadores: campo con 26 asientos de rol
    x2, w2 = COLS[1]
    cw, chh = 300, 164
    cx0, cy0 = x2 + (w2 - cw) / 2, Y + 70
    pos = lz.campo_cenital(cx0, cy0, cw, chh, jugadores=26, atencion_desde=9, etiquetas_rol=True,
                           color_atencion=st, semilla=3, velocidades=False)
    # el ① va fuera del campo (dentro se confundiría con un dorsal)
    lz.numero(cx0 - 14, cy0 + 14, 1, st)
    lz.numero(cx0 + cw * 0.5, cy0 + chh - 10, 2, st)
    lz.text(x2 + w2 / 2, Y + 251, "1 capa · d_p 64 · 4 cabezas · solo los 5 de estado", 11, GRIS, anchor="middle",
            mono=True)
    lz.flecha(tx + 46, Y + UP_R, cx0 - 2, Y + UP_R, st, 1.8)

    # ③ a lo largo del tiempo: temporal por jugador → media → ⊕ → codificador 6 + decodificador 6
    x3, w3 = COLS[2]
    tam, sep = 7.5, 1.6
    paso = tam + sep
    filas, cols, fsel = 13, 10, 0
    rx = x3 + 26
    ry = Y + UP_R - fsel * paso - tam / 2
    colores = [LOCAL] * 7 + [VISITA] * 6
    for i in range(filas):
        for j in range(cols):
            lz.rect(rx + j * paso, ry + i * paso, tam, tam, st if i == fsel else aclarar(colores[i], 0.5), rx=1.5)
    lz.rect(rx - 3, ry + fsel * paso - 3, cols * paso - sep + 6, tam + 6, "none", st, 1.6, rx=3)
    arcos_fila(lz, rx + tam / 2, ry + fsel * paso - 3, paso, 6, (0, 2, 4, 5, 8, 9), st)
    lz.text(rx - 9, ry + filas * paso / 2 + 14, "26 huecos", 11, GRIS, cursiva=True, anchor="middle", rot=-90)
    lz.flecha(rx, ry + filas * paso + 5, rx + cols * paso, ry + filas * paso + 5, GRIS, 1.1, tam_punta=6)
    lz.text(rx, ry + filas * paso + 19, "cada uno mira su historia", 11, GRIS, cursiva=True)
    lz.flecha(cx0 + cw + 2, Y + UP_R, rx - 5, Y + UP_R, st, 1.8)
    # media → ⊕ (codo)
    ex = rx + cols * paso + 2
    lz.flecha_codo([(ex, Y + UP_R), (SUMA_X, Y + UP_R), (SUMA_X, Y + SUM_R - 14)], st, 1.8, tam_punta=8)
    lz.etiqueta((ex + SUMA_X) / 2 + 6, Y + UP_R - 11, "media de los 26", 11, GRIS, fondo=P["claro"], opacidad_fondo=1)
    suma(lz, SUMA_X, Y + SUM_R, st)
    lz.text(SUMA_X - 18, Y + SUM_R + 4, "(?)", 11, P["texto"], anchor="end", negrita=True)
    # codificador y decodificador
    bw, bh, by = 138, 150, Y + SUM_R - 75
    ex1 = SUMA_X + 36
    lz.flecha(SUMA_X + 14, Y + SUM_R, ex1, Y + SUM_R, st, 1.8)
    lz.pila_capas(ex1, by, bw, bh, 6, "pave", "Codificador")
    dx1 = ex1 + bw + 24
    lz.flecha(ex1 + bw, Y + SUM_R, dx1, Y + SUM_R, st, 1.8)
    lz.pila_capas(dx1, by, bw, bh, 6, "pave", "Decodificador")
    lz.text((ex1 + dx1 + bw) / 2, by + bh + 15, "6 + 6 capas · d 512 · 8 cabezas", 11, GRIS, anchor="middle", mono=True)

    # carril de abajo: los 364 tal cual → ⊕
    ly = Y + LANE_R
    lz.flecha_codo([(tx + 5, ty + h_t + 3), (tx + 5, ly), (SUMA_X, ly), (SUMA_X, Y + SUM_R + 14)], st, 1.6,
                   tam_punta=8)
    lz.etiqueta(x2 + w2 / 2, ly, "los 364 tal cual, sin atención (como el baseline)", 11, P["texto"], fondo=P["claro"],
                opacidad_fondo=1)
    lz.parrafo(SUMA_X + 12, ly - 13, dx1 + bw - SUMA_X - 12, "(?) la media se suma a esta entrada, con unos «game-state "
               "logits» y un «Frame One-Hot» que el informe no define", 11, GRIS, 1.22, cursiva=True)

    # ④ qué sale: tuplas (fotograma, acción, rol), una a una → equipo y dorsal
    x4, w4 = COLS[3]
    lx, lyy, lw = x4 + 12, Y + 76, w4 - 22
    alto_l = lz.lista_eventos(lx, lyy, lw, [("312", "pase", "L7"), ("338", "conducción", "L9"),
                                            ("361", "pase", "L9"), ("…", "", "")],
                              ("fotograma", "acción", "rol"), estilo="salida", anchos=(0.36, 0.40, 0.24))
    lz.flecha(dx1 + bw, Y + SUM_R - 22, lx - 1, Y + SUM_R - 22, st, 1.8)
    # vuelta: lo escrito vuelve a entrar en el decodificador
    lz.flecha(lx - 1, Y + SUM_R + 22, dx1 + bw + 1, Y + SUM_R + 22, st, 1.4, discont=True, tam_punta=7)
    lz.numero(lx + 14, lyy + alto_l + 16, 4, st)
    lz.parrafo(lx + 32, lyy + alto_l + 5, lw - 32, "cada tupla escrita vuelve a entrar (flecha a trazos)", 11, GRIS, 1.2,
               cursiva=True)
    # rol → equipo y dorsal (deducido)
    yy = Y + 240
    wi = lz.insignia(lx, yy, "rol L9", st, 11.5)
    lz.flecha(lx + wi + 4, yy + 9, lx + wi + 26, yy + 9, st, 1.5, tam_punta=7)
    lz.texto_rico(lx + wi + 32, yy + 13, "**equipo y dorsal**", 12.5, P["texto"])
    mini_jugador(lz, x4 + w4 - 20, yy + 12, st, 11)
    lz.text(lx + wi + 32, yy + 30, "deducido: el informe no lo dice", 11, GRIS, cursiva=True)


def franja_nuestra(lz: Lienzo, Y):
    lz.franja(M, Y, W - 2 * M, FR_H, "nuestro", "NUESTRO")
    columnas_cabecera(lz, Y, "nuestro", [
        ("Qué entra (ventana de ~30 s)", "22 jugadores × (9 números + rol) + 31 curvas, por paso"),
        ("Atención entre jugadores en cada instante", "22 jugadores + una ficha «campo»"),
        ("A lo largo del tiempo", "un transformer temporal para todo el campo"),
        ("Qué sale", "9 probabilidades por instante"),
    ])
    st = N["stroke"]
    # ① qué entra: 22 jugadores × 384 pasos (9 rasgos + rol) y, aparte, las 31 curvas del spotter
    x1, w1 = COLS[0]
    gx, gy = x1 + 22, Y + 92
    colores = [LOCAL] * 11 + [VISITA] * 11
    ancho, alto, sel = rejilla_filas(lz, gx, gy, colores, 33, celda=(3, 23))
    lz.flecha(gx, gy - 9, gx + ancho, gy - 9, GRIS, 1.1, tam_punta=6)
    lz.text(gx, gy - 15, "384 pasos = 30,7 s (12,5 por segundo)", 11, GRIS, cursiva=True)
    lz.text(gx - 9, gy + alto / 2, "22 jugadores", 11.5, GRIS, cursiva=True, anchor="middle", rot=-90)
    tx, ty = x1 + 236, Y + 76
    canales = [(D["fill"], D["stroke"])] * 9 + [(N["fill"], st)]
    tira_canales(lz, tx, ty, canales, ["x", "y", "vx", "vy", "equipo", "con caja", "cx", "cy", "alto", "rol"])
    lupa(lz, sel, tx, ty, ty + 9 * PASO_C + 10.5)
    # curvas del spotter (carril de abajo)
    cyy = Y + 214
    lz.curvas(gx, cyy, 112, 42, n_series=4, semilla=7, picos=False, etiqueta_t=None)
    lz.text(gx + 124, cyy + 14, "31 curvas de", 11.5, N["texto"], negrita=True)
    lz.text(gx + 124, cyy + 28, "T-DEED SNB_tv3", 11.5, N["texto"], negrita=True)
    lz.text(gx + 124, cyy + 43, "[p, log p] = 62", 11, GRIS, mono=True)

    # ② atención entre jugadores + ficha «campo»
    x2, w2 = COLS[1]
    cw, chh = 300, 164
    cx0, cy0 = x2 + (w2 - cw) / 2, Y + 70
    pos = lz.campo_cenital(cx0, cy0, cw, chh, jugadores=22, token_campo=True, atencion_desde=9, etiquetas_rol=True,
                           color_atencion=st, semilla=3, velocidades=False)
    lz.numero(cx0 - 14, cy0 + 14, 1, st)
    lz.numero(cx0 + cw + 14, cy0 + 14, 3, st)
    lz.text(x2 + w2 / 2, Y + 251, "2 capas · d_p 64 · 4 cabezas", 11, GRIS, anchor="middle", mono=True)
    lz.flecha(tx + 70, Y + UP_R, cx0 - 2, Y + UP_R, st, 1.8)

    # ③ a lo largo del tiempo: sin temporal por jugador; ⊕; transformer temporal ×4
    x3, w3 = COLS[2]
    fantasma(lz, x3 + 18, Y + SUM_R - 6, 122, 54, "sin temporal por jugador")
    lz.flecha_codo([(cx0 + cw + 2, Y + UP_R), (SUMA_X, Y + UP_R), (SUMA_X, Y + SUM_R - 14)], st, 1.8, tam_punta=8)
    lz.etiqueta((cx0 + cw + SUMA_X) / 2 + 18, Y + UP_R - 11, "campo + media → 192", 11, GRIS, mono=True,
                fondo=N["claro"], opacidad_fondo=1)
    suma(lz, SUMA_X, Y + SUM_R, st)
    bw, bh, by = 138, 150, Y + SUM_R - 75
    ex1 = SUMA_X + 36
    lz.flecha(SUMA_X + 14, Y + SUM_R, ex1, Y + SUM_R, st, 1.8)
    lz.pila_capas(ex1, by, bw, bh, 4, "nuestro", "Temporal")
    dx1 = ex1 + bw + 24
    fantasma(lz, dx1, Y + 74, bw, 50, "sin decodificador: no escribe tuplas")
    lz.text(ex1 + bw / 2, by + bh + 15, "4 capas · d 192 · 8 cabezas", 11, GRIS, anchor="middle", mono=True)

    # carril de abajo: curvas → ⊕
    ly = Y + LANE_R
    lz.flecha_codo([(gx + 56, cyy + 44), (gx + 56, ly), (SUMA_X, ly), (SUMA_X, Y + SUM_R + 14)], st, 1.6, tam_punta=8)
    lz.etiqueta(x2 + w2 / 2, ly, "las 31 curvas, sin atención entre jugadores · 62 → 192", 11, N["texto"],
                fondo=N["claro"], opacidad_fondo=1)
    lz.texto_rico(SUMA_X + 12, ly + 4, "Modelo entero: **1,96 M** parámetros (PAVE no publica el suyo)", 11, GRIS,
                  cursiva=True, color_negrita=N["texto"])

    # ④ qué sale: 9 probabilidades por paso (clasificación densa), sin jugador
    x4, w4 = COLS[3]
    clases = ["fondo", "pase", "conducción", "cabezazo", "centro", "banda", "bloqueo", "tiro", "entrada"]
    fh = 12.5
    mx, my, mw, mh = x4 + 86, Y + 74, w4 - 98, 9 * fh
    lz.mapa_calor(mx, my, mw, mh, 9, 32, semilla=4, picos=[(1, 6), (2, 14), (1, 22), (7, 27)], color=st)
    for k, c in enumerate(clases):
        lz.text(mx - 6, my + (k + 0.5) * fh + 4, c, 11, GRIS, anchor="end")
    lz.flecha(ex1 + bw, Y + SUM_R, x4 + 4, Y + SUM_R, st, 1.8, etiqueta="9 por paso", etq_dy=-11, etq_t=0.62)
    lz.numero(x4 + 12, my + mh + 12, 5, st)
    lz.text(x4 + 28, my + mh + 16, "un valor por clase y paso", 11, GRIS, cursiva=True)
    yy = Y + 214
    alto_l = lz.lista_eventos(x4 + 12, yy, w4 - 22, [("00:12,4", "pase", "0,91", ""), ("00:13,5", "conducción", "0,84", "")],
                              ("instante", "acción", "nota", "quién"), estilo="salida", anchos=(0.26, 0.34, 0.19, 0.21),
                              tam=11)
    qx = x4 + 12 + (w4 - 22) * 0.895
    lz.cruz(qx, yy + alto_l * 0.66, 16, ROJO)


# ---------------------------------------------------------------------------------------------------------------------
# Banda de chips
def banda_chips(lz: Lienzo, y, h):
    lz.rect(M, y, W - 2 * M, h, "#f6f8fb", rx=8)
    chips = [
        ("=", "**Igual:** las dos juntan lo que vio la Etapa 1 con dónde están todos durante ~30 s."),
        ("≠", "**Distinto:** PAVE, 26 asientos fijos (uno por puesto); nosotros, 22 jugadores + una ficha «campo»."),
        ("≠", "**Distinto:** PAVE escribe una lista de tuplas, una a una; nosotros damos 9 probabilidades en cada instante."),
        ("≠", "**Distinto:** PAVE sabe «quién» (equipo y dorsal); nosotros, solo «qué» y «cuándo»."),
    ]
    for k, ((x, w), (s, t)) in enumerate(zip(COLS, chips)):
        ancho = w + 22 if k < 3 else W - M - 10 - x
        alto = lz.alto_parrafo(ancho - 38, t, 12.5, 1.3)
        lz.chip_comparacion(x, y + (h - max(28, alto)) / 2, s, t, ancho)


# ---------------------------------------------------------------------------------------------------------------------
# Recuadro «Lo que aprendimos de las posiciones»
def trayectoria_fuga(lz: Lienzo, x, y, w, h):
    """Trayectoria de un jugador fuera de plano: lo suave que haría, lo que rellena FOOTPASS (codos en los eventos) y
    nuestra recta sin anclas (la prueba sin fuga)."""
    t0, t1 = 0.17, 0.85                          # tramo sin cámara (nadie con caja)
    eventos = [(0.34, "pase"), (0.52, "conducción"), (0.70, "tiro")]

    def f(t):                                     # lo que haría un jugador de verdad (suave)
        return 0.50 + 0.25 * math.sin(2 * math.pi * 1.15 * t + 0.5) + 0.07 * math.sin(2 * math.pi * 3.2 * t + 1.0)

    def X(t):
        return x + t * w

    def Yv(v):
        return y + h - 8 - v * (h - 26)
    lz.rect(x, y, w, h, "#ffffff", GRIS_LINEA, 1)
    lz.rect(X(t0), y + 1, X(t1) - X(t0), h - 2, "#eceff3")
    lz.text((X(t0) + X(t1)) / 2, y + 14, "sin cámara: nadie con caja (repetición, primer plano)", 11, GRIS, cursiva=True,
            anchor="middle")
    for a, b in ((0, t0), (t1, 1)):
        lz.text((X(a) + X(b)) / 2, y + 14, "se le ve", 11, GRIS, cursiva=True, anchor="middle")
    lz.flecha(x, y + h, x + w + 10, y + h, "#7d8a99", 1.2, tam_punta=7)
    lz.text(x + w + 10, y + h + 19, "tiempo (unos 30 s) →", 11, GRIS, cursiva=True, anchor="end")
    lz.text(x - 9, y + h / 2, "posición", 11.5, GRIS, cursiva=True, anchor="middle", rot=-90)
    # lo que haría (suave): medido donde se le ve, desconocido en el tramo
    pts = [(X(k / 160), Yv(f(k / 160))) for k in range(161)]
    lz.polilinea([p for p in pts if p[0] <= X(t0) + 0.5], TINTA, 2.6)
    lz.polilinea([p for p in pts if p[0] >= X(t1) - 0.5], TINTA, 2.6)
    lz.polilinea([p for p in pts if X(t0) <= p[0] <= X(t1)], TINTA, 1.6, discont=True, d=5, g=4, opacidad=0.8)
    # nuestra prueba sin fuga: una recta entre las dos apariciones, sin anclas
    lz.linea(X(t0), Yv(f(t0)), X(t1), Yv(f(t1)), N["stroke"], 2.0)
    # imputación de FOOTPASS: rectas con codos en los eventos
    anclas = [(t0, f(t0))] + [(te, f(te)) for te, _ in eventos] + [(t1, f(t1))]
    lz.polilinea([(X(t), Yv(v)) for t, v in anclas], ROJO, 2.8)
    for te, et in eventos:
        px, py = X(te), Yv(f(te))
        lz.discontinua(px, py + 9, px, y + h - 6, aclarar(ROJO, 0.3), 1.1, d=3, g=3)
        lz.circulo(px, py, 8.5, "none", ROJO, 1.6)
        lz.poligono([(px, y + h - 6), (px + 6, y + h), (px, y + h + 6), (px - 6, y + h)], ROJO, "#ffffff", 1)
        lz.text(px, y + h + 19, et, 11, ROJO, anchor="middle", negrita=True)
    return X, Yv, f, eventos


def tarjeta(lz: Lienzo, x, y, w, h, titulo, texto, color=None):
    """Tarjeta blanca con título en color y texto llano."""
    color = color or A["stroke"]
    lz.rect(x, y, w, h, "#ffffff", aclarar(color, 0.45), 1.2, rx=8)
    lz.rect(x, y + 8, 4, h - 16, color, rx=2)
    cy = lz.parrafo(x + 14, y + 8, w - 24, titulo, 12.5, color, 1.25, negrita=True)
    lz.parrafo(x + 14, cy + 1, w - 24, texto, 12, TINTA, 1.3)


def recuadro_fuga(lz: Lienzo, x, y, w, h):
    lz.rect(x, y, w, h, A["claro"], A["stroke"], 1.6, rx=10)
    lz.triangulo_aviso(x + 16, y + 12, 24, ROJO)
    lz.text(x + 50, y + 31, "Lo que aprendimos de las posiciones (§7.41-7.44)", 17, A["texto"], negrita=True)
    lz.insignia(x + w - 14, y + 14, "VÍA CERRADA EL 19-12", ROJO, 12, anchor="end")
    lz.text(x + 50, y + 50, "La Etapa 2 con las posiciones de FOOTPASS parecía la gran palanca, pero la mayor parte "
            "(≈ 3,7 de 5,4 puntos) era fuga de la etiqueta, y la Etapa 2 no viaja fuera de FOOTPASS.", 12.5, A["texto"],
            cursiva=True)

    # A · la trayectoria
    ax, ay, aw, ah = x + 40, y + 68, 400, 132
    X, Yv, f, eventos = trayectoria_fuga(lz, ax, ay, aw, ah)
    lyy = ay + ah + 38
    filas = [("roja", "**FOOTPASS rellena**: rectas con codos justo en los eventos", ROJO),
             ("verde", "**sin fuga** (nuestra prueba): una recta, sin anclas", N["stroke"]),
             ("negra", "**lo que haría el jugador**: suave (fuera de plano no se sabe)", TINTA)]
    for k, (_, t, c) in enumerate(filas):
        yk = lyy + 18 * k
        if c == TINTA:
            lz.discontinua(ax, yk, ax + 24, yk, c, 1.6, d=5, g=4)
        else:
            lz.linea(ax, yk, ax + 24, yk, c, 2.6)
        lz.texto_rico(ax + 32, yk + 4, t, 12, TINTA, color_negrita=c if c != TINTA else TINTA)
    lz.numero(X(0.43), Yv((f(0.34) + f(0.52)) / 2) - 16, 6, ROJO)
    te = eventos[1][0]
    lz.numero(X(te) + 21, Yv(f(te)) + 16, 7, ROJO)

    # B · el globo «codo = evento»
    gx, gy, gw = ax + aw + 22, y + 66, 196
    alto = lz.caja_texto(gx, gy, gw, "El modelo aprende «codo = evento»",
                         "Sin cámara, la aceleración máxima en los eventos es **×5** la de un instante al azar, y la "
                         "posición inventada del ejecutor cae justo donde se anotó el evento en el **74-79 %** de los "
                         "eventos que nadie ve.",
                         "aviso", 12, 13.5, 10)
    t2 = eventos[2][0]
    lz.flecha(gx - 2, gy + 26, X(t2) + 10, Yv(f(t2)) - 7, ROJO, 1.4, tam_punta=7)
    lz.parrafo(gx + 2, gy + alto + 6, gw - 4, "Un vídeo sin FOOTPASS no trae esos codos.", 12, A["texto"], 1.25,
               cursiva=True, negrita=True)

    # C · los números
    px = gx + gw + 22
    puntos(lz, px, y + 66, x + w - 18 - px)

    # D · tres tarjetas
    ty = y + h - 88
    tw = (w - 32 - 2 * 12) / 3
    tarjeta(lz, x + 16, ty, tw, 76, "Lee velocidades, no metros",
            "Sin las velocidades se hunde a 10,1 / 6,2 (métrica interna): le valen trayectorias suaves, no metros exactos.")
    tarjeta_no_viaja(lz, x + 16 + tw + 12, ty, tw, 76)
    tarjeta(lz, x + 16 + 2 * (tw + 12), ty, tw, 76, "PAVE usa esos mismos datos",
            "Su DST lee las mismas posiciones: parte de su 60,9 en val viene de ahí; no sabemos cuánto. En producción, "
            "nosotros solo usamos la Etapa 1.",
            ESTILOS["pave"]["stroke"])


def tarjeta_no_viaja(lz: Lienzo, x, y, w, h):
    """Tarjeta «no viaja» dibujada: por partido, la F1 al mejor umbral solo con la etapa 1 (punto gris) y con la
    etapa 2 de solo curvas encima (barra roja: el rango de las variantes), §7.43."""
    lz.rect(x, y, w, h, "#ffffff", aclarar(ROJO, 0.45), 1.2, rx=8)
    lz.rect(x, y + 8, 4, h - 16, ROJO, rx=2)
    lz.text(x + 14, y + 21, "No viaja fuera de FOOTPASS (§7.43)", 12.5, ROJO, negrita=True)
    lz.text(x + w - 10, y + 21, "F1 al mejor umbral", 11, GRIS, cursiva=True, anchor="end")
    filas = [("Middlesbrough", 86.3, (84.7, 85.2), "86,3 → 84,7-85,2"),
             ("Vandalia", 72.2, (56, 64), "72,2 → 56-64"),
             ("La Roca", 65.9, (45, 56), "65,9 → 45-56")]
    vmin, vmax = 40, 90
    ex0, ex1 = x + 104, x + w - 104
    xt = ex1 + 12

    def Xv(v):
        return ex0 + (v - vmin) / (vmax - vmin) * (ex1 - ex0)
    for k, (nom, antes, (lo, hi), txt) in enumerate(filas):
        cy = y + 37 + 15 * k
        lz.text(x + 14, cy + 4, nom, 11, TINTA)
        lz.linea(ex0, cy, ex1, cy, "#e3e7ec", 1)
        if Xv(antes) - Xv(hi) > 12:
            lz.flecha(Xv(antes) - 5, cy, Xv(hi) + 2, cy, GRIS, 1.1, tam_punta=5)
        lz.circulo(Xv(antes), cy, 4.2, "#7d8a99", "#ffffff", 1)
        lz.rect(Xv(lo), cy - 3.5, max(3, Xv(hi) - Xv(lo)), 7, aclarar(ROJO, 0.25), "#ffffff", 0.6, rx=3.5)
        antes_t, despues_t = txt.split(" → ")
        wa = lz.texto_rico(xt, cy + 4, antes_t, 11, TINTA)
        lz.text(xt + wa + 3, cy + 4, "→ " + despues_t, 11, ROJO, negrita=True)


def puntos(lz: Lienzo, x, y, w):
    """Puntos sobre una escala 52-70 (rótulos a la izquierda, cifra y nota en columna a la derecha). Con dos semillas,
    una barra va de una a la otra y el punto es la media; la franja vertical es la del control (el ruido)."""
    filas = [
        ("Etapa 1 sola (T-DEED SNB_tv3)", 54.7, GRIS, "", None),
        ("Etapa 2, solo curvas (control)", 61.3, N["stroke"], "media", (60.6, 61.9)),
        ("+ posiciones de FOOTPASS", 66.7, ROJO, "con fuga", (66.2, 67.2)),
        ("+ posiciones sin fuga", 63.0, N["stroke"], "+1,7", (62.3, 63.6)),
        ("+ nuestro tracking", 61.9, N["stroke"], "empata", None),
    ]
    lz.text(x, y + 12, "Macro-F1@0,15 · FOOTPASS val · solo la clase", 12.5, TINTA, negrita=True)
    lz.text(x, y + 28, "(PAVE exige además equipo y dorsal: es otra prueba)", 11, GRIS, cursiva=True)
    lw = max(medir(f[0], 11.5) for f in filas) + 10
    cw = 84                                  # columna de cifra y nota
    vmin, vmax = 53, 68
    px0, pw = x + lw, w - lw - cw - 8
    top = y + 40
    rh = 23

    def Xv(v):
        return px0 + (v - vmin) / (vmax - vmin) * pw
    fin = top + rh * len(filas) + 2
    lz.rect(Xv(60.6), top, Xv(61.9) - Xv(60.6), fin - top, aclarar(N["stroke"], 0.8))
    for k in range(vmin, vmax + 1, 3):
        if k > vmin:
            lz.discontinua(Xv(k), top, Xv(k), fin, "#d5dbe3", 0.8, d=2, g=3)
        lz.text(Xv(k), fin + 14, str(k), 11, GRIS, anchor="middle")
    lz.linea(px0, fin, px0 + pw, fin, "#7d8a99", 1)
    lz.linea(px0, top, px0, fin, "#7d8a99", 1)
    lz.parrafo(x, fin + 20, w, "Cápsula: de una semilla a la otra (el mismo modelo con otro azar: 1,0-1,3 de ruido); "
               "raya: la media. Franja: el control. +1,7 queda al borde del ruido. El tracking, 1 semilla.", 11,
               N["texto"], 1.25, cursiva=True)
    xt = px0 + pw + 12
    for i, (et, v, c, nota, rango) in enumerate(filas):
        cy = top + rh * i + rh / 2 + 1
        lz.text(px0 - 8, cy + 4, et, 11.5, TINTA, anchor="end")
        lz.linea(px0, cy, Xv(rango[0] if rango else v), cy, aclarar(c, 0.55), 1.3)
        if rango:         # dos semillas: cápsula de una a la otra y raya blanca en la media
            x0r, x1r = Xv(rango[0]), Xv(rango[1])
            if c == ROJO:
                lz.rect(x0r - 2, cy - 6, x1r - x0r + 4, 12, "#ffffff", ROJO, 2, rx=6)
                lz.linea(Xv(v), cy - 4, Xv(v), cy + 4, ROJO, 1.6)
            else:
                lz.rect(x0r - 2, cy - 6, x1r - x0r + 4, 12, c, "#ffffff", 1, rx=6)
                lz.linea(Xv(v), cy - 4, Xv(v), cy + 4, "#ffffff", 1.6)
        else:
            lz.circulo(Xv(v), cy, 5.5, c, "#ffffff", 1.3)
        t = num(v)
        lz.text(xt, cy + 4.3, t, 12, c if c != GRIS else TINTA, negrita=True)
        if c == ROJO:     # cifra con fuga: tachada
            lz.linea(xt - 2, cy, xt + medir(t, 12, True) + 2, cy, ROJO, 1.6)
        if nota:
            lz.text(xt + medir(t, 12, True) + 5, cy + 4, nota, 11, c if c == ROJO else GRIS, cursiva=True)
    return fin + 34 - y


# ---------------------------------------------------------------------------------------------------------------------
def dibujar() -> Lienzo:
    lz = Lienzo()
    y0 = lz.cabecera(
        "Leer la jugada: el estado del juego",
        "Etapa 2 · leer la jugada (estado del juego), a fondo · PAVE (DST) frente a NUESTRO (sobre T-DEED SNB_tv3)",
        "arriba PAVE (naranja), abajo NUESTRO (verde); cada columna es el mismo paso en las dos, y la banda del medio dice "
        "si es igual (=) o distinto (≠). Los círculos numerados se explican en «En llano». (?) = no publicado o sin definir.",
        derecha="v2 · 21-12-2026 · lámina 3/4")
    y_pie = lz.pie(["Cifras: esquema_comparado/HECHOS.md", "PAVE: arXiv 2606.28389 (§3, fig. 1)",
                    "NUESTRO: scripts/estado_juego/modelo.py; comparativa_benchmark §7.41-7.44"],
                   [("pave", "PAVE"), ("nuestro", "NUESTRO"), ("datos", "datos de FOOTPASS"), ("salida", "salida"),
                    ("aviso", "fuga / aviso"), ("igual", "igual"), ("distinto", "distinto")])
    yp = y0 + 2
    franja_pave(lz, yp)
    yc = yp + FR_H + 4
    banda_chips(lz, yc, 50)
    yn = yc + 54
    franja_nuestra(lz, yn)
    yb = yn + FR_H + 10
    hb = y_pie - 8 - yb
    wl = 476
    xp = W - M - wl
    recuadro_fuga(lz, M, yb, xp - 12 - M, hb)
    alto_ll = lz.panel_en_llano(xp, yb, wl, [
        (1, "Atención", "Cada jugador «pregunta» a los demás a quién hacer caso; cuanto más gruesa la línea, más caso.",
         P["stroke"]),
        (2, "Hueco de rol", "PAVE reserva 26 asientos fijos, uno por puesto (13 por equipo); siempre quedan 4 vacíos. "
         "El asiento dice «quién».", P["stroke"]),
        (3, "Ficha («token») «campo»", "Una ficha extra que no es ningún jugador: escucha a los 22 y guarda el resumen "
         "del instante.", N["stroke"]),
        (4, "Autorregresivo", "Escribe la respuesta pieza a pieza, como un acta: cada tupla escrita vuelve a entrar para "
         "decidir la siguiente.", P["stroke"]),
        (5, "Clasificación densa", "No escribe nada: en cada instante da una probabilidad a cada una de las 9 opciones "
         "(fondo + 8 acciones).", N["stroke"]),
        (6, "Imputación", "Inventar la posición de quien no sale en la imagen. FOOTPASS la rellena con su propio "
         "algoritmo.", ROJO),
        (7, "Fuga de la etiqueta", "Los datos de entrada esconden la respuesta: aquí, un codo justo en el instante del "
         "evento.", ROJO),
    ], tam=13)
    lz.parrafo(xp + 14, yb + alto_ll + 6, wl - 28, "Las tablas de salida, la trayectoria y los mapas de calor son ejemplos "
               "dibujados, no datos reales.", 11, GRIS, 1.25, cursiva=True)
    return lz


if __name__ == "__main__":
    svg, png = guardar(dibujar(), SALIDA / "lamina_3")
    print(png)
