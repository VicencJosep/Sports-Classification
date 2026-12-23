"""Lámina 4 de 4 · Decisión final, métrica y resultados (PAVE frente a NUESTRO, esquemas v2).

Arriba, las piezas de la «Decisión final» y la «Salida» en las mismas columnas (PAVE en naranja, NUESTRO en verde) con
un chip =/≠/≈ por columna; en medio, cómo se mide (ventana de ±12 fotogramas, equipo y dorsal, Macro-F1@0,15); abajo,
los resultados en FOOTPASS val (barras y puntos por clase) y «Qué nos llevamos».

Única fuente de cifras: scripts/esquema_comparado/HECHOS.md (la sección va al lado de cada dato). Los eventos de las
listas y las curvas son ilustrativos (no son cifras).

Uso (en el host): PYTHONPATH=<pylib> python3 scripts/esquema_comparado/lamina_4.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from base import (ESTILOS, GRIS, GRIS_LINEA, M, TINTA, W, Lienzo, aclarar, guardar, medir, num,  # noqa: E402
                  oscurecer)

SALIDA = Path("/tmp/claude-1000/-media-dd1-Projects-Vicen--Sports-Classification/"
              "f2947577-6ad8-4452-bf09-ec1db6f8f089/scratchpad/previews")

PAVE = ESTILOS["pave"]["stroke"]
NUE = ESTILOS["nuestro"]["stroke"]
ROJO = ESTILOS["aviso"]["stroke"]
GRIS_OFF = "#9aa5b1"
T_PAVE = oscurecer(PAVE, 0.3)            # títulos dentro de la franja PAVE
T_NUE = oscurecer(NUE, 0.15)

# Columnas comunes (x, ancho) de las dos franjas: ① cuántos · ② cómo se juntan · ③ cómo se filtra · ④ salida
COLS = [(82, 215), (329, 365), (726, 240), (998, 262)]
ANCHO_IZQ = 1240                          # franjas de x = M a 1272
XR = M + ANCHO_IZQ + 18                   # columna derecha: «En llano» y «Qué nos llevamos»
WR = W - M - XR

# Eventos ilustrativos: los mismos tres en las dos salidas (solo cambia «quién»)
EVENTOS = [("31 402", "20:56,1", "pase", "local", "8", "0,82"),
           ("31 455", "20:58,2", "tiro", "local", "9", "0,55"),
           ("31 610", "21:04,4", "entrada", "visit.", "4", "0,31")]


# ---------------------------------------------------------------------------------------------------------------------
# Piezas de la franja PAVE
def titulo_col(lz, i, y, texto, color, sub=None):
    """Título en negrita de la pieza dentro de la franja (y = línea base) y subtítulo opcional en cursiva."""
    x, w = COLS[i]
    lz.text(x, y, texto, 13.5, color, negrita=True)
    if sub:
        lz.text(x, y + 17, sub, 11.5, GRIS, cursiva=True)


def tarjetas_dst(lz, x, y, w):
    """① PAVE: 4 variantes del DST con su Macro-F1 en val (HECHOS §1 «Decisión y salida»; P §3.3)."""
    st = ESTILOS["pave"]
    datos = [("A", "base", 56.7), ("B", "más ancho", 57.1), ("C", "2 capas entre jugadores", 57.2),
             ("D", "en paralelo", 56.9)]
    h, g = 27, 7
    for i, (letra, desc, v) in enumerate(datos):
        yy = y + i * (h + g)
        lz.rect(x, yy, w, h, st["fill"], st["stroke"], 1.2, rx=5)
        lz.text(x + 9, yy + 18, f"DST {letra}", 12.5, st["texto"], negrita=True)
        lz.text(x + 54, yy + 18, desc, 11, GRIS, cursiva=True)
        lz.text(x + w - 9, yy + 18, num(v), 12.5, TINTA, negrita=True, anchor="end")
    return 4 * h + 3 * g


def votacion_pave(lz, x, y, w, h):
    """② PAVE: Weighted Event Fusion. Filas = modelos A-D; cada grupo (mismo equipo, dorsal y acción a ±12 f) da un
    evento con nota = media × √(n/4); con 1 voto se tira, salvo la entrada (HECHOS §1; P §4.1-4.2). Devuelve los
    centros x de los grupos y la y de los rombos."""
    lw = 18
    x0, x1 = x + lw, x + w
    top, res_h = 22, 40
    rh = (h - top - res_h) / 4
    for i, letra in enumerate("ABCD"):
        yy = y + top + i * rh + rh / 2
        lz.linea(x0, yy, x1, yy, "#eadfd0", 1)
        lz.text(x0 - 6, yy + 4, letra, 11, GRIS, negrita=True, anchor="end")
    # (posición 0-1, modelos que votan, desplazamientos en px, rótulo k/4, efecto, aceptado)
    grupos = [(0.09, [0, 1, 2, 3], [-6, 3, -2, 7], "4/4", "×1", True),
              (0.30, [0, 2, 3], [4, -5, 1], "3/4", "×0,87", True),
              (0.51, [1, 3], [-4, 5], "2/4", "×0,71", True),
              (0.71, [2], [2], "1/4", "se tira", False),
              (0.915, [1], [-3], "1/4", "se queda", True)]
    semi = 13                                   # ±12 fotogramas en píxeles del dibujo
    yr = y + top + 4 * rh
    lz.linea(x0, yr + 3, x1, yr + 3, GRIS_LINEA, 1)
    centros = []
    for k, (t, votan, dxs, rot, efecto, ok) in enumerate(grupos):
        gx = x0 + t * (x1 - x0 - 10)
        col = PAVE if ok else GRIS_OFF
        for i, dx in zip(votan, dxs):
            yy = y + top + i * rh + rh / 2
            lz.rect(gx + dx - 2.5, yy - rh * 0.32, 5, rh * 0.64, col, rx=2)
        bw = 2 * semi + 10
        lz.rect_discontinuo(gx - bw / 2, y + top + 1, bw, 4 * rh - 2, col, 1.1, rx=5, d=4, g=3)
        cy = yr + 15
        d = 6.5
        lz.poligono([(gx, cy - d), (gx + d, cy), (gx, cy + d), (gx - d, cy)], col if ok else "#ffffff", col, 1.3)
        lz.text(gx + d + 4, cy + 4, rot, 11, TINTA if ok else GRIS, negrita=ok)
        if not ok:
            lz.cruz(gx + d + 4 + medir(rot, 11) + 8, cy, 9, ROJO, 1.6)
        lz.text(gx, cy + 22, efecto, 11, TINTA if ok else ROJO, anchor="middle", negrita=not ok or k == 4,
                mono=efecto.startswith("×"))
        centros.append(gx)
    # rótulos de arriba: tolerancia sobre el primer grupo y «entrada» sobre el último
    g0 = centros[0]
    lz.flecha(g0 - semi, y + 9, g0 + semi, y + 9, GRIS, 1.1, tam_punta=5, doble=True)
    lz.text(g0 + semi + 5, y + 13, "±12 f", 11, GRIS, mono=True)
    lz.etiqueta(centros[4], y + 9, "entrada", 11, PAVE, negrita=True, cursiva=False)
    return centros, yr + 15


def termometro_pave(lz, x, y, w):
    """③ PAVE: escala de puntuación 0-1 con el corte de 0,15; ajuste τ = 0 (HECHOS §1; P §3.4). Los rombos son los
    grupos aceptados en ② con nota ilustrativa: el 2/4 flojo cae por debajo del corte."""
    h = 12
    x0, x1 = x + 8, x + w - 8

    def X(v):
        return x0 + v * (x1 - x0)
    xu = X(0.15)
    lz.rect(x0, y, x1 - x0, h, "#f3ece3", "none", rx=6)
    lz.rect(x0 + 4, y + 1, xu - x0 - 4, h - 2, aclarar(ROJO, 0.78), "none")
    lz.rect(x0, y, x1 - x0, h, "none", PAVE, 1, rx=6)
    lz.discontinua(xu, y - 18, xu, y + h + 4, ROJO, 1.4, d=4, g=3)
    for v, t in ((0, "0"), (1, "1")):
        lz.text(X(v), y + h + 15, t, 11, GRIS, anchor="middle")
    lz.text(xu, y + h + 15, "0,15", 11, ROJO, anchor="middle", negrita=True, mono=True)
    # rombos: (nota, rótulo del grupo de ②, aceptado); el rótulo enlaza cada rombo con su grupo de la votación
    for v, rot, ok in ((0.82, "4/4", True), (0.55, "3/4", True), (0.31, "entrada", True), (0.10, "2/4", False)):
        cx, cy, d = X(v), y - 13, 6.5
        col = PAVE if ok else GRIS_OFF
        lz.poligono([(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)], col if ok else "#ffffff", col, 1.3)
        lz.linea(cx, cy + d, cx, y, col, 1, opacidad=0.7)
        lz.text(cx, y - 25, rot, 11, TINTA if ok else GRIS, anchor="middle", negrita=ok)
    lz.text(X(0.10), y - 40, "no cuenta", 11, ROJO, anchor="middle", cursiva=True)
    return h + 18


def lista_salida(lz, x, y, w, columnas, filas, estilo, anchos):
    return lz.lista_eventos(x, y, w, filas, columnas, estilo, anchos=anchos, tam=11.5)


# ---------------------------------------------------------------------------------------------------------------------
# Piezas de la franja NUESTRO
def tarjeta_nuestra(lz, x, y, w):
    """① NUESTRO: un solo modelo (HECHOS §1: «Un modelo; 2 semillas promediadas, no ensemble»)."""
    st = ESTILOS["nuestro"]
    h = 52
    lz.rect(x, y, w, h, st["fill"], st["stroke"], 1.4, rx=6)
    lz.text(x + 10, y + 21, "T-DEED SNB_tv3", 13, st["texto"], negrita=True)
    lz.text(x + 10, y + 40, "+ Etapa 2 · leer la jugada", 12, st["texto"])
    return h


def nota_votar(lz, x, y, w):
    """① NUESTRO: lo que dio copiar la votación de PAVE: SNB_tv3 solo → fusión de PAVE con las 9 variantes de su
    receta, F1 al mejor umbral (HECHOS §1 y §5; 7.33 tabla, fila ENSE9)."""
    alto = 72
    lz.rect(x, y, w, alto, "#ffffff", "none", rx=6)
    lz.rect_discontinuo(x, y, w, alto, GRIS_OFF, 1.2, rx=6, d=5, g=3)
    lz.text(x + 9, y + 16, "¿Votar como PAVE?", 11.5, T_NUE, negrita=True)
    lz.text(x + w - 9, y + 16, "= ruido", 11.5, ROJO, negrita=True, anchor="end")
    lz.text(x + 9, y + 31, "F1 al mejor umbral: solo → 9 votando", 11, GRIS, cursiva=True)
    for k, (nom, a, b) in enumerate((("FOOTPASS", "82,3", "82,1"), ("Middlesbrough", "86,3", "86,9"))):
        yy = y + 48 + k * 16
        lz.text(x + 9, yy, nom, 11, TINTA)
        lz.text(x + w - 9, yy, f"{a} → {b}", 11.5, TINTA, anchor="end", negrita=True)
    return alto


def nms_suave(lz, x, y, w, h):
    """③ NUESTRO: curva de una clase; candidatos ≥ 0,01, NMS suave ±12 pasos (±0,96 s) y corte 0,15 (HECHOS §1).
    El pico vecino cae dentro de la ventana del principal y el NMS suave lo rebaja; el pico débil no llega al corte."""
    yb = y + h
    hu = h * 0.95
    picos = [(0.30, 0.82, 0.03), (0.47, 0.42, 0.024), (0.86, 0.10, 0.022)]

    def f(t):
        v = 0.035 + 0.012 * math.sin(t * 41)
        return v + sum(a * math.exp(-((t - c) / s) ** 2 / 2) for c, a, s in picos)
    # ventana del NMS alrededor del pico principal (sombreada) y su cota
    px = x + w * 0.30
    sx = w * 0.21
    lz.rect(px - sx, y + 4, 2 * sx, h - 4, aclarar("#4f6484", 0.88), "none")
    lz.flecha(px - sx, y - 4, px + sx, y - 4, GRIS, 1.1, tam_punta=5, doble=True)
    lz.etiqueta(px, y - 4, "±12 pasos = ±0,96 s", 11, GRIS, mono=True, cursiva=False)
    lz.linea(x, yb, x + w, yb, "#8a96a3", 1)
    lz.linea(x, y + 4, x, yb, "#8a96a3", 1)
    N = 120
    pts = [(x + w * k / N, yb - hu * f(k / N)) for k in range(N + 1)]
    lz.poligono(pts + [(x + w, yb), (x, yb)], NUE, opacidad=0.10)
    lz.polilinea(pts, NUE, 1.7)
    yu = yb - hu * 0.15
    lz.discontinua(x, yu, x + w, yu, ROJO, 1.3, d=5, g=4)
    lz.text(x + w + 4, yu + 4, "0,15", 11, ROJO, negrita=True, mono=True)
    # pico principal: se queda
    lz.circulo(px, yb - hu * f(0.30), 4.2, NUE, "#ffffff", 1.2)
    lz.text(px - 8, yb - hu * f(0.30) + 4, "queda", 11, T_NUE, anchor="end", negrita=True)
    # vecino: rebajado por debajo del corte
    vx, vy = x + w * 0.47, yb - hu * f(0.47)
    lz.circulo(vx, vy, 4, "#ffffff", GRIS_OFF, 1.4)
    lz.flecha(vx, vy + 6, vx, yu + 7, ROJO, 1.4, tam_punta=6)
    lz.text(vx + 8, vy + 4, "rebajado", 11, ROJO, cursiva=True)
    # pico débil: no llega
    wx, wy = x + w * 0.86, yb - hu * f(0.86)
    lz.circulo(wx, wy, 4, "#ffffff", GRIS_OFF, 1.4)
    lz.text(wx, wy - 11, "no llega", 11, GRIS, cursiva=True, anchor="middle")


# ---------------------------------------------------------------------------------------------------------------------
# Franja media: cómo se mide
def ventana_tolerancia(lz, x, y, w):
    """⑤-⑥: un pase real, la ventana de ±12 f (±0,48 s) y tres predicciones posibles; a la derecha, si cuentan para
    NOSOTROS (solo acción) y para PAVE (acción + equipo + dorsal). HECHOS §2."""
    ax0, ax1 = x + 26, x + 330                   # eje de −25 a +25 fotogramas
    cx = (ax0 + ax1) / 2
    fpx = (ax1 - ax0) / 50                        # píxeles por fotograma
    top = y + 22
    rh = 23
    yb = top + 3 * rh
    # banda de tolerancia
    lz.rect(cx - 12 * fpx, top - 4, 24 * fpx, 3 * rh + 8, aclarar("#4f6484", 0.86), "none", rx=4)
    lz.discontinua(cx - 12 * fpx, top - 4, cx - 12 * fpx, yb + 4, "#4f6484", 1.1, d=4, g=3)
    lz.discontinua(cx + 12 * fpx, top - 4, cx + 12 * fpx, yb + 4, "#4f6484", 1.1, d=4, g=3)
    # evento real
    lz.linea(cx, top - 10, cx, yb + 4, TINTA, 2)
    lz.etiqueta(cx, top - 14, "pase real · local 8", 11.5, TINTA, cursiva=False, negrita=True, borde=TINTA)
    # eje
    lz.linea(ax0, yb + 6, ax1, yb + 6, "#7d8a99", 1.2)
    for f, t in ((-24, "−24"), (-12, "−12 f"), (0, "0"), (12, "+12 f"), (24, "+24")):
        xx = cx + f * fpx
        lz.linea(xx, yb + 6, xx, yb + 10, "#7d8a99", 1)
        lz.text(xx, yb + 21, t, 11, GRIS, anchor="middle", mono=True)
    lz.text(cx, yb + 36, "±12 fotogramas = ±0,48 s", 11.5, "#4f6484", anchor="middle", negrita=True)
    # tres predicciones: (letra, fotograma, rótulo, cuenta para nosotros, cuenta para PAVE)
    casos = [("a", -5, "pase · local 8", True, True),
             ("b", 7, "pase · local 4", True, False),
             ("c", 19, "pase · local 8", False, False)]
    xr, xn, xp = ax1 + 14, ax1 + 132, ax1 + 192
    lz.text(xn, top - 9, "NUESTRO", 11, NUE, negrita=True, anchor="middle")
    lz.text(xp, top - 9, "PAVE", 11, PAVE, negrita=True, anchor="middle")
    for k, (letra, f, rot, ok_n, ok_p) in enumerate(casos):
        yy = top + k * rh + rh / 2
        lz.linea(ax0, yy, ax1, yy, "#e1e6ec", 1)
        lz.text(ax0 - 10, yy + 4, letra, 12, TINTA, negrita=True, anchor="middle")
        px = cx + f * fpx
        d = 6
        lz.poligono([(px, yy - d), (px + d, yy), (px, yy + d), (px - d, yy)], TINTA, "#ffffff", 1)
        lz.texto_rico(xr, yy + 4, rot if letra != "b" else "pase · local **4**", 11.5, TINTA, color_negrita=ROJO)
        for xx, ok in ((xn, ok_n), (xp, ok_p)):
            (lz.check if ok else lz.cruz)(xx, yy, 13, NUE if ok else ROJO)
    lz.text(xn, yb + 21, "solo acción", 11, GRIS, cursiva=True, anchor="middle")
    lz.text(xp, yb + 21, "+ quién", 11, GRIS, cursiva=True, anchor="middle")
    return {"ventana": (cx - 12 * fpx, top - 4), "pave": (xp, top - 9), "fin_x": xp + 30}


def macro_f1(lz, x, y, w):
    """⑦: Macro-F1 = media de las 8 clases; cada una pesa 1/8 aunque tenga 26 o 3.059 eventos (HECHOS §1 y §2)."""
    clases = [("pase", 3059), ("conducción", 2470), ("cabezazo", 162), ("centro", 111), ("banda", 97),
              ("bloqueo", 78), ("tiro", 67), ("entrada", 26)]
    g = 4
    tw = (w - 7 * g) / 8
    th = 50
    yt = y + 22
    lz.llave(x, yt - 4, x + w, yt - 4, 7, GRIS, etiqueta="cada clase pesa 1/8 de la nota, tenga los eventos que "
             "tenga (debajo, cuántos hay en val)", tam=11)
    for i, (c, n) in enumerate(clases):
        tx = x + i * (tw + g)
        lz.rect(tx, yt, tw, th, "#ffffff", "#9fb0c4", 1.1, rx=4)
        hb = (th - 22) * n / 3059
        lz.rect(tx + 1, yt + th - 1 - hb, tw - 2, hb, aclarar("#4f6484", 0.45), "none")
        lz.text(tx + tw / 2, yt + 14, c, 11.5 if medir(c, 11.5) < tw - 6 else 11, TINTA, anchor="middle")
        lz.text(tx + tw / 2, yt + th + 14, f"{n:,}".replace(",", "."), 11, GRIS, anchor="middle", mono=True)
    return yt + th + 18 - y


# ---------------------------------------------------------------------------------------------------------------------
# Resultados
def barras_resultados(lz, x, y, w):
    """⑧: Macro-F1@0,15 en FOOTPASS val. PAVE (P tabla 1, HECHOS §1 y §3) y NUESTRO (HECHOS §3: medias de 2
    semillas donde las hay, con las semillas como puntos). Eje desde 40."""
    lw, bw = 252, 168
    bx = x + lw
    vmin, vmax = 40.0, 70.0

    def X(v):
        return bx + (v - vmin) / (vmax - vmin) * bw
    filas = [("g", "PAVE · tiene que acertar además equipo y dorsal", PAVE),
             ("b", "DST A, solo", 56.7, "pave", (), None),
             ("b", "DST C, el mejor solo", 57.2, "pave", (), None),
             ("b", "ensemble de 4 (votación)", 60.9, "pave", (), "+4,2 sobre A"),
             ("g", "NUESTRO · solo la acción: cota superior", NUE),
             ("b", "T-DEED SNB_tv3 (solo Etapa 1)", 54.7, "nuestro", (), None),
             ("b", "+ Etapa 2 sobre las curvas", 61.3, "nuestro", (61.9, 60.6), "+6,6"),
             ("b", "curvas + nuestro tracking", 61.9, "nuestro", (), "+0: empata (1 semilla)"),
             ("b", "curvas + posiciones de FOOTPASS sin fuga", 63.0, "nuestro", (62.3, 63.6), "+1,7: al borde del ruido"),
             ("b", "curvas + posiciones de FOOTPASS con fuga", 66.7, "aviso", (67.2, 66.2), "+3,7 más, por la fuga")]
    bh, paso, gh = 18, 25, 21
    top = y
    yy = top
    pos = []
    i_fondo = len(lz.e)                          # la rejilla se pinta detrás de barras y cifras
    for f in filas:
        if f[0] == "g":
            lz.text(x, yy + 14, f[1], 12, f[2], negrita=True)
            yy += gh
            continue
        _, et, v, est, semillas, nota = f
        lz.text(bx - 8, yy + bh / 2 + 4.3, et, 12, TINTA, anchor="end")
        L = X(v) - bx
        if est == "aviso":
            st = ESTILOS["aviso"]
            lz.rect(bx, yy, L, bh, st["fill"])
            lz.rayado(bx, yy, L, bh, ROJO, 5, 1.1, 0.6)
            lz.rect(bx, yy, L, bh, "none", ROJO, 1.5)
        else:
            lz.rect(bx, yy, L, bh, aclarar(ESTILOS[est]["stroke"], 0.12))
        for s in semillas:
            lz.circulo(X(s), yy + bh / 2, 3.2, "#ffffff", TINTA, 1.2)
        vt = num(v)
        xt = max(X(v), *(X(s) + 4 for s in semillas)) if semillas else X(v)
        lz.text(xt + 7, yy + bh / 2 + 4.3, vt, 12, ROJO if est == "aviso" else TINTA, negrita=True)
        if nota:
            lz.text(xt + 7 + medir(vt, 12, True) + 7, yy + bh / 2 + 4, nota, 11, ROJO if est == "aviso" else GRIS,
                    cursiva=True)
        pos.append(yy)
        yy += paso
    fin = yy - (paso - bh)
    # eje y rejilla, por grupos (los rótulos de grupo quedan limpios)
    tramos = [(pos[0] - 3, pos[2] + bh + 3), (pos[3] - 3, fin + 3)]
    with lz.detras(i_fondo):
        for ya, yb_ in tramos:
            for v in range(45, 71, 5):
                lz.discontinua(X(v), ya, X(v), yb_, "#d5dce4", 0.8, d=2, g=3)
    for ya, yb_ in tramos:
        lz.linea(bx, ya, bx, yb_, "#7d8a99", 1)
    for v in range(40, 71, 5):
        tx = X(v)
        lz.linea(tx, fin + 3, tx, fin + 7, "#7d8a99", 1)
        if v % 10 == 0:
            lz.text(tx, fin + 19, str(v), 11, GRIS, anchor="middle")
    lz.text(bx - 22, fin + 19, "el eje empieza en 40", 11, GRIS, anchor="end", cursiva=True)
    # leyenda de las semillas
    lz.circulo(X(70) + 26, fin + 15, 3.2, "#ffffff", TINTA, 1.2)
    lz.text(X(70) + 34, fin + 19, "= cada semilla", 11, GRIS, cursiva=True)
    return fin + 24 - y


def puntos_por_clase(lz, x, y, w):
    """⑨: F1 por clase en FOOTPASS val (HECHOS §3, tabla por clase). Filas ordenadas: primero donde gana PAVE."""
    clases = ["banda", "conducción", "tiro", "pase", "centro", "cabezazo", "bloqueo", "entrada"]
    # valores de HECHOS §3 (cond., pase, centro, banda, tiro, cabez., entrada, bloqueo → reordenados por nombre)
    tabla = {
        "PAVE": dict(conducción=83.9, pase=84.0, centro=76.4, banda=82.8, tiro=67.7, cabezazo=45.0, entrada=12.3,
                     bloqueo=35.4),
        "SNB_tv3": dict(conducción=64.4, pase=74.2, centro=69.4, banda=57.3, tiro=48.4, cabezazo=67.0, entrada=19.0,
                        bloqueo=37.6),
        "curvas": dict(conducción=81.1, pase=80.6, centro=65.3, banda=77.5, tiro=64.1, cabezazo=70.8, entrada=17.0,
                       bloqueo=38.5),
        "sinfuga": dict(conducción=80.0, pase=81.6, centro=73.4, banda=73.3, tiro=61.0, cabezazo=72.4, entrada=17.2,
                        bloqueo=45.3),
    }
    verde_claro, verde_osc = "#7fb893", "#174d2e"

    def marca(tipo, cx, cy):
        if tipo == "PAVE":
            d = 6.5
            lz.poligono([(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)], PAVE, "#ffffff", 1.2)
        elif tipo == "SNB_tv3":
            lz.circulo(cx, cy, 4.3, "#ffffff", verde_claro, 1.8)
        elif tipo == "curvas":
            lz.circulo(cx, cy, 4.6, NUE, "#ffffff", 1.2)
        else:
            lz.rect(cx - 4.3, cy - 4.3, 8.6, 8.6, verde_osc, "#ffffff", 1.0)
    # leyenda
    ley = [("PAVE", "PAVE (ensemble)"), ("SNB_tv3", "T-DEED SNB_tv3 (solo Etapa 1)"),
           ("curvas", "+ Etapa 2 sobre curvas (semilla 0)"), ("sinfuga", "curvas + posiciones de FOOTPASS sin fuga (media)")]
    for k, (tipo, t) in enumerate(ley):
        lx, ly = x + 4 + (k % 2) * 236, y + 6 + (k // 2) * 17
        marca(tipo, lx + 6, ly)
        lz.text(lx + 16, ly + 4, t, 11, TINTA)
    lw = 92
    ax0, ax1 = x + lw, x + w - 70
    top = y + 40
    rh = 22

    def X(v):
        return ax0 + v / 100 * (ax1 - ax0)
    for i, c in enumerate(clases):
        yy = top + i * rh
        gana_pave = i < 5
        lz.rect(x, yy + 1, w, rh - 2, ESTILOS["pave" if gana_pave else "nuestro"]["claro"], "none", rx=3)
        lz.text(ax0 - 8, yy + rh / 2 + 4, c, 12, TINTA, anchor="end")
        vals = [tabla[s][c] for s in tabla]
        lz.linea(X(min(vals)), yy + rh / 2, X(max(vals)), yy + rh / 2, "#b9c3ce", 1.4)
        # desplazamiento vertical pequeño para que no se tapen las dos variantes de la Etapa 2
        for s, dy in (("SNB_tv3", 0), ("curvas", -4), ("sinfuga", 4), ("PAVE", 0)):
            marca(s, X(tabla[s][c]), yy + rh / 2 + dy)
    yf = top + 8 * rh
    # rótulos de los dos bloques a la derecha
    for (i0, i1), t, col in (((0, 5), "gana PAVE", PAVE), ((5, 8), "ganamos", NUE)):
        y_a, y_b = top + i0 * rh + 3, top + i1 * rh - 3
        lz.linea(ax1 + 14, y_a, ax1 + 14, y_b, col, 2)
        lz.text(ax1 + 20, (y_a + y_b) / 2 + 4, t, 11.5, col, negrita=True)
    lz.linea(ax0, yf + 2, ax1, yf + 2, "#7d8a99", 1)
    for v in range(0, 101, 20):
        lz.linea(X(v), yf + 2, X(v), yf + 6, "#7d8a99", 1)
        lz.text(X(v), yf + 18, str(v), 11, GRIS, anchor="middle")
        if 0 < v < 100:
            lz.discontinua(X(v), top, X(v), yf, "#dde3ea", 0.8, d=2, g=3)
    yt = lz.parrafo(x, yf + 26, w, "**PAVE gana donde decide la posición** (banda, conducción, tiro); **nosotros, donde "
                    "decide el contacto** (cabezazo, bloqueo). Ojo: los rombos de PAVE exigen además equipo y dorsal.",
                    12, TINTA, 1.3)
    return yt - y


# ---------------------------------------------------------------------------------------------------------------------
def dibujar() -> Lienzo:
    lz = Lienzo()
    y0 = lz.cabecera(
        "Decisión final, métrica y resultados",
        "Decisión final y Salida, a fondo, y luego la métrica y las cifras · PAVE (4 DST + votación) frente a NUESTRO "
        "(1 modelo)",
        "arriba PAVE (naranja), abajo NUESTRO (verde); cada columna es el mismo paso en las dos y la banda del medio dice "
        "si es igual (=), distinto (≠) o parecido (≈). Debajo, cómo se mide y los resultados. Círculos → «En llano». "
        "Listas y curvas: ejemplos.",
        derecha="v2 · 21-12-2026 · lámina 4/4")
    y_pie = lz.pie(
        ["Cifras: esquema_comparado/HECHOS.md", "PAVE: arXiv 2606.28389 (§3.3-5)", "métrica: arXiv 2607.07320 §3.2",
         "NUESTRO: comparativa_benchmark §7.33, §7.39, §7.41-7.44"],
        [("pave", "PAVE"), ("nuestro", "NUESTRO"), ("aviso", "fuga / aviso"), ("salida", "salida"),
         ("igual", "igual"), ("distinto", "distinto"), ("parecido", "parecido")])

    # ---- fila de títulos de columna ------------------------------------------------------------------------------
    yt = y0 + 2
    xa, xb = COLS[0][0], COLS[2][0] + COLS[2][1]
    lz.linea(xa, yt + 9, xb, yt + 9, "#9fb0c4", 1.4)
    for xx in (xa, xb):
        lz.linea(xx, yt + 4, xx, yt + 14, "#9fb0c4", 1.4)
    lz.etiqueta((xa + xb) / 2, yt + 9, "Decisión final", 12.5, TINTA, cursiva=False, negrita=True)
    for i, ((cx, cw), t) in enumerate(zip(COLS, ["Cuántos modelos", "Cómo se juntan", "Cómo se filtra", "Salida"])):
        lz.numero(cx + 11, yt + 33, i + 1, TINTA, 11)
        lz.text(cx + 29, yt + 38.5, t, 15, TINTA, negrita=True)

    # ---- franja PAVE -----------------------------------------------------------------------------------------------
    hs = 200
    yp = yt + 52
    lz.franja(M, yp, ANCHO_IZQ, hs, "pave", "PAVE")
    yl = yp + 24                                        # línea base de los títulos de pieza
    titulo_col(lz, 0, yl, "4 modelos DST", T_PAVE, "Macro-F1 en val de cada uno solo")
    tarjetas_dst(lz, COLS[0][0], yl + 30, COLS[0][1])
    titulo_col(lz, 1, yl, "Votación: Weighted Event Fusion", T_PAVE,
               "por (equipo, dorsal, acción); nota = media × √(n/4)")
    votacion_pave(lz, COLS[1][0], yl + 26, COLS[1][1], 128)
    titulo_col(lz, 2, yl, "Ajuste τ = 0 · corte 0,15", T_PAVE, "no retocan las notas")
    termometro_pave(lz, COLS[2][0], yl + 84, COLS[2][1])
    lz.parrafo(COLS[2][0], yl + 120, COLS[2][1], "Elegir τ por clase en val salió peor en challenge: **48,0** frente a "
               "**48,6**.", 11.5, TINTA, 1.3)
    titulo_col(lz, 3, yl, "Lista con quién", T_PAVE)
    lz.insignia(COLS[3][0] + COLS[3][1], yl - 13, "deducido", PAVE, 11, anchor="end", hueco=True)
    lista_salida(lz, COLS[3][0], yl + 14, COLS[3][1], ["fotograma", "acción", "equipo", "dorsal", "nota"],
                 [(e[0], e[2], e[3], e[4], e[5]) for e in EVENTOS], "salida", [0.25, 0.23, 0.19, 0.16, 0.17])
    lz.parrafo(COLS[3][0], yl + 104, COLS[3][1], "El DST escribe (fotograma, acción, rol); del rol salen equipo y "
               "dorsal. El informe no lo detalla.", 11.5, GRIS, 1.3, cursiva=True)
    # flechas entre columnas (a media altura de los dibujos)
    yfl = yl + 86
    for i in range(3):
        x1 = COLS[i][0] + COLS[i][1] + 5
        lz.flecha(x1, yfl, COLS[i + 1][0] - 6, yfl, PAVE, 1.8, tam_punta=8)

    # ---- chips ----------------------------------------------------------------------------------------------------
    yc = yp + hs + 6
    chips = [("≠", "**Distinto:** PAVE junta 4 modelos; nosotros, 1."),
             ("≠", "**Distinto:** PAVE exige que coincidan 2 de 4; nosotros promediamos un solo modelo."),
             ("≈", "**Parecido:** los dos cortan en 0,15; solo nosotros rebajamos picos vecinos."),
             ("≠", "**Distinto:** PAVE dice también quién; nosotros, qué y cuándo.")]
    alto_chips = 0
    for (cx, cw), (s, t) in zip(COLS, chips):
        alto_chips = max(alto_chips, lz.alto_parrafo(cw - 38, t, 12, 1.3))
    for (cx, cw), (s, t) in zip(COLS, chips):
        lz.chip_comparacion(cx, yc + (44 - max(28, alto_chips)) / 2, s, t, cw, 12)

    # ---- franja NUESTRO -------------------------------------------------------------------------------------------
    yn = yc + 50
    lz.franja(M, yn, ANCHO_IZQ, hs, "nuestro", "NUESTRO")
    yl2 = yn + 24
    titulo_col(lz, 0, yl2, "1 modelo", T_NUE, "cifras: media de 2 semillas, no ensemble")
    tarjeta_nuestra(lz, COLS[0][0], yl2 + 30, COLS[0][1])
    nota_votar(lz, COLS[0][0], yl2 + 92, COLS[0][1])
    titulo_col(lz, 1, yl2, "Media de las ventanas que se pisan", T_NUE,
               "el mismo modelo; ventanas de 384 pasos (30,7 s), solape ½")
    lz.ventanas_solapadas(COLS[1][0] + 18, yl2 + 30, COLS[1][1] - 18, 120, 4, NUE, semilla=3)
    titulo_col(lz, 2, yl2, "NMS suave · corte 0,15", T_NUE, "candidatos ≥ 0,01; un pico por jugada")
    nms_suave(lz, COLS[2][0] + 4, yl2 + 52, COLS[2][1] - 44, 100)
    titulo_col(lz, 3, yl2, "Lista sin quién", T_NUE)
    lista_salida(lz, COLS[3][0], yl2 + 14, COLS[3][1], ["instante", "acción", "nota"],
                 [(e[1], e[2], e[5]) for e in EVENTOS], "salida", [0.4, 0.36, 0.24])
    lz.parrafo(COLS[3][0], yl2 + 104, COLS[3][1], "En producción, hoy, solo la Etapa 1 (T-DEED SNB_tv3).", 11.5, GRIS,
               1.3, cursiva=True)
    yfl2 = yl2 + 80
    for i in range(3):
        x1 = COLS[i][0] + COLS[i][1] + 5
        lz.flecha(x1, yfl2, COLS[i + 1][0] - 6, yfl2, NUE, 1.8, tam_punta=8)

    # ---- franja media: cómo se mide ---------------------------------------------------------------------------------
    ym = yn + hs + 12
    hm = 170
    xi = lz.franja(M, ym, ANCHO_IZQ, hm, "base", "CÓMO SE MIDE")
    lz.text(xi, ym + 22, "Acierto = misma acción a ±12 fotogramas del evento real", 13.5, TINTA, negrita=True)
    r = ventana_tolerancia(lz, xi, ym + 36, 560)
    lz.numero(r["ventana"][0] - 2, r["ventana"][1] + 2, 5, "#4f6484")
    lz.numero(r["pave"][0] + 28, r["pave"][1] - 4, 6, PAVE)
    xmf = 692
    lz.text(xmf, ym + 22, "Macro-F1@0,15: la nota de cada clase y luego la media", 13.5, TINTA, negrita=True)
    lz.numero(xmf - 16, ym + 17, 7, "#4f6484")
    alto_mf = macro_f1(lz, xmf, ym + 36, M + ANCHO_IZQ - 16 - xmf)
    lz.chip_comparacion(xmf, ym + 36 + alto_mf + 6, "≈", "**Parecido:** mismos 3 partidos de val, ±12 fotogramas y "
                        "corte 0,15; pero a PAVE se le pide además quién (6).", M + ANCHO_IZQ - 16 - xmf, 12)

    # ---- resultados ------------------------------------------------------------------------------------------------
    yr = ym + hm + 12
    hr = y_pie - 8 - yr
    xi = lz.franja(M, yr, ANCHO_IZQ, hr, "datos", "RESULTADOS")
    lz.text(xi, yr + 22, "Macro-F1@0,15 en FOOTPASS val (3 partidos)", 13.5, TINTA, negrita=True)
    lz.numero(xi + medir("Macro-F1@0,15 en FOOTPASS val (3 partidos)", 13.5, True) + 18, yr + 17, 8, TINTA)
    barras_resultados(lz, xi, yr + 36, 560)
    xpc = 690
    lz.text(xpc, yr + 22, "Por clase: dónde gana cada uno", 13.5, TINTA, negrita=True)
    lz.numero(xpc + medir("Por clase: dónde gana cada uno", 13.5, True) + 18, yr + 17, 9, TINTA)
    puntos_por_clase(lz, xpc, yr + 36, M + ANCHO_IZQ - 14 - xpc)

    # ---- columna derecha: «En llano» y «Qué nos llevamos» ----------------------------------------------------------
    items = [
        (1, "Cuántos modelos", "PAVE entrena 4 variantes de su Etapa 2, el DST (56,7-57,2 cada una sola). "
            "Nosotros, una.", TINTA),
        (2, "Cómo se juntan", "PAVE se queda con lo que dicen al menos 2 de los 4 (mismo jugador y acción, a ±12 "
            "fotogramas); lo que dice uno solo se tira, salvo la entrada. Nosotros no votamos: media de las ventanas "
            "que se pisan.", TINTA),
        (3, "Cómo se filtra", "Los dos tiran lo que puntúa menos de 0,15 (lo manda la prueba); PAVE no retoca las "
            "notas (τ\u00a0=\u00a00). Nosotros además rebajamos los picos vecinos (NMS suave).", TINTA),
        (4, "Salida", "PAVE entrega qué, cuándo y quién; nosotros, qué y cuándo.", TINTA),
        (5, "Ventana", "Acierta si es la misma acción y cae a menos de medio segundo del evento real (a). La c "
            "llega tarde: fallo.", "#4f6484"),
        (6, "Quién", "A PAVE le piden además equipo y dorsal: la b es acierto para nosotros y fallo para él.", PAVE),
        (7, "Macro-F1", "F1: nota de 0 a 100 que castiga inventar y dejarse eventos. Macro: media de las 8 clases; "
            "la entrada pesa igual que el pase.", "#4f6484"),
        (8, "Barras", "A nosotros solo se nos pide la acción: es lo más que sacaríamos acertando siempre quién "
            "(cota superior). Puntos: cada semilla (otro azar). Rayada: con fuga, no vale.", TINTA),
        (9, "Por clase", "PAVE gana donde decide la posición; nosotros, donde decide el contacto.", TINTA),
    ]
    alto_ll = lz.panel_en_llano(XR, y0 + 2, WR, items, tam=12)
    # aviso de comparabilidad, a la altura de la franja media (HECHOS §2 y §3)
    texto_av = ("No es la misma prueba: a PAVE se le exige además equipo y dorsal. Val es optimista: PAVE "
                "elige sus ajustes en val (+1-2) y SNB_tv3, su versión. Ruido entre semillas: 1,6 en SNB_tv3; "
                "1,0-1,3 en la Etapa 2. En challenge PAVE saca 58,9 (1.º de 6); nosotros no tenemos cifra.")
    alto_av = max(48, lz.alto_parrafo(WR - 64, "**Para leer las cifras.** " + texto_av, 12, 1.32) + 20)
    ya = max(ym + (hm - alto_av) / 2, y0 + 2 + alto_ll + 12)
    lz.aviso(XR, ya, WR, texto_av, "Para leer las cifras.", tam=12)
    # «Qué nos llevamos», alineado con la franja de resultados
    yq = yr
    nb = " "                                # espacio que no parte línea
    texto = ("• **Leer la jugada sirve, pero solo en FOOTPASS.** La Etapa 2 sobre nuestras curvas sube de 54,7 a "
             "61,3 (+6,6); fuera (Middlesbrough, Vandalia, La Roca) queda por debajo de la Etapa 1 sola: aprende "
             f"cómo anota FOOTPASS. Vía cerrada el 19-12.\n\n"
             "• **Las posiciones de FOOTPASS esconden la respuesta** (fuga de la etiqueta). Sin ella aportan +1,7, "
             "al borde del ruido. PAVE usa esos mismos datos: parte de su 60,9 sale de ahí; no sabemos cuánto.\n\n"
             f"• **Nuestro tracking empata** (61,9 con y sin él) y cuesta 4,3-5,5{nb}h por partido. Trackear los 48 "
             f"partidos de train (≈{nb}9 días de GPU) está sin decidir.\n\n"
             "• **En producción sigue la Etapa 1** (T-DEED SNB_tv3); copiar la votación de PAVE no suma.")
    lz.caja_texto(XR, yq, WR, "Qué nos llevamos", texto, "nota", tam=12.5, tam_titulo=15, pad=14,
                  alto_min=y_pie - 8 - yq)
    return lz




if __name__ == "__main__":
    svg, png = guardar(dibujar(), SALIDA / "lamina_4")
    print("ok", svg, png)
