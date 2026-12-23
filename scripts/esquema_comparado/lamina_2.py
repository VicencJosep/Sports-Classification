"""Lámina 2 de 4 (v2): «Etapa 1 · ver la acción», a fondo.

PAVE (TAAD) arriba y NUESTRO (T-DEED SNB_tv3) abajo, pieza a pieza en cuatro columnas comunes: qué mira, red de
imagen, red temporal y qué sale. En medio, la banda de comparación (=, ≠, ≈); a la derecha, el panel «En llano» con los
números de los círculos; abajo, a todo lo ancho, «Ventajas y precio».

Cifras: solo de scripts/esquema_comparado/HECHOS.md (§1 «Etapa 1», §2 comparabilidad, §3 lecciones, §4 glosario). Las
dimensiones de los tensores salen de esas cifras y del código de T-DEED (model.py, shift.py).

Uso (en el host, con PyMuPDF en el PYTHONPATH):
    PYTHONPATH=<pylib> python3 scripts/esquema_comparado/lamina_2.py [carpeta_de_salida]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from base import (ESTILOS, FLECHA, GRIS, GRIS_LINEA, TINTA, W, M, Lienzo, aclarar, estilo_de,  # noqa: E402
                  guardar, medir)

SALIDA = Path("/tmp/claude-1000/-media-dd1-Projects-Vicen--Sports-Classification/"
              "f2947577-6ad8-4452-bf09-ec1db6f8f089/scratchpad/previews")

# ---- rejilla de la lámina ---------------------------------------------------------------------------------------------
XL0, XL1 = M, 1276            # zona izquierda: franjas y banda de comparación
XR0, XR1 = 1292, W - M        # columna derecha: «En llano», aviso y frase final
CW, GAP = 242, 70             # ancho de columna y hueco entre columnas (flechas y cotas del dato van en el hueco)
X_INT = XL0 + 36 + 14         # x interior de las franjas (tras la pestaña)
COLUMNAS = ("Qué mira", "Red de imagen", "Red temporal", "Qué sale")
PX_S = 25                     # regla de tiempo común a las dos franjas: 25 unidades por segundo
HF = 306                      # alto de cada franja
BANDA = 66                    # alto de la banda de comparación
Y_REGLA = 168                 # y de la regla de tiempo dentro de la zona de dibujo (la misma en las dos franjas)
NB = " "                 # espacio que no parte línea («2 s» no se separa)

C_PAVE = ESTILOS["pave"]["stroke"]
C_NUES = ESTILOS["nuestro"]["stroke"]
C_BASE = ESTILOS["base"]["stroke"]
ROJO = ESTILOS["aviso"]["stroke"]
CAJA = "#ffe14d"              # amarillo de las cajas del dataset (como en fotograma())


def cx(i: int) -> float:
    """x izquierda de la columna i (0-3), la misma en las dos franjas."""
    return X_INT + i * (CW + GAP)


# ---- dibujos locales (solo primitivas del Lienzo) ----------------------------------------------------------------------
def cota(lz: Lienzo, xc, yc, lineas) -> None:
    """Cota del dato en monoespaciada (una o varias líneas) con fondo blanco, centrada en (xc, yc)."""
    lh = 13.5
    w = max(medir(t, 11, mono=True) for t in lineas) + 8
    h = lh * len(lineas) + 4
    lz.rect(xc - w / 2, yc - h / 2, w, h, "#ffffff", GRIS_LINEA, 0.8, rx=3)
    for k, t in enumerate(lineas):
        lz.text(xc, yc - h / 2 + 2 + lh * k + lh * 0.72, t, 11, TINTA, anchor="middle", mono=True)


def regla_tiempo(lz: Lienzo, x, y, segundos, color, etiqueta) -> None:
    """Regla de 0 a 8 s con la misma escala en las dos franjas; la barra de color es la duración del clip."""
    largo = 8 * PX_S
    lz.linea(x, y, x + largo, y, GRIS_LINEA, 1.2)
    for s in range(9):
        lz.linea(x + s * PX_S, y - 3, x + s * PX_S, y + 3, "#9aa6b2", 1)
    for s in (0, 2, 4, 6, 8):
        lz.text(x + s * PX_S, y + 16, f"{s} s" if s == 8 else str(s), 11, GRIS, anchor="middle")
    lz.rect(x, y - 5, segundos * PX_S, 10, color, rx=3)
    lz.text(x, y - 11, etiqueta, 11.5, TINTA, negrita=True)


def estela_tracklet(lz: Lienzo, fx, fy, fw, fh, jugadores) -> tuple[float, float]:
    """Sobre el fotograma de delante: la caja de un jugador y su estela (cajas anteriores a trazos) = un tracklet.
    El tracklet que se sigue va en naranja; las demás cajas, en amarillo. Devuelve el centro del borde de abajo de
    la caja resaltada (para enlazar el número, que va debajo del fotograma)."""
    yf, yn, r = fy + 0.315 * fh, fy + 0.975 * fh, 0.60          # misma perspectiva que fotograma() en base.py
    yh = (yf - r * yn) / (1 - r)
    candidatos = [j for j in jugadores if fx + 0.25 * fw < j[0] < fx + 0.7 * fw and j[1] > fy + 0.55 * fh]
    px, py, _ = max(candidatos or jugadores, key=lambda j: j[1])
    hf = 0.15 * fh * (py - yh) / (yn - yh)                        # alto de la figurita a esa profundidad
    bw, bh = hf * 0.64 + 4, hf * 1.12 + 4
    pasos = [(-3, -0.10), (-2, -0.05), (-1, -0.02), (0, 0)]
    centros = []
    for k, (a, b) in enumerate(pasos):
        bx, by = px + a * hf * 0.75 - bw / 2, py + b * hf - hf * 1.06 - 2
        centros.append((bx + bw / 2, by + bh / 2))
        if k < len(pasos) - 1:
            lz.rect_discontinuo(bx, by, bw, bh, C_PAVE, 1.2, d=3, g=2, opacidad=0.6 + 0.13 * k)
        else:
            lz.rect(bx, by, bw, bh, "none", C_PAVE, 2.4)
    lz.polilinea(centros, C_PAVE, 1.3, discont=True, d=3, g=3)
    return px, py - hf * 1.06 - 2 + bh


def trapecio(lz: Lienzo, x, y, w, h, estilo) -> None:
    """Red 2D de fotos: trapecio que se estrecha (la imagen se resume en una ficha)."""
    st = estilo_de(estilo)
    lz.poligono([(x, y), (x + w, y), (x + w * 0.78, y + h), (x + w * 0.22, y + h)], st["fill"], st["stroke"], 1.3)


def marca(lz: Lienzo, xc, yc, tipo) -> None:
    """✓ ventaja, ✗ precio, – ni lo uno ni lo otro (dibujados, no glifos)."""
    if tipo == "si":
        lz.circulo(xc, yc, 10, "#e4f3e8")
        lz.check(xc, yc, 12, C_NUES)
    elif tipo == "no":
        lz.circulo(xc, yc, 10, "#fdecea")
        lz.cruz(xc, yc, 12, ROJO)
    else:
        lz.circulo(xc, yc, 10, "#eef1f5")
        lz.linea(xc - 5, yc, xc + 5, yc, "#8a96a3", 2, cap="round")


# ---- columnas de PAVE (x, y = esquina de la zona de dibujo de la columna) --------------------------------------------
def pave_mira(lz: Lienzo, x, y) -> None:
    """Clip de 2 s con las cajas del dataset; la estela de una caja es el tracklet."""
    n, w, h = 4, 196, 112
    r = lz.tira_fotogramas(x + 6, y, w, h, n=n, cajas=True, semilla=3)
    dx, dy = w * 0.05, h * 0.065
    fy = y + (n - 1) * dy
    ex, ey = estela_tracklet(lz, x + 6, fy, w - (n - 1) * dx, h - (n - 1) * dy, r["jugadores"])
    ny = y + h + 16                                       # el número va bajo el fotograma, con una guía corta hasta la caja
    lz.linea(ex, ny - 11, ex, ey + 1, C_PAVE, 1.3)
    lz.numero(ex, ny, 1, C_PAVE)
    lz.text(ex + 16, ny + 4, "un tracklet", 11.5, C_PAVE, negrita=True)
    regla_tiempo(lz, x + 6, Y_REGLA + y, 2, C_BASE, f"clip de 2{NB}s = 50 f (del baseline; ?)")


def pave_red_imagen(lz: Lienzo, x, y) -> None:
    """X3D-L (CNN 3D, del baseline) sobre el clip entero; RoI-Align recorta su resumen con la caja."""
    lz.cubo(x + 10, y + 28, 76, 76, prof=28, estilo="base", etiqueta="X3D-L", dims="(T, H', W', C)")
    lz.numero(x + 12, y + 24, 2, C_PAVE)
    lz.flecha(x + 116, y + 76, x + 134, y + 76, FLECHA, 1.5, tam_punta=7)
    # un fotograma del resumen (mapa de rasgos) con la caja del jugador encima
    sx, sy, sw_, sh = x + 138, y + 42, 94, 64
    st = ESTILOS["base"]
    lz.rect(sx, sy, sw_, sh, st["fill"], st["stroke"], 1.2, rx=2)
    for k in range(1, 8):
        lz.linea(sx + sw_ * k / 8, sy, sx + sw_ * k / 8, sy + sh, st["stroke"], 0.5, opacidad=0.3)
    for k in range(1, 5):
        lz.linea(sx, sy + sh * k / 5, sx + sw_, sy + sh * k / 5, st["stroke"], 0.5, opacidad=0.3)
    bx, by, bw, bh = sx + 46, sy + 18, 18, 30
    lz.rect(bx, by, bw, bh, CAJA, "#b8960c", 1.6, opacidad=0.85)
    lz.text(sx + sw_ / 2, sy - 9, "RoI-Align", 12.5, st["texto"], negrita=True, anchor="middle")
    lz.numero(bx + bw + 13, by - 3, 3, C_PAVE)
    # de la caja sale un vector por fotograma del jugador
    tx, ty = sx + 6, sy + sh + 30
    lz.discontinua(bx, by + bh, tx, ty, "#b8960c", 1.1, d=3, g=2)
    lz.discontinua(bx + bw, by + bh, tx + 81, ty, "#b8960c", 1.1, d=3, g=2)
    lz.fila_tokens(tx, ty, 5, 13, "base", resaltar=(2,), sep=4)
    lz.text(tx + 40, ty + 28, "1 vector por jugador", 11, GRIS, cursiva=True, anchor="middle")
    lz.text(tx + 40, ty + 41, "y fotograma", 11, GRIS, cursiva=True, anchor="middle")


def pave_red_temporal(lz: Lienzo, x, y) -> None:
    """TCN del baseline (no consta si sigue) + transformer temporal que añade PAVE."""
    st = ESTILOS["base"]
    lz.rect(x + 12, y + 2, CW - 24, 30, st["claro"], rx=6)
    lz.rect_discontinuo(x + 12, y + 2, CW - 24, 30, st["stroke"], 1.2, rx=6)
    lz.text(x + CW / 2, y + 21.5, "TCN del baseline: ¿sigue? (?)", 12, st["texto"], anchor="middle")
    lz.pila_capas(x + 12, y + 44, CW - 24, 118, n=4, estilo="pave", etiqueta="Transformer temporal",
                  sub="d 256 · 4 capas · 8 cabezas")
    lz.numero(x + 12, y + 44, 4, C_PAVE)


def pave_sale(lz: Lienzo, x, y) -> None:
    """Mapa jugadores × tiempo, una capa por clase (9 = 8 + fondo); congelado para la etapa 2."""
    mx, my, mw, mh = x + 34, y + 36, 168, 100
    cota(lz, x + 50, y + 6, ["(J, 50, 9)"])
    lz.text(mx + mw + 14, y + 11, "× 9 clases", 11.5, ESTILOS["pave"]["texto"], negrita=True, anchor="end")
    for k in (2, 1):
        lz.rect(mx + k * 7, my - k * 7, mw, mh, aclarar(C_PAVE, 0.82), C_PAVE, 0.9)
    picos = lz.mapa_calor(mx, my, mw, mh, 6, 21, semilla=5, picos=[(1, 4), (3, 12), (4, 17)], color=C_PAVE,
                          etiqueta_filas="jugadores (J)", etiqueta_cols="tiempo: 50 f")
    lz.numero(picos[1][0] + 15, picos[1][1] - 15, 5, C_PAVE)
    lz.parrafo(x + CW / 2, y + 156, CW - 10, f"**congelados**: entran tal cual en la Etapa{NB}2{NB}·{NB}leer{NB}la{NB}jugada (estado{NB}del{NB}juego)", 11.5, GRIS,
               1.3, cursiva=True, anchor="middle", color_negrita=TINTA)


# ---- columnas de NUESTRO ----------------------------------------------------------------------------------------------
def nuestro_mira(lz: Lienzo, x, y) -> None:
    """Clip de 8 s de imagen entera, sin cajas."""
    lz.tira_fotogramas(x + 6, y, 200, 112, n=6, cajas=False, semilla=11)
    regla_tiempo(lz, x + 6, Y_REGLA + y, 8, C_NUES, f"clip de 8{NB}s = 100 f (1 de cada 2)")


def nuestro_red_imagen(lz: Lienzo, x, y) -> None:
    """RegNetY-800MF (2D, foto a foto) con GSF entre vecinos; una ficha de 768 por fotograma."""
    n, fw, fh, sep = 4, 42, 24, 18
    x0 = x + (CW - (n * fw + (n - 1) * sep)) / 2
    centros = []
    for k in range(n):
        fx = x0 + k * (fw + sep)
        lz.fotograma(fx, y + 4, fw, fh, balon=k == 2, semilla=20 + k, marcador=False)
        c = fx + fw / 2
        centros.append(c)
        lz.flecha(c, y + 4 + fh + 2, c, y + 50, FLECHA, 1.2, tam_punta=6)
        trapecio(lz, fx - 2, y + 52, fw + 4, 30, "nuestro")
        lz.flecha(c, y + 84, c, y + 108, FLECHA, 1.2, tam_punta=6)
    medio = (fw + 4) * 0.78 / 2 + 3                       # medio ancho del trapecio a media altura, con aire
    for k in range(n - 1):
        lz.flecha(centros[k] + medio, y + 67, centros[k + 1] - medio, y + 67, C_NUES, 1.6, tam_punta=6, doble=True)
    lz.numero((centros[1] + centros[2]) / 2, y + 40, 6, C_NUES)
    lz.fila_tokens(centros[0] - 9, y + 110, n, 18, "nuestro", sep=fw + sep - 18)
    lz.text(centros[-1] + 16, y + 124, "…", 13, GRIS)
    lz.text(x + CW / 2, y + 148, "1 ficha de 768 por fotograma", 11.5, GRIS, cursiva=True, anchor="middle")
    lz.text(x + CW / 2, y + 166, "↔ GSF: se mezcla 1/4 de los canales", 11.5, C_NUES, cursiva=True, anchor="middle")


def nuestro_red_temporal(lz: Lienzo, x, y) -> None:
    """«U» temporal de SGP: 100 → 50 → 25 → 50 → 100 con saltos."""
    lz.u_temporal(x + 4, y, CW - 8, 138, niveles=(100, 50, 25), estilo="nuestro")
    lz.numero(x + 14, y + 40, 7, C_NUES)
    lz.parrafo(x + CW / 2, y + 150, CW - 10, "ventanas de 9 y 41 fichas (0,7 y 3,3 s)", 11.5, GRIS, 1.3,
               cursiva=True, anchor="middle")


def nuestro_sale(lz: Lienzo, x, y) -> None:
    """31 curvas para todo el partido + desplazamiento; dos cabezas."""
    cota(lz, x + 84, y + 6, ["(100, 31) + (100, 1)"])
    picos = lz.curvas(x + 22, y + 22, CW - 34, 78, n_series=4, semilla=7, etiqueta_t="tiempo: todo el partido →",
                      colores=[C_NUES, "#4f6484", "#b8960c", "#8e44ad"], n_picos=2)
    alto = min(picos, key=lambda p: p[1])
    lz.numero(alto[0] + 16, alto[1] + 2, 8, C_NUES)
    y2 = y + 122
    lz.insignia(x + 22, y2, "BAS · 13 · afinada", C_NUES)
    lz.insignia(x + 22, y2 + 24, "SoccerNet-v2 · 18 · no se entrena", "#7a7a7a", hueco=True)
    lz.insignia(x + 22, y2 + 48, "+ desplazamiento del pico", C_NUES, hueco=True)


# ---- tabla «Ventajas y precio» ------------------------------------------------------------------------------------------
# (criterio, (marca, texto PAVE), (marca, texto NUESTRO), por qué importa)
FILAS = [
    ("Necesita cajas e identidades",
     ("no", "Sí: cajas, equipo y dorsal del dataset; no detecta ni sigue a nadie"),
     ("si", "No: le basta el vídeo"),
     "Fuera de FOOTPASS hay que trackear, y el nuestro pierde la identidad (§7.44)."),
    ("Sabe quién",
     ("si", "Sí: una nota por tracklet, y cada tracklet trae su equipo y dorsal"),
     ("no", "No: solo qué pasa y cuándo"),
     "La prueba de PAVE exige equipo y dorsal; nosotros no damos esa respuesta."),
    ("Contexto de tiempo",
     ("no", f"2{NB}s por jugador (del baseline; ?)"),
     ("si", f"8{NB}s de todo el campo"),
     f"La Etapa 2 añade unos 30{NB}s a los dos (PAVE 750 f; nosotros 384 pasos)."),
    ("Resolución (ancho × alto)",
     ("medio", "640 × 352, como el baseline (PAVE no lo declara; ?)"),
     ("medio", "796 × 448: más píxeles y la imagen entera"),
     "Los dos reducen el vídeo Full HD; no está medido cuánto pesa."),
    ("Parámetros",
     ("medio", "no publicado"),
     ("medio", "≈ 46 M (deducido de §7.31)"),
     "Sin la cifra de PAVE no se puede comparar el coste."),
    ("Resultado de la Etapa 1 sola (Macro-F1@0,15)",
     ("medio", "su TAAD mejorado no se mide solo. El TAAD del baseline solo da **23,8** en test (= challenge), "
               "con equipo y dorsal"),
     ("medio", "**54,7** en val, solo la clase (optimista: la versión del modelo se eligió con val)"),
     "**No es la misma prueba.** En challenge, cambiar solo el TAAD lleva el baseline de 46,4 a 48,6; la Etapa 2 "
     "y la votación de PAVE, a 58,9."),
]


def tabla_ventajas(lz: Lienzo, x, y, w) -> float:
    """Tabla gráfica de ventajas (✓) y precios (✗) a todo lo ancho. Devuelve el alto."""
    i0 = len(lz.e)
    lz.text(x + 16, y + 25, "Ventajas y precio de cada forma de mirar", 15.5, TINTA, negrita=True)
    lx = x + w - 16                                        # leyenda de marcas, a la derecha del título
    for tipo, txt in (("medio", "ni lo uno ni lo otro"), ("no", "precio"), ("si", "ventaja")):
        lx -= medir(txt, 11.5)
        lz.text(lx, y + 24, txt, 11.5, GRIS)
        lx -= 16
        marca(lz, lx, y + 20, tipo)
        lx -= 26
    tam, il = 12, 1.3
    w0, wq = 232, 450                                      # criterio y «por qué importa»
    wc = (w - 32 - w0 - wq) / 2
    xp = x + 16 + w0
    xn = xp + wc
    xq = xn + wc
    yh = y + 38
    for xx, ww, est, tit in ((xp, wc, "pave", "PAVE (TAAD)"), (xn, wc, "nuestro", "NUESTRO (T-DEED SNB_tv3)")):
        lz.rect(xx + 3, yh, ww - 6, 24, ESTILOS[est]["stroke"], rx=5)
        lz.text(xx + ww / 2, yh + 16.5, tit, 13, "#ffffff", negrita=True, anchor="middle")
    lz.rect(xq + 3, yh, wq - 3, 24, "#eef1f5", rx=5)
    lz.text(xq + wq / 2, yh + 16.5, "Por qué importa", 13, TINTA, negrita=True, anchor="middle")
    cy = yh + 30
    for k, (crit, (tp, txp), (tn, txn), imp) in enumerate(FILAS):
        a0 = lz.alto_parrafo(w0 - 12, crit, tam, il, negrita=True)
        a1 = lz.alto_parrafo(wc - 48, txp, tam, il)
        a2 = lz.alto_parrafo(wc - 48, txn, tam, il)
        a3 = lz.alto_parrafo(wq - 16, imp, tam, il, cursiva=True)
        alto = max(a0, a1, a2, a3, 20) + 8
        if k % 2 == 0:
            lz.rect(x + 8, cy, w - 16, alto, "#f5f7fa", rx=4)
        lz.parrafo(x + 18, cy + (alto - a0) / 2, w0 - 12, crit, tam, TINTA, il, negrita=True)
        for xx, tipo, txt, a, est in ((xp, tp, txp, a1, "pave"), (xn, tn, txn, a2, "nuestro")):
            marca(lz, xx + 20, cy + alto / 2, tipo)
            lz.parrafo(xx + 38, cy + (alto - a) / 2, wc - 48, txt, tam, TINTA, il, color_negrita=ESTILOS[est]["stroke"])
        lz.parrafo(xq + 10, cy + (alto - a3) / 2, wq - 16, imp, tam, GRIS, il, cursiva=True,
                   color_negrita=ROJO if "misma prueba" in imp else TINTA)
        cy += alto + 2
    alto_total = cy - y + 6
    with lz.detras(i0):
        lz.rect(x, y, w, alto_total, "#ffffff", GRIS_LINEA, 1.2, rx=10)
    return alto_total


# ---- lámina -----------------------------------------------------------------------------------------------------------
def franja_comparada(lz: Lienzo, y, estilo, rotulo, cabeceras, dibujos, cotas, entreno) -> None:
    """Una franja (PAVE o NUESTRO): cabeceras de columna, dibujos, flechas con la cota del dato y línea de entrenamiento.
    cotas[i] = (líneas encima de la flecha, líneas debajo) para el hueco entre la columna i y la i+1."""
    lz.franja(XL0, y, XL1 - XL0, HF, estilo, rotulo)
    for i, (texto, est, sub) in enumerate(cabeceras):
        lz.cabecera_columna(cx(i), y + 10, CW, texto, est, sub=sub)
    yd = y + 66                                           # zona de dibujo (~190 de alto)
    for i, f in enumerate(dibujos):
        f(lz, cx(i), yd)
    ya = yd + 76                                          # flechas entre columnas
    for i, (encima, debajo) in enumerate(cotas):
        x1, x2 = cx(i) + CW + 6, cx(i + 1) - 6
        xm = (x1 + x2) / 2
        lz.flecha(x1, ya, x2, ya, FLECHA, 2.2, tam_punta=10)
        if encima:
            cota(lz, xm, ya - 12 - 13.5 * len(encima) / 2, encima)
        if debajo:
            cota(lz, xm, ya + 12 + 13.5 * len(debajo) / 2, debajo)
    lz.parrafo(X_INT, y + HF - 30, XL1 - X_INT - 14, entreno, 11.5, GRIS, 1.3, cursiva=True, color_negrita=TINTA)


def dibujar() -> Lienzo:
    lz = Lienzo()
    y0 = lz.cabecera(
        "Cómo ve la acción cada uno: jugador a jugador o la imagen entera",
        "Etapa 1 · ver la acción, a fondo · PAVE (TAAD) frente a NUESTRO (T-DEED SNB_tv3)",
        "arriba PAVE (naranja), abajo NUESTRO (verde); cada columna es la misma pieza en las dos y la banda del medio "
        "dice si es distinto (≠) o parecido (≈). Círculos → «En llano»; monoespaciada = forma del dato; (?) = no "
        "publicado: como el baseline.",
        derecha="v2 · 21-12-2026 · lámina 2/4")
    lz.pie(
        ["Cifras: esquema_comparado/HECHOS.md", "PAVE: arXiv 2606.28389 §2.1-2.2, pave_valoracion.md §1-2, "
         "datasets_catalogo/4B", "NUESTRO: core/ball_spotting.py, model.py, shift.py; comparativa_benchmark §7.31, "
         "§7.33, §7.37, §7.39, §7.41, §7.44"],
        [("datos", "datos de FOOTPASS"), ("base", "baseline de FOOTPASS"), ("pave", "lo que añade PAVE"),
         ("nuestro", "NUESTRO"), ("distinto", "distinto"), ("parecido", "parecido")])

    # regla de columnas, común a las dos franjas
    yr = y0 + 2
    for i, t in enumerate(COLUMNAS):
        x = cx(i)
        lz.rect(x, yr, CW, 26, "#eef1f5", rx=13)
        lz.text(x + CW / 2, yr + 18, t, 14, TINTA, negrita=True, anchor="middle")
        if i < 3:
            lz.flecha(x + CW + 12, yr + 13, x + CW + GAP - 12, yr + 13, "#8a96a3", 1.6, tam_punta=8)

    y_pave = yr + 34
    y_band = y_pave + HF
    y_nues = y_band + BANDA

    franja_comparada(
        lz, y_pave, "pave", "PAVE",
        [("Vídeo + cajas del dataset", "datos", "la red ve el fotograma entero"),
         ("X3D-L + RoI-Align", "base", "del baseline de FOOTPASS"),
         ("Transformer temporal", "pave", "lo añade PAVE, por tracklet"),
         ("9 logits por jugador", "base", "uno por clase (8 + fondo) y fotograma")],
        [pave_mira, pave_red_imagen, pave_red_temporal, pave_sale],
        [(["(50, 3,", "352, 640)"], ["+ cajas", "(J, 50, 4)"]), (["(J, 50, C)"], None), (["(J, 50, 256)"], None)],
        "**Entrenamiento (lo añade PAVE):** arreglan un fallo del ritmo de aprendizaje (lr) · peso del fondo 0,05 · 4 → 6 tracklets por "
        "clip · sin código ni pesos publicados. **J** = jugadores con caja (8,7 por instante, de media, en val).")
    franja_comparada(
        lz, y_nues, "nuestro", "NUESTRO",
        [("Imagen entera, 8 s", "nuestro", "sin cajas ni identidades"),
         ("RegNetY-800MF + GSF", "nuestro", "red de fotos que mira a las vecinas"),
         ("«U» temporal SGP", "nuestro", "codificador-decodificador con saltos"),
         ("31 curvas para todo el campo", "nuestro", "caché .npz de todo el partido")],
        [nuestro_mira, nuestro_red_imagen, nuestro_red_temporal, nuestro_sale],
        [(["(100, 3,", "448, 796)"], None), (["(100, 768)"], None), (["(100, 768)"], None)],
        "**Entrenamiento:** parte de challenge2 · mezcla FOOTPASS 0,5 · SN-BAS 0,33 · SoccerTrack 0,17 · 8.000 clips · "
        "1 GPU. La cabeza de SoccerNet-v2 no se entrena: sale siempre de challenge2.")

    # banda de comparación: un chip por columna, alineado con ella
    chips = [("≠", f"**Distinto:** PAVE mira a cada jugador (2{NB}s); nosotros, todo el campo (8{NB}s)."),
             ("≠", "**Distinto:** PAVE, red 3D sobre el fotograma y un vector por jugador; nosotros, red de fotos con GSF."),
             ("≈", "**Parecido:** los dos mezclan instantes: PAVE con atención, nosotros con convoluciones."),
             ("≈", "**Parecido:** una nota por clase e instante; PAVE, por jugador; nosotros, para todo el campo.")]
    for i, (s, t) in enumerate(chips):
        alto = max(28, lz.alto_parrafo(CW - 38, t, 12, 1.3))
        lz.chip_comparacion(cx(i), y_band + (BANDA - alto) / 2, s, t, CW, tam=12)

    # columna derecha: En llano + aviso + frase final
    items = [
        (1, "Tracklet", "El recorrido de un jugador durante unos segundos: su caja, fotograma a fotograma. En "
                        "FOOTPASS viene hecho.", C_PAVE),
        (2, "CNN 3D", "Una red que mira varios fotogramas a la vez, así que ve el movimiento (X3D-L).", C_PAVE),
        (3, "RoI-Align", "Recortar del resumen de la imagen la zona de un jugador. La red ve el fotograma entero; la "
                         "caja se usa después.", C_PAVE),
        (4, "Transformer", "Capas de atención: cada ficha consulta a las demás. Aquí, cada instante de un jugador mira "
                           "a sus otros instantes.", C_PAVE),
        (5, "Logit", "La puntuación bruta de una clase, antes de pasarla a probabilidad. La novena clase es el "
                     "fondo: «no pasa nada».", C_PAVE),
        (6, "GSF", "Deja a una red de fotos sueltas asomarse a las vecinas: una cuarta parte de los canales se mezcla "
                   "con los fotogramas de al lado.", C_NUES),
        (7, "SGP", "La mezcla temporal de T-DEED, con convoluciones: resume el clip a 50 y 25 pasos y lo vuelve a "
                   "abrir; los saltos conservan el detalle.", C_NUES),
        (8, "Curva y desplazamiento", "La curva es la probabilidad de una clase en el tiempo; el desplazamiento "
                                      "corrige el pico para clavar el instante.", C_NUES),
    ]
    yy = y_pave
    yy += lz.panel_en_llano(XR0, yy, XR1 - XR0, items, tam=12.5) + 10
    yy += lz.aviso(XR0, yy, XR1 - XR0,
                   "PAVE se mide exigiendo clase, equipo y dorsal; nosotros, solo la clase. Y en otros partidos "
                   "(23,8 en test, 54,7 en val): no se restan.",
                   titulo="No es la misma prueba.", tam=12) + 10
    lz.caja_texto(XR0, yy, XR1 - XR0, "En una frase",
                  "PAVE responde **quién hizo qué**, pero necesita que alguien le dé las cajas y los dorsales. "
                  "Nosotros respondemos **qué pasó y cuándo** con el vídeo solo.", "nota", tam=12.5, tam_titulo=14)

    # tabla de ventajas, a todo lo ancho
    tabla_ventajas(lz, XL0, y_nues + HF + 12, XR1 - XL0)
    return lz


if __name__ == "__main__":
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else SALIDA
    svg, png = guardar(dibujar(), destino / "lamina_2")
    print(svg, png, sep="\n")
