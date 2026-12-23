#!/usr/bin/env python3
"""Diapositiva 16:9 «Qué le hace la etapa 2 a las curvas» (estado del juego, variante solo con curvas).

Responde a «¿cómo afecta a la curva de probabilidades el paso intermedio del estado del juego?». A la izquierda, tres
tramos reales de FOOTPASS val con las curvas de T-DEED (`SNB_tv3`, antes) y las de la etapa 2 (`EJ_solo_spot`, semilla
0, después) alineadas en el tiempo; a la derecha, los efectos medidos en los 3 partidos de val; abajo, lo que no hace.

Datos (solo lectura):
  · output/estado_juego/efecto_curvas/tramos.json: curvas por paso (0,08 s), eventos reales y detecciones (pico, nota,
    acierto) de los tres tramos;
  · output/estado_juego/efecto_curvas/efecto_curvas.{json,md}: calibración (§1), falsas alarmas (§2), eventos sobre la
    raya (§3), clase ganadora (§4) y F1 a 0,15 y al mejor umbral (§7). Esas cifras van copiadas en EFECTOS y RESUMEN y
    `comprobar` las contrasta todas con efecto_curvas.json (ventana exacta de ±12 fotogramas, como la métrica oficial;
    las `medidas_val` de tramos.json usan el paso redondeado y difieren en 0,1-0,2 puntos, por eso no se usan);
  · docs/comparativa_benchmark/7.43_segunda_etapa_curvas_fuera_footpass.md: no viaja fuera de FOOTPASS.

Uso (en el host, con PyMuPDF en el PYTHONPATH; reutiliza base.py sin tocarlo):
    PYTHONPATH=<carpeta con pymupdf> python3 scripts/esquema_comparado/etapa2_curvas.py [--salida CARPETA]
Salida en docs/estado_del_arte/pave_esquema/: etapa2_efecto_curvas.svg (1600 × 900), .png (3840 × 2160) y .pdf.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import GRIS, GRIS_LINEA, TINTA, Lienzo, fitz, medir  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
TRAMOS = RAIZ / "output/estado_juego/efecto_curvas/tramos.json"
MEDIDAS = RAIZ / "output/estado_juego/efecto_curvas/efecto_curvas.json"
CARPETA = RAIZ / "docs/estado_del_arte/pave_esquema"
NOMBRE = "etapa2_efecto_curvas"
ANCHO, ALTO, PNG_ANCHO = 1600, 900, 3840
MX = 24

ANTES, DESPUES = "SNB_tv3", "EJ_solo_spot"
C_ANTES, C_DESPUES = "#8a96a3", TINTA          # «antes» en gris y «después» en tinta, en toda la diapositiva
RAYA = "#3d4b5c"                               # la raya del 0,15
FONDO_TIRA = "#f5f7f9"
LINEA_EVENTO = "#b9c3ce"
PERDIDO = "#c0392b"

# Un color por clase, el mismo en los tres tramos. Validado con dataviz/validate_palette.js por grupos que se ven
# juntos: {pase, conducción, saque} y {centro, cabezazo, tiro, bloqueo} pasan (avisos de contraste → rótulos directos).
CLASES = {"pass": ("pase", "#2f6fb5"), "drive": ("conducción", "#d7822a"), "throw-in": ("saque de banda", "#2e7d4f"),
          "cross": ("centro", "#8e44ad"), "header": ("cabezazo", "#1baf7a"), "shot": ("tiro", "#e34948"),
          "block": ("bloqueo", "#eda100")}

# Por tramo: rótulo (≤ 6 palabras), clases que se dibujan (de fondo a delante), ventana en pasos relativos al inicio
# del tramo (None = entero), notas de pico que se rotulan [(modelo, clase, paso relativo, dx, dy, anchor[, valor])] y
# frase opcional dentro de la tira de después. `valor` corrige el redondeo doble del JSON (guarda 3 decimales): el centro
# de T-DEED vale 0,1647 en el npz, el JSON guarda 0,165 y a 2 decimales saldría 0,17. La frase del tramo 1 está medida
# en el npz: a más de 12 pasos (1 s) de los dos eventos reales, el máximo de las 8 clases es 0,024 (a ±7 pasos del pase
# aún hay un hombro de 0,15).
TRAMO_CFG = {
    "limpieza": dict(rotulo="Limpia falsas alarmas", clases=["drive", "pass", "throw-in"], ventana=None,
                     notas=[], frase_despues="a más de 1 s de los eventos reales, nada pasa de 0,03"),
    "cambio_de_clase": dict(rotulo="Cambia la clase (aquí acierta)", clases=["block", "header", "cross", "shot"],
                            ventana=(124, 196),
                            notas=[(ANTES, "shot", 172, 12, 0, "start"), (ANTES, "cross", 152, -10, -6, "end", 0.16),
                                   (DESPUES, "cross", 155, -10, 0, "end"), (DESPUES, "header", 171, 0, -16, "middle"),
                                   (DESPUES, "shot", 171, 32, -2, "start")],
                            frase_despues=None),
    "dano": dict(rotulo="A veces pierde uno", clases=["drive", "pass"], ventana=(230, 299),
                 notas=[(ANTES, "pass", 265, 0, -20, "middle")],
                 frase_despues=None),
}

# Efectos en los 3 partidos de val (efecto_curvas.json/.md, semilla 0; la semilla 1 da casi lo mismo). Las falsas que
# quita son casi todas picos sin ningún evento a ±6 pasos (3.149 → 768); las que caen sobre otra acción apenas bajan
# (1.208 → 1.061). La calibración no queda en la diagonal: tras la etapa 2 los picos medios aciertan más de lo que dice
# su nota (52 % con 0,3-0,5; 77 % con 0,5-0,7), así que «valen más», no «son exactas».
EFECTOS = [
    dict(ico="falsas", titulo="Calla las falsas alarmas", antes="4.430", despues="1.830", sufijo="(−59 %)",
         sub="picos falsos sobre la raya; sobre todo, sin acción cerca"),
    dict(ico="calibracion", titulo="Las notas medias valen más", antes="25 %", despues="52 %", sufijo="",
         sub="aciertan los picos con nota 0,3-0,5"),
    dict(ico="pierde", titulo="Pierde algunos eventos reales", antes="93,7 %", despues="88,4 %", sufijo="",
         sub="eventos sobre la raya; el tiro, de 97 a 75 %"),
    dict(ico="igual", titulo="No elige mejor la clase", antes="86,9 %", despues="86,9 %", sufijo="",
         sub="arregla 197 eventos y estropea 196"),
]
# Calibración (efecto_curvas.md §1, total): centro del tramo de nota → % de picos que aciertan.
CALIB = {"antes": [(0.225, 10), (0.4, 25), (0.6, 50), (0.85, 90)],
         "despues": [(0.225, 20), (0.4, 52), (0.6, 77), (0.85, 95)]}
RESUMEN_TITULO = "Resultado en la cifra oficial"
RESUMEN = [("F1 contando todo lo que pasa de 0,15", "54,7", "61,9"),
           ("F1 con el mejor umbral por clase", "65,0", "64,7")]
RESUMEN_PIE = "Con un buen umbral por clase, T-DEED solo ya llega a lo mismo."
AVISO = ("**Esta variante solo lee curvas:** no ve el vídeo ni a los jugadores.   "
         "**Solo ayuda en FOOTPASS:** fuera (Middlesbrough y amateur) empeora (§7.43).")
FUENTES = ("Datos: FOOTPASS val (partidos 18, 24 y 47; 6.070 eventos reales), T-DEED = SNB_tv3, etapa 2 = EJ_solo_spot "
           "(semilla 0; la 1 da casi lo mismo) · tramos elegidos como ejemplo · output/estado_juego/efecto_curvas/ · §7.41-7.43")


class Lienzo169(Lienzo):
    """Lienzo de base.py a 1600 × 900; solo cambia la cabecera del SVG (1 unidad = 0,75 pt → 1200 × 675 pt)."""

    def __init__(self) -> None:
        super().__init__(ANCHO, ALTO)

    def svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{ANCHO * 0.75:g}pt" height="{ALTO * 0.75:g}pt" viewBox="0 0 {ANCHO} {ALTO}">\n'
                + "\n".join(self.e) + "\n</svg>\n")


# ---------------------------------------------------------------------------------------------------------------------
# Piezas pequeñas
def pildora(lz: Lienzo, x, y, texto, color, tam=13) -> float:
    """Píldora maciza con texto blanco en negrita (y = borde superior). Devuelve el ancho."""
    w, h = medir(texto, tam, True) + 18, tam + 8
    lz.rect(x, y, w, h, color, rx=h / 2)
    lz.text(x + w / 2, y + h / 2 + tam * 0.36, texto, tam, "#ffffff", negrita=True, anchor="middle")
    return w


def numero(lz: Lienzo, cx, cy, n, r=12) -> None:
    lz.circulo(cx, cy, r, TINTA)
    lz.text(cx, cy + 13 * 0.36, str(n), 13, "#ffffff", negrita=True, anchor="middle")


def marca_falsa(lz: Lienzo, cx, cy, r=6.5, aro=TINTA) -> None:
    """Círculo blanco con aspa: un pico falso (sobre la raya y sin evento real de su clase). En las tiras, el aro va
    del color de la clase del pico, para que se vea de qué curva es la falsa."""
    lz.circulo(cx, cy, r, "#ffffff", aro, 1.4 if aro == TINTA else 2)
    a = r * 0.45
    lz.linea(cx - a, cy - a, cx + a, cy + a, TINTA, 1.6, cap="round")
    lz.linea(cx - a, cy + a, cx + a, cy - a, TINTA, 1.6, cap="round")


def leyenda_clases(lz: Lienzo, x_der, y_base, clases) -> None:
    """Muestras de línea + nombre, alineadas a la derecha en x_der."""
    items = [CLASES[c] for c in reversed(clases)]
    x = x_der
    for nombre, color in items:
        x -= medir(nombre, 13)
        lz.text(x, y_base, nombre, 13, TINTA)
        x -= 22
        lz.linea(x, y_base - 4.5, x + 16, y_base - 4.5, color, 3, cap="round")
        x -= 14


# ---------------------------------------------------------------------------------------------------------------------
# Un tramo: cabecera, dos tiras (antes / después) y los eventos reales debajo
COL_ROT = 86            # columna de rótulos de cada tira
GUTTER = 30             # números del eje (1, 0,15) entre la columna y la tira


def tramo(lz: Lienzo, x, y, w, t, n, h_tira, dos_lineas=False) -> float:
    """Dibuja un tramo con esquina superior izquierda en (x, y) y ancho w. Devuelve su alto."""
    cfg = TRAMO_CFG[t["id"]]
    largo = len(t["curvas"][ANTES]["pass"])
    i0, i1 = cfg["ventana"] or (0, largo - 1)
    p0 = t["paso_inicio"]
    dur = (i1 - i0) * 0.08

    # cabecera: número y rótulo; partido, minuto y duración en gris; leyenda de clases a la derecha (o debajo)
    numero(lz, x + 12, y + 12, n)
    lz.text(x + 32, y + 18, cfg["rotulo"], 17, TINTA, negrita=True)
    minuto = int((t["seg_inicio"] + i0 * 0.08) // 60)
    sub = f'partido {t["partido"].split("_")[1]} · min {minuto} · {num(dur, 0)} s'
    if dos_lineas:
        lz.text(x + 32, y + 40, sub, 13, GRIS)
        leyenda_clases(lz, x + w, y + 40, cfg["clases"])
        y_t = y + 54
    else:
        lz.text(x + 32 + medir(cfg["rotulo"], 17, True) + 10, y + 18, sub, 13, GRIS)
        leyenda_clases(lz, x + w, y + 18, cfg["clases"])
        y_t = y + 32

    xp = x + COL_ROT + GUTTER
    wp = w - COL_ROT - GUTTER - 4

    def sx(i):
        return xp + (i - i0) / (i1 - i0) * wp

    eventos = [(e["paso"] - p0, e["clase"], e["estado"][DESPUES]) for e in t["eventos_reales"]]
    for k, (modelo, etiqueta, color) in enumerate(((ANTES, "T-DEED", C_ANTES), (DESPUES, "Etapa 2", C_DESPUES))):
        yt = y_t + k * (h_tira + 8)
        alto_util = h_tira - 18           # 18 arriba para las marcas de los picos

        def sy(v):
            return yt + h_tira - v * alto_util

        dets = t["detecciones"][modelo]
        falsas = [d for d in dets if not d["acierto"] and i0 <= d["paso"] - p0 <= i1]
        # rótulos de la tira
        pildora(lz, x, yt + 8, etiqueta, color)
        lz.text(x + 2, yt + 46, "antes" if k == 0 else "después", 13, GRIS)
        txt = f'{len(falsas)} falsa' + ("" if len(falsas) == 1 else "s")
        marca_falsa(lz, x + 8, yt + 66)
        lz.text(x + 20, yt + 70.5, txt, 13, TINTA, negrita=True)
        # fondo, base, 1 y raya del 0,15
        lz.rect(xp, yt, wp, h_tira, FONDO_TIRA)
        lz.linea(xp, sy(1), xp + wp, sy(1), GRIS_LINEA, 0.8)
        lz.linea(xp, sy(0), xp + wp, sy(0), "#9aa5b1", 1)
        lz.text(xp - 6, sy(1) + 4, "1", 12, GRIS, anchor="end")
        lz.text(xp - 6, sy(0.15) + 4, "0,15", 12, RAYA, anchor="end", negrita=True)
        for pr, _, _ in eventos:
            lz.linea(sx(pr), yt, sx(pr), yt + h_tira, LINEA_EVENTO, 1.2)
        # curvas
        for c in cfg["clases"]:
            v = t["curvas"][modelo][c]
            pts = [(sx(i), sy(v[i])) for i in range(i0, i1 + 1)]
            lz.polilinea(pts, CLASES[c][1], 2.2)
        lz.discontinua(xp, sy(0.15), xp + wp, sy(0.15), RAYA, 1.4, d=7, g=5)
        # picos falsos (si dos se pisan, el segundo sube)
        ocupado: list[tuple[float, float]] = []
        for d in sorted(falsas, key=lambda d: d["paso"]):
            cx, cy = sx(d["paso"] - p0), sy(d["confianza"]) - 9
            while any(abs(cx - a) < 14 and abs(cy - b) < 14 for a, b in ocupado):
                cy -= 14
            ocupado.append((cx, cy))
            marca_falsa(lz, cx, cy, aro=CLASES[d["clase"]][1])
        # evento perdido en la etapa 2: círculo rojo en la raya y rótulo con la nota que le queda
        if k == 1:
            for pr, c, estado in eventos:
                if estado == "perdido":
                    v = max(t["curvas"][modelo][c][max(i0, pr - 6):pr + 7])
                    lz.circulo(sx(pr), sy(0.15), 7, "#ffffff", PERDIDO, 2)
                    s = f"{CLASES[c][0]} perdido: {num(v, 2)}"
                    lz.etiqueta(sx(pr), sy(0.15) - 22, s, 13, PERDIDO, cursiva=False, negrita=True, borde=PERDIDO,
                                opacidad_fondo=1)
        # notas de pico rotuladas
        for modelo_n, c, pr, dx, dy, anchor, *valor in cfg["notas"]:
            if modelo_n != modelo:
                continue
            v = t["curvas"][modelo][c][pr]
            assert not valor or abs(valor[0] - v) <= 0.006, (c, pr, v, valor)
            s = f"{CLASES[c][0]} {num(valor[0] if valor else v, 2)}"
            wv = medir(s, 13, True) + 8
            xc = sx(pr) + dx + {"start": wv / 2, "end": -wv / 2, "middle": 0}[anchor]
            lz.etiqueta(xc, sy(v) + dy, s, 13, TINTA, cursiva=False, negrita=True, opacidad_fondo=0.9)
        if k == 1 and cfg["frase_despues"]:
            lz.text(xp + 10, yt + 34, cfg["frase_despues"], 13, GRIS, cursiva=True)

    # eventos reales bajo las tiras (los rótulos no salen de la tira ni se pisan)
    yb = y_t + 2 * h_tira + 8
    lz.text(xp - 6, yb + 26, "real", 12, GRIS, anchor="end", cursiva=True)
    x_libre = xp + medir("1 s", 12) + wp / dur + 20        # la escala de 1 s ocupa el principio de la fila
    for j, (pr, c, _) in enumerate(eventos):
        cx = sx(pr)
        lz.poligono([(cx, yb + 3), (cx + 6, yb + 12), (cx - 6, yb + 12)], TINTA)
        nombre = CLASES[c][0]
        an = medir(nombre, 14, True)
        sig = sx(eventos[j + 1][0]) if j + 1 < len(eventos) else None
        if cx + an / 2 > xp + wp:
            x0 = cx + 6 - an
        elif sig is not None and sig - cx < an / 2 + medir(CLASES[eventos[j + 1][1]][0], 14, True) / 2 + 12:
            x0 = cx + 4 - an
        elif j > 0 and cx - sx(eventos[j - 1][0]) < an / 2 + medir(CLASES[eventos[j - 1][1]][0], 14, True) / 2 + 12:
            x0 = cx - 4
        else:
            x0 = cx - an / 2
        lz.text(x0, yb + 28, nombre, 14, TINTA, negrita=True)
        assert x0 > x_libre, f"el rótulo {nombre} pisa la escala"
    # escala de 1 s al principio de la fila
    u = wp / dur
    xs = xp + medir("1 s", 12) + 6
    lz.text(xp, yb + 28, "1 s", 12, GRIS)
    lz.linea(xs, yb + 24, xs + u, yb + 24, GRIS, 1.6)
    lz.linea(xs, yb + 20, xs, yb + 28, GRIS, 1.6)
    lz.linea(xs + u, yb + 20, xs + u, yb + 28, GRIS, 1.6)
    return yb + 36 - y


def num(v: float, dec: int = 1) -> str:
    s = f"{v:,.{dec}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return s


# ---------------------------------------------------------------------------------------------------------------------
# Efectos (derecha)
def ico_falsas(lz, x, y, w, h):
    """Arriba, curva gris con dientes falsos (aspas) sobre la raya; abajo, la misma limpia con solo el pico real."""
    for k, (color, picos) in enumerate(((C_ANTES, [(0.1, .55, 1), (0.32, .45, 1), (0.55, .95, 0), (0.85, .5, 1)]),
                                        (C_DESPUES, [(0.55, .85, 0)]))):
        yb = y + (k + 1) * h / 2 - 2
        hh = h / 2 - 6
        lz.linea(x, yb, x + w, yb, "#9aa5b1", 1)
        pts = [(x, yb - 1)]
        for t, a, _ in picos:
            pts += [(x + (t - 0.05) * w, yb - 1), (x + t * w, yb - a * hh), (x + (t + 0.05) * w, yb - 1)]
        pts.append((x + w, yb - 1))
        lz.discontinua(x, yb - 0.25 * hh, x + w, yb - 0.25 * hh, RAYA, 1, d=4, g=3)
        lz.polilinea(pts, color, 2)
        for t, a, falso in picos:
            if falso:
                marca_falsa(lz, x + t * w, yb - a * hh - 5, 4.5)


def ico_calibracion(lz, x, y, w, h):
    """Nota (x) frente a % de aciertos (y): la diagonal es «acierta lo que dice»."""
    lz.linea(x, y + h, x + w, y + h, "#9aa5b1", 1)
    lz.linea(x, y, x, y + h, "#9aa5b1", 1)
    lz.discontinua(x, y + h, x + w, y, "#9aa5b1", 1, d=4, g=3)
    for clave, color in (("antes", C_ANTES), ("despues", C_DESPUES)):
        pts = [(x + nota * w, y + h - pct / 100 * h) for nota, pct in CALIB[clave]]
        lz.polilinea(pts, color, 2)
        for px, py in pts:
            lz.circulo(px, py, 2.6, color)


def ico_pierde(lz, x, y, w, h):
    """El mismo pico: antes sobre la raya, después debajo."""
    yb = y + h - 2
    yr = yb - 0.4 * h
    lz.linea(x, yb, x + w, yb, "#9aa5b1", 1)
    for cx, a, color in ((x + w * 0.3, 0.75, C_ANTES), (x + w * 0.7, 0.28, C_DESPUES)):
        lz.polilinea([(cx - 14, yb - 1), (cx, yb - a * h), (cx + 14, yb - 1)], color, 2.2)
    lz.discontinua(x, yr, x + w, yr, RAYA, 1, d=4, g=3)
    lz.circulo(x + w * 0.7, yr, 5, "#ffffff", PERDIDO, 1.8)


def ico_igual(lz, x, y, w, h):
    """Dos barras iguales (antes gris, después tinta) con un «=» entre ellas."""
    bw = w * 0.3
    for k, color in enumerate((C_ANTES, C_DESPUES)):
        bx = x + k * (w - bw)
        lz.rect(bx, y + h * 0.15, bw, h * 0.85 - 2, color, rx=3)
    cx, cy = x + w / 2, y + h * 0.58
    lz.linea(cx - 7, cy - 4, cx + 7, cy - 4, TINTA, 2.4, cap="round")
    lz.linea(cx - 7, cy + 4, cx + 7, cy + 4, TINTA, 2.4, cap="round")
    lz.linea(x - 2, y + h, x + w + 2, y + h, "#9aa5b1", 1)


ICONOS = {"falsas": ico_falsas, "calibracion": ico_calibracion, "pierde": ico_pierde, "igual": ico_igual}


def efecto(lz: Lienzo, x, y, w, h, ef) -> None:
    lz.rect(x, y, w, h, "#ffffff", GRIS_LINEA, 1.2, rx=8)
    iw, ih = 92, 64
    ICONOS[ef["ico"]](lz, x + 18, y + (h - ih) / 2, iw, ih)
    tx = x + 18 + iw + 22
    y = y + (h - 92) / 2 + 2
    lz.text(tx, y + 27, ef["titulo"], 17, TINTA, negrita=True)
    # cifra: antes en gris → después en tinta
    xx = tx
    lz.text(xx, y + 56, ef["antes"], 22, C_ANTES, negrita=True)
    xx += medir(ef["antes"], 22, True) + 8
    lz.text(xx, y + 55, "→", 20, GRIS)
    xx += medir("→", 20) + 8
    lz.text(xx, y + 56, ef["despues"], 22, TINTA, negrita=True)
    xx += medir(ef["despues"], 22, True)
    if ef["sufijo"]:
        lz.text(xx + 8, y + 56, ef["sufijo"], 15, TINTA, negrita=True)
    lz.text(tx, y + 77, ef["sub"], 13, GRIS)


def resumen(lz: Lienzo, x, y, w) -> float:
    h = 116
    lz.rect(x, y, w, h, "#fdf6d6", "#b8960c", 1.2, rx=8)
    lz.text(x + 16, y + 26, RESUMEN_TITULO, 16, TINTA, negrita=True)
    for k, (lbl, a, b) in enumerate(RESUMEN):
        yb = y + 52 + k * 24
        lz.text(x + 16, yb, lbl, 13.5, TINTA)
        xd = x + w - 16
        lz.text(xd, yb, b, 17, TINTA, negrita=True, anchor="end")
        xd -= medir(b, 17, True) + 6
        lz.text(xd, yb, "→", 15, GRIS, anchor="end")
        xd -= medir("→", 15) + 6
        lz.text(xd, yb, a, 17, C_ANTES, negrita=True, anchor="end")
    lz.text(x + 16, y + h - 14, RESUMEN_PIE, 13, GRIS, cursiva=True)
    return h


# ---------------------------------------------------------------------------------------------------------------------
def comprobar(M) -> None:
    """Todas las cifras de EFECTOS, CALIB y RESUMEN tienen que coincidir con efecto_curvas.json."""
    a, b = M["medidas"][ANTES], M["medidas"][DESPUES]
    ta, tb = a["total"], b["total"]
    pct = round(100 * (tb["falsas"] / ta["falsas"] - 1))
    assert (num(ta["falsas"], 0), num(tb["falsas"], 0), f"(−{-pct} %)") == \
        (EFECTOS[0]["antes"], EFECTOS[0]["despues"], EFECTOS[0]["sufijo"])
    ca, cb = ta["calibracion"], tb["calibracion"]
    assert (num(ca["0.30-0.50"]["precision"], 0) + " %", num(cb["0.30-0.50"]["precision"], 0) + " %") == \
        (EFECTOS[1]["antes"], EFECTOS[1]["despues"])
    for clave, c in (("antes", ca), ("despues", cb)):
        assert [round(c[k]["precision"]) for k in ("0.15-0.30", "0.30-0.50", "0.50-0.70", "0.70-1.00")] == \
            [p for _, p in CALIB[clave]], clave
    assert (num(ta["eventos_con_altura_015"]) + " %", num(tb["eventos_con_altura_015"]) + " %") == \
        (EFECTOS[2]["antes"], EFECTOS[2]["despues"])
    tiro = f'de {num(a["shot"]["eventos_con_altura_015"], 0)} a {num(b["shot"]["eventos_con_altura_015"], 0)} %'
    assert tiro in EFECTOS[2]["sub"], tiro
    cam = M["cambios"][DESPUES]["total"]
    assert (num(100 * cam["acierta_antes"] / cam["n"]) + " %", num(100 * cam["acierta_despues"] / cam["n"]) + " %") == \
        (EFECTOS[3]["antes"], EFECTOS[3]["despues"])
    assert f'arregla {cam["fallo_a_acierto"]} eventos y estropea {cam["acierto_a_fallo"]}' == EFECTOS[3]["sub"]
    assert (num(ta["f1_015"]), num(tb["f1_015"])) == RESUMEN[0][1:]
    assert (num(ta["f1_mejor"]), num(tb["f1_mejor"])) == RESUMEN[1][1:]
    assert num(ta["n_gt"], 0) + " eventos reales" in FUENTES


def dibujar(D) -> Lienzo169:
    lz = Lienzo169()
    lz.text(MX, 40, "Qué le hace la etapa 2 a las curvas", 26, TINTA, negrita=True)
    lz.texto_rico(MX, 66, "T-DEED dibuja una curva por acción; la etapa 2 (estado del juego, solo con las curvas) la "
                  "**reescribe** mirando 30 s de curvas a la vez. Al final cuenta lo que pasa de **0,15**.", 15, GRIS, color_negrita=TINTA)

    # de abajo arriba: fuentes, franja roja y, encima, el contenido hasta y_fin
    alto_aviso = 44
    ya = ALTO - 30 - alto_aviso
    y_fin = ya - 18
    x_izq, w_izq = MX, 1010
    x_der = x_izq + w_izq + 34
    w_der = ANCHO - MX - x_der
    t = {tr["id"]: tr for tr in D["tramos"]}
    y = 92
    # alto de un tramo = cabecera (32 o 54) + 2 tiras + 8 + 36 de eventos; el sobrante se reparte entre las tiras
    h1, sep_tramos = 122, 26
    h2 = (y_fin - y - (76 + 2 * h1) - sep_tramos - 98) / 2
    a1 = tramo(lz, x_izq, y, w_izq, t["limpieza"], 1, h1)
    y2 = y + a1 + sep_tramos
    w2 = (w_izq - 34) / 2
    tramo(lz, x_izq, y2, w2, t["cambio_de_clase"], 2, h2, dos_lineas=True)
    a3 = tramo(lz, x_izq + w2 + 34, y2, w2, t["dano"], 3, h2, dos_lineas=True)
    assert abs(y2 + a3 - y_fin) < 1, (y2 + a3, y_fin)
    lz.linea(x_izq + w2 + 17, y2 + 4, x_izq + w2 + 17, y_fin - 6, GRIS_LINEA, 1)

    # derecha: efectos medidos, del mismo alto que la columna izquierda
    lz.text(x_der, y + 18, "En los 3 partidos de val", 17, TINTA, negrita=True)
    lz.text(x_der + medir("En los 3 partidos de val", 17, True) + 10, y + 18, "antes → después", 13, GRIS)
    alto_res, sep = 116, 14
    ye = y + 32
    he = (y_fin - ye - alto_res - 4 * sep) / 4
    for k, ef in enumerate(EFECTOS):
        efecto(lz, x_der, ye + k * (he + sep), w_der, he, ef)
    resumen(lz, x_der, y_fin - alto_res, w_der)

    # abajo: lo que no hace
    lz.rect(MX, ya, ANCHO - 2 * MX, alto_aviso, "#fdecea", "#c0392b", 1.2, rx=8)
    lz.triangulo_aviso(MX + 14, ya + 10, 24)
    lz.texto_rico(MX + 50, ya + 28, AVISO, 15, "#5e1a12")
    lz.text(MX, ALTO - 14, FUENTES, 12, GRIS)
    return lz


def comprobar_lienzo(lz: Lienzo169) -> None:
    svg = lz.svg()
    tams = [float(t) for t in re.findall(r'font-size="([\d.]+)"', svg)]
    assert min(tams) >= 12, f"texto de {min(tams)} < 12"
    assert medir(FUENTES, 12) <= ANCHO - 2 * MX, "la línea de fuentes no cabe"


def guardar(lz: Lienzo169, carpeta: Path) -> tuple[Path, Path, Path]:
    carpeta.mkdir(parents=True, exist_ok=True)
    svg, png, pdf = (carpeta / f"{NOMBRE}.{ext}" for ext in ("svg", "png", "pdf"))
    svg.write_text(lz.svg(), encoding="utf-8")
    doc = fitz.open("pdf", fitz.open(str(svg)).convert_to_pdf())
    pag = doc[0]
    z = PNG_ANCHO / pag.rect.width
    pag.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False).save(str(png))
    doc.set_metadata({"title": "Qué le hace la etapa 2 a las curvas", "author": "Sports-Classification"})
    doc.save(str(pdf), deflate=True)
    return svg, png, pdf


def main() -> None:
    ap = argparse.ArgumentParser(description="Diapositiva: efecto de la etapa 2 en las curvas (SVG + PNG + PDF).")
    ap.add_argument("--salida", type=Path, default=CARPETA, help="carpeta de salida (por defecto, pave_esquema/)")
    args = ap.parse_args()
    D = json.loads(TRAMOS.read_text(encoding="utf-8"))
    comprobar(json.loads(MEDIDAS.read_text(encoding="utf-8")))
    lz = dibujar(D)
    comprobar_lienzo(lz)
    for r in guardar(lz, args.salida):
        print(r)


if __name__ == "__main__":
    main()
