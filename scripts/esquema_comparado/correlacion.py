#!/usr/bin/env python3
"""Correspondencia entre la v1 de los esquemas de PAVE (dos láminas A3 del 18-12) y la diapositiva 16:9.

Responde a «¿el esquema anterior era correcto? Lo veo muy diferente». Es la misma cadena; cambian el zoom (la v1 dibuja
el interior de cada pieza y la diapositiva, solo qué hace) y la orientación (la v1 es una lámina por modelo, de
izquierda a derecha; la diapositiva pone los dos juntos, de arriba abajo, y cada columna de la v1 es una fila suya).
Los fallos de la v1 son de detalle, salvo el 66,7 frente a 60,9, que la fuga de la etiqueta dejó superado.

Qué dibuja (1600 × 900 unidades, 16:9):
  · en la cabecera, el título y, a su derecha, la respuesta corta a la pregunta («¿Era correcta la v1? En lo esencial,
    sí…»);
  · arriba, las miniaturas de las dos láminas v1 con cada columna enmarcada y numerada 1-5 (los números 1-4, en una tira
    encima de su columna, para no tapar nada; la columna 4 se parte: sus cajas de arriba son la 4 y la caja amarilla
    «Salida», la 5, numerada a su derecha; lo de abajo, sombreado, no pasa a la diapositiva), una flecha «girar y quitar
    el detalle» y la diapositiva con sus filas numeradas igual;
  · debajo, la tabla de correspondencia: por fila, las cajas de cada lámina (chips con el título acortado y, si ayuda,
    el dibujo de la diapositiva que las resume), lo que dice la diapositiva (PAVE · = o ≠ · NOSOTROS) y, en rojo, los
    fallos comprobados de la v1 (seis como mucho);
  · al final, la franja roja con el fallo que cambia la conclusión y la línea gris con lo que no pasa a la diapositiva.

Lee sin tocarlos: v1/1_pave.svg y v1/2_nuestro.svg (los escribe scripts/esquema_pave.py; de ahí salen las cajas y sus
coordenadas) y la diapositiva (diapositiva_pave_vs_nosotros.svg y su script, scripts/esquema_pave_diapositiva.py, del que
toma la rejilla de filas y las frases tal cual). Antes de dibujar comprueba que cada caja de las dos láminas sale una
sola vez, en su fila de la tabla o en la línea «no pasan», y que las frases siguen en el SVG de la diapositiva. Cifras
de los fallos: HECHOS.md (en esta carpeta), §7.41-7.44 de docs/comparativa_benchmark/ y el informe de PAVE.

Uso (en el host, con PyMuPDF en el PYTHONPATH; reutiliza base.py sin tocarlo):
    PYTHONPATH=<carpeta con pymupdf> python3 scripts/esquema_comparado/correlacion.py [--salida CARPETA]
Salida en docs/estado_del_arte/pave_esquema/: correlacion_v1_diapositiva.svg (1600 × 900), .png (3840 × 2160) y .pdf.
"""
from __future__ import annotations

import argparse
import base64
import html
import importlib.util
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import CESPED, PIEL, Lienzo, aclarar, fitz, medir, oscurecer  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
CARPETA = RAIZ / "docs/estado_del_arte/pave_esquema"
LAMINAS = {"pave": CARPETA / "v1/1_pave.svg", "nos": CARPETA / "v1/2_nuestro.svg"}
DIAPO_SVG = CARPETA / "diapositiva_pave_vs_nosotros.svg"
DIAPO_PY = RAIZ / "scripts/esquema_pave_diapositiva.py"
NOMBRE = "correlacion_v1_diapositiva"
ANCHO, ALTO, PNG_ANCHO = 1600, 900, 3840
MX = 20                                    # margen lateral

# Paleta de la diapositiva (misma que scripts/esquema_pave_diapositiva.py)
NAR, NAR_PILDORA, NAR_BG, NAR_BORDE, NAR_PISTA = "#d7822a", "#b5621a", "#fff4e8", "#e3a868", "#f5d9b9"
VER, VER_BG, VER_BORDE, VER_AREA = "#2e7d4f", "#eef7f1", "#7fb894", "#cfe8d9"
IGU, IGU_BG, DIS = "#4f6484", "#d6dfeb", "#8e44ad"
TXT, GRIS, OSCURO, AMARILLO = "#1c2a3a", "#56616e", "#2b3440", "#ffd84d"
ROJO_J, AZUL_J = "#d64541", "#2f6fb5"      # camisetas
ROJO = "#c0392b"                           # fallos de la v1
NAR_TXT, VER_TXT = oscurecer(NAR, 0.38), oscurecer(VER, 0.18)
DET_BG, DET_BORDE, DET_TXT = "#f1f3f5", "#c3c9d0", "#6d7784"   # chips de detalle (entrenamiento, receta)

# ---------------------------------------------------------------------------------------------------------------------
# Contenido: qué caja de la v1 cae en cada fila de la diapositiva.
# `caja` = primera línea del título de la caja en el SVG de la v1 (clave exacta para la comprobación);
# `texto` = el chip (≤ 5 palabras); `icono` = dibujo de la diapositiva que la resume; `gris` = detalle que la
# diapositiva no dibuja; `fallo` = etiqueta roja con un fallo comprobado de la v1 (ids de la revisión entre corchetes).
# Algunos chips van más cortos que el título («Transformer por tracklet», «384 pasos = 30,7 s», «Entrenamiento») para
# que cada lado de las filas 2 y 3 quepa en dos líneas: ese alto se lo llevan las miniaturas.


def C(texto, caja, icono=None, gris=False, tachado=False, fallo=None) -> dict:
    return dict(texto=texto, caja=caja, icono=icono, gris=gris, tachado=tachado, fallo=fallo)


FILAS_V1 = {
    1: dict(pave=[C("Vídeo broadcast", "Vídeo broadcast", "tv"),
                  C("Datos tácticos certificados", "Datos tácticos certificados", "lista")],
            nos=[C("Vídeo de TV", "Vídeo de TV", "tv"),
                 C("Posiciones de los 22", "Posiciones de los 22", "lista",
                   fallo="no es un techo: tiene fuga")]),                                # [X1, N2]
    2: dict(pave=[C("X3D-L (CNN 3D)", "X3D-L (CNN 3D)"),
                  C("RoI-Align por jugador", "RoI-Align por jugador y fotograma", "recortes"),
                  C("Transformer por tracklet", "Transformer temporal por tracklet"),
                  C("Entrenamiento del TAAD", "Entrenamiento del TAAD", gris=True),
                  C("Salida: logits TAAD", "Salida: logits TAAD congelados", "barras")],
            # P8/E9 («PAVE: 2 s de un jugador recortado») no va en rojo aunque esté comprobado: la diapositiva hace la
            # misma simplificación («mira a cada jugador por separado», con recortes) y la etiqueta haría dudar de ella.
            nos=[C("Clip de 8 s → RegNetY", "Clip de 100 fotogramas a paso 2 (8", "tira"),
                 C("Codificador-decodificador SGP", "Codificador-decodificador temporal"),
                 C("Cabezas", "Cabezas"),
                 C("Receta de SNB_tv3", "Receta de SNB_tv3", gris=True,
                   fallo="1 GPU, no 2; sin mixup"),                                      # [X4, N4]
                 C("Salida: caché SNB_tv3", "Salida: caché <vídeo>.tdeed.SNB_tv3.npz", "curva")]),
    3: dict(pave=[C("750 fotogramas = 30 s", "Entrada por fotograma (ventana de 750 fotogramas = 30 s)", "crono"),
                  C("Atención por jugador", "Atención por jugador, orden espacial-primero", "campo"),
                  C("Codificador-decodificador (baseline DST)", "Transformer codificador-decodificador (baseline DST)"),
                  C("Entrenamiento e inferencia", "Entrenamiento e inferencia del DST", gris=True)],
            nos=[C("384 pasos = 30,7 s", "Entrada por paso (ventana W = 384 pasos = 30,7 s)", "crono"),
                 C("Rama de posiciones", "Rama de posiciones: atención entre los 22 + token", "campo"),
                 C("Rama del spotter", "Rama del spotter"),
                 C("Fusión y transformer temporal", "Fusión y transformer temporal",
                   fallo="1,96 M parámetros, no 2,6"),                                   # [X3, N3]
                 C("Entrenamiento", "Entrenamiento (entrenar.py)", gris=True)]),
    4: dict(pave=[C("4 DST, misma atención", "4 DST con la misma atención", "modelos4",
                    fallo="el modelo D va en paralelo"),                                 # [P2, E7]
                  C("Weighted Event Fusion", "Weighted Event Fusion", "urna")],
            nos=[C("4 DST + Weighted Event Fusion", "4 DST + Weighted Event Fusion", "modelo1", tachado=True),
                 C("Inferencia por ventanas", "Inferencia por ventanas"),
                 C("Arnés oficial", "Arnés oficial (el mismo que mide a")]),
    5: dict(pave=[C("Salida: con equipo y dorsal", "Salida", "tabla_quien",
                    fallo="ensemble: +4 puntos, no «reduce varianza»")],                  # [P4, E2]
            nos=[C("Salida: paso, clase, puntuación", "Salida", "tabla_sin",
                   fallo="66,7 → 63,0 sin fuga")]),                                      # [X1, N1, N2]
}
# Cajas que no pasan a la diapositiva (los recuadros de abajo de cada lámina, sombreados en la miniatura).
NO_PASAN = {"pave": ["Progresión publicada (Macro-F1 val · challenge)", "Métrica y protocolo de PCBAS 2026",
                     "Figura 1 del informe de PAVE (su único esquema): codificador del DST con atención "
                     "espacial-primero"],
            "nos": ["Correspondencia pieza a pieza (PAVE → nosotros)",
                    "Resultados §7.41 (FOOTPASS val, Macro-F1@0,15, ±12 fotogramas, solo clase)",
                    "Salvedades y siguientes pasos"]}

TITULO = "La v1 y la diapositiva cuentan la misma cadena: cambian el zoom y la orientación"
# Respuesta directa a «¿era correcta la v1?», a la derecha del título: dos líneas de tramos (texto, color, negrita)
RESPUESTA = ([("¿Era correcta la v1? ", GRIS, False), ("En lo esencial, sí:", TXT, True),
              (" sus fallos son de detalle (", GRIS, False), ("en rojo", ROJO, True), ("),", GRIS, False)],
             [("salvo el ", GRIS, False), ("66,7 frente al 60,9 de PAVE", ROJO, True),
              (", que la fuga invalida (franja de abajo).", GRIS, False)])
T_RESPUESTA = 14
PIE_V1 = "v1: una lámina por modelo · izquierda → derecha · todo el detalle"
PIE_DIAPO = "diapositiva: los dos juntos · arriba → abajo · una idea por pieza"
FRANJA = ("**Lo que sí cambia la conclusión: el 66,7 frente al 60,9 de PAVE.**\n"
          "Es otra prueba (a PAVE se le exige además equipo y dorsal) y, sobre todo, unos 3,7 puntos eran fuga de la "
          "etiqueta: sin ella, **63,0**. Además, la etapa 2 no funciona fuera de FOOTPASS (vía cerrada el 19-12).")
NO_PASAN_TXT = ("No pasan a la diapositiva (están en las láminas A3 v2): entrenamiento y receta (en gris), resultados "
                "(progresión publicada y §7.41), métrica y protocolo, salvedades, correspondencia pieza a pieza y figura "
                "del informe.")


# ---------------------------------------------------------------------------------------------------------------------
# Lectura de las fuentes (solo lectura)
def modulo_diapositiva():
    """Carga scripts/esquema_pave_diapositiva.py como módulo (sin ejecutar su main) para leer FILAS y la rejilla."""
    spec = importlib.util.spec_from_file_location("esquema_pave_diapositiva", DIAPO_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cajas_v1(ruta: Path) -> list[dict]:
    """Cajas de una lámina v1 leídas de su SVG: rectángulo de más de 150 × 40 bajo la banda del título seguido de su
    primera línea de título en negrita. Devuelve [{x, y, w, h, fill, titulo}] en unidades de la lámina (1680 × 1188)."""
    cajas, abierta = [], None
    for etiqueta, attrs, contenido in re.findall(r"<(rect|text)([^>]*)>([^<]*)", ruta.read_text(encoding="utf-8")):
        a = dict(re.findall(r'([\w:-]+)="([^"]*)"', attrs))
        if etiqueta == "rect":
            w, h, y = float(a.get("width", 0)), float(a.get("height", 0)), float(a.get("y", 0))
            abierta = dict(x=float(a.get("x", 0)), y=y, w=w, h=h, fill=a.get("fill", "")) \
                if w > 150 and h > 40 and y > 90 else None
        elif abierta is not None and a.get("font-weight") == "bold":
            abierta["titulo"] = html.unescape(contenido).strip()
            cajas.append(abierta)
            abierta = None
    return cajas


X_COLUMNAS = (28, 359, 777, 1301)          # columnas de la v1 (XA, XB, XC, XD de scripts/esquema_pave.py)


def fila_de(caja: dict) -> int:
    """Fila de la diapositiva a la que va una caja de la v1: su columna (1-4); la amarilla de la columna 4 es la 5;
    0 = recuadros de abajo (no pasan)."""
    if caja["y"] > 850:
        return 0
    col = min(range(4), key=lambda i: abs(caja["x"] - X_COLUMNAS[i])) + 1
    return 5 if col == 4 and caja["fill"] == "#fdf6d6" else col


def comprobar_cajas(cajas: dict[str, list[dict]]) -> list[str]:
    """Cada caja de las dos láminas sale una sola vez: en el chip de su fila o en NO_PASAN. Devuelve el resumen."""
    resumen = []
    for lado, lista in cajas.items():
        usadas = {(n, c["caja"]) for n, f in FILAS_V1.items() for c in f[lado]}
        assert len(usadas) == sum(len(f[lado]) for f in FILAS_V1.values()), f"{lado}: chip repetido"
        vistas = set()
        for caja in lista:
            n, t = fila_de(caja), caja["titulo"]
            assert (n, t) not in vistas, f"{lado}: caja duplicada en la lámina: {t}"
            vistas.add((n, t))
            if n == 0:
                assert t in NO_PASAN[lado], f"{lado}: caja de abajo sin destino: {t}"
            else:
                assert (n, t) in usadas, f"{lado}: la caja «{t}» (fila {n}) no está en la tabla"
            resumen.append(f"{lado} fila {n or 'no pasa'}: {t}")
        sobran = usadas - vistas
        assert not sobran, f"{lado}: chips sin caja en la lámina: {sobran}"
        assert set(NO_PASAN[lado]) == {t for n, t in vistas if n == 0}, f"{lado}: NO_PASAN no cuadra"
    return resumen


def comprobar_frases(filas_diapo) -> None:
    """Las frases que se citan siguen en el SVG de la diapositiva (por si su script cambió después de generarlo)."""
    svg = DIAPO_SVG.read_text(encoding="utf-8")
    for f in filas_diapo:
        textos = [f["nombre"], f["etapa"], *f["pave"][0].split("|"), *f["nos"][0].split("|"), f["pave"][1],
                  f["nos"][1], f.get("etiqueta_nos")]
        for t in filter(None, textos):
            assert f">{html.escape(t, quote=False)}<" in svg, f"la diapositiva ya no dice «{t}»"


def rasterizar(ruta: Path, ancho_px: int) -> tuple[str, int, int]:
    """SVG → PNG en base64 a `ancho_px` de ancho (con PyMuPDF). Devuelve (base64, ancho, alto)."""
    pdf = fitz.open("pdf", fitz.open(str(ruta)).convert_to_pdf())
    pag = pdf[0]
    z = ancho_px / pag.rect.width
    pix = pag.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False)
    return base64.b64encode(pix.tobytes("png")).decode(), pix.width, pix.height


# ---------------------------------------------------------------------------------------------------------------------
# Lienzo 16:9
class Lienzo169(Lienzo):
    """Lienzo de base.py a 1600 × 900; solo cambia la cabecera del SVG (1 unidad = 0,75 pt → 1200 × 675 pt)."""

    def __init__(self) -> None:
        super().__init__(ANCHO, ALTO)

    def svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{ANCHO * 0.75:g}pt" height="{ALTO * 0.75:g}pt" viewBox="0 0 {ANCHO} {ALTO}">\n'
                + "\n".join(self.e) + "\n</svg>\n")

    def imagen(self, x, y, w, h, b64: str) -> None:
        self.e.append(f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                      f'preserveAspectRatio="none" xlink:href="data:image/png;base64,{b64}"/>')


def numero(lz: Lienzo, cx, cy, n, r=11.5, tam=13) -> None:
    """Círculo oscuro numerado con anillo blanco (texto de 12-13, nunca por debajo del mínimo de 12)."""
    lz.circulo(cx, cy, r + 2, "#ffffff")
    lz.circulo(cx, cy, r, TXT)
    lz.text(cx, cy + tam * 0.36, str(n), tam, "#ffffff", negrita=True, anchor="middle")


def pildora(lz: Lienzo, x, y, texto, color, tam=13) -> float:
    """Píldora maciza con texto blanco en negrita (y = borde superior). Devuelve el ancho."""
    w, h = medir(texto, tam, True) + 22, tam + 9
    lz.rect(x, y, w, h, color, rx=h / 2)
    lz.text(x + w / 2, y + h / 2 + tam * 0.36, texto, tam, "#ffffff", negrita=True, anchor="middle")
    return w


# ---------------------------------------------------------------------------------------------------------------------
# Dibujos de la diapositiva en pequeño (tesela de ICO_W × ICO_H, esquina superior izquierda en x, y)
ICO_W, ICO_H = 30, 18


def ico_tv(lz, x, y):
    lz.rect(x + 5, y + 2, 20, 12, OSCURO, rx=1.4)
    lz.rect(x + 6.3, y + 3.3, 17.4, 9.4, CESPED)
    for dx, dy, col in ((4.5, 6.5, ROJO_J), (8.5, 4.8, AZUL_J), (12.5, 7.4, ROJO_J), (15.3, 5.2, AZUL_J)):
        lz.circulo(x + 6.3 + dx, y + 3.3 + dy - 1.5, 0.95, col)
    lz.rect(x + 14, y + 14, 2, 1.8, OSCURO)
    lz.rect(x + 10.5, y + 15.6, 9, 1.4, OSCURO, rx=0.7)


def ico_lista(lz, x, y):
    lz.rect(x + 9, y + 1.5, 12, 15, "#ffffff", GRIS, 0.8, rx=1.5)
    for i, col in enumerate((ROJO_J, AZUL_J, ROJO_J)):
        yy = y + 4 + i * 4
        lz.rect(x + 10.8, yy, 2.8, 2.8, col, rx=0.5)
        lz.linea(x + 15, yy + 1.4, x + 19.2, yy + 1.4, "#b8c1cc", 1.2, cap="round")


def ico_recortes(lz, x, y):
    """Dos recortes de jugador con marco naranja (la etapa 1 de PAVE en la diapositiva)."""
    for dx, col in ((5.5, ROJO_J), (16, AZUL_J)):
        x0 = x + dx
        lz.rect(x0, y + 1.5, 9, 15, CESPED, NAR, 1.1, rx=1)
        lz.circulo(x0 + 4.5, y + 5, 1.5, PIEL)
        lz.rect(x0 + 3, y + 6.7, 3, 4.6, col, rx=0.5)
        lz.linea(x0 + 3.6, y + 11.2, x0 + 3, y + 14.6, OSCURO, 0.9)
        lz.linea(x0 + 5.4, y + 11.2, x0 + 6, y + 14.6, OSCURO, 0.9)


def ico_barras(lz, x, y):
    """Barritas naranjas (lo que sale bajo cada jugador en la diapositiva)."""
    for i, p in enumerate((0.85, 0.3, 0.6)):
        yy = y + 3 + i * 4.6
        lz.rect(x + 4, yy, 22, 3.2, NAR_PISTA, rx=1.6)
        lz.rect(x + 4, yy, 22 * p, 3.2, NAR, rx=1.6)


def ico_tira(lz, x, y):
    """Tira de película: fotogramas enteros (la etapa 1 nuestra en la diapositiva)."""
    lz.rect(x + 2, y + 2.5, 26, 13, OSCURO, rx=1)
    for i in range(3):
        lz.rect(x + 3.6 + i * 8.4, y + 5.2, 6.8, 7.6, CESPED)
    for k in range(8):
        for yy in (y + 3.2, y + 13.6):
            lz.rect(x + 3.3 + k * 3.2, yy, 1.5, 1.1, "#ffffff")


def ico_curva(lz, x, y):
    """Curva verde con dos picos (la salida de T-DEED en la diapositiva)."""
    b = y + 15.5
    pts = [(x + 3, b - 1), (x + 6.5, b - 1.4), (x + 10, b - 10), (x + 13.5, b - 1.8), (x + 18, b - 1.4),
           (x + 21, b - 6), (x + 24, b - 1.4), (x + 27, b - 1)]
    lz.poligono(pts + [(x + 27, b), (x + 3, b)], VER_AREA)
    lz.polilinea(pts, VER, 1.3)
    lz.linea(x + 3, b, x + 27.5, b, VER, 1)
    lz.circulo(x + 10, b - 10, 1.3, VER)
    lz.circulo(x + 21, b - 6, 1.3, VER)


def ico_crono(lz, x, y):
    """Cronómetro de 30 s."""
    cx, cy, r = x + 15, y + 10.2, 6.6
    lz.rect(cx - 1.7, y + 1, 3.4, 2.2, OSCURO, rx=0.6)
    lz.circulo(cx, cy, r, "#ffffff", OSCURO, 1.5)
    rr = r - 1.7
    lz.path(f"M{cx},{cy} L{cx},{cy - rr} A{rr},{rr} 0 0 1 {cx},{cy + rr} Z", "#c9d4e4", "none")
    lz.linea(cx, cy, cx, cy + rr - 0.4, OSCURO, 1.2)
    lz.circulo(cx, cy, 0.9, OSCURO)


def ico_campo(lz, x, y):
    """Campo visto desde arriba con las líneas de atención (la etapa 2 en la diapositiva)."""
    lz.rect(x + 2.5, y + 2, 25, 14, CESPED, "#ffffff", 0.7)
    lz.linea(x + 15, y + 2, x + 15, y + 16, "#ffffff", 0.7)
    foco = (x + 15.5, y + 9)
    otros = [(x + 7, y + 6, ROJO_J), (x + 9.5, y + 12.5, ROJO_J), (x + 20, y + 5, AZUL_J), (x + 22, y + 12, AZUL_J),
             (x + 12, y + 4.6, AZUL_J), (x + 24.5, y + 8, ROJO_J)]
    for px, py, _ in otros[:4]:
        lz.linea(*foco, px, py, AMARILLO, 1.0)
    for px, py, col in otros:
        lz.circulo(px, py, 1.25, col, "#ffffff", 0.4)
    lz.circulo(*foco, 1.4, ROJO_J, AMARILLO, 0.7)


def _modelo(lz, cx, cy, s, color):
    """Tesela de modelo con una red 3-2-3, como el icono de la diapositiva."""
    lz.rect(cx - s / 2, cy - s / 2, s, s, "#ffffff", color, max(0.9, s * 0.07), rx=s * 0.22)
    capas = [(-0.27, (-0.24, 0.0, 0.24)), (0.0, (-0.13, 0.13)), (0.27, (-0.24, 0.0, 0.24))]
    nodos = [[(cx + dx * s, cy + dy * s) for dy in dys] for dx, dys in capas]
    for a, b in zip(nodos, nodos[1:]):
        for p in a:
            for q in b:
                lz.linea(*p, *q, color, max(0.4, s * 0.035))
    for capa in nodos:
        for p in capa:
            lz.circulo(*p, s * 0.08, color)


def ico_modelos4(lz, x, y):
    for i in range(4):
        _modelo(lz, x + 4.6 + i * 6.95, y + 9, 6.2, NAR)


def ico_modelo1(lz, x, y):
    _modelo(lz, x + 15, y + 9, 15, VER)


def ico_urna(lz, x, y):
    """Urna con una papeleta marcada (la votación de PAVE)."""
    lz.rect(x + 12, y + 1.2, 6.4, 7.4, "#ffffff", OSCURO, 0.7, rx=0.6)
    lz.polilinea([(x + 13.4, y + 4.8), (x + 14.8, y + 6.3), (x + 17, y + 3)], NAR, 1.1)
    lz.poligono([(x + 6.5, y + 10.6), (x + 23.5, y + 10.6), (x + 21.8, y + 8.6), (x + 8.2, y + 8.6)], NAR_BG, NAR, 0.9)
    lz.rect(x + 10.4, y + 8.9, 9.6, 1.4, OSCURO, rx=0.7)
    lz.rect(x + 6.5, y + 10.6, 17, 6.4, NAR_PISTA, NAR, 1.0, rx=1)


def _tabla(lz, x, y, quien: bool):
    lz.rect(x + 3, y + 1.5, 24, 15, "#ffffff", "#aab4c0", 0.8, rx=2)
    lz.linea(x + 4.5, y + 5, x + 25.5, y + 5, "#d5dbe3", 0.8)
    for i, col in enumerate((ROJO_J, AZUL_J, ROJO_J)):
        yy = y + 7.4 + i * 3.4
        lz.circulo(x + 6, yy, 0.9, GRIS)
        lz.linea(x + 8, yy, x + 17, yy, "#8f9aa7", 1.1, cap="round")
        if quien:
            lz.rect(x + 20.5, yy - 1.3, 3.2, 2.6, col, rx=0.4)
        else:
            lz.rect(x + 20.5, yy - 1.3, 3.2, 2.6, "#f1f1f1", "#a9a9a9", 0.5, rx=0.4)


ICONOS = {"tv": ico_tv, "lista": ico_lista, "recortes": ico_recortes, "barras": ico_barras, "tira": ico_tira,
          "curva": ico_curva, "crono": ico_crono, "campo": ico_campo, "modelos4": ico_modelos4,
          "modelo1": ico_modelo1, "urna": ico_urna,
          "tabla_quien": lambda lz, x, y: _tabla(lz, x, y, True), "tabla_sin": lambda lz, x, y: _tabla(lz, x, y, False)}


def tesela(lz, x, y, icono) -> None:
    lz.rect(x, y, ICO_W, ICO_H, "#ffffff", "#c5cdd6", 0.8, rx=3)
    ICONOS[icono](lz, x, y)


# ---------------------------------------------------------------------------------------------------------------------
# Chips de la tabla
CH, CH_TAM, HUECO_H, HUECO_V = 24, 12.5, 6, 7
FALLO_TAM, FALLO_H = 12, 20


def ancho_chip(c) -> float:
    return medir(c["texto"], CH_TAM) + (53 if c["icono"] else 22)


def ancho_fallo(texto) -> float:
    return medir(texto, FALLO_TAM, True) + 18


def ancho_total(c) -> float:
    return ancho_chip(c) + (4 + ancho_fallo(c["fallo"]) if c["fallo"] else 0)


def colocar(chips, ancho) -> list[list[dict]]:
    """Reparte los chips en líneas (en su orden de la lámina) sin pasar de `ancho`."""
    lineas, actual, w = [], [], 0.0
    for c in chips:
        a = ancho_total(c)
        if actual and w + HUECO_H + a > ancho:
            lineas.append(actual)
            actual, w = [], 0.0
        w += (HUECO_H if actual else 0) + a
        actual.append(c)
    return lineas + ([actual] if actual else [])


def alto_chips(lineas) -> float:
    return len(lineas) * CH + (len(lineas) - 1) * HUECO_V


def chip(lz: Lienzo, x, y, c, lado) -> float:
    """Píldora con el título acortado de la caja y, a la derecha, el dibujo de la diapositiva que la resume."""
    if c["gris"]:
        fondo, borde, color = DET_BG, DET_BORDE, DET_TXT
    elif lado == "pave":
        fondo, borde, color = NAR_BG, NAR_BORDE, NAR_TXT
    else:
        fondo, borde, color = VER_BG, VER_BORDE, VER_TXT
    w = ancho_chip(c)
    lz.rect(x, y, w, CH, fondo, borde, 1.1, rx=CH / 2)
    tw = medir(c["texto"], CH_TAM)
    lz.text(x + 11, y + CH / 2 + CH_TAM * 0.36, c["texto"], CH_TAM, color)
    if c["tachado"]:                     # como en la v1: la caja está tachada en rojo («no usado»)
        lz.linea(x + 9, y + CH / 2 + 0.5, x + 13 + tw, y + CH / 2 + 0.5, ROJO, 1.5)
    if c["icono"]:
        tesela(lz, x + w - ICO_W - 7, y + (CH - ICO_H) / 2, c["icono"])
    return w


def fallo(lz: Lienzo, x, y, texto) -> float:
    """Etiqueta roja con un fallo comprobado de la v1, pegada al chip (punta hacia la izquierda)."""
    w = ancho_fallo(texto)
    yc = y + CH / 2
    lz.poligono([(x, yc), (x + 6, yc - 5), (x + 6, yc + 5)], ROJO)
    lz.rect(x + 5, yc - FALLO_H / 2, w - 5, FALLO_H, ROJO, rx=4)
    lz.text(x + 5 + (w - 5) / 2, yc + FALLO_TAM * 0.36, texto, FALLO_TAM, "#ffffff", negrita=True, anchor="middle")
    return w


def dibujar_chips(lz, x, y, lineas, lado) -> None:
    for i, linea in enumerate(lineas):
        cx, cy = x, y + i * (CH + HUECO_V)
        for c in linea:
            w = chip(lz, cx, cy, c, lado)
            if c["fallo"]:
                w += 4 + fallo(lz, cx + w + 4, cy, c["fallo"])
            cx += w + HUECO_H


# ---------------------------------------------------------------------------------------------------------------------
# Miniaturas con sus marcas
TIRA = 22                                  # tira encima de cada lámina con los números de columna 1-4


def miniatura_lamina(lz: Lienzo169, ruta: Path, cajas: list[dict], x, y, w) -> float:
    """Lámina v1 en pequeño con cada columna enmarcada y numerada; lo de abajo, sombreado («no pasa»). → alto.
    Los números 1-4 van en la tira de encima (y - TIRA … y), centrados sobre su columna; el 5, a la derecha del título
    «Salida», que es el único hueco libre junto a esa caja."""
    b64, pw, ph = rasterizar(ruta, 1100)
    h = w * ph / pw
    s = w / 1680
    lz.imagen(x, y, w, h, b64)
    lz.rect(x, y, w, h, "none", "#b3bdc9", 1)
    P = 7                                                  # holgura del marco, en unidades de la lámina
    abajo = [c for c in cajas if fila_de(c) == 0]
    x0, y0 = min(c["x"] for c in abajo) - P, min(c["y"] for c in abajo) - P
    x1, y1 = max(c["x"] + c["w"] for c in abajo) + P, max(c["y"] + c["h"] for c in abajo) + P
    lz.rect(x + x0 * s, y + y0 * s, (x1 - x0) * s, (y1 - y0) * s, "#5f6b78", rx=3, opacidad=0.42)
    t = "no pasa a la diapositiva"
    tw = medir(t, 12, True) + 16
    lz.rect(x + (x0 + x1) / 2 * s - tw / 2, y + (y0 + y1) / 2 * s - 10, tw, 20, "#ffffff", "#8b95a1", 0.8, rx=10)
    lz.text(x + (x0 + x1) / 2 * s, y + (y0 + y1) / 2 * s + 4.3, t, 12, "#4a5562", negrita=True, anchor="middle")
    for n in range(1, 6):
        cs = [c for c in cajas if fila_de(c) == n]
        x0 = min(c["x"] for c in cs) - P
        y0 = (96 if n <= 4 else min(c["y"] for c in cs)) - P      # 96 = barra de título de la columna
        x1, y1 = max(c["x"] + c["w"] for c in cs) + P, max(c["y"] + c["h"] for c in cs) + P
        lz.rect(x + x0 * s, y + y0 * s, (x1 - x0) * s, (y1 - y0) * s, "none", TXT, 1.7, rx=4)
        # dentro de la lámina, cualquier sitio tapaba algo: el título de la columna («SIN ENSEMBLE» perdía el «SIN»),
        # el de la primera caja o el de la lámina; y en el hueco entre columnas no se sabía de cuál era
        if n <= 4:
            numero(lz, x + (x0 + x1) / 2 * s, y - TIRA / 2, n, r=9.5, tam=12.5)
        else:
            numero(lz, x + x1 * s + 4.5, y + (min(c["y"] for c in cs) + 20) * s, n, r=9.5, tam=12.5)
    return h


def miniatura_diapositiva(lz: Lienzo169, D, x, y, w) -> float:
    """Diapositiva en pequeño con sus cinco filas numeradas a la izquierda (mismos números que las columnas)."""
    b64, pw, ph = rasterizar(DIAPO_SVG, 1200)
    h = w * ph / pw
    s = w / D.W
    lz.imagen(x, y, w, h, b64)
    lz.rect(x, y, w, h, "none", "#b3bdc9", 1)
    for i in range(len(D.FILAS)):
        fy = D.Y0 + i * (D.FILA_H + D.HUECO)
        numero(lz, x - 17, y + (fy + D.FILA_H / 2) * s, i + 1)
    return h


def flecha_giro(lz: Lienzo, x0, x1, yc) -> None:
    """Flecha gruesa «girar y quitar el detalle» con el esquema columnas → filas debajo."""
    cx = (x0 + x1) / 2
    lz.text(cx, yc - 36, "girar y", 15, TXT, negrita=True, anchor="middle")
    lz.text(cx, yc - 17, "quitar el detalle", 15, TXT, negrita=True, anchor="middle")
    lz.linea(x0, yc, x1 - 14, yc, TXT, 4.5, cap="butt")
    lz.punta(x1, yc, 1, 0, TXT, 18)
    # columnas → filas
    gy, gw, gh = yc + 22, 46, 32
    ax = cx - gw - 16
    lz.rect(ax, gy, gw, gh, "#ffffff", "#9aa6b3", 1, rx=2)
    for k in range(4):
        lz.rect(ax + 4 + k * 10.5, gy + 4, 7.5, gh - 8, aclarar(TXT, 0.55), rx=1)
    lz.punta(cx + 6, gy + gh / 2, 1, 0, GRIS, 9)
    lz.linea(cx - 9, gy + gh / 2, cx - 1, gy + gh / 2, GRIS, 1.6)
    bx = cx + 14
    lz.rect(bx, gy, gw + 10, gh, "#ffffff", "#9aa6b3", 1, rx=2)
    for k in range(5):
        lz.rect(bx + 4, gy + 3.5 + k * 5.2, gw + 2, 3.6, aclarar(TXT, 0.55), rx=1)
    lz.text(cx, gy + gh + 17, "columna → fila", 12.5, GRIS, anchor="middle")


# ---------------------------------------------------------------------------------------------------------------------
# Tabla
X_NOMBRE, W_NOMBRE = MX, 150
W_CENTRO = 395                             # cabe «posiciones, equipos… del dataset» (fila 1) sin rozar los chips
W_LADO = (ANCHO - 2 * MX - W_NOMBRE - W_CENTRO - 3 * 12) / 2
X_PAVE = X_NOMBRE + W_NOMBRE + 12
X_CENTRO = X_PAVE + W_LADO + 12
X_NOS = X_CENTRO + W_CENTRO + 12
CX_CENTRO = X_CENTRO + W_CENTRO / 2
PAD_LADO = 8                                # aire dentro de la columna de chips
T_FRASE, T_SUB = 13, 12
AIRE = 21                                   # del centro del símbolo = / ≠ al texto de cada lado
L_FRASE, L_SUB = 16.5, 15


def bloque_frase(princ, sub, etiqueta=None) -> list[tuple[str, float, bool, str]]:
    """Líneas (texto, tamaño, negrita, color) de la frase de un carril, tal cual la diapositiva («|» = salto)."""
    out = [(t, T_FRASE, True, None) for t in princ.split("|")]
    out += [(t, T_SUB, False, GRIS) for t in (sub.split("|") if sub else [])]
    if etiqueta:                         # en dos líneas para no salirse de la columna central
        a, _, b = etiqueta.partition(" · ")
        out += [((a, b) if b else (etiqueta,), T_SUB, False, "etiqueta")]
    return out


def _alto_linea(t, neg, col) -> float:
    return L_FRASE if neg else (L_SUB * len(t) + 6 if col == "etiqueta" else L_SUB)


def alto_bloque(lineas) -> float:
    return sum(_alto_linea(t, neg, col) for t, _, neg, col in lineas)


def partir(lineas) -> tuple[list, list]:
    """(frase principal, lo que cuelga debajo)."""
    return [l for l in lineas if l[2]], [l for l in lineas if not l[2]]


def eje_frases(bp, bn, yc) -> float:
    """Altura del eje común de las dos frases principales y del símbolo, para que todo el bloque quede centrado."""
    T = max(alto_bloque(partir(b)[0]) / 2 for b in (bp, bn))
    B = max(alto_bloque(partir(b)[0]) / 2 + alto_bloque(partir(b)[1]) for b in (bp, bn))
    return yc - (B - T) / 2


def dibujar_bloque(lz, x, eje, lineas, anchor, color) -> None:
    y = eje - alto_bloque(partir(lineas)[0]) / 2
    for t, tam, neg, col in lineas:
        lh = _alto_linea(t, neg, col)
        if col == "etiqueta":           # «experimento · no está en producción», recuadrada como en la diapositiva
            tw = max(medir(u, tam) for u in t) + 16
            ex = x if anchor == "start" else x - tw
            lz.rect(ex, y + 3, tw, lh - 3, "#ffffff", "#aab2bc", 0.9, rx=7)
            for k, u in enumerate(t):
                lz.text(ex + 8, y + 3 + 3 + L_SUB / 2 + tam * 0.36 + k * L_SUB, u, tam, GRIS)
        else:
            lz.text(x, y + lh / 2 + tam * 0.36, t, tam, col or color, negrita=neg, anchor=anchor)
        y += lh


def preparar_filas(D) -> list[dict]:
    """Junta, por fila, lo de la diapositiva (FILAS de su script) con los chips de la v1 y calcula el alto."""
    filas = []
    for i, f in enumerate(D.FILAS):
        v1 = FILAS_V1[i + 1]
        lp = colocar(v1["pave"], W_LADO - 2 * PAD_LADO)
        ln = colocar(v1["nos"], W_LADO - 2 * PAD_LADO)
        bp = bloque_frase(f["pave"][0], f["pave"][1])        # con su línea pequeña, como en la diapositiva
        bn = bloque_frase(f["nos"][0], f["nos"][1], f.get("etiqueta_nos"))
        eje = eje_frases(bp, bn, 0)          # el bloque central ocupa de -T a +B alrededor del eje
        T = max(alto_bloque(partir(x)[0]) / 2 for x in (bp, bn))
        alto = max(alto_chips(lp), alto_chips(ln), 2 * (T - eje), 34) + 18
        filas.append(dict(n=i + 1, diapo=f, lp=lp, ln=ln, bp=bp, bn=bn, alto=alto))
    return filas


def cabecera_tabla(lz: Lienzo, y) -> float:
    """Títulos de columna y leyenda de las marcas; devuelve la y donde empiezan las filas."""
    b = y + 14
    lz.text(X_NOMBRE + 2, b, "fila de la diapositiva", 12.5, GRIS, negrita=True)
    w = lz.texto_rico(X_PAVE + PAD_LADO, b, "v1 · PAVE", 14, NAR_PILDORA, negrita=True)
    lz.text(X_PAVE + PAD_LADO + w + 8, b, "cajas de esa columna de la lámina 1", 12.5, GRIS)
    lz.text(CX_CENTRO, b, "en la diapositiva", 14, TXT, negrita=True, anchor="middle")
    w = lz.texto_rico(X_NOS + PAD_LADO, b, "v1 · NOSOTROS", 14, VER, negrita=True)
    lz.text(X_NOS + PAD_LADO + w + 8, b, "cajas de esa columna de la lámina 2", 12.5, GRIS)
    lz.linea(MX, y + 23, ANCHO - MX, y + 23, "#c9d2dc", 1.2)
    return y + 27


def leyenda(lz: Lienzo, x_der, b) -> None:
    """Leyenda de las marcas de la tabla, alineada a la derecha en la línea base `b`."""
    items = []
    items.append(("tesela", "= dibujo de la diapositiva que la resume"))
    items.append(("gris", "= detalle que la diapositiva no dibuja"))
    items.append(("rojo", "= fallo de la v1 comprobado"))
    anchos = []
    for k, t in items:
        a = {"tesela": ICO_W, "gris": 52, "rojo": 40}[k] + 6 + medir(t, 12.5)
        anchos.append(a)
    x = x_der - sum(anchos) - 22 * (len(items) - 1)
    for (k, t), a in zip(items, anchos):
        if k == "tesela":
            tesela(lz, x, b - 13, "crono")
            dx = ICO_W
        elif k == "gris":
            lz.rect(x, b - 15, 52, 20, DET_BG, DET_BORDE, 1.1, rx=10)
            dx = 52
        else:
            lz.poligono([(x, b - 5), (x + 6, b - 10), (x + 6, b)], ROJO)
            lz.rect(x + 5, b - 15, 35, 20, ROJO, rx=4)
            dx = 40
        lz.text(x + dx + 6, b, t, 12.5, GRIS)
        x += a + 22


def dibujar_tabla(lz: Lienzo, filas, y) -> float:
    for f in filas:
        d, h = f["diapo"], f["alto"]
        yc = y + h / 2
        if d["igual"]:                  # como en la diapositiva: lo igual va sobre una banda pizarra
            lz.rect(MX, y + 2, ANCHO - 2 * MX, h - 4, aclarar(IGU_BG, 0.45), rx=8)
        else:
            lz.linea(MX + 8, y + h, ANCHO - MX - 8, y + h, "#e3e8ee", 1)
        # nombre de la fila
        numero(lz, X_NOMBRE + 13, yc, f["n"], 12.5)
        nx = X_NOMBRE + 33
        partes = d["nombre"].split(" ") if medir(d["nombre"], 13.5, True) > W_NOMBRE - 36 else [d["nombre"]]
        if len(partes) > 1:             # ENTENDER LA JUGADA → dos líneas
            partes = [partes[0], " ".join(partes[1:])]
        lineas = ([(d["etapa"], 12, GRIS)] if d["etapa"] else []) + [(p, 13.5, TXT) for p in partes]
        ly = yc - (len(lineas) * 16) / 2
        for t, tam, col in lineas:
            lz.text(nx, ly + 12, t, tam, col, negrita=True)
            ly += 16
        # chips de las dos láminas
        dibujar_chips(lz, X_PAVE + PAD_LADO, yc - alto_chips(f["lp"]) / 2, f["lp"], "pave")
        dibujar_chips(lz, X_NOS + PAD_LADO, yc - alto_chips(f["ln"]) / 2, f["ln"], "nos")
        # lo que dice la diapositiva: PAVE · = o ≠ · NOSOTROS
        eje = eje_frases(f["bp"], f["bn"], yc)
        lz.simbolo_chip(CX_CENTRO, eje, 13, "=" if d["igual"] else "≠", IGU if d["igual"] else DIS)
        dibujar_bloque(lz, CX_CENTRO - AIRE, eje, f["bp"], "end", NAR_TXT)
        dibujar_bloque(lz, CX_CENTRO + AIRE, eje, f["bn"], "start", VER_TXT)
        y += h
    return y


def franja_roja(lz: Lienzo, y) -> float:
    x, w = MX, ANCHO - 2 * MX
    alto_t = lz.alto_parrafo(w - 64, FRANJA, 13, 1.32)
    alto = alto_t + 16
    lz.rect(x, y, w, alto, "#fdecea", ROJO, 1.4, rx=8)
    lz.triangulo_aviso(x + 16, y + alto / 2 - 11, 25, ROJO)
    lz.parrafo(x + 52, y + 8, w - 64, FRANJA, 13, "#5e1a12", 1.32, color_negrita=ROJO)
    return alto


# ---------------------------------------------------------------------------------------------------------------------
def dibujar(D, cajas) -> Lienzo169:
    lz = Lienzo169()
    filas = preparar_filas(D)
    alto_tabla = sum(f["alto"] for f in filas)

    # cabecera: título y, a su derecha, la respuesta a la pregunta del usuario (bloque alineado a la izquierda)
    lz.text(MX, 33, TITULO, 23, TXT, negrita=True)
    anchos = [sum(medir(t, T_RESPUESTA, neg) for t, _, neg in linea) for linea in RESPUESTA]
    xr = ANCHO - MX - max(anchos)
    assert xr - (MX + medir(TITULO, 23, True)) >= 30, "la respuesta choca con el título"
    for k, linea in enumerate(RESPUESTA):
        x = xr
        for t, col, neg in linea:         # el SVG se come los espacios de los bordes de cada <text>: se ponen a mano
            sangria = medir(" " * (len(t) - len(t.lstrip(" "))), T_RESPUESTA, neg)
            lz.text(x + sangria, 23 + k * 18, t.strip(" "), T_RESPUESTA, col, negrita=neg)
            x += medir(t, T_RESPUESTA, neg)

    # de abajo arriba: línea gris, franja roja, tabla, cabecera de la tabla y leyenda; lo que queda, miniaturas
    y_gris = ALTO - 15
    alto_franja = lz.alto_parrafo(ANCHO - 2 * MX - 64, FRANJA, 13, 1.32) + 16
    y_franja = y_gris - 22 - alto_franja
    y_filas = y_franja - 10 - alto_tabla
    y_cab_tabla = y_filas - 27
    y_leyenda = y_cab_tabla - 12
    y_pies = y_leyenda - 30
    y_pild, y_min = 50, 78
    alto_min = y_pies - 18 - y_min
    # anchos: dos láminas A3 (con la tira de números encima) + flecha + diapositiva, todas del mismo alto total
    a3 = (alto_min - TIRA) * 1680 / 1188
    ad = alto_min * D.W / D.H
    x_p = MX + 6
    x_n = x_p + a3 + 20
    x_d = ANCHO - MX - ad
    assert x_d - (x_n + a3) > 200, f"no cabe la flecha: {x_d - (x_n + a3):.0f}"

    h1 = TIRA + miniatura_lamina(lz, LAMINAS["pave"], cajas["pave"], x_p, y_min + TIRA, a3)
    miniatura_lamina(lz, LAMINAS["nos"], cajas["nos"], x_n, y_min + TIRA, a3)
    hd = miniatura_diapositiva(lz, D, x_d, y_min, ad)
    for x, txt, sub, col in ((x_p, "v1 · PAVE", "lámina 1 · A3 · 18-12", NAR_PILDORA),
                             (x_n, "v1 · NOSOTROS", "lámina 2 · A3 · 18-12", VER),
                             (x_d, "diapositiva", "16:9 · la que va al PowerPoint", TXT)):
        w = pildora(lz, x, y_pild, txt, col)
        lz.text(x + w + 8, y_pild + 15.5, sub, 12.5, GRIS)
    flecha_giro(lz, x_n + a3 + 22, x_d - 38, y_min + max(h1, hd) / 2)
    yp = y_min + max(h1, hd) + 20
    lz.text((x_p + x_n + a3) / 2, yp, PIE_V1, 13, GRIS, cursiva=True, anchor="middle")
    lz.text(x_d + ad / 2, yp, PIE_DIAPO, 13, GRIS, cursiva=True, anchor="middle")

    leyenda(lz, ANCHO - MX, y_leyenda)
    y = cabecera_tabla(lz, y_cab_tabla)
    y = dibujar_tabla(lz, filas, y + 4)
    franja_roja(lz, y + 10)
    lz.text(MX, y_gris, NO_PASAN_TXT, 12.5, GRIS)
    return lz


def comprobar_lienzo(lz: Lienzo169) -> None:
    """Ningún texto por debajo de 12 unidades y la línea gris dentro del lienzo."""
    svg = lz.svg()
    tams = [float(t) for t in re.findall(r'font-size="([\d.]+)"', svg)]
    assert min(tams) >= 12, f"texto de {min(tams)} < 12"
    assert medir(NO_PASAN_TXT, 12.5) <= ANCHO - 2 * MX, "la línea gris no cabe"


def guardar(lz: Lienzo169, carpeta: Path) -> tuple[Path, Path, Path]:
    """Escribe el SVG y, con PyMuPDF, el PNG (3840 × 2160) y el PDF."""
    carpeta.mkdir(parents=True, exist_ok=True)
    svg, png, pdf = (carpeta / f"{NOMBRE}.{ext}" for ext in ("svg", "png", "pdf"))
    svg.write_text(lz.svg(), encoding="utf-8")
    doc = fitz.open("pdf", fitz.open(str(svg)).convert_to_pdf())
    pag = doc[0]
    z = PNG_ANCHO / pag.rect.width
    pag.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False).save(str(png))
    doc.set_metadata({"title": "Correspondencia entre la v1 y la diapositiva (PAVE frente a nosotros)",
                      "author": "Sports-Classification"})
    doc.save(str(pdf), deflate=True)
    return svg, png, pdf


def main() -> None:
    ap = argparse.ArgumentParser(description="Correspondencia v1 ↔ diapositiva (SVG + PNG + PDF).")
    ap.add_argument("--salida", type=Path, default=CARPETA, help="carpeta de salida (por defecto, pave_esquema/)")
    args = ap.parse_args()
    D = modulo_diapositiva()
    comprobar_frases(D.FILAS)
    cajas = {lado: cajas_v1(ruta) for lado, ruta in LAMINAS.items()}
    resumen = comprobar_cajas(cajas)
    lz = dibujar(D, cajas)
    comprobar_lienzo(lz)
    for r in guardar(lz, args.salida):
        print(r)
    print(f"{len(resumen)} cajas comprobadas (cada una una sola vez)")


if __name__ == "__main__":
    main()
