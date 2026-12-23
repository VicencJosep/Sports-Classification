"""Monta los esquemas comparados v2 «PAVE frente a nuestra cadena»: 4 láminas A3 y su explicación en llano.

Qué hace:
  1. Importa dibujar() de lamina_1..4.py y guarda cada lámina en docs/estado_del_arte/pave_esquema/ como
     lamina_N_<slug>.svg y .png (PNG a 200 dpi); slugs: vista_general, etapa1, etapa2, decision_resultados.
  2. Monta esquemas_pave.pdf: portada y, por lámina, su página A3 apaisada vectorial (SVG → PDF) seguida de una página A3
     con su explicación (lamina_N_explicacion.md → HTML → insert_htmlbox, en dos columnas equilibradas). 9 páginas.
  3. Monta esquemas_pave.docx con python-docx en la misma secuencia: la lámina como imagen a página completa y la
     explicación con títulos, párrafos, viñetas, listas numeradas y negritas reales, a dos columnas.

Uso (en el host, con PyMuPDF y python-docx en el PYTHONPATH):
    PYTHONPATH=/tmp/claude-1000/-media-dd1-Projects-Vicen--Sports-Classification/f2947577-6ad8-4452-bf09-ec1db6f8f089/scratchpad/pylib python3 /media/dd1/Projects/Vicenç/Sports-Classification/scripts/esquema_comparado/generar.py

Única fuente de cifras: HECHOS.md (las tres líneas de la portada salen de su §0). La v1 (dos láminas sueltas) está en
pave_esquema/v1/ y la genera scripts/esquema_pave.py.
"""
from __future__ import annotations

import html
import importlib
import re
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from base import (BANDA, DISTINTO, ESTILOS, GRIS, GRIS_LINEA, IGUAL, M, PARECIDO, SUBTITULO, TINTA, W,  # noqa: E402
                  Lienzo, aclarar, fitz, guardar, medir)

RAIZ = AQUI.parents[1]
SALIDA = RAIZ / "docs/estado_del_arte/pave_esquema"
FECHA = "21-12-2026"
TITULO = "PAVE frente a nuestra cadena · esquemas comparados (v2)"
SUBTITULO_DOC = ("PAVE (ganador de PCBAS 2026) frente a NUESTRO (T-DEED SNB_tv3 + estado del juego) · FOOTPASS, "
                 "8 acciones")
LAMINAS = [(1, "vista_general"), (2, "etapa1"), (3, "etapa2"), (4, "decision_resultados")]
DPI_PNG = 200

NARANJA = ESTILOS["pave"]["stroke"]
VERDE = ESTILOS["nuestro"]["stroke"]
COLOR_H1 = BANDA        # el de la banda de título de las láminas
COLOR_H2 = IGUAL        # el azul gris de la fila «IDEA» y de las cabeceras de columna

# Portada: tres líneas sacadas de HECHOS.md §0 (sin cifras nuevas).
RESUMEN_IGUAL = ("**Igual:** dos etapas. Una red de vídeo puntúa cada acción en cada fotograma; luego un transformer "
                 "que lee unos 30 s, con atención entre jugadores, vuelve a decidir. Mismos datos (FOOTPASS), mismas "
                 "8 acciones, ±12 fotogramas y umbral 0,15.")
RESUMEN_DISTINTO = ("**Distinto:** PAVE mira jugador a jugador y sabe **quién** hace cada acción (equipo y dorsal); "
                    "vota con 4 modelos. Nosotros miramos la imagen entera (T-DEED SNB_tv3, 8 s): **qué** pasa y "
                    "**cuándo**, con 9 probabilidades por instante y 1 modelo.")
RESUMEN_CIFRAS_TIT = "No es la misma prueba."
RESUMEN_CIFRAS = ("PAVE saca 60,9 en val y 58,9 en challenge acertando acción, equipo y dorsal; nosotros, 54,7 → 61,9 "
                  "en val acertando solo la acción. Las posiciones de FOOTPASS esconden la respuesta (fuga de la "
                  "etiqueta): sin ella aportan +1,7 y con nuestro tracking, +0. La Etapa 2 no viaja fuera de FOOTPASS "
                  "(vía cerrada el 19-12) y PAVE usa esos mismos datos.")
FUENTES_PORTADA = ["Cifras: scripts/esquema_comparado/HECHOS.md", "PAVE: arXiv 2606.28389",
                   "métrica: arXiv 2607.07320 §3.2", "NUESTRO: comparativa_benchmark §7.33, §7.39, §7.41-7.44"]
LEYENDA = [("pave", "PAVE"), ("nuestro", "NUESTRO"), ("datos", "datos de FOOTPASS"), ("aviso", "fuga / aviso"),
           ("igual", "igual"), ("distinto", "distinto"), ("parecido", "parecido")]


# ---------------------------------------------------------------------------------------------------------------------
# Markdown simple → bloques
def leer_md(ruta: Path) -> tuple[str, list[tuple]]:
    """Devuelve (título del «# », bloques). Bloques: ("h2", txt), ("p", txt), ("ol", n, txt), ("ul", txt)."""
    titulo, bloques, actual = "", [], None

    def cerrar():
        nonlocal actual
        if actual:
            actual[-1] = espacios_duros(actual[-1])
            bloques.append(tuple(actual))
        actual = None

    for linea in ruta.read_text(encoding="utf-8").splitlines():
        s = linea.strip()
        if not s:
            cerrar()
        elif s.startswith("## "):
            cerrar()
            bloques.append(("h2", espacios_duros(s[3:].strip())))
        elif s.startswith("# "):
            cerrar()
            titulo = s[2:].strip()
        elif m := re.match(r"(\d+)\.\s+(.*)", s):
            cerrar()
            actual = ["ol", int(m.group(1)), m.group(2)]
        elif s.startswith("- "):
            cerrar()
            actual = ["ul", s[2:]]
        elif actual:
            actual[-1] += " " + s
        else:
            actual = ["p", s]
    cerrar()
    return titulo, bloques


def espacios_duros(s: str) -> str:
    """Que «8 s», «1,96 M», «74-79 %» o «d 512» no se partan al final de una línea."""
    s = re.sub(r"(\d) (?=(?:s|f|M|h|m|%|pt)(?:[\s.,;:)»]|$))", "\\1\u00a0", s)
    return re.sub(r"\b(d|d_p) (?=\d)", "\\1\u00a0", s)


def trozos_negrita(s: str) -> list[tuple[str, bool]]:
    """«a **b** c» → [("a ", False), ("b", True), (" c", False)]."""
    partes = s.split("**")
    return [(p, i % 2 == 1) for i, p in enumerate(partes) if p]


def en_linea(s: str) -> str:
    return "".join(f"<b>{html.escape(t)}</b>" if b else html.escape(t) for t, b in trozos_negrita(s))


def titulo_corto(titulo_md: str) -> str:
    """«Lámina 2 · Cómo ve…» → «Cómo ve…»."""
    return titulo_md.split("·", 1)[1].strip() if "·" in titulo_md else titulo_md


# ---------------------------------------------------------------------------------------------------------------------
# PDF: página de explicación (HTML en dos columnas)
def css(tam: float) -> str:
    return f"""
* {{font-family: sans-serif; color: {TINTA};}}
body {{font-size: {tam}pt; line-height: 1.42;}}
h2 {{font-size: {tam * 1.3:.1f}pt; color: {COLOR_H2}; font-weight: bold; margin: {tam * 1.15:.1f}pt 0 {tam * 0.45:.1f}pt 0;}}
h2.arriba {{margin-top: 0;}}
p {{margin: 0 0 {tam * 0.6:.1f}pt 0;}}
ol, ul {{margin: 0 0 {tam * 0.6:.1f}pt 0; padding-left: {tam * 1.6:.1f}pt;}}
li {{margin: 0 0 {tam * 0.5:.1f}pt 0;}}
b {{font-weight: bold; color: {BANDA};}}
"""


def html_de(bloques: list[tuple]) -> str:
    out, i = [], 0
    while i < len(bloques):
        b = bloques[i]
        if b[0] == "h2":
            clase = ' class="arriba"' if i == 0 else ""
            out.append(f"<h2{clase}>{en_linea(b[1])}</h2>")
            i += 1
        elif b[0] == "p":
            out.append(f"<p>{en_linea(b[1])}</p>")
            i += 1
        else:
            tipo, items = b[0], []
            inicio = b[1] if tipo == "ol" else 1
            while i < len(bloques) and bloques[i][0] == tipo:
                items.append(f"<li>{en_linea(bloques[i][-1])}</li>")
                i += 1
            out.append(f'<ol start="{inicio}">' + "".join(items) + "</ol>" if tipo == "ol"
                       else "<ul>" + "".join(items) + "</ul>")
    return "".join(out)


def alto_html(html_txt: str, ancho: float, tam: float) -> float:
    """Alto que ocupa el HTML en una columna del ancho dado (se mide en una página de prueba)."""
    alto_prueba = 4000
    d = fitz.open()
    p = d.new_page(width=ancho + 20, height=alto_prueba + 20)
    sobra, _ = p.insert_htmlbox(fitz.Rect(10, 10, 10 + ancho, 10 + alto_prueba), html_txt, css=css(tam), scale_low=1)
    return alto_prueba - sobra


def repartir(bloques: list[tuple], ancho: float, alto_max: float) -> tuple[float, int, float, float]:
    """Elige cuerpo (13 → 11 pt) y corte en dos columnas lo más igualadas posible. → (tam, corte, alto1, alto2)."""
    for tam in (13, 12.5, 12, 11.5, 11):
        mejor = None
        for k in range(1, len(bloques)):
            if bloques[k - 1][0] == "h2":          # un título nunca se queda solo al pie de la columna 1
                continue
            a1 = alto_html(html_de(bloques[:k]), ancho, tam)
            a2 = alto_html(html_de(bloques[k:]), ancho, tam)
            if max(a1, a2) > alto_max:
                continue
            nota = max(a1, a2) + (0 if bloques[k][0] == "h2" else 24) + (18 if a2 > a1 else 0)
            if mejor is None or nota < mejor[0]:
                mejor = (nota, k, a1, a2)
        if mejor:
            return tam, mejor[1], mejor[2], mejor[3]
    raise RuntimeError("la explicación no cabe en una página ni a 11 pt")


def banda_titulo(pg, titulo: str, sub: str, derecha: str, alto: float) -> None:
    """Banda oscura como la de las láminas, con el filete naranja / verde debajo."""
    w = pg.rect.width
    pg.draw_rect(fitz.Rect(0, 0, w, alto), color=None, fill=_rgb(BANDA))
    pg.draw_rect(fitz.Rect(0, alto, w / 2, alto + 3), color=None, fill=_rgb(NARANJA))
    pg.draw_rect(fitz.Rect(w / 2, alto, w, alto + 3), color=None, fill=_rgb(VERDE))
    x0 = M * w / W
    pg.insert_htmlbox(fitz.Rect(x0, alto * 0.18, w - 230, alto * 0.62), f"<b>{html.escape(titulo)}</b>",
                      css="* {font-family: sans-serif; font-size: 18pt; color: #ffffff;}", scale_low=0.6)
    pg.insert_htmlbox(fitz.Rect(x0, alto * 0.64, w - 230, alto - 2), html.escape(sub),
                      css=f"* {{font-family: sans-serif; font-size: 10pt; color: {SUBTITULO};}}", scale_low=0.7)
    pg.insert_htmlbox(fitz.Rect(w - 300, alto * 0.24, w - x0, alto * 0.6), html.escape(derecha),
                      css=f"* {{font-family: sans-serif; font-size: 9.5pt; color: {SUBTITULO}; text-align: right;}}")


def pie_pagina(pg, izquierda: str, derecha: str) -> None:
    w, h = pg.rect.width, pg.rect.height
    x0 = 45
    pg.draw_line(fitz.Point(x0, h - 34), fitz.Point(w - x0, h - 34), color=_rgb(GRIS_LINEA), width=0.7)
    estilo = f"* {{font-family: sans-serif; font-size: 8.5pt; color: {GRIS}; font-style: italic;}}"
    pg.insert_htmlbox(fitz.Rect(x0, h - 29, w / 2, h - 12), html.escape(izquierda), css=estilo)
    pg.insert_htmlbox(fitz.Rect(w / 2, h - 29, w - x0, h - 12), html.escape(derecha),
                      css=estilo.replace("italic;", "italic; text-align: right;"))


def _rgb(c: str) -> tuple[float, float, float]:
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


def pagina_explicacion(pdf, ancho: float, alto: float, n: int, titulo_md: str, bloques: list[tuple],
                       pag_lamina: int, pag: int, total: int) -> float:
    """Añade la página A3 con la explicación de la lámina n. Devuelve el cuerpo de letra usado."""
    pg = pdf.new_page(width=ancho, height=alto)
    alto_banda = 84 * ancho / W
    banda_titulo(pg, titulo_md, f"Explicación en llano · va detrás de la lámina {n} (página {pag_lamina})",
                 f"v2 · {FECHA} · explicación {n}/4", alto_banda)
    margen, hueco = 52, 44
    y0, y1 = alto_banda + 34, alto - 50
    ancho_col = (ancho - 2 * margen - hueco) / 2
    tam, k, a1, a2 = repartir(bloques, ancho_col, y1 - y0)
    for i, trozo in enumerate((bloques[:k], bloques[k:])):
        x = margen + i * (ancho_col + hueco)
        sobra, _ = pg.insert_htmlbox(fitz.Rect(x, y0, x + ancho_col, y1), html_de(trozo), css=css(tam), scale_low=1)
        if sobra < 0:
            raise RuntimeError(f"explicación {n}: la columna {i + 1} no cabe")
    xm = margen + ancho_col + hueco / 2
    pg.draw_line(fitz.Point(xm, y0 + 4), fitz.Point(xm, y0 + max(a1, a2)), color=_rgb(GRIS_LINEA), width=0.7)
    pie_pagina(pg, f"{TITULO} · {FECHA}", f"página {pag} de {total}")
    return tam


# ---------------------------------------------------------------------------------------------------------------------
# PDF: portada (Lienzo de base.py + miniaturas vectoriales de las láminas)
def esquema_de_lamina(lz: Lienzo, x: float, y: float, w: float) -> float:
    """Maqueta de una lámina (franjas, banda de chips y «En llano») para explicar cómo se leen. Devuelve la y final."""
    lz.text(x, y + 18, "Cómo está hecha cada lámina", 18, TINTA, negrita=True)
    y += 36
    w_panel, sep = 150, 16
    ws = w - w_panel - sep
    xi = x + 36 + 14                                    # x interior de una franja (pestaña de 36 + 14)
    n_col, g = 5, 8
    cw = (x + ws - 10 - xi - (n_col - 1) * g) / n_col
    cols = [xi + i * (cw + g) for i in range(n_col)]
    alto_cab = 34
    for cx, t in zip(cols, ("Entrada", "Etapa 1", "Etapa 2", "Decisión final", "Salida")):
        lz.rect(cx, y, cw, alto_cab, IGUAL, rx=4)
        lineas = t.split(" ") if medir(t, 11, True) > cw - 6 else [t]          # «Decisión final» en dos líneas
        for k, ln in enumerate(lineas):
            yb = y + alto_cab / 2 + 4 + (k - (len(lineas) - 1) / 2) * 13
            lz.text(cx + cw / 2, yb, ln, 11, "#ffffff", negrita=True, anchor="middle")
    y_pave = y + alto_cab + 8
    alto_f, alto_b = 74, 42
    y_banda = y_pave + alto_f + 8
    y_nue = y_banda + alto_b + 8
    numeros = []
    for yf, est, etq in ((y_pave, "pave", "PAVE"), (y_nue, "nuestro", "NUESTRO")):
        lz.franja(x, yf, ws, alto_f, est, etq)
        e = ESTILOS[est]
        for cx in cols:
            lz.rect(cx, yf + 12, cw, alto_f - 24, e["fill"], e["stroke"], 1.1, rx=5)
            for k, f in enumerate((0.7, 0.5, 0.62)):
                lz.linea(cx + 8, yf + 24 + k * 9, cx + 8 + (cw - 16) * f, yf + 24 + k * 9, aclarar(e["stroke"], 0.4),
                         3, cap="round")
        numeros.append((cols[1] + cw - 4, yf + 12, e["stroke"]))
    numeros.append((cols[3] + cw - 4, y_pave + 12, ESTILOS["pave"]["stroke"]))
    lz.rect(xi - 6, y_banda, x + ws - xi, alto_b, "#f7f9fc", GRIS_LINEA, 1, rx=8)
    for cx, sg in zip(cols, ("≈", "≠", "≈", "≠", "≠")):
        lz.simbolo_chip(cx + cw / 2, y_banda + alto_b / 2, 12, sg, {"=": IGUAL, "≠": DISTINTO, "≈": PARECIDO}[sg])
    for i, (nx, ny, c) in enumerate(numeros, 1):
        lz.numero(nx, ny, i, c, r=10)
    # panel «En llano»
    xp, yp, hp = x + ws + sep, y_pave, y_nue + alto_f - y_pave
    lz.rect(xp, yp, w_panel, hp, "#ffffff", GRIS_LINEA, 1, rx=8)
    lz.text(xp + 12, yp + 22, "En llano", 13, TINTA, negrita=True)
    for i, (_, _, c) in enumerate(numeros, 1):
        yi = yp + 34 + (i - 1) * 50
        lz.numero(xp + 22, yi + 10, i, c, r=10)
        for k, f in enumerate((1.0, 0.85, 0.6)):
            lz.linea(xp + 40, yi + 4 + k * 9, xp + 40 + (w_panel - 54) * f, yi + 4 + k * 9, GRIS_LINEA, 3, cap="round")
    y_fin = y_nue + alto_f + 12
    return lz.parrafo(x, y_fin, w, "Mismas columnas arriba y abajo: cada pieza de PAVE tiene debajo la nuestra que hace "
                      "el mismo trabajo, y el chip del medio las compara. Los números del dibujo se explican en el "
                      "panel «En llano» y, más despacio, en la página de detrás.", 12.5, GRIS, cursiva=True)


def portada(titulos: dict[int, str], paginas: dict[int, tuple[int, int]]) -> tuple[Lienzo, list[tuple]]:
    """Dibuja la portada. Devuelve el lienzo y los huecos de las miniaturas [(n, x, y, w, h)] en unidades del lienzo."""
    lz = Lienzo()
    y = lz.cabecera(TITULO, SUBTITULO_DOC, derecha=FECHA) - 8
    y = lz.parrafo(M, y + 2, W - 2 * M, "**Cómo leer este documento.** Cuatro láminas A3. En cada una, PAVE va arriba "
                   "(naranja) y NUESTRO abajo (verde), con las mismas columnas; la banda del medio dice si cada pieza "
                   "es igual (=), distinta (≠) o parecida (≈). Detrás de cada lámina va una página con su explicación "
                   "en llano, y sus números son los círculos de la lámina.", 13, "#3a4656", cursiva=True,
                   color_negrita=TINTA)
    y_pie = lz.pie(" · ".join(FUENTES_PORTADA), LEYENDA)
    y_top = y + 34

    # columna izquierda: en tres líneas
    ancho_izq = 560
    lz.text(M, y_top + 20, "En tres líneas", 22, TINTA, negrita=True)
    yy = y_top + 50
    yy += lz.chip_comparacion(M, yy, "=", RESUMEN_IGUAL, ancho_izq, tam=15) + 30
    yy += lz.chip_comparacion(M, yy, "≠", RESUMEN_DISTINTO, ancho_izq, tam=15) + 30
    yy += lz.aviso(M, yy, ancho_izq, RESUMEN_CIFRAS, titulo=RESUMEN_CIFRAS_TIT, tam=15) + 30
    yy = lz.parrafo(M, yy, ancho_izq, "Salvo aviso, las cifras son Macro-F1@0,15 en FOOTPASS val. «No publicado» y "
                    "«deducido» marcan lo que PAVE no dice; lo tachado en rojo lleva la fuga de la etiqueta.", 13, GRIS, cursiva=True)
    y_fin_esquema = esquema_de_lamina(lz, M, yy + 40, ancho_izq)
    assert y_fin_esquema < y_pie - 10, "el esquema de la portada no cabe"

    # derecha: índice con miniaturas 2 × 2
    x_ind = M + ancho_izq + 56
    ancho_ind = W - M - x_ind
    lz.text(x_ind, y_top + 20, "Índice", 22, TINTA, negrita=True)
    hueco_x, hueco_y = 34, 30
    wm = (ancho_ind - hueco_x) / 2
    hm = wm * 1188 / 1680
    alto_pie_mini = 72
    huecos = []
    for i, (n, _) in enumerate(LAMINAS):
        fila, col = divmod(i, 2)
        x = x_ind + col * (wm + hueco_x)
        ym = y_top + 44 + fila * (hm + alto_pie_mini + hueco_y)
        lz.rect(x + 4, ym + 4, wm, hm, "#e3e8ee", rx=3)                 # sombra
        lz.rect(x, ym, wm, hm, "#ffffff", GRIS_LINEA, 1, rx=3)
        huecos.append((n, x, ym, wm, hm))
        lz.numero(x + 13, ym + hm + 22, n, BANDA, r=13)
        y_fin = lz.parrafo(x + 34, ym + hm + 11, wm - 34, f"**Lámina {n} · {titulos[n]}**", 14, TINTA, 1.25)
        pl, pe = paginas[n]
        lz.text(x + 34, y_fin + 14, f"página {pl} · explicación en la página {pe}", 12, GRIS, cursiva=True)
        assert y_fin + 18 <= ym + hm + alto_pie_mini, f"pie de la miniatura {n} demasiado alto"
    assert y_top + 44 + 2 * (hm + alto_pie_mini) + hueco_y < y_pie, "la portada no cabe"
    return lz, huecos


# ---------------------------------------------------------------------------------------------------------------------
# Word
def docx(laminas: list[dict], ruta: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT, WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    def color(c: str) -> RGBColor:
        return RGBColor.from_string(c.lstrip("#").upper())

    d = Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(12)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.15
    for nombre, tam, c in (("Title", 30, COLOR_H1), ("Heading 1", 22, COLOR_H1), ("Heading 2", 15, COLOR_H2)):
        s = d.styles[nombre]
        s.font.name, s.font.size, s.font.color.rgb = "Calibri", Pt(tam), color(c)
        s.font.bold = True
        for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):     # si no, Word usa la del tema
            s.element.rPr.rFonts.attrib.pop(qn(f"w:{a}"), None)
    d.core_properties.title = TITULO
    d.core_properties.author = "Sports-Classification"
    d.core_properties.subject = SUBTITULO_DOC

    def pagina(sec, margen_cm: float, columnas: int = 1) -> None:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Cm(42.0), Cm(29.7)          # A3 apaisado
        for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, m, Cm(margen_cm))
        sec.header_distance = sec.footer_distance = Cm(min(0.5, margen_cm))
        cols = sec._sectPr.find(qn("w:cols"))
        if cols is None:
            cols = OxmlElement("w:cols")
            sec._sectPr.append(cols)
        cols.set(qn("w:num"), str(columnas))
        cols.set(qn("w:space"), str(int(Cm(1.2).twips)))

    def nueva_seccion(tipo, margen_cm: float, columnas: int = 1):
        """Sección nueva; el salto de la anterior se lleva a su último párrafo para no dejar un párrafo vacío."""
        sec = d.add_section(tipo)
        body = d.element.body
        p_salto = body[-2]
        previo = p_salto.getprevious()
        if (previo is not None and previo.tag == qn("w:p") and previo.find(f"{qn('w:pPr')}/{qn('w:sectPr')}") is None
                and len(p_salto) == 1):
            previo.get_or_add_pPr().append(p_salto.find(qn("w:pPr")).find(qn("w:sectPr")))
            body.remove(p_salto)
        else:                                         # el párrafo vacío se queda: que no ocupe
            p_salto.get_or_add_pPr()
            pf = d.paragraphs[-1].paragraph_format
            pf.space_before = pf.space_after = Pt(0)
            pf.line_spacing = Pt(1)
        pagina(sec, margen_cm, columnas)
        return sec

    def texto(p, s: str, tam: float | None = None, cursiva: bool = False, color_txt: str | None = None) -> None:
        for t, b in trozos_negrita(s):
            r = p.add_run(t)
            r.bold = b or None
            r.italic = cursiva or None
            if tam:
                r.font.size = Pt(tam)
            if color_txt:
                r.font.color.rgb = color(color_txt)

    numeracion = d.part.numbering_part.element
    num_lista = d.styles["List Number"].element.pPr.numPr.numId.val
    abstracto = numeracion.num_having_numId(num_lista).abstractNumId.val

    def lista_nueva() -> int:
        """Instancia de numeración que reinicia en 1 (si no, Word sigue contando de una lista a la siguiente)."""
        num = numeracion.add_num(abstracto)
        num.add_lvlOverride(ilvl=0).add_startOverride(1)
        return num.numId

    # portada
    pagina(d.sections[0], 2.0)
    d.add_paragraph(TITULO, style="Title")
    p = d.add_paragraph()
    texto(p, f"{SUBTITULO_DOC} · {FECHA}", 13, color_txt=GRIS)
    p = d.add_paragraph()
    texto(p, "**Cómo leer este documento.** Cuatro láminas A3. En cada una, PAVE va arriba (naranja) y NUESTRO abajo "
          "(verde), con las mismas columnas; la banda del medio dice si cada pieza es igual (=), distinta (≠) o "
          "parecida (≈). Detrás de cada lámina va una página con su explicación en llano, y sus números son los "
          "círculos de la lámina.", cursiva=True)
    d.add_heading("En tres líneas", level=2)
    for s in (RESUMEN_IGUAL, RESUMEN_DISTINTO, f"**{RESUMEN_CIFRAS_TIT}** {RESUMEN_CIFRAS}"):
        texto(d.add_paragraph(style="List Bullet"), s)
    d.add_heading("Índice", level=2)
    tabla = d.add_table(rows=2, cols=len(laminas))
    tabla.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, lam in enumerate(laminas):
        c0, c1 = tabla.cell(0, j), tabla.cell(1, j)
        c0.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c0.paragraphs[0].add_run().add_picture(str(lam["png"]), width=Cm(8.9))
        texto(c1.paragraphs[0], f"**Lámina {lam['n']} · {lam['titulo']}**", 11)
    p = d.add_paragraph()
    texto(p, "Cifras: scripts/esquema_comparado/HECHOS.md. Se regenera con scripts/esquema_comparado/generar.py; "
          "SVG y PDF vectorial en docs/estado_del_arte/pave_esquema/.", 10, cursiva=True, color_txt=GRIS)

    for lam in laminas:
        # la lámina a página completa
        nueva_seccion(WD_SECTION.NEW_PAGE, 0.5)
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        pf.space_before = pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        p.add_run().add_picture(str(lam["png"]), height=Cm(28.3))
        # su explicación: título a una columna y cuerpo a dos
        nueva_seccion(WD_SECTION.NEW_PAGE, 1.8)
        d.add_heading(lam["titulo_md"], level=1)
        p = d.add_paragraph()
        texto(p, f"Explicación en llano de la lámina {lam['n']} de 4 · v2 · {FECHA}", 11, cursiva=True,
              color_txt=GRIS)
        nueva_seccion(WD_SECTION.CONTINUOUS, 1.8, columnas=2)
        num_id, previo = None, None
        for b in lam["bloques"]:
            if b[0] == "h2":
                d.add_heading(b[1], level=2)
            elif b[0] == "p":
                texto(d.add_paragraph(), b[1])
            elif b[0] == "ul":
                texto(d.add_paragraph(style="List Bullet"), b[1])
            else:
                if previo != "ol":
                    num_id = lista_nueva()
                p = d.add_paragraph(style="List Number")
                num_pr = p._p.get_or_add_pPr().get_or_add_numPr()
                num_pr.get_or_add_ilvl().val = 0
                num_pr.get_or_add_numId().val = num_id
                texto(p, b[2])
            previo = b[0]
        nueva_seccion(WD_SECTION.CONTINUOUS, 1.8)     # cierra el tramo a dos columnas: Word las equilibra
    d.save(str(ruta))


# ---------------------------------------------------------------------------------------------------------------------
def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    laminas = []
    for n, slug in LAMINAS:
        mod = importlib.import_module(f"lamina_{n}")
        svg, png = guardar(mod.dibujar(), SALIDA / f"lamina_{n}_{slug}", dpi=DPI_PNG)
        titulo_md, bloques = leer_md(AQUI / f"lamina_{n}_explicacion.md")
        laminas.append(dict(n=n, slug=slug, svg=svg, png=png, titulo_md=titulo_md, titulo=titulo_corto(titulo_md),
                            bloques=bloques, pdf=fitz.open("pdf", fitz.open(str(svg)).convert_to_pdf())))
        print("ok", svg.name, png.name)

    total = 1 + 2 * len(laminas)
    paginas = {lam["n"]: (2 + 2 * i, 3 + 2 * i) for i, lam in enumerate(laminas)}
    ancho, alto = laminas[0]["pdf"][0].rect.width, laminas[0]["pdf"][0].rect.height

    pdf = fitz.open()
    lz, huecos = portada({lam["n"]: lam["titulo"] for lam in laminas}, paginas)
    svg_portada = SALIDA / "_portada.svg"
    svg_portada.write_text(lz.svg(), encoding="utf-8")
    pdf.insert_pdf(fitz.open("pdf", fitz.open(str(svg_portada)).convert_to_pdf()))
    svg_portada.unlink()
    esc = ancho / W
    por_n = {lam["n"]: lam for lam in laminas}
    for n, x, y, w, h in huecos:
        pdf[0].show_pdf_page(fitz.Rect(x * esc, y * esc, (x + w) * esc, (y + h) * esc), por_n[n]["pdf"], 0)

    for lam in laminas:
        pdf.insert_pdf(lam["pdf"])
        pl, pe = paginas[lam["n"]]
        tam = pagina_explicacion(pdf, ancho, alto, lam["n"], lam["titulo_md"], lam["bloques"], pl, pe, total)
        print(f"ok explicación {lam['n']} ({tam} pt)")

    pdf.set_metadata({"title": TITULO, "author": "Sports-Classification", "subject": SUBTITULO_DOC,
                      "keywords": "PAVE, PCBAS 2026, FOOTPASS, T-DEED, SNB_tv3, estado del juego",
                      "creator": "scripts/esquema_comparado/generar.py"})
    pdf.set_toc([[1, "Portada", 1]] + [x for lam in laminas for x in (
        [1, f"Lámina {lam['n']} · {lam['titulo']}", paginas[lam["n"]][0]],
        [2, "Explicación", paginas[lam["n"]][1]])])
    ruta_pdf = SALIDA / "esquemas_pave.pdf"
    pdf.save(str(ruta_pdf), deflate=True, garbage=3)
    print("ok", ruta_pdf.name, len(pdf), "páginas")

    ruta_docx = SALIDA / "esquemas_pave.docx"
    docx(laminas, ruta_docx)
    from docx import Document
    dd = Document(str(ruta_docx))
    print("ok", ruta_docx.name, len(dd.sections), "secciones,", len(dd.inline_shapes), "imágenes,",
          len(dd.paragraphs), "párrafos")


if __name__ == "__main__":
    main()
