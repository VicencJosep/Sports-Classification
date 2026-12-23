"""Librería común de dibujo para las láminas comparadas «PAVE frente a NUESTRO» (esquemas v2, 4 láminas A3).

Cada lámina es un `Lienzo` SVG de 1680 × 1188 unidades (A3 apaisado; 1 unidad = 0,708 pt) que se guarda como SVG, PNG
(120 dpi, ~1980 px de ancho) y PDF con PyMuPDF. Todo va en unidades del lienzo. `y` es el BORDE SUPERIOR del elemento
salvo en text/texto_rico (línea base) y en numero/etiqueta/simbolo_chip/check/cruz (centro). Lo que apila devuelve su alto.
Deterministas: el azar sale de random.Random(semilla).

Uso (en el host, con PyMuPDF en el PYTHONPATH):
    PYTHONPATH=<pylib> python3 scripts/esquema_comparado/base.py     # muestrario de todo → previews/muestrario.png
    # en scripts/esquema_comparado/lamina_N.py:
    import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
    from base import *
    lz = Lienzo()
    y0 = lz.cabecera("1 · Vista general", "PAVE frente a NUESTRO", "arriba PAVE, abajo lo nuestro; mismas columnas.",
                     derecha="Lámina 1 de 4")
    y_pie = lz.pie(["arXiv 2606.28389 §2", "docs/comparativa_benchmark.md §7.41"],
                   [("pave", "PAVE"), ("nuestro", "nuestro"), ("igual", "igual"), ("distinto", "distinto")])
    xi = lz.franja(M, y0, W - 2 * M, 380, "pave", "PAVE")          # → x interior, tras la pestaña
    lz.cabecera_columna(xi, y0 + 10, 300, "Etapa 1 · TAAD", "pave", sub="visión por jugador", paso=2)
    r = lz.fotograma(xi, y0 + 70, 220, 124, cajas=True)            # r["jugadores"][k] = (x, y, color) → numerar encima
    lz.numero(r["jugadores"][5][0], r["jugadores"][5][1] - 30, 1, ESTILOS["pave"]["stroke"])
    lz.flecha(xi + 230, y0 + 132, xi + 290, y0 + 132, etiqueta="[T, 3, H, W]", etq_mono=True, etq_dy=-12)
    alto = lz.chip_comparacion(xi, y0 + 400, "≠", "**Distinto:** PAVE mira jugador a jugador.", 380)
    lz.panel_en_llano(x, y, 420, [(1, "Recortes", "PAVE sigue a cada jugador con su caja.", ESTILOS["pave"]["stroke"])])
    guardar(lz, SALIDA / "1_general")                               # → 1_general.svg y 1_general.png
    pdf_de_svgs([SALIDA / f"{n}.svg" for n in nombres], SALIDA / "laminas.pdf", "PAVE frente a NUESTRO")

QUÉ RENDERIZA MuPDF 1.28 (probado el 21-12-2026; SVG de prueba en previews/pruebas/)
  Sí:  opacity en formas, texto y <g>; fill-opacity y stroke-opacity en formas; transform translate/rotate/matrix (texto
       vertical con rot=-90); path con A/a, C, Q, T, Z; polyline, polygon, ellipse; rx en rect; stroke-linecap/-linejoin
       round; <tspan> con font-weight/font-style y con x/dy; <use> de <defs>; Helvetica (NimbusSans) y Courier; glifos
       → ← ↔ ↑ ↓ × ≠ ≈ ≤ ≥ ± √ … · « » ñ á ° ² ∑ σ λ − – — en Helvetica; ✓ ✗ ⚠ ① ▶ ● ■ ∥ salen de una Noto de reserva
       (sin negrita: mejor check(), cruz(), triangulo_aviso(), numero(), simbolo_chip(), que son dibujos).
  No:  stroke-dasharray (sale continua) → discontinua(), polilinea(discont=True), rect_discontinuo(); marker → flecha();
       linearGradient, radialGradient y pattern (pintan NEGRO) → colores planos y rayado(); clipPath (se ignora) →
       recortar_poligono(), recortar_segmento(); fill-opacity en <text> (usar opacidad=); rgba() (negro); letter-spacing;
       dominant-baseline; CSS/<style>; text-anchor middle/end en un <text> con <tspan> de otro peso (se descoloca) →
       texto_rico() y parrafo() miden y anclan a mano.
  Medidas: fitz.get_text_length falla (se come el carácter que sigue a «á»; da 0,278 em a → … —): medir() usa
       fitz.Font(...).text_length y una tabla medida sobre el render para lo que no es Latin-1 (coincide al 0,1).
  Regla de las láminas: text() nunca baja de 11 (lo sube solo); los pictogramas quitan rótulos si no caben.

ESTILOS (nombre o dict con fill/stroke/texto/claro): "pave" naranja, "nuestro" verde, "base" azul gris (baseline de
FOOTPASS que PAVE conserva), "datos" gris, "salida" amarillo, "aviso" rojo, "off" gris apagado, "nota" blanco.
estilo_de(e) → dict. Constantes: W, H, M=32, TINTA, GRIS, GRIS_LINEA, FLECHA, IGUAL (azul), DISTINTO (morado), PARECIDO
(ámbar), LOCAL (rojo), VISITA (azul), CESPED, SERIES (curvas). Color: mezclar(c1,c2,t), aclarar(c,t), oscurecer(c,t).
num(67.2) → "67,2" (coma decimal). Texto con **negrita** en línea: parrafo, texto_rico, caja_texto, chip_comparacion,
panel_en_llano, aviso, cabecera (como_leer), pie (fuentes), barras_h (etiquetas).

PRIMITIVAS (métodos de Lienzo)
  rect(x,y,w,h, fill="none", stroke="none", sw=1.2, rx=0, opacidad=1)            rectángulo
  rect_discontinuo(x,y,w,h, color, sw=1.2, rx=0, d=6, g=4)                         recuadro a trazos (también redondeado)
  text(x,y_base,s, tam=13, color, negrita, cursiva, anchor="start"|"middle"|"end", mono, rot=0, opacidad)   sin **
  texto_rico(x,y_base,s, tam, color, anchor, negrita, cursiva, mono, color_negrita) → ancho             con **negrita**
  etiqueta(cx,cy,s, tam=11, color=GRIS, fondo="#fff", mono, cursiva=True, borde=None, negrita) → (w,h) rótulo con fondo
  linea(x1,y1,x2,y2, color, sw, opacidad, cap) · discontinua(x1,y1,x2,y2, color, sw, d=6, g=4)
  polilinea(puntos, color, sw, discont=False, cerrada=False, relleno="none", d, g) · poligono(puntos, fill, stroke, sw)
  circulo(cx,cy,r, fill, stroke, sw) · elipse(cx,cy,rx,ry, fill, stroke, sw) · path(d, fill="none", stroke, sw)
  punta(x,y,dx,dy, color, tam=9) triángulo con vértice en (x,y) · rayado(x,y,w,h, color, sep=6) rayas recortadas al rect
  flecha(x1,y1,x2,y2, color=FLECHA, grosor=1.8, etiqueta=None, discont=False, tam_punta=None, etq_t=.5, etq_dx=0,
         etq_dy=0, etq_mono=False, etq_tam=11, doble=False)   recta; la etiqueta (rótulo blanco) se desplaza con etq_dx/dy
  flecha_codo(puntos, color, grosor, etiqueta=None, discont, tramo=None, ...)  codos; etiqueta en el tramo más largo
  llave(x1,y1,x2,y2, prof=10, color=GRIS, etiqueta=None, lado=1, mono=False)   llave; lado=1 abomba a la izquierda del
         sentido 1→2 (arriba si va de izquierda a derecha), lado=-1 al otro lado; rótulo pasado el pico
  check(cx,cy,tam,color) ✓ · cruz(cx,cy,tam,color) ✗ · triangulo_aviso(x,y,tam=24) · simbolo_chip(cx,cy,r,"="|"≠"|"≈",color)
  with lz.grupo(transform=None, opacidad=1): ...   · with lz.detras(len(lz.e) antes): ...  (pinta detrás de lo ya hecho)
TEXTO
  medir(s, tam=13, negrita, cursiva, mono) → ancho · envolver(s, ancho, tam, negrita) → [líneas, conservan **]
  lz.parrafo(x,y_top,ancho,s, tam=13, color, interlineado=1.35, negrita, cursiva, mono, anchor, color_negrita) → y final
         («\n» salto, «\n\n» media línea en blanco, «• » viñeta con sangría; anchor="middle" → x es el centro)
  lz.alto_parrafo(ancho, s, tam, interlineado) → alto sin dibujar
  lz.caja_texto(x,y,w, titulo, texto, estilo="base", tam=13, tam_titulo=15, pad=12, insignia=(txt,color), alto_min=0,
         centrado=False) → alto (caja ajustada al texto)
COMPOSICIÓN
  cabecera(titulo, subtitulo=None, como_leer=None, derecha=None) → y de inicio del contenido (~124 con una línea)
  pie(fuentes: str|[str], leyenda=[(estilo|"igual"|"distinto"|"parecido"|"#hex", texto)]) → y del filete (tope útil);
         llamarlo al principio para saber dónde acaba el espacio
  franja(x,y,w,h, estilo, etiqueta_vertical) → x interior (pestaña de 36 + 14 de aire; el rótulo encoge si no cabe)
  cabecera_columna(x,y,w, texto, estilo="base", sub=None, paso=None) → alto (barra de 30 + subtítulo en cursiva)
  chip_comparacion(x,y, "="|"≠"|"≈", texto, ancho, tam=12.5) → alto (círculo de 28 + frase; **...** en el color del chip)
  numero(cx,cy, n, color=TINTA, r=11) · insignia(x,y_top, texto, color, tam=11.5, anchor="start", hueco=False) → ancho
  panel_en_llano(x,y,w, [(n, titulo, texto[, color])], titulo="En llano", tam=12.5) → alto
  aviso(x,y,w, texto, titulo=None, tam=12.5) → alto (recuadro rojo con triángulo dibujado)
PICTOGRAMAS DE FÚTBOL
  fotograma(x,y,w,h, cajas=False, balon=True, jugadores=22, semilla=0, marcador=True) → {"jugadores": [(x,y,color)],
         "balon": (x,y)}   plano de TV en perspectiva; cajas finas amarillas si cajas=True; proporción típica h ≈ 0,56·w
  tira_fotogramas(x,y,w,h, n=5, etiqueta=None, semilla=0, cajas=False) → dict del fotograma de delante; rótulo en y+h+15
  recorte_jugador(x,y,tam, color=LOCAL, pose=0..3) recorte de un jugador: alto tam, ancho 0,62·tam
  tira_recortes(x,y, n=5, tam=80, color, etiqueta=None, sep=None, flecha_t=True) → (ancho, alto)   tracklet + eje t
  campo_cenital(x,y,w,h, jugadores=22|26, token_campo=False, atencion_desde=None, etiquetas_rol=False, balon=False,
         velocidades=True, color_atencion=TINTA, semilla=0) → [(x,y,equipo,rol)]; 26 = 22 + 4 huecos de rol vacíos
         (círculos a trazos abajo, roles 12-13); atención = líneas con grosor/opacidad = peso; roles legibles con w ≥ 300
  tabla_posiciones(x,y,w,h, filas=5, semilla=0, columnas=("jug","x","y","vx","vy","vis")) → alto   (w ≥ 220)
PICTOGRAMAS DE RED
  cubo(x,y,w,h, prof=None, estilo="base", etiqueta=None, dims=None, rejilla=False) → alto   tensor 3D: cara frontal w×h
         abajo a la izquierda; ocupa w+prof × h+0,6·prof (+18 si dims, en mono debajo)
  pila_capas(x,y,w,h, n=4, estilo, etiqueta=None, sub=None, partes=("atención","MLP")) → alto   transformer ×n (n>6 se
         abrevia con ⋮); partes rotuladas si w ≥ 120 y caben ~25 por capa; sub en mono debajo (+18)
  fila_tokens(x,y, n, tam=16, estilo, resaltar=(), etiquetas=None, sep=None) → ancho
  rejilla_tokens(x,y, filas, cols, tam=14, estilo, resaltar_fila=None, resaltar_col=None, etiqueta_filas=None,
         etiqueta_cols=None) → (w,h)   jugadores × tiempo; rótulos fuera (filas girado en x-9, columnas en y-8)
  u_temporal(x,y,w,h, niveles=(100,50,25), estilo, titulos=("codificador","decodificador"), etiqueta_salto="salto")
         codificador-decodificador temporal en U con saltos (alias embudo); títulos y «salto» solo si w ≥ 200
  mapa_calor(x,y,w,h, filas, cols, semilla=0, picos=[(fila,col)], color="#d7822a", etiqueta_filas, etiqueta_cols)
         → [(cx,cy)] de los picos (recuadrados)
SEÑAL Y DECISIÓN
  curvas(x,y,w,h, n_series=3, semilla=0, picos=True, umbral=None, etiquetas_series=None, colores=SERIES,
         etiqueta_t="tiempo →", n_picos=3) → [(x,y,serie,valor)]; umbral 0-1 (línea roja a trazos); pico bajo el umbral
         = círculo hueco; con etiquetas_series la leyenda ocupa 20 arriba; etiqueta_t va debajo (y+h+14)
  linea_tiempo(x,y,w, marcas=[(t 0-1, color, etiqueta)], escala=None, ticks=10) → alto   rótulos suben si se pisan
  votacion(x,y,w,h, n_modelos=4, semilla=0, color, tolerancia="±12 fotogramas", grupos=[(t, votos)], etiquetas=True)
         → [(x, votos, aceptado)]; recuadro a trazos por grupo y evento k/N abajo; 1 voto = descartado; textos si w ≥ 230
  ventanas_solapadas(x,y,w,h, n=4, color, semilla=0, etiquetas=True)   ventanas con solape ½ y su media; rótulos si
         h ≥ ~30·n + 50
  lista_eventos(x,y,w, filas, columnas, estilo="salida", anchos=None (fracciones), tam=12, mono=False) → alto
  barras_h(x,y,w, datos=[(etiqueta, valor, estilo, nota)], vmin=0, vmax=100, marca_ref=(valor, texto)|None,
         alto_barra=22, sep=10, decimales=1, sufijo="", eje=True) → alto; "aviso" = rayado + borde rojo y valor rojo;
         eje con marcas redondas (deja ver si vmin ≠ 0)
GUARDADO
  guardar(lz, ruta_base, dpi=120) → (svg, png) · pdf_de_svgs([svg, ...], pdf, titulo=None) → pdf (vectorial)
  Lienzo(w=W, h=H) admite otro alto para pruebas; lz.svg() da el texto SVG.
"""
from __future__ import annotations

import math
import random
import warnings
from contextlib import contextmanager
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
try:
    import pymupdf as fitz  # PyMuPDF ≥ 1.24
except ImportError:  # pragma: no cover
    import fitz

# ---------------------------------------------------------------------------------------------------------------------
# Constantes y estilos
W, H = 1680, 1188            # lienzo A3 apaisado
M = 32                       # margen
TINTA = "#1c2a3a"            # texto principal
GRIS = "#5a6675"             # texto secundario
GRIS_LINEA = "#c9d2dc"       # filetes y bordes suaves
FLECHA = "#3d4b5c"
BANDA = "#1f2a3a"
SUBTITULO = "#c8d3e0"
FUENTE, MONO = "Helvetica", "Courier"
IGUAL, DISTINTO, PARECIDO = "#4f6484", "#8e44ad", "#b8960c"
LOCAL, VISITA = "#d64541", "#2f6fb5"
CESPED, CESPED_FRANJA, PIEL = "#5f9e5a", "#68a763", "#e2b48e"
AMARILLO_CAJA = "#ffe14d"
SERIES = ["#4f6484", "#d7822a", "#2e7d4f", "#8e44ad", "#b8960c"]

ESTILOS = {
    "pave": dict(fill="#fff1df", stroke="#d7822a", texto="#4a2a0c", claro="#fffaf3"),
    "nuestro": dict(fill="#e4f3e8", stroke="#2e7d4f", texto="#12301d", claro="#f4faf6"),
    "base": dict(fill="#eef2f8", stroke="#4f6484", texto="#1c2a3a", claro="#f7f9fc"),
    "datos": dict(fill="#f4f4f4", stroke="#7a7a7a", texto="#222222", claro="#fafafa"),
    "salida": dict(fill="#fdf6d6", stroke="#b8960c", texto="#3a3000", claro="#fffcef"),
    "aviso": dict(fill="#fdecea", stroke="#c0392b", texto="#5e1a12", claro="#fff7f6"),
    "off": dict(fill="#f6f6f6", stroke="#b5b5b5", texto="#8a8a8a", claro="#fbfbfb"),
    "nota": dict(fill="#ffffff", stroke="#cfd6de", texto="#3a4656", claro="#ffffff"),
}
_ALIAS = {"ours": "nuestro", "nuestra": "nuestro", "out": "salida", "data": "datos", "entrada": "datos"}


def estilo_de(e) -> dict:
    """Devuelve el dict de un estilo por nombre (o el propio dict si ya lo es)."""
    if isinstance(e, dict):
        return e
    return ESTILOS[_ALIAS.get(e, e)]


def _rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def mezclar(c1: str, c2: str, t: float) -> str:
    """Color a una fracción t del camino de c1 a c2 (t=0 → c1)."""
    a, b = _rgb(c1), _rgb(c2)
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def aclarar(c: str, t: float) -> str:
    return mezclar(c, "#ffffff", t)


def oscurecer(c: str, t: float) -> str:
    return mezclar(c, "#000000", t)


def num(v: float, dec: int = 1) -> str:
    """Número con coma decimal: num(67.2) → '67,2'."""
    return f"{v:.{dec}f}".replace(".", ",")


def _n(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------------------------------------------------
# Medida y envoltura de texto
# Anchos (em) medidos sobre el render de MuPDF para lo que no es Latin-1 (fitz.get_text_length los da mal).
_EM = {"→": 1.0, "←": 1.0, "↔": 1.0, "↑": 0.5, "↓": 0.5, "≠": 0.549, "≈": 0.549, "≤": 0.549, "≥": 0.549, "✓": 0.829,
       "✗": 0.664, "⚠": 0.926, "⊕": 1.0, "∥": 0.36, "√": 0.453, "…": 1.0, "①": 1.0, "∑": 0.996, "σ": 0.617, "λ": 0.5,
       "▶": 0.799, "●": 0.894, "■": 0.834, "−": 0.584, "–": 0.556, "—": 1.0, "≡": 0.583, "∆": 0.612, "Δ": 0.668,
       "×": 0.584, "±": 0.584, "·": 0.278, "‘": 0.222, "’": 0.222, "“": 0.333, "”": 0.333, "•": 0.35, "⋮": 0.3,
       "α": 0.58, "β": 0.57, "θ": 0.56, "μ": 0.58, "τ": 0.45, "ε": 0.5, "∈": 0.7, "∞": 0.8, "⁄": 0.17}


_FUENTES: dict = {}


def medir(s: str, tam: float = 13, negrita: bool = False, cursiva: bool = False, mono: bool = False) -> float:
    """Ancho de `s` en unidades del lienzo tal como lo pinta MuPDF (Helvetica, Courier). Usa fitz.Font.text_length:
    fitz.get_text_length se come el carácter que sigue a una vocal con tilde."""
    if mono:
        return len(s) * 0.6 * tam
    fn = ("hebi" if cursiva else "hebo") if negrita else ("heit" if cursiva else "helv")
    if fn not in _FUENTES:
        _FUENTES[fn] = fitz.Font(fn)
    total, buf = 0.0, []
    for ch in s:
        if ord(ch) < 256:
            buf.append(ch)
        else:
            total += _EM.get(ch, 0.6) * tam
    return total + (_FUENTES[fn].text_length("".join(buf), fontsize=tam) if buf else 0.0)


def _runs(s: str, negrita: bool = False) -> list[tuple[str, bool]]:
    """'a **b** c' → [('a ', F), ('b', T), (' c', F)]."""
    return [(p, negrita or i % 2 == 1) for i, p in enumerate(s.split("**")) if p]


def _palabras(s: str, negrita: bool = False) -> list[list[tuple[str, bool]]]:
    pals: list[list[tuple[str, bool]]] = [[]]
    for t, b in _runs(s, negrita):
        for k, tr in enumerate(t.split(" ")):
            if k > 0:
                pals.append([])
            if tr:
                pals[-1].append((tr, b))
    return [p for p in pals if p]


def _ancho_pal(p, tam, cursiva, mono) -> float:
    return sum(medir(t, tam, b, cursiva, mono) for t, b in p)


def _envolver(s: str, ancho: float, tam: float, negrita=False, cursiva=False, mono=False):
    """Envuelve con medida real → [(palabras | None, sangría)]; None = línea en blanco (media altura)."""
    lineas = []
    esp = medir(" ", tam, False, cursiva, mono)
    for par in s.split("\n"):
        if not par.strip():
            lineas.append((None, 0.0))
            continue
        pals = _palabras(par, negrita)
        sangria = _ancho_pal(pals[0], tam, cursiva, mono) + esp if par.lstrip("*").startswith("• ") else 0.0
        actual, wa, ind = [], 0.0, 0.0
        for p in pals:
            wp = _ancho_pal(p, tam, cursiva, mono)
            if actual and wa + esp + wp > ancho - ind + 0.01:
                lineas.append((actual, ind))
                actual, wa, ind = [], 0.0, sangria
            wa += (esp if actual else 0.0) + wp
            actual.append(p)
        if actual:
            lineas.append((actual, ind))
    return lineas


def _a_runs(palabras) -> list[tuple[str, bool]]:
    runs: list[tuple[str, bool]] = []
    for i, pal in enumerate(palabras):
        for j, (t, b) in enumerate(pal):
            if i > 0 and j == 0:
                runs[-1] = (runs[-1][0] + " ", runs[-1][1])
            if runs and runs[-1][1] == b:
                runs[-1] = (runs[-1][0] + t, b)
            else:
                runs.append((t, b))
    return runs


def envolver(s: str, ancho: float, tam: float = 13, negrita: bool = False, cursiva: bool = False) -> list[str]:
    """Líneas de `s` que caben en `ancho` (conserva las marcas **negrita**)."""
    out = []
    for pals, _ in _envolver(s, ancho, tam, negrita, cursiva):
        if pals is None:
            out.append("")
            continue
        out.append("".join(f"**{t}**" if b and not negrita else t for t, b in _a_runs(pals)))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Geometría auxiliar
def recortar_segmento(x1, y1, x2, y2, x0, y0, xa, ya):
    """Recorta el segmento al rectángulo [x0,xa]×[y0,ya] (Liang-Barsky); None si queda fuera."""
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - x0), (dx, xa - x1), (-dy, y1 - y0), (dy, ya - y1)):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1:
        return None
    return x1 + t0 * dx, y1 + t0 * dy, x1 + t1 * dx, y1 + t1 * dy


def recortar_poligono(pts, x0, y0, x1, y1):
    """Recorta un polígono convexo o no al rectángulo (Sutherland-Hodgman)."""
    def corte(pts, dentro, inter):
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            if dentro(b):
                if not dentro(a):
                    out.append(inter(a, b))
                out.append(b)
            elif dentro(a):
                out.append(inter(a, b))
        return out

    def ix(xc):
        return lambda a, b: (xc, a[1] + (b[1] - a[1]) * (xc - a[0]) / (b[0] - a[0]))

    def iy(yc):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (yc - a[1]) / (b[1] - a[1]), yc)

    for dentro, inter in ((lambda p: p[0] >= x0, ix(x0)), (lambda p: p[0] <= x1, ix(x1)),
                          (lambda p: p[1] >= y0, iy(y0)), (lambda p: p[1] <= y1, iy(y1))):
        if not pts:
            break
        pts = corte(pts, dentro, inter)
    return pts


def _guiones(puntos, d, g):
    """Parte una polilínea en tramos de `d` separados por `g` (siguiendo la longitud acumulada)."""
    tramos, actual = [], []
    en_trazo, resto = True, d
    for (x1, y1), (x2, y2) in zip(puntos, puntos[1:]):
        L = math.hypot(x2 - x1, y2 - y1)
        if L == 0:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        t = 0.0
        if en_trazo and not actual:
            actual = [(x1, y1)]
        while t < L:
            paso = min(resto, L - t)
            t += paso
            resto -= paso
            p = (x1 + ux * t, y1 + uy * t)
            if en_trazo:
                actual.append(p)
            if resto <= 1e-9:
                if en_trazo:
                    tramos.append(actual)
                    actual = []
                else:
                    actual = [p]
                en_trazo = not en_trazo
                resto = d if en_trazo else g
    if en_trazo and len(actual) > 1:
        tramos.append(actual)
    return tramos


def _rect_redondeado_pts(x, y, w, h, rx, n=6):
    rx = min(rx, w / 2, h / 2)
    pts = []
    for cx, cy, a0 in ((x + w - rx, y + rx, -90), (x + w - rx, y + h - rx, 0), (x + rx, y + h - rx, 90), (x + rx, y + rx, 180)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + rx * math.cos(a), cy + rx * math.sin(a)))
    pts.append(pts[0])
    return pts


# ---------------------------------------------------------------------------------------------------------------------
class Lienzo:
    """SVG con solo lo que MuPDF pinta bien. `self.e` guarda los elementos en orden de dibujo."""

    def __init__(self, w: float = W, h: float = H, fondo: str = "#ffffff") -> None:
        self.w, self.h = w, h
        self.e: list[str] = [f'<rect x="0" y="0" width="{w}" height="{h}" fill="{fondo}"/>']

    def svg(self) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{_n(self.w * 1190 / 1680)}pt" height="{_n(self.h * 842 / 1188)}pt" '
                f'viewBox="0 0 {_n(self.w)} {_n(self.h)}">\n' + "\n".join(self.e) + "\n</svg>\n")

    # ---- utilidades de orden -----------------------------------------------------------------------------------------
    @contextmanager
    def grupo(self, transform: str | None = None, opacidad: float = 1.0):
        """`with lz.grupo("translate(10,0) rotate(15)", 0.5): ...` agrupa con transformación u opacidad."""
        a = (f' transform="{transform}"' if transform else "") + (f' opacity="{_n(opacidad)}"' if opacidad < 1 else "")
        self.e.append(f"<g{a}>")
        yield self
        self.e.append("</g>")

    @contextmanager
    def detras(self, indice: int):
        """Lo que se dibuje dentro se inserta en la posición `indice` (p. ej. el fondo de una caja ya rellenada)."""
        n = len(self.e)
        yield self
        nuevos = self.e[n:]
        del self.e[n:]
        self.e[indice:indice] = nuevos

    # ---- primitivas ----------------------------------------------------------------------------------------------------
    @staticmethod
    def _op(opacidad: float) -> str:
        return f' opacity="{_n(opacidad)}"' if opacidad < 1 else ""

    @staticmethod
    def _st(stroke: str, sw: float) -> str:
        return f' stroke="{stroke}" stroke-width="{_n(sw)}"' if stroke != "none" else ""

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.2, rx=0, opacidad=1.0) -> None:
        if w <= 0 or h <= 0:
            return
        r = f' rx="{_n(rx)}"' if rx else ""
        self.e.append(f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}"{r} fill="{fill}"'
                      f'{self._st(stroke, sw)}{self._op(opacidad)}/>')

    def rect_discontinuo(self, x, y, w, h, color=GRIS, sw=1.2, rx=0, d=6, g=4, opacidad=1.0) -> None:
        pts = _rect_redondeado_pts(x, y, w, h, rx) if rx else [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
        self.polilinea(pts, color, sw, discont=True, d=d, g=g, opacidad=opacidad)

    def text(self, x, y, s, tam=13, color=TINTA, negrita=False, cursiva=False, anchor="start", mono=False, rot=0,
             opacidad=1.0) -> None:
        """Texto en una línea; `y` es la línea base. `rot` en grados alrededor de (x, y) (-90 = vertical hacia arriba)."""
        tam = max(tam, 11)
        a = (' font-weight="bold"' if negrita else "") + (' font-style="italic"' if cursiva else "")
        a += f' transform="rotate({_n(rot)} {_n(x)} {_n(y)})"' if rot else ""
        a += f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.e.append(f'<text x="{_n(x)}" y="{_n(y)}" font-family="{MONO if mono else FUENTE}" font-size="{_n(tam)}" '
                      f'fill="{color}"{a}{self._op(opacidad)}>{_esc(s)}</text>')

    def _runs_svg(self, x, y, runs, tam, color, cursiva, mono, anchor, color_negrita=None, opacidad=1.0) -> float:
        tam = max(tam, 11)
        ancho = sum(medir(t, tam, b, cursiva, mono) for t, b in runs)
        if len(runs) == 1:
            t, b = runs[0]
            self.text(x, y, t, tam, (color_negrita or color) if b else color, b, cursiva, anchor, mono, opacidad=opacidad)
            return ancho
        x0 = x - (ancho / 2 if anchor == "middle" else ancho if anchor == "end" else 0)
        partes = []
        for t, b in runs:
            c = f' fill="{color_negrita}"' if b and color_negrita else ""
            partes.append(f'<tspan font-weight="{"bold" if b else "normal"}"{c}>{_esc(t)}</tspan>')
        a = ' font-style="italic"' if cursiva else ""
        self.e.append(f'<text x="{_n(x0)}" y="{_n(y)}" font-family="{MONO if mono else FUENTE}" font-size="{_n(tam)}" '
                      f'fill="{color}"{a}{self._op(opacidad)}>' + "".join(partes) + "</text>")
        return ancho

    def texto_rico(self, x, y, s, tam=13, color=TINTA, anchor="start", negrita=False, cursiva=False, mono=False,
                   color_negrita=None, opacidad=1.0) -> float:
        """Una línea con **negrita** en línea; mide y ancla a mano. Devuelve el ancho."""
        return self._runs_svg(x, y, _runs(s, negrita) or [("", False)], tam, color, cursiva, mono, anchor, color_negrita,
                              opacidad)

    def etiqueta(self, cx, cy, s, tam=11, color=GRIS, fondo="#ffffff", mono=False, cursiva=True, borde=None,
                 negrita=False, opacidad_fondo=0.92) -> tuple[float, float]:
        """Rótulo pequeño centrado en (cx, cy) con fondo (para cotas junto a flechas). Devuelve (w, h)."""
        tam = max(tam, 11)
        w = medir(s, tam, negrita, cursiva, mono) + 8
        h = tam + 5
        self.rect(cx - w / 2, cy - h / 2, w, h, fondo, borde or "none", 0.8, rx=3, opacidad=opacidad_fondo)
        self.text(cx, cy + tam * 0.35, s, tam, color, negrita, cursiva, "middle", mono)
        return w, h

    def linea(self, x1, y1, x2, y2, color=TINTA, sw=1.2, opacidad=1.0, cap=None) -> None:
        c = f' stroke-linecap="{cap}"' if cap else ""
        self.e.append(f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" stroke="{color}" '
                      f'stroke-width="{_n(sw)}"{c}{self._op(opacidad)}/>')

    def discontinua(self, x1, y1, x2, y2, color="#8a96a3", sw=1.2, d=6, g=4, opacidad=1.0) -> None:
        """Línea a trazos dibujada a mano (MuPDF ignora stroke-dasharray)."""
        self.polilinea([(x1, y1), (x2, y2)], color, sw, discont=True, d=d, g=g, opacidad=opacidad)

    def polilinea(self, puntos, color=TINTA, sw=1.2, discont=False, cerrada=False, relleno="none", opacidad=1.0, d=6,
                  g=4, join="round") -> None:
        puntos = list(puntos)
        if cerrada and puntos[0] != puntos[-1]:
            puntos.append(puntos[0])
        if discont:
            for tramo in _guiones(puntos, d, g):
                self.polilinea(tramo, color, sw, False, False, "none", opacidad, join=join)
            return
        pts = " ".join(f"{_n(a)},{_n(b)}" for a, b in puntos)
        self.e.append(f'<polyline points="{pts}" fill="{relleno}" stroke="{color}" stroke-width="{_n(sw)}" '
                      f'stroke-linejoin="{join}" stroke-linecap="round"{self._op(opacidad)}/>')

    def poligono(self, puntos, fill, stroke="none", sw=1.0, opacidad=1.0) -> None:
        if len(puntos) < 3:
            return
        pts = " ".join(f"{_n(a)},{_n(b)}" for a, b in puntos)
        j = ' stroke-linejoin="round"' if stroke != "none" else ""
        self.e.append(f'<polygon points="{pts}" fill="{fill}"{self._st(stroke, sw)}{j}{self._op(opacidad)}/>')

    def circulo(self, cx, cy, r, fill, stroke="none", sw=1.0, opacidad=1.0) -> None:
        self.e.append(f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(r)}" fill="{fill}"{self._st(stroke, sw)}'
                      f'{self._op(opacidad)}/>')

    def elipse(self, cx, cy, rx, ry, fill, stroke="none", sw=1.0, opacidad=1.0) -> None:
        self.e.append(f'<ellipse cx="{_n(cx)}" cy="{_n(cy)}" rx="{_n(rx)}" ry="{_n(ry)}" fill="{fill}"'
                      f'{self._st(stroke, sw)}{self._op(opacidad)}/>')

    def path(self, d, fill="none", stroke=TINTA, sw=1.2, opacidad=1.0) -> None:
        self.e.append(f'<path d="{d}" fill="{fill}"{self._st(stroke, sw)} stroke-linejoin="round" '
                      f'stroke-linecap="round"{self._op(opacidad)}/>')

    def punta(self, x, y, dx, dy, color=FLECHA, tam=9) -> None:
        """Triángulo de flecha con el vértice en (x, y) apuntando en la dirección (dx, dy)."""
        L = math.hypot(dx, dy) or 1
        dx, dy = dx / L, dy / L
        px, py = -dy, dx
        a = tam * 0.5
        self.poligono([(x, y), (x - dx * tam + px * a, y - dy * tam + py * a), (x - dx * tam * 0.78, y - dy * tam * 0.78),
                       (x - dx * tam - px * a, y - dy * tam - py * a)], color)

    def rayado(self, x, y, w, h, color="#c0392b", sep=6, sw=1.0, opacidad=0.5) -> None:
        """Rayas diagonales recortadas al rectángulo (sustituye a <pattern>)."""
        k = -h
        while k < w:
            s = recortar_segmento(x + k, y + h, x + k + h, y, x, y, x + w, y + h)
            if s:
                self.linea(*s, color=color, sw=sw, opacidad=opacidad)
            k += sep

    # ---- flechas ---------------------------------------------------------------------------------------------------
    def _etq_flecha(self, xa, ya, xb, yb, etiqueta, t, dx, dy, mono, tam, color):
        ex, ey = xa + (xb - xa) * t + dx, ya + (yb - ya) * t + dy
        self.etiqueta(ex, ey, etiqueta, tam, color, mono=mono, cursiva=not mono)

    def flecha(self, x1, y1, x2, y2, color=FLECHA, grosor=1.8, etiqueta=None, discont=False, tam_punta=None, etq_t=0.5,
               etq_dx=0, etq_dy=0, etq_mono=False, etq_tam=11, etq_color=GRIS, doble=False, opacidad=1.0) -> None:
        """Flecha recta con punta de polígono; `etiqueta` en un rótulo blanco sobre el trazo (desplazable)."""
        tp = tam_punta or max(8.0, grosor * 4.4)
        L = math.hypot(x2 - x1, y2 - y1) or 1
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        xa, ya = (x1 + ux * tp * 0.7, y1 + uy * tp * 0.7) if doble else (x1, y1)
        xb, yb = x2 - ux * tp * 0.7, y2 - uy * tp * 0.7
        if discont:
            self.discontinua(xa, ya, xb, yb, color, grosor, opacidad=opacidad)
        else:
            self.linea(xa, ya, xb, yb, color, grosor, opacidad)
        self.punta(x2, y2, ux, uy, color, tp)
        if doble:
            self.punta(x1, y1, -ux, -uy, color, tp)
        if etiqueta:
            self._etq_flecha(x1, y1, x2, y2, etiqueta, etq_t, etq_dx, etq_dy, etq_mono, etq_tam, etq_color)

    def flecha_codo(self, puntos, color=FLECHA, grosor=1.8, etiqueta=None, discont=False, tam_punta=None, tramo=None,
                    etq_t=0.5, etq_dx=0, etq_dy=0, etq_mono=False, etq_tam=11, etq_color=GRIS) -> None:
        """Flecha por varios puntos (codos rectos); punta en el último. La etiqueta va en el tramo más largo o en `tramo`."""
        pts = list(puntos)
        tp = tam_punta or max(8.0, grosor * 4.4)
        (xa, ya), (xb, yb) = pts[-2], pts[-1]
        L = math.hypot(xb - xa, yb - ya) or 1
        ux, uy = (xb - xa) / L, (yb - ya) / L
        cuerpo = pts[:-1] + [(xb - ux * tp * 0.7, yb - uy * tp * 0.7)]
        self.polilinea(cuerpo, color, grosor, discont=discont)
        self.punta(xb, yb, ux, uy, color, tp)
        if etiqueta:
            if tramo is None:
                tramo = max(range(len(pts) - 1), key=lambda i: math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
            (x1, y1), (x2, y2) = pts[tramo], pts[tramo + 1]
            self._etq_flecha(x1, y1, x2, y2, etiqueta, etq_t, etq_dx, etq_dy, etq_mono, etq_tam, etq_color)

    def llave(self, x1, y1, x2, y2, prof=10, color=GRIS, sw=1.3, etiqueta=None, lado=1, tam=11, mono=False) -> None:
        """Llave entre (x1,y1) y (x2,y2) con el pico hacia la normal (lado=1: izquierda del sentido 1→2, p. ej. arriba
        si va de izquierda a derecha). La etiqueta va pasado el pico."""
        L = math.hypot(x2 - x1, y2 - y1) or 1
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = uy * lado, -ux * lado
        d = prof

        def P(lx, ly):
            return f"{_n(x1 + ux * lx + nx * ly)},{_n(y1 + uy * lx + ny * ly)}"
        q = min(d / 2, L / 4)
        dd = (f"M{P(0, 0)} Q{P(0, d / 2)} {P(q, d / 2)} L{P(L / 2 - q, d / 2)} Q{P(L / 2, d / 2)} {P(L / 2, d)} "
              f"Q{P(L / 2, d / 2)} {P(L / 2 + q, d / 2)} L{P(L - q, d / 2)} Q{P(L, d / 2)} {P(L, 0)}")
        self.path(dd, "none", color, sw)
        if etiqueta:
            ex, ey = x1 + ux * L / 2 + nx * (d + 4), y1 + uy * L / 2 + ny * (d + 4)
            if abs(ny) > abs(nx):           # llave horizontal: rótulo encima o debajo
                self.text(ex, ey + (tam * 0.8 if ny > 0 else -2), etiqueta, tam, color, cursiva=not mono, anchor="middle",
                          mono=mono)
            else:                           # llave vertical: rótulo al lado
                self.text(ex + (2 if nx > 0 else -2), ey + tam * 0.35, etiqueta, tam, color, cursiva=not mono,
                          anchor="start" if nx > 0 else "end", mono=mono)

    def check(self, cx, cy, tam=12, color="#2e7d4f", sw=None) -> None:
        """Marca ✓ dibujada (centrada en cx, cy; `tam` = alto)."""
        s = tam / 2
        self.polilinea([(cx - s * 0.8, cy + s * 0.05), (cx - s * 0.2, cy + s * 0.65), (cx + s * 0.85, cy - s * 0.7)],
                       color, sw or max(1.6, tam * 0.16))

    def cruz(self, cx, cy, tam=12, color="#c0392b", sw=None) -> None:
        """Marca ✗ dibujada."""
        s = tam * 0.4
        w = sw or max(1.6, tam * 0.16)
        self.linea(cx - s, cy - s, cx + s, cy + s, color, w, cap="round")
        self.linea(cx - s, cy + s, cx + s, cy - s, color, w, cap="round")

    def triangulo_aviso(self, x, y, tam=24, color="#c0392b") -> None:
        """Triángulo de aviso con «!» (esquina superior izquierda en x, y; ancho = tam)."""
        h = tam * 0.88
        self.poligono([(x + tam / 2, y), (x + tam, y + h), (x, y + h)], color, color, tam * 0.1)
        self.rect(x + tam / 2 - tam * 0.055, y + h * 0.3, tam * 0.11, h * 0.38, "#ffffff", rx=tam * 0.05)
        self.circulo(x + tam / 2, y + h * 0.82, tam * 0.065, "#ffffff")

    def simbolo_chip(self, cx, cy, r, signo, color) -> None:
        """Círculo de color con «=», «≠» o «≈» dibujados en blanco."""
        self.circulo(cx, cy, r, color)
        a, sw = r * 0.48, max(1.6, r * 0.17)
        if signo == "≈":
            for dy in (-r * 0.22, r * 0.22):
                self.path(f"M{_n(cx - a)},{_n(cy + dy + 1)} Q{_n(cx - a / 2)},{_n(cy + dy - r * 0.25)} {_n(cx)},{_n(cy + dy)} "
                          f"T{_n(cx + a)},{_n(cy + dy - 1)}", "none", "#ffffff", sw)
            return
        for dy in (-r * 0.22, r * 0.22):
            self.linea(cx - a, cy + dy, cx + a, cy + dy, "#ffffff", sw, cap="round")
        if signo == "≠":
            self.linea(cx + a * 0.55, cy - r * 0.62, cx - a * 0.55, cy + r * 0.62, "#ffffff", sw, cap="round")

    # ---- texto en bloque -------------------------------------------------------------------------------------------
    def parrafo(self, x, y, ancho, texto, tam=13, color=TINTA, interlineado=1.35, negrita=False, cursiva=False, mono=False,
                anchor="start", color_negrita=None, opacidad=1.0) -> float:
        """Párrafo envuelto desde el borde superior `y`; devuelve la y de abajo. Con anchor="middle", x es el centro."""
        tam = max(tam, 11)
        lh = tam * interlineado
        cy = y
        for pals, ind in _envolver(texto, ancho, tam, negrita, cursiva, mono):
            if pals is None:
                cy += lh * 0.5
                continue
            base = cy + lh / 2 + tam * 0.35
            self._runs_svg(x + ind, base, _a_runs(pals), tam, color, cursiva, mono, anchor, color_negrita, opacidad)
            cy += lh
        return cy

    def alto_parrafo(self, ancho, texto, tam=13, interlineado=1.35, negrita=False, cursiva=False, mono=False) -> float:
        lh = max(tam, 11) * interlineado
        return sum(lh * (0.5 if p is None else 1) for p, _ in _envolver(texto, ancho, max(tam, 11), negrita, cursiva, mono))

    def caja_texto(self, x, y, w, titulo, texto, estilo="base", tam=13, tam_titulo=15, pad=12, insignia=None, alto_min=0,
                   centrado=False, sw=1.4, rx=8) -> float:
        """Caja con título en negrita y párrafo (admite **negrita**); alto ajustado al texto. `insignia`=(texto, color)."""
        st = estilo_de(estilo)
        i0 = len(self.e)
        cy = y + pad - 2
        xt = x + w / 2 if centrado else x + pad
        anchor = "middle" if centrado else "start"
        reserva = (medir(insignia[0], 11.5, True) + 22) if insignia else 0
        if titulo:
            cy = self.parrafo(xt, cy, w - 2 * pad - reserva, titulo, tam_titulo, st["texto"], 1.25, negrita=True,
                              anchor=anchor)
            cy += 2
        if texto:
            cy = self.parrafo(xt, cy, w - 2 * pad, texto, tam, st["texto"], anchor=anchor)
        alto = max(alto_min, cy - y + pad - 2)
        with self.detras(i0):
            self.rect(x, y, w, alto, st["fill"], st["stroke"], sw, rx)
        if insignia:
            self.insignia(x + w - 8, y + 7, insignia[0], insignia[1], anchor="end")
        return alto

    # ---- composición -------------------------------------------------------------------------------------------------
    def cabecera(self, titulo, subtitulo=None, como_leer=None, derecha=None) -> float:
        """Banda oscura de título + línea «Cómo leer esta lámina». Devuelve la y donde empieza el contenido."""
        self.rect(0, 0, self.w, 84, BANDA)
        self.rect(0, 84, self.w / 2, 4, ESTILOS["pave"]["stroke"])
        self.rect(self.w / 2, 84, self.w / 2, 4, ESTILOS["nuestro"]["stroke"])
        self.text(M, 41, titulo, 26, "#ffffff", negrita=True)
        if subtitulo:
            self.text(M, 67, subtitulo, 14, SUBTITULO)
        if derecha:
            self.text(self.w - M, 41, derecha, 13, SUBTITULO, anchor="end")
        y = 96
        if como_leer:
            y = self.parrafo(M, 95, self.w - 2 * M, "**Cómo leer esta lámina.** " + como_leer, 13, "#3a4656",
                             cursiva=True, color_negrita=TINTA)
        return y + 8

    def pie(self, fuentes, leyenda=(), tam=11) -> float:
        """Pie: leyenda de colores a la izquierda, fuentes en cursiva a la derecha. Devuelve la y del filete superior."""
        if isinstance(fuentes, (list, tuple)):
            fuentes = " · ".join(fuentes)
        items = []
        for est, txt in leyenda:
            items.append((est, txt, 26 + medir(txt, 11.5) + 16))
        ley_w = sum(i[2] for i in items)
        fw = max(480, self.w - 2 * M - ley_w - 30)
        lineas = envolver(fuentes, fw, tam, cursiva=True)
        lh = tam * 1.35
        alto = max(len(lineas) * lh, 16)
        y0 = self.h - 12 - alto
        self.linea(M, y0 - 8, self.w - M, y0 - 8, GRIS_LINEA, 1)
        for i, ln in enumerate(lineas):
            self.texto_rico(self.w - M, y0 + i * lh + lh / 2 + tam * 0.35, ln, tam, GRIS, anchor="end", cursiva=True)
        x, cy = M, y0 + alto / 2
        for est, txt, wi in items:
            if est in ("igual", "distinto", "parecido"):
                self.simbolo_chip(x + 9, cy, 8, {"igual": "=", "distinto": "≠", "parecido": "≈"}[est],
                                  {"igual": IGUAL, "distinto": DISTINTO, "parecido": PARECIDO}[est])
            elif est.startswith("#"):
                self.rect(x, cy - 6.5, 20, 13, est, rx=3)
            else:
                st = estilo_de(est)
                self.rect(x, cy - 6.5, 20, 13, st["fill"], st["stroke"], 1.4, rx=3)
            self.text(x + 26, cy + 4, txt, 11.5, TINTA)
            x += wi
        return y0 - 8

    def franja(self, x, y, w, h, estilo, etiqueta_vertical=None, ancho_etiqueta=36) -> float:
        """Fondo claro de una franja de comparación con pestaña vertical a la izquierda. Devuelve la x interior."""
        st = estilo_de(estilo)
        self.rect(x, y, w, h, st["claro"], aclarar(st["stroke"], 0.45), 1, rx=10)
        a, r = ancho_etiqueta, 10
        self.path(f"M{_n(x + r)},{_n(y)} H{_n(x + a)} V{_n(y + h)} H{_n(x + r)} A{r},{r} 0 0 1 {_n(x)},{_n(y + h - r)} "
                  f"V{_n(y + r)} A{r},{r} 0 0 1 {_n(x + r)},{_n(y)} Z", st["stroke"], "none")
        if etiqueta_vertical:
            tam = 16
            while tam > 11 and medir(etiqueta_vertical, tam, True) > h - 16:
                tam -= 0.5
            self.text(x + a / 2 + tam * 0.36, y + h / 2, etiqueta_vertical, tam, "#ffffff", negrita=True, anchor="middle",
                      rot=-90)
        return x + a + 14

    def cabecera_columna(self, x, y, w, texto, estilo="base", sub=None, paso=None) -> float:
        """Barra de color con el nombre de la columna (y número de paso opcional) + subtítulo en cursiva. → alto."""
        st = estilo_de(estilo)
        self.rect(x, y, w, 30, st["stroke"], rx=6)
        dx = 0
        if paso is not None:
            self.circulo(x + 17, y + 15, 10, "#ffffff")
            self.text(x + 17, y + 19.4, str(paso), 12.5, st["stroke"], negrita=True, anchor="middle")
            dx = 12
        tam = 14.5
        while tam > 12 and medir(texto, tam, True) > w - 16 - 2 * dx:
            tam -= 0.5
        self.text(x + w / 2 + dx, y + 20, texto, tam, "#ffffff", negrita=True, anchor="middle")
        alto = 30
        if sub:
            alto = self.parrafo(x + w / 2, y + 33, w - 8, sub, 11.5, GRIS, 1.3, cursiva=True, anchor="middle") - y
        return alto

    def chip_comparacion(self, x, y, signo, texto, ancho, tam=12.5) -> float:
        """Chip «=» (azul), «≠» (morado) o «≈» (ámbar) con una frase llana a la derecha. Devuelve el alto."""
        r = 14
        color = {"=": IGUAL, "≠": DISTINTO, "≈": PARECIDO}[signo]
        alto_t = self.alto_parrafo(ancho - 2 * r - 10, texto, tam, 1.3)
        alto = max(2 * r, alto_t)
        self.simbolo_chip(x + r, y + alto / 2, r, signo, color)
        self.parrafo(x + 2 * r + 10, y + (alto - alto_t) / 2, ancho - 2 * r - 10, texto, tam, TINTA, 1.3,
                     color_negrita=color)
        return alto

    def numero(self, cx, cy, n, color=TINTA, r=11) -> None:
        """Círculo numerado (con anillo blanco para leerse sobre dibujos)."""
        self.circulo(cx, cy, r + 1.6, "#ffffff")
        self.circulo(cx, cy, r, color)
        t = max(11, r * 1.08)
        self.text(cx, cy + t * 0.36, str(n), t, "#ffffff", negrita=True, anchor="middle")

    def insignia(self, x, y, texto, color=TINTA, tam=11.5, anchor="start", hueco=False) -> float:
        """Píldora con texto en negrita (y = borde superior). hueco=True: borde de color y fondo blanco. → ancho."""
        tam = max(tam, 11)
        w, h = medir(texto, tam, True) + 14, tam + 7
        x0 = x - (w / 2 if anchor == "middle" else w if anchor == "end" else 0)
        self.rect(x0, y, w, h, "#ffffff" if hueco else color, color if hueco else "none", 1.2, rx=h / 2)
        self.text(x0 + w / 2, y + h / 2 + tam * 0.36, texto, tam, color if hueco else "#ffffff", negrita=True,
                  anchor="middle")
        return w

    def panel_en_llano(self, x, y, w, items, titulo="En llano", tam=12.5, pad=14) -> float:
        """Panel blanco con las notas numeradas: items = [(n, titulo, texto[, color])]. Devuelve el alto."""
        i0 = len(self.e)
        self.text(x + pad, y + pad + 12, titulo, 15, TINTA, negrita=True)
        cy = y + pad + 22
        self.linea(x + pad, cy, x + w - pad, cy, GRIS_LINEA, 1)
        cy += 8
        for it in items:
            n, tit, txt = it[:3]
            color = it[3] if len(it) > 3 else TINTA
            lh = tam * 1.32
            self.numero(x + pad + 11, cy + lh / 2 + 0.5, n, color, 10)
            cuerpo = (f"**{tit}.** " if tit else "") + txt
            cy = self.parrafo(x + pad + 30, cy, w - 2 * pad - 30, cuerpo, tam, TINTA, 1.32) + 7
        alto = cy - y + pad - 7
        with self.detras(i0):
            self.rect(x, y, w, alto, "#fbfcfd", GRIS_LINEA, 1.2, rx=10)
        return alto

    def aviso(self, x, y, w, texto, titulo=None, tam=12.5) -> float:
        """Recuadro rojo con triángulo de aviso dibujado. Devuelve el alto."""
        st = ESTILOS["aviso"]
        i0 = len(self.e)
        cuerpo = (f"**{titulo}** " if titulo else "") + texto
        alto_t = self.alto_parrafo(w - 64, cuerpo, tam, 1.32)
        alto = max(48, alto_t + 20)
        self.triangulo_aviso(x + 14, y + alto / 2 - 12, 26, st["stroke"])
        self.parrafo(x + 52, y + (alto - alto_t) / 2, w - 64, cuerpo, tam, st["texto"], 1.32, color_negrita=st["stroke"])
        with self.detras(i0):
            self.rect(x, y, w, alto, st["fill"], st["stroke"], 1.4, rx=8)
        return alto

    # ---- pictogramas de fútbol -----------------------------------------------------------------------------------------
    @staticmethod
    def _formacion(rng: random.Random, n: int):
        """Posiciones (u, v, equipo, rol) en el campo (u a lo largo, v a lo ancho; 0-1), deterministas."""
        loc = [(0.05, 0.50), (0.20, 0.16), (0.18, 0.39), (0.18, 0.61), (0.20, 0.84), (0.36, 0.22), (0.34, 0.44),
               (0.35, 0.63), (0.37, 0.82), (0.47, 0.35), (0.49, 0.66)]
        vis = [(0.95, 0.50), (0.79, 0.18), (0.80, 0.40), (0.80, 0.60), (0.79, 0.82), (0.64, 0.30), (0.66, 0.51),
               (0.64, 0.71), (0.57, 0.19), (0.58, 0.50), (0.57, 0.81)]
        out = []
        n_loc = (n + 1) // 2
        for lista, eq, k in ((loc, LOCAL, n_loc), (vis, VISITA, n - n_loc)):
            for r, (u, v) in enumerate(lista[:k]):
                ju, jv = (0.0, 0.0) if r == 0 else (rng.uniform(-0.025, 0.025), rng.uniform(-0.035, 0.035))
                out.append((u + ju, v + jv, eq, r + 1))
        return out

    def _figurita(self, px, py, hf, color, caja=False, sw_caja=0.8) -> None:
        """Jugador pequeño visto por la tele: sombra, piernas, pantalón, camiseta, cabeza (pies en px, py)."""
        self.elipse(px, py, hf * 0.27, hf * 0.06, "#000000", opacidad=0.18)
        for s in (-1, 1):
            self.linea(px + s * hf * 0.07, py - hf * 0.42, px + s * hf * 0.10, py - hf * 0.02, "#26303b", hf * 0.11, cap="round")
        self.rect(px - hf * 0.16, py - hf * 0.53, hf * 0.32, hf * 0.15, "#26303b", rx=hf * 0.03)
        self.rect(px - hf * 0.19, py - hf * 0.81, hf * 0.38, hf * 0.32, color, rx=hf * 0.07)
        self.circulo(px, py - hf * 0.90, hf * 0.10, PIEL)
        if caja:
            self.rect(px - hf * 0.32, py - hf * 1.06, hf * 0.64, hf * 1.12, "none", AMARILLO_CAJA, sw_caja)

    def fotograma(self, x, y, w, h, cajas=False, balon=True, jugadores=22, semilla=0, marcador=True, borde=True) -> dict:
        """Fotograma de TV en perspectiva (plano general): grada, vallas, césped a franjas, líneas y jugadores."""
        rng = random.Random(semilla)
        yg = y + 0.29 * h                                  # empieza el césped
        yf, yn, r = y + 0.315 * h, y + 0.975 * h, 0.60     # bandas lejana y cercana, escala lejana/cercana
        xc, wn = x + w * 0.5, w * 1.30
        yh = (yf - r * yn) / (1 - r)

        def P(u, v):
            s = 1 / (1 / r + (1 - 1 / r) * v)
            return xc + (u - 0.5) * wn * s, yh + (yn - yh) * s, s

        # grada y vallas
        self.rect(x, y, w, yg - y + 1, "#34404f")
        for f in (0.07, 0.14, 0.21):
            self.rect(x, y + f * h, w, 0.012 * h, "#45515f")
        self.rect(x, y + 0.245 * h, w, 0.045 * h, "#dfe6ee")
        for k in range(6):
            self.rect(x + (k + 0.15) * w / 6, y + 0.258 * h, w / 6 * 0.55, 0.019 * h, "#b9c6d4")
        # césped y franjas (recortadas a mano: MuPDF no hace clipPath)
        self.rect(x, yg, w, y + h - yg, CESPED)
        caja = (x, yg, x + w, y + h)
        N = 16
        for k in range(-4, N + 4):
            if k % 2:
                continue
            u0, u1 = k / N, (k + 1) / N
            pts = [P(u0, -0.05)[:2], P(u1, -0.05)[:2], P(u1, 1.25)[:2], P(u0, 1.25)[:2]]
            self.poligono(recortar_poligono(pts, *caja), CESPED_FRANJA)
        # líneas del campo
        sw = max(0.7, w / 300)
        lineas = [[(0, 0), (1, 0)], [(0, 1), (1, 1)], [(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0.5, 0), (0.5, 1)]]
        pa, ph, ga, gh = 16.5 / 105, 20.16 / 68, 5.5 / 105, 9.16 / 68
        for lado in (0, 1):
            f = (lambda u: u) if lado == 0 else (lambda u: 1 - u)
            lineas.append([(f(0), 0.5 - ph), (f(pa), 0.5 - ph), (f(pa), 0.5 + ph), (f(0), 0.5 + ph)])
            lineas.append([(f(0), 0.5 - gh), (f(ga), 0.5 - gh), (f(ga), 0.5 + gh), (f(0), 0.5 + gh)])
            arco = []
            for k in range(25):
                a = math.radians(-53 + 106 * k / 24)
                arco.append((f(11 / 105 + 9.15 / 105 * math.cos(a)), 0.5 + 9.15 / 68 * math.sin(a)))
            lineas.append(arco)
        lineas.append([(0.5 + 9.15 / 105 * math.cos(2 * math.pi * k / 48), 0.5 + 9.15 / 68 * math.sin(2 * math.pi * k / 48))
                       for k in range(49)])
        for ln in lineas:
            pts = []
            for (u0, v0), (u1, v1) in zip(ln, ln[1:]):
                for t in (0, 0.5):
                    pts.append((u0 + (u1 - u0) * t, v0 + (v1 - v0) * t))
            pts.append(ln[-1])
            scr = [P(u, v)[:2] for u, v in pts]
            for (x1, y1), (x2, y2) in zip(scr, scr[1:]):
                s = recortar_segmento(x1, y1, x2, y2, x + 1, yg, x + w - 1, y + h - 1)
                if s:
                    self.linea(*s, color="#ffffff", sw=sw, opacidad=0.9, cap="round")
        # jugadores (de lejos a cerca)
        pos = []
        hf0 = 0.15 * h
        for u, v, eq, _ in sorted(self._formacion(rng, jugadores), key=lambda p: p[1]):
            u = 0.5 + (u - 0.5) * 0.82
            px, py, s = P(u, v)
            hf = hf0 * s
            if px - hf * 0.35 < x + 2 or px + hf * 0.35 > x + w - 2 or py > y + h - 2:
                continue
            self._figurita(px, py, hf, eq, cajas, max(0.7, w / 420))
            pos.append((px, py, eq))
        bal = None
        if balon:
            bx, by, s = P(0.5 + (0.52 - 0.5) * 0.82 + 0.02, 0.60)
            self.circulo(bx, by, max(1.6, hf0 * s * 0.09), "#ffffff", "#111111", max(0.5, w / 500))
            bal = (bx, by)
        # marcador sobreimpreso (sin texto: no se leería a ese tamaño)
        if marcador and w >= 120:
            mx, my, mw, mh = x + 0.03 * w, y + 0.035 * h, 0.2 * w, 0.075 * h
            self.rect(mx, my, mw, mh, "#11161d", rx=mh * 0.2, opacidad=0.92)
            for k, c in enumerate((LOCAL, VISITA)):
                self.rect(mx + mw * (0.06 + 0.5 * k), my + mh * 0.25, mw * 0.1, mh * 0.5, c, rx=1)
                self.rect(mx + mw * (0.2 + 0.5 * k), my + mh * 0.38, mw * 0.22, mh * 0.24, "#ffffff", rx=1, opacidad=0.8)
        if borde:
            self.rect(x, y, w, h, "none", "#1f2a3a", max(1.2, w / 200), rx=2)
        return {"jugadores": pos, "balon": bal}

    def tira_fotogramas(self, x, y, w, h, n=5, etiqueta=None, semilla=0, cajas=False) -> dict:
        """Clip: n fotogramas apilados en profundidad (el de delante abajo a la izquierda). Rótulo en y+h+15."""
        dx, dy = w * 0.05, h * 0.065
        fw, fh = w - (n - 1) * dx, h - (n - 1) * dy
        out = {}
        for k in range(n - 1, -1, -1):
            fx, fy = x + k * dx, y + (n - 1 - k) * dy
            out = self.fotograma(fx, fy, fw, fh, cajas=cajas and k == 0, semilla=semilla + k, marcador=(k == 0))
            if k:
                self.rect(fx, fy, fw, fh, "#ffffff", opacidad=min(0.6, 0.1 + 0.11 * k))
                self.rect(fx, fy, fw, fh, "none", "#1f2a3a", max(1.2, fw / 200), rx=2)
        if etiqueta:
            self.text(x + w / 2, y + h + 15, etiqueta, 11.5, GRIS, cursiva=True, anchor="middle")
        return out

    def recorte_jugador(self, x, y, tam, color=LOCAL, pose=0, fondo=True, borde=True) -> None:
        """Recorte (caja) de un jugador: alto `tam`, ancho 0,62·tam; `pose` 0-3 cambia la zancada."""
        wc = tam * 0.62
        if fondo:
            self.rect(x, y, wc, tam, "#6faa69")
            self.linea(x, y + tam * 0.80, x + wc, y + tam * 0.72, "#ffffff", max(0.6, tam * 0.012), opacidad=0.55)
        piernas = [(-22, 15), (-8, 8), (-15, 22), (-4, 5)][pose % 4]   # (izquierda, derecha): sin cruzarse
        cx = x + wc / 2 + [0, 0.01, 0, -0.01][pose % 4] * tam
        u = tam
        self.elipse(cx, y + u * 0.935, u * 0.17, u * 0.025, "#000000", opacidad=0.2)
        cadera, hombro = y + u * 0.60, y + u * 0.29
        oscuro = oscurecer(color, 0.25)

        def pierna(signo, ang):
            hx = cx + signo * u * 0.045
            a1, a2 = math.radians(ang), math.radians(ang - 10 if ang > 0 else ang + 4)
            kx, ky = hx + math.sin(a1) * u * 0.165, cadera + math.cos(a1) * u * 0.165
            fx, fy = kx + math.sin(a2) * u * 0.155, ky + math.cos(a2) * u * 0.155
            self.linea(hx, cadera, kx, ky, PIEL, u * 0.06, cap="round")
            self.linea(kx, ky, fx, fy, oscuro, u * 0.055, cap="round")
            self.elipse(fx + u * 0.02, fy + u * 0.005, u * 0.04, u * 0.018, "#1b1f24")

        def brazo(signo, ang):
            sx = cx + signo * u * 0.115
            a = math.radians(ang + signo * 9)
            ex, ey = sx + math.sin(a) * u * 0.12, hombro + u * 0.02 + math.cos(a) * u * 0.12
            hx, hy = ex + math.sin(a * 0.6) * u * 0.11, ey + math.cos(a * 0.6) * u * 0.11
            self.linea(sx, hombro + u * 0.02, ex, ey, color, u * 0.06, cap="round")
            self.linea(ex, ey, hx, hy, PIEL, u * 0.045, cap="round")

        pierna(-1, piernas[0])
        brazo(1, -piernas[0] * 0.9)
        self.poligono([(cx - u * 0.125, hombro), (cx + u * 0.125, hombro), (cx + u * 0.10, y + u * 0.53),
                       (cx - u * 0.10, y + u * 0.53)], color, oscuro, max(0.5, u * 0.008))
        self.poligono([(cx - u * 0.105, y + u * 0.52), (cx + u * 0.105, y + u * 0.52), (cx + u * 0.115, y + u * 0.635),
                       (cx + u * 0.01, y + u * 0.635), (cx, y + u * 0.6), (cx - u * 0.01, y + u * 0.635),
                       (cx - u * 0.115, y + u * 0.635)], "#20262e")
        pierna(1, piernas[1])
        brazo(-1, -piernas[1] * 0.9)
        self.rect(cx - u * 0.025, hombro - u * 0.04, u * 0.05, u * 0.05, PIEL)
        self.circulo(cx, y + u * 0.175, u * 0.072, PIEL)
        self.path(f"M{_n(cx - u * 0.072)},{_n(y + u * 0.17)} A{_n(u * 0.072)},{_n(u * 0.072)} 0 0 1 {_n(cx + u * 0.072)},"
                  f"{_n(y + u * 0.17)} Z", "#3b2a20", "none")
        if borde:
            self.rect(x, y, wc, tam, "none", "#1f2a3a", max(1.0, tam / 90))

    def tira_recortes(self, x, y, n=5, tam=80, color=LOCAL, etiqueta=None, sep=None, flecha_t=True) -> tuple[float, float]:
        """Tracklet: el mismo jugador recortado en n instantes, con eje de tiempo debajo. Devuelve (ancho, alto)."""
        sep = tam * 0.1 if sep is None else sep
        wc = tam * 0.62
        for i in range(n):
            self.recorte_jugador(x + i * (wc + sep), y, tam, color, pose=i)
        ancho = n * wc + (n - 1) * sep
        alto = tam
        if flecha_t:
            self.flecha(x, y + tam + 9, x + ancho, y + tam + 9, GRIS, 1.3, tam_punta=7)
            self.text(x + ancho + 4, y + tam + 13, "t", 11.5, GRIS, cursiva=True)
            alto += 14
        if etiqueta:
            self.text(x + ancho / 2, y + alto + 13, etiqueta, 11.5, GRIS, cursiva=True, anchor="middle")
            alto += 17
        return ancho, alto

    def campo_cenital(self, x, y, w, h, jugadores=22, token_campo=False, atencion_desde=None, etiquetas_rol=False,
                      balon=False, velocidades=True, color_atencion=TINTA, semilla=0) -> list:
        """Campo visto desde arriba con jugadores (puntos), flechitas de velocidad y, si se pide, atención desde un jugador
        (líneas con opacidad = peso). jugadores=26 → 22 en el campo + 4 huecos de rol vacíos (círculos a trazos en la banda
        de abajo). Devuelve [(x, y, equipo, rol)] de los 22."""
        rng = random.Random(semilla)
        self.rect(x, y, w, h, CESPED, rx=3)
        mx, my = w * 0.05, h * (0.13 if jugadores > 22 else 0.07)
        x0, y0, pw, ph = x + mx, y + h * 0.07, w - 2 * mx, h - h * 0.07 - my
        for k in range(12):
            if k % 2 == 0:
                self.rect(x0 + k * pw / 12, y + 1, pw / 12, h - 2, CESPED_FRANJA)
        sw = max(0.8, w / 320)
        blanco = "#ffffff"

        def X(u):
            return x0 + u * pw

        def Y(v):
            return y0 + v * ph
        self.rect(x0, y0, pw, ph, "none", blanco, sw)
        self.linea(X(0.5), y0, X(0.5), y0 + ph, blanco, sw)
        self.elipse(X(0.5), Y(0.5), 9.15 / 105 * pw, 9.15 / 68 * ph, "none", blanco, sw)
        self.circulo(X(0.5), Y(0.5), sw * 1.2, blanco)
        for lado in (0, 1):
            f = (lambda u: u) if lado == 0 else (lambda u: 1 - u)
            for a_, b_ in ((16.5, 20.16), (5.5, 9.16)):
                u1 = f(a_ / 105)
                self.rect(min(X(f(0)), X(u1)), Y(0.5 - b_ / 68), abs(X(u1) - X(f(0))), 2 * b_ / 68 * ph, "none", blanco, sw)
            gx = X(f(0)) - (pw * 0.018 if lado == 0 else 0)
            self.rect(gx, Y(0.5 - 3.66 / 68), pw * 0.018, 7.32 / 68 * ph, "none", blanco, sw)
        r = max(3.2, w * 0.016)
        if etiquetas_rol:
            r = max(r, 8.2)
        pos = []
        for u, v, eq, rol in self._formacion(rng, min(jugadores, 22)):
            pos.append((X(u), Y(v), eq, rol))
        # atención (debajo de los puntos)
        if atencion_desde is not None and 0 <= atencion_desde < len(pos):
            ax, ay = pos[atencion_desde][:2]
            pesos = []
            for j, (px, py, _, _) in enumerate(pos):
                if j == atencion_desde:
                    pesos.append(0)
                    continue
                d = math.hypot(px - ax, py - ay) / pw
                pesos.append(math.exp(-d / 0.22) * (0.55 + 0.45 * rng.random()))
            mx_p = max(pesos) or 1
            for j, (px, py, _, _) in enumerate(pos):
                if j == atencion_desde:
                    continue
                p = pesos[j] / mx_p
                self.linea(ax, ay, px, py, color_atencion, 0.5 + 2.4 * p, opacidad=0.1 + 0.8 * p, cap="round")
            if token_campo:
                self.linea(ax, ay, x + w - 30, y + 14, color_atencion, 1.6, opacidad=0.6, cap="round")
        # velocidades
        if velocidades:
            for px, py, eq, _ in pos:
                ang = (0 if eq == LOCAL else math.pi) + rng.uniform(-1.1, 1.1)
                L = r * rng.uniform(1.6, 3.0)
                ex, ey = px + math.cos(ang) * (r + L), py + math.sin(ang) * (r + L)
                self.linea(px + math.cos(ang) * r, py + math.sin(ang) * r, ex - math.cos(ang) * 2.5,
                           ey - math.sin(ang) * 2.5, TINTA, max(0.9, r * 0.22), opacidad=0.75)
                self.punta(ex, ey, math.cos(ang), math.sin(ang), TINTA, max(4.0, r * 0.9))
        # puntos
        for j, (px, py, eq, rol) in enumerate(pos):
            if j == atencion_desde:
                self.circulo(px, py, r * 2.0, "#ffffff", opacidad=0.55)
                self.circulo(px, py, r * 1.75, "none", color_atencion, 2.0)
            self.circulo(px, py, r, eq, "#ffffff", max(0.9, r * 0.2))
            if etiquetas_rol:
                self.text(px, py + 11 * 0.36, str(rol), 11, "#ffffff", negrita=True, anchor="middle")
        # huecos de rol vacíos (26 = 2 × 13 roles)
        for k in range(max(0, jugadores - 22)):
            eq = LOCAL if k % 2 == 0 else VISITA
            hx = x + w * ((0.30 if eq == LOCAL else 0.63) + 0.07 * (k // 2))
            hy = y + h - my * 0.48
            self.circulo(hx, hy, r, "#ffffff", opacidad=0.85)
            pts = [(hx + r * math.cos(2 * math.pi * i / 24), hy + r * math.sin(2 * math.pi * i / 24)) for i in range(25)]
            self.polilinea(pts, eq, max(1.0, r * 0.17), discont=True, d=r * 0.45, g=r * 0.35)
            if etiquetas_rol:
                self.text(hx, hy + 11 * 0.36, str(12 + k // 2), 11, eq, negrita=True, anchor="middle")
        if balon and pos:
            px, py = pos[min(9, len(pos) - 1)][:2]
            self.circulo(px + r * 1.6, py + r * 0.9, max(2.4, r * 0.55), "#ffffff", "#111111", 0.9)
        if token_campo:
            tw = medir("campo", 11, True) + 12
            self.rect(x + w - tw - 5, y + 5, tw, 18, TINTA, "#ffffff", 1, rx=4)
            self.text(x + w - tw / 2 - 5, y + 18, "campo", 11, "#ffffff", negrita=True, anchor="middle")
        return pos

    def tabla_posiciones(self, x, y, w, h, filas=5, semilla=0, columnas=("jug", "x", "y", "vx", "vy", "vis")) -> float:
        """Trocito de tabla de datos tácticos (mono): una fila por jugador y un «…» final. Devuelve el alto."""
        rng = random.Random(semilla)
        rh = h / (filas + 2)
        tam = max(11, min(13, rh * 0.62))
        cw = w / len(columnas)
        self.rect(x, y, w, rh, "#e4e8ee")
        for j, c in enumerate(columnas):
            self.text(x + cw * (j + 0.5), y + rh / 2 + tam * 0.36, c, tam, TINTA, negrita=True, anchor="middle", mono=True)
        for i in range(filas + 1):
            yy = y + rh * (i + 1)
            if i % 2:
                self.rect(x, yy, w, rh, "#f5f7f9")
            if i == filas:
                for j in range(len(columnas)):
                    self.text(x + cw * (j + 0.5), yy + rh / 2 + tam * 0.3, "…", tam, GRIS, anchor="middle")
                continue
            eq = LOCAL if i % 2 == 0 else VISITA
            vals = [f"{'L' if eq == LOCAL else 'V'}{rng.randint(2, 11)}", num(rng.uniform(5, 100)), num(rng.uniform(3, 65)),
                    num(rng.uniform(-6, 6)), num(rng.uniform(-6, 6)), "1" if rng.random() > 0.25 else "0"]
            for j, v in enumerate(vals[:len(columnas)]):
                if j == 0:
                    self.circulo(x + cw * 0.18, yy + rh / 2, min(4, rh * 0.18), eq)
                    self.text(x + cw * 0.18 + 7, yy + rh / 2 + tam * 0.36, v, tam, TINTA, mono=True)
                else:
                    c = "#c0392b" if (columnas[j] == "vis" and v == "0") else TINTA
                    self.text(x + cw * (j + 0.5), yy + rh / 2 + tam * 0.36, v, tam, c, anchor="middle", mono=True)
        self.linea(x, y + rh, x + w, y + rh, "#7a7a7a", 1)
        self.rect(x, y, w, rh * (filas + 2), "none", "#7a7a7a", 1.2)
        return rh * (filas + 2)

    # ---- pictogramas de red ----------------------------------------------------------------------------------------
    def cubo(self, x, y, w, h, prof=None, estilo="base", etiqueta=None, dims=None, rejilla=False, tam=12.5) -> float:
        """Tensor 3D: cara frontal (w×h) abajo a la izquierda, cara superior y lateral en profundidad. → alto total."""
        st = estilo_de(estilo)
        prof = 0.35 * min(w, h) if prof is None else prof
        dx, dy = prof, prof * 0.6
        fy = y + dy
        self.poligono([(x, fy), (x + dx, y), (x + w + dx, y), (x + w, fy)], mezclar(st["fill"], "#ffffff", 0.55),
                      st["stroke"], 1.2)
        self.poligono([(x + w, fy), (x + w + dx, y), (x + w + dx, y + h), (x + w, fy + h)],
                      mezclar(st["fill"], st["stroke"], 0.28), st["stroke"], 1.2)
        self.rect(x, fy, w, h, st["fill"], st["stroke"], 1.2)
        if rejilla:
            for k in range(1, 6):
                self.linea(x + w * k / 6, fy, x + w * k / 6, fy + h, st["stroke"], 0.6, opacidad=0.3)
                self.linea(x + w * k / 6, fy, x + w * k / 6 + dx, y, st["stroke"], 0.6, opacidad=0.3)
            for k in range(1, 4):
                self.linea(x, fy + h * k / 4, x + w, fy + h * k / 4, st["stroke"], 0.6, opacidad=0.3)
        if etiqueta:
            alto_t = self.alto_parrafo(w - 8, etiqueta, tam, 1.2, negrita=True)
            self.parrafo(x + w / 2, fy + (h - alto_t) / 2, w - 8, etiqueta, tam, st["texto"], 1.2, negrita=True,
                         anchor="middle")
        alto = h + dy
        if dims:
            self.text(x + w / 2, fy + h + 14, dims, 11, GRIS, anchor="middle", mono=True)
            alto += 18
        return alto

    def pila_capas(self, x, y, w, h, n=4, estilo="base", etiqueta=None, sub=None, partes=("atención", "MLP"),
                   tam=12.5) -> float:
        """Bloque transformer: recuadro con n capas apiladas (cada una «atención | MLP» si cabe) e insignia «×n»."""
        st = estilo_de(estilo)
        self.rect(x, y, w, h, st["claro"], st["stroke"], 1.4, rx=8)
        top = y + 8
        con_insignia = w >= 90
        if etiqueta:
            top = self.parrafo(x + 10, y + 6, w - (56 if con_insignia else 20), etiqueta, tam, st["texto"], 1.2,
                               negrita=True) + 2
        if con_insignia:
            self.insignia(x + w - 8, y + 7, f"×{n}", st["stroke"], 11, anchor="end")
        visibles = list(range(n)) if n <= 6 else [0, 1, 2, None, n - 1]
        zona = y + h - 8 - top
        bh = min(26, (zona - (len(visibles) - 1) * 4) / len(visibles))
        cy = top + (zona - (len(visibles) * bh + (len(visibles) - 1) * 4)) / 2
        for v in visibles:
            if v is None:
                for k in range(3):
                    self.circulo(x + w / 2, cy + bh * (0.2 + 0.3 * k), 1.6, st["stroke"])
                cy += bh + 4
                continue
            if partes and bh >= 15 and w >= 120:
                w1 = (w - 24) * 0.55
                for k, (xx, ww, t) in enumerate(((x + 10, w1, partes[0]), (x + 14 + w1, w - 24 - w1, partes[1]))):
                    self.rect(xx, cy, ww, bh, st["fill"] if k == 0 else mezclar(st["fill"], st["stroke"], 0.18),
                              st["stroke"], 1, rx=4)
                    if medir(t, 11) < ww - 6:
                        self.text(xx + ww / 2, cy + bh / 2 + 11 * 0.36, t, 11, st["texto"], anchor="middle")
            else:
                self.rect(x + 10, cy, w - 20, bh, st["fill"], st["stroke"], 1, rx=4)
            cy += bh + 4
        alto = h
        if sub:
            self.text(x + w / 2, y + h + 14, sub, 11, GRIS, anchor="middle", mono=True)
            alto += 18
        return alto

    def fila_tokens(self, x, y, n, tam=16, estilo="base", resaltar=(), etiquetas=None, sep=None, color_resalte=None,
                    rx=3) -> float:
        """Fila de n tokens cuadrados; los de `resaltar` van rellenos del color fuerte. Rótulos opcionales debajo."""
        st = estilo_de(estilo)
        sep = tam * 0.25 if sep is None else sep
        for i in range(n):
            res = i in resaltar
            self.rect(x + i * (tam + sep), y, tam, tam, (color_resalte or st["stroke"]) if res else st["fill"], st["stroke"],
                      1, rx=rx)
            if etiquetas and i < len(etiquetas) and etiquetas[i]:
                self.text(x + i * (tam + sep) + tam / 2, y + tam + 13, etiquetas[i], 11, GRIS, anchor="middle")
        return n * tam + (n - 1) * sep

    def rejilla_tokens(self, x, y, filas, cols, tam=14, estilo="base", resaltar_fila=None, resaltar_col=None,
                       etiqueta_filas=None, etiqueta_cols=None, sep=None) -> tuple[float, float]:
        """Rejilla filas × columnas (jugadores × tiempo). Fila/columna resaltadas (cruce más oscuro) con contorno."""
        st = estilo_de(estilo)
        sep = tam * 0.2 if sep is None else sep
        paso = tam + sep
        fuerte = st["stroke"]
        for i in range(filas):
            for j in range(cols):
                f, c = i == resaltar_fila, j == resaltar_col
                fill = fuerte if (f and c) else mezclar(st["fill"], fuerte, 0.5) if (f or c) else st["fill"]
                self.rect(x + j * paso, y + i * paso, tam, tam, fill, mezclar(st["fill"], fuerte, 0.6), 0.8, rx=2)
        ancho, alto = cols * paso - sep, filas * paso - sep
        if resaltar_fila is not None:
            self.rect(x - 3, y + resaltar_fila * paso - 3, ancho + 6, tam + 6, "none", fuerte, 1.6, rx=4)
        if resaltar_col is not None:
            self.rect(x + resaltar_col * paso - 3, y - 3, tam + 6, alto + 6, "none", fuerte, 1.6, rx=4)
        if etiqueta_filas:
            self.text(x - 9, y + alto / 2, etiqueta_filas, 11.5, GRIS, cursiva=True, anchor="middle", rot=-90)
        if etiqueta_cols:
            self.text(x + ancho / 2, y - 8, etiqueta_cols, 11.5, GRIS, cursiva=True, anchor="middle")
        return ancho, alto

    def u_temporal(self, x, y, w, h, niveles=(100, 50, 25), estilo="base", titulos=("codificador", "decodificador"),
                   etiqueta_salto="salto") -> None:
        """Codificador-decodificador temporal en U: barras ∝ longitud temporal, bajada, cuello, subida y saltos."""
        st = estilo_de(estilo)
        L = len(niveles)
        if w < 200:                                  # sin sitio para rótulos de 11
            titulos, etiqueta_salto = None, None
        top = y + (16 if titulos else 0)
        fila = (y + h - top) / L
        bh = min(24, fila * 0.5)
        maxw = w * 0.36
        cxl, cxr = x + w * 0.25, x + w * 0.75
        if titulos:
            self.text(cxl, y + 11, titulos[0], 11.5, GRIS, cursiva=True, anchor="middle")
            self.text(cxr, y + 11, titulos[1], 11.5, GRIS, cursiva=True, anchor="middle")

        def barra(cx, yy, n):
            bw = max(min(26.0, maxw), maxw * n / niveles[0])
            bx = cx - bw / 2
            self.rect(bx, yy, bw, bh, st["fill"], st["stroke"], 1.2, rx=3)
            celdas = max(2, round(12 * n / niveles[0]))
            for k in range(1, celdas):
                self.linea(bx + bw * k / celdas, yy + 2, bx + bw * k / celdas, yy + bh - 2, st["stroke"], 0.6, opacidad=0.35)
            t = str(n)
            if medir(t, 11, mono=True) + 8 < bw and bh >= 14:
                self.rect(bx + bw / 2 - medir(t, 11, mono=True) / 2 - 3, yy + bh / 2 - 7, medir(t, 11, mono=True) + 6, 14,
                          st["fill"], rx=2)
                self.text(bx + bw / 2, yy + bh / 2 + 4, t, 11, st["texto"], anchor="middle", mono=True)
            return bx, bw

        geo = []
        for i, n in enumerate(niveles):
            yy = top + i * fila + (fila - bh) / 2
            if i < L - 1:
                bl = barra(cxl, yy, n)
                br = barra(cxr, yy, n)
                geo.append((yy, bl, br))
            else:
                bc = barra(x + w / 2, yy, n)
                geo.append((yy, bc, bc))
        for i in range(L - 1):
            yy, (blx, blw), (brx, brw) = geo[i]
            yn, (nlx, nlw), (nrx, nrw) = geo[i + 1]
            if i < L - 2:
                self.flecha(cxl, yy + bh + 1, cxl, yn - 1, st["stroke"], 1.4, tam_punta=7)
                self.flecha(cxr, yn - 1, cxr, yy + bh + 1, st["stroke"], 1.4, tam_punta=7)
            else:
                self.flecha(cxl, yy + bh + 1, nlx + nlw * 0.3, yn - 1, st["stroke"], 1.4, tam_punta=7)
                self.flecha(nlx + nlw * 0.7, yn - 1, cxr, yy + bh + 1, st["stroke"], 1.4, tam_punta=7)
            self.flecha(blx + blw + 3, yy + bh / 2, brx - 3, yy + bh / 2, GRIS, 1.1, discont=True, tam_punta=6,
                        etiqueta=etiqueta_salto if (i == L - 2 and etiqueta_salto) else None)

    embudo = u_temporal

    def mapa_calor(self, x, y, w, h, filas, cols, semilla=0, picos=(), color="#d7822a", etiqueta_filas=None,
                   etiqueta_cols=None, marcar_picos=True) -> list:
        """Mapa de calor filas × columnas (p. ej. jugadores × tiempo): ruido bajo + picos gaussianos en `picos`."""
        rng = random.Random(semilla)
        cw, ch = w / cols, h / filas
        gap = 0.6 if min(cw, ch) > 4 else 0
        centros = []
        for i in range(filas):
            for j in range(cols):
                v = rng.random() * 0.13
                for pf, pc in picos:
                    v += math.exp(-((j - pc) / max(1.2, cols / 40)) ** 2 / 2) * (1.0 if i == pf else 0.12)
                v = min(1.0, v)
                self.rect(x + j * cw, y + i * ch, cw - gap, ch - gap, mezclar("#ffffff", color, 0.06 + 0.94 * v))
        for pf, pc in picos:
            cx, cy = x + (pc + 0.5) * cw, y + (pf + 0.5) * ch
            centros.append((cx, cy))
            if marcar_picos:
                self.rect(x + pc * cw - 1.5, y + pf * ch - 1.5, cw + 3 - gap, ch + 3 - gap, "none", TINTA, 1.2, rx=1.5)
        self.rect(x - 0.5, y - 0.5, w + 1, h + 1, "none", GRIS_LINEA, 1)
        if etiqueta_filas:
            self.text(x - 8, y + h / 2, etiqueta_filas, 11.5, GRIS, cursiva=True, anchor="middle", rot=-90)
        if etiqueta_cols:
            self.text(x + w / 2, y + h + 14, etiqueta_cols, 11.5, GRIS, cursiva=True, anchor="middle")
        return centros

    # ---- señal y decisión --------------------------------------------------------------------------------------------
    def curvas(self, x, y, w, h, n_series=3, semilla=0, picos=True, umbral=None, etiquetas_series=None, colores=None,
               etiqueta_t="tiempo →", n_picos=3, relleno=True) -> list:
        """Probabilidad (0-1) en el tiempo, una curva por serie, con picos marcados y umbral a trazos. → picos."""
        rng = random.Random(semilla)
        colores = colores or SERIES
        if etiquetas_series:                      # leyenda en una fila encima del gráfico
            lx = x + 4
            for s, t in enumerate(etiquetas_series):
                self.linea(lx, y + 6, lx + 16, y + 6, colores[s % len(colores)], 2.4, cap="round")
                self.text(lx + 21, y + 10, t, 11, TINTA)
                lx += 21 + medir(t, 11) + 16
            h -= 20
            y += 20
        self.linea(x, y + h, x + w, y + h, "#8a96a3", 1)
        self.linea(x, y, x, y + h, "#8a96a3", 1)
        if etiqueta_t and w >= 100:
            self.text(x + w, y + h + 14, etiqueta_t, 11, GRIS, cursiva=True, anchor="end")
        N = 140
        hu = h * 0.92          # escala vertical: 1,0 queda un poco por debajo del borde
        salida = []
        for s in range(n_series):
            col = colores[s % len(colores)]
            cs = sorted(rng.uniform(0.06, 0.94) for _ in range(n_picos))
            alts = [rng.uniform(0.25, 0.95) for _ in cs]
            fase, fase2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
            sig = 0.022

            def f(t):
                v = 0.05 + 0.025 * math.sin(t * 37 + fase) + 0.02 * math.sin(t * 91 + fase2)
                return min(1.0, v + sum(a * math.exp(-((t - c) / sig) ** 2 / 2) for c, a in zip(cs, alts)))
            pts = [(x + w * k / N, y + h - hu * f(k / N)) for k in range(N + 1)]
            if relleno:
                self.poligono(pts + [(x + w, y + h), (x, y + h)], col, opacidad=0.08)
            self.polilinea(pts, col, 1.6)
            if picos:
                for c, a in zip(cs, alts):
                    px, py = x + w * c, y + h - hu * f(c)
                    arriba = umbral is None or f(c) >= umbral
                    self.circulo(px, py, 3.4, col if arriba else "#ffffff", col if not arriba else "#ffffff",
                                 1.3 if not arriba else 1.0)
                    salida.append((px, py, s, f(c)))
        if umbral is not None:
            yu = y + h - hu * umbral
            self.discontinua(x, yu, x + w, yu, "#c0392b", 1.3, d=5, g=4)
            if w >= 150:
                self.etiqueta(x + w - medir("umbral", 11, cursiva=True) / 2 - 6, yu - 8, "umbral", 11, "#c0392b")
        return salida

    def linea_tiempo(self, x, y, w, marcas, escala=None, ticks=10, color_eje="#7d8a99", tam=11) -> float:
        """Eje de tiempo con marcas [(t 0-1, color, etiqueta)]; los rótulos suben de nivel si se pisan. → alto."""
        tam = max(11, tam)
        niveles, ocupado = [], {}
        for t, _, et in marcas:
            ancho = medir(et or "", tam) + 8
            cx = min(max(x + t * w, x + ancho / 2), x + w - ancho / 2)
            nivel = 0
            while any(abs(cx - ox) < (ancho + ow) / 2 for ox, ow in ocupado.get(nivel, [])):
                nivel += 1
            ocupado.setdefault(nivel, []).append((cx, ancho))
            niveles.append((cx, nivel))
        n_niv = (max(n for _, n in niveles) + 1) if niveles else 0
        ye = y + n_niv * (tam + 5) + 10
        self.linea(x, ye, x + w - 6, ye, color_eje, 1.4)
        self.punta(x + w, ye, 1, 0, color_eje, 8)
        for k in range(ticks + 1):
            self.linea(x + w * k / ticks * 0.985, ye, x + w * k / ticks * 0.985, ye + 4, color_eje, 1)
        for (t, col, et), (cx, nivel) in zip(marcas, niveles):
            mx = x + t * w
            yb = y + (n_niv - 1 - nivel) * (tam + 5) + tam
            self.linea(mx, ye, mx, yb + 3, col, 1, opacidad=0.6)
            self.circulo(mx, ye, 4.5, col, "#ffffff", 1.2)
            if et:
                self.text(cx, yb, et, tam, TINTA, anchor="middle")
        alto = ye - y + 8
        if escala:
            self.text(x + w, ye + 17, escala, 11, GRIS, cursiva=True, anchor="end")
            alto += 12
        return alto

    def votacion(self, x, y, w, h, n_modelos=4, semilla=0, color="#d7822a", tolerancia="±12 fotogramas", grupos=None,
                 etiquetas=True) -> list:
        """Votación entre modelos: n filas con marcas en el tiempo; las que caen a ±tolerancia forman un grupo
        (recuadro a trazos) y dan un evento abajo con su k/N; el de un solo voto se descarta. → [(x, k, aceptado)]."""
        rng = random.Random(semilla)
        grupos = grupos or [(0.22, n_modelos), (0.55, max(2, n_modelos - 1)), (0.85, 1)]
        lw = 64 if etiquetas else 0
        x0, x1 = x + lw, x + w
        textos = (x1 - x0) >= 160
        top, res_h = 22, 30
        rh = (h - top - res_h - 8) / n_modelos
        semi = 0.06
        for i in range(n_modelos):
            yy = y + top + i * rh + rh / 2
            self.linea(x0, yy, x1, yy, "#dde3ea", 1)
            if etiquetas:
                self.text(x0 - 8, yy + 4, f"modelo {i + 1}", 11, GRIS, anchor="end")
        yr = y + h - res_h
        self.linea(x0, yr - 4, x1, yr - 4, GRIS_LINEA, 1)
        if etiquetas:
            self.text(x0 - 8, yr + res_h / 2 + 4, "evento", 11, TINTA, negrita=True, anchor="end")
        out = []
        for gi, (c, k) in enumerate(grupos):
            gx = x0 + c * (x1 - x0)
            acept = k >= 2
            col = color if acept else "#9aa5b1"
            votan = sorted(rng.sample(range(n_modelos), k))
            for i in votan:
                yy = y + top + i * rh + rh / 2
                mx = gx + rng.uniform(-0.7, 0.7) * semi * (x1 - x0)
                self.rect(mx - 2.5, yy - rh * 0.3, 5, rh * 0.6, col, rx=2)
            bw = 2 * semi * (x1 - x0) + 10
            self.rect_discontinuo(gx - bw / 2, y + top + 1, bw, n_modelos * rh - 2, col, 1.1, rx=5, d=4, g=3)
            self.flecha(gx, y + top + n_modelos * rh, gx, yr + res_h / 2 - 9, col, 1.2, tam_punta=6)
            cy = yr + res_h / 2
            d = 7
            self.poligono([(gx, cy - d), (gx + d, cy), (gx, cy + d), (gx - d, cy)], col if acept else "#ffffff", col, 1.3)
            if textos:
                self.text(gx + d + 5, cy + 4, f"{k}/{n_modelos}", 11, TINTA if acept else GRIS, negrita=acept)
            if not acept and textos:
                self.cruz(gx + d + 5 + medir(f"{k}/{n_modelos}", 11) + 9, cy, 9, "#c0392b", 1.6)
            if gi == 0 and tolerancia and textos:
                self.flecha(gx - semi * (x1 - x0), y + 9, gx + semi * (x1 - x0), y + 9, GRIS, 1.1, tam_punta=5, doble=True)
                self.text(gx + semi * (x1 - x0) + 6, y + 13, tolerancia, 11, GRIS, mono=True)
            out.append((gx, k, acept))
        return out

    def ventanas_solapadas(self, x, y, w, h, n=4, color="#4f6484", semilla=0, etiquetas=True) -> None:
        """Ventanas deslizantes que se solapan la mitad (una por fila) y, abajo, la media donde se pisan."""
        rng = random.Random(semilla)
        ww = 2 * w / (n + 1)
        paso = ww / 2
        res_h = max(26, h * 0.24)
        rh = (h - res_h - 14) / n
        bh = rh * 0.82
        rotulo = etiquetas and ww > 70 and bh >= 17
        fase = rng.uniform(0, 6.28)

        def senal(t):
            return 0.5 + 0.32 * math.sin(t * 9 + fase) * math.exp(-((t - 0.55) / 0.35) ** 2)
        for k in range(n + 2):
            gx = x + k * paso
            if gx <= x + w + 0.5:
                self.discontinua(gx, y, gx, y + h, "#c9d2dc", 0.8, d=3, g=3)
        for i in range(n):
            bx, by = x + i * paso, y + i * rh
            self.rect(bx, by, ww, bh, aclarar(color, 0.86), color, 1.1, rx=4)
            c0, c1 = by + (16 if rotulo else 3), by + bh - 3
            if c1 - c0 >= 6:
                pts = []
                for k in range(41):
                    t = (bx - x + ww * k / 40) / w
                    v = min(1, max(0, senal(t) + rng.uniform(-0.06, 0.06)))
                    pts.append((bx + ww * k / 40, c1 - (c1 - c0) * v))
                self.polilinea(pts, color, 1.2, opacidad=0.85)
            if rotulo:
                self.text(bx + 6, by + 12.5, f"ventana {i + 1}", 11, TINTA)
        yr = y + h - res_h
        for k in range(n + 1):
            cub = 1 if k in (0, n) else 2
            self.rect(x + k * paso, yr, paso, res_h, aclarar(color, 0.86 if cub == 1 else 0.6), "none")
        self.rect(x, yr, w, res_h, "none", color, 1.2, rx=3)
        pts = [(x + w * k / 80, yr + res_h - 4 - (res_h - 8) * senal(k / 80)) for k in range(81)]
        self.polilinea(pts, oscurecer(color, 0.2), 1.8)
        if etiquetas and w >= 140:
            self.insignia(x + 6, yr - 9, "media", oscurecer(color, 0.1), 11)

    def lista_eventos(self, x, y, w, filas, columnas, estilo="salida", anchos=None, tam=12, mono=False) -> float:
        """Tabla pequeña de salida (cabecera en negrita, filas cebradas). `anchos` en fracciones de w. → alto."""
        st = estilo_de(estilo)
        tam = max(11, tam)
        rh = tam * 1.8
        nc = len(columnas)
        if anchos is None:
            maxw = [max([medir(str(c), tam, True)] + [medir(str(f[j]), tam, mono=mono) for f in filas]) + 14
                    for j, c in enumerate(columnas)]
            anchos = [m / sum(maxw) for m in maxw]
        xs = [x]
        for a in anchos:
            xs.append(xs[-1] + a * w)
        self.rect(x, y, w, rh, mezclar(st["fill"], st["stroke"], 0.3))
        for j, c in enumerate(columnas):
            self.text(xs[j] + 7, y + rh / 2 + tam * 0.36, str(c), tam, st["texto"], negrita=True)
        for i, f in enumerate(filas):
            yy = y + rh * (i + 1)
            self.rect(x, yy, w, rh, st["fill"] if i % 2 else "#ffffff")
            for j in range(nc):
                t = str(f[j]) if j < len(f) else ""
                disp = xs[j + 1] - xs[j] - 12
                while t and medir(t, tam, mono=mono) > disp:
                    t = t[:-2] + "…"
                self.text(xs[j] + 7, yy + rh / 2 + tam * 0.36, t, tam, TINTA, mono=mono)
        alto = rh * (len(filas) + 1)
        for j in range(1, nc):
            self.linea(xs[j], y, xs[j], y + alto, aclarar(st["stroke"], 0.5), 0.8)
        self.rect(x, y, w, alto, "none", st["stroke"], 1.2)
        return alto

    def barras_h(self, x, y, w, datos, vmin=0.0, vmax=100.0, marca_ref=None, alto_barra=22, sep=10, ancho_etiqueta=None,
                 tam=12.5, decimales=1, sufijo="", eje=True, n_ticks=5) -> float:
        """Barras horizontales de resultados: [(etiqueta, valor, estilo, nota)]. Estilo "aviso" = rayado y borde rojos.
        `marca_ref` = (valor, texto): línea vertical a trazos. El eje marca vmin..vmax (no oculta un eje recortado)."""
        lw = ancho_etiqueta or min(w * 0.42, max(medir(d[0], tam) for d in datos) + 14)
        textos = []
        for d in datos:
            nota = d[3] if len(d) > 3 else None
            textos.append(medir(num(d[1], decimales) + sufijo, tam, True) + (medir(nota, 11, cursiva=True) + 8 if nota else 0))
        rw = max(textos) + 12
        bx, bw = x + lw, w - lw - rw
        top = y + (18 if marca_ref else 0)

        def X(v):
            return bx + (min(max(v, vmin), vmax) - vmin) / (vmax - vmin) * bw
        yy = top
        for d in datos:
            et, v, est = d[0], d[1], d[2] if len(d) > 2 else "base"
            nota = d[3] if len(d) > 3 else None
            st = estilo_de(est)
            lineas = envolver(et, lw - 12, tam)
            lh = tam * 1.15
            for k, ln in enumerate(lineas[:2]):
                self.texto_rico(bx - 10, yy + alto_barra / 2 + tam * 0.36 + (k - (min(2, len(lineas)) - 1) / 2) * lh, ln,
                                tam, TINTA, anchor="end")
            L = X(v) - bx
            if est == "aviso":
                self.rect(bx, yy, L, alto_barra, st["fill"])
                self.rayado(bx, yy, L, alto_barra, st["stroke"], 6, 1.1, 0.55)
                self.rect(bx, yy, L, alto_barra, "none", st["stroke"], 1.6)
            elif est in ("off", "datos"):
                self.rect(bx, yy, L, alto_barra, st["fill"], st["stroke"], 1.2)
            else:
                self.rect(bx, yy, L, alto_barra, aclarar(st["stroke"], 0.15))
            vt = num(v, decimales) + sufijo
            self.text(bx + L + 6, yy + alto_barra / 2 + tam * 0.36, vt, tam, st["stroke"] if est == "aviso" else TINTA,
                      negrita=True)
            if nota:
                self.text(bx + L + 6 + medir(vt, tam, True) + 8, yy + alto_barra / 2 + 4, nota, 11,
                          st["stroke"] if est == "aviso" else GRIS, cursiva=True)
            yy += alto_barra + sep
        fin = yy - sep
        if eje:
            self.linea(bx, top - 3, bx, fin + 3, "#7d8a99", 1)
            bruto = (vmax - vmin) / n_ticks
            mag = 10 ** math.floor(math.log10(bruto))
            paso = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= bruto - 1e-9)
            v = math.ceil(vmin / paso - 1e-9) * paso
            while v <= vmax + 1e-9:
                tx = X(v)
                self.linea(tx, fin + 3, tx, fin + 7, "#7d8a99", 1)
                if v > vmin + 1e-9:
                    self.discontinua(tx, top - 3, tx, fin + 3, "#e1e6ec", 0.8, d=2, g=3)
                self.text(tx, fin + 19, num(v, 0 if paso >= 1 else 1), 11, GRIS, anchor="middle")
                v += paso
            fin += 22
        if marca_ref:
            rx_ = X(marca_ref[0])
            self.discontinua(rx_, top - 6, rx_, yy - sep + 4, "#1c2a3a", 1.3, d=4, g=3)
            self.text(rx_, y + 11, marca_ref[1], 11, TINTA, cursiva=True, anchor="middle")
        return fin - y


# ---------------------------------------------------------------------------------------------------------------------
# Guardado
def guardar(lz: Lienzo, ruta_base, dpi: int = 120) -> tuple[Path, Path]:
    """Escribe ruta_base.svg y ruta_base.png (dpi 120 → ~1980 px de ancho en A3). Devuelve (svg, png)."""
    base = Path(ruta_base)
    if base.suffix in (".svg", ".png"):
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    svg, png = Path(str(base) + ".svg"), Path(str(base) + ".png")
    svg.write_text(lz.svg(), encoding="utf-8")
    doc = fitz.open(str(svg))
    pdf = fitz.open("pdf", doc.convert_to_pdf())
    pdf[0].get_pixmap(dpi=dpi).save(str(png))
    return svg, png


def pdf_de_svgs(rutas_svg, ruta_pdf, titulo: str | None = None) -> Path:
    """Une varios SVG en un PDF vectorial (una página por SVG)."""
    pdf = fitz.open()
    for r in rutas_svg:
        d = fitz.open(str(r))
        pdf.insert_pdf(fitz.open("pdf", d.convert_to_pdf()))
    if titulo:
        pdf.set_metadata({"title": titulo, "author": "Sports-Classification"})
    ruta_pdf = Path(ruta_pdf)
    ruta_pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(str(ruta_pdf), deflate=True)
    return ruta_pdf


# ---------------------------------------------------------------------------------------------------------------------
# Muestrario
def _celda(lz: Lienzo, x, y, w, h, nombre) -> tuple[float, float, float, float]:
    """Recuadro gris rotulado con el nombre de la función; devuelve el área interior (x, y, w, h)."""
    lz.rect(x, y, w, h, "#ffffff", "#dde3ea", 1, rx=6)
    lz.text(x + 8, y + 15, nombre, 11, "#6b7785", mono=True)
    return x + 10, y + 24, w - 20, h - 32


def muestrario(ruta_base) -> tuple[Path, Path]:
    lz = Lienzo()
    y0 = lz.cabecera("Muestrario de la librería de esquemas", "scripts/esquema_comparado/base.py · pictogramas, "
                     "composición, señal y decisión", "cada recuadro dibuja una función a un tamaño de uso típico; el nombre "
                     "va arriba a la izquierda en monoespaciada.", derecha="v2 · 21-12-2026")
    y_pie = lz.pie(["Pruebas de render: previews/pruebas/*.svg (MuPDF 1.28)", "colores de tokens de la v2"],
                   [("pave", "PAVE"), ("nuestro", "nuestro"), ("base", "baseline FOOTPASS"), ("datos", "datos"),
                    ("salida", "salida"), ("aviso", "aviso"), ("igual", "igual"), ("distinto", "distinto")])
    g = 10
    # fila 1: imagen
    fy, fh = y0, 172
    x = M
    cx, cy, cw, ch = _celda(lz, x, fy, 250, fh, "fotograma()")
    lz.fotograma(cx, cy, cw, ch - 4, semilla=1)
    x += 250 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 250, fh, "fotograma(cajas=True)")
    r = lz.fotograma(cx, cy, cw, ch - 4, cajas=True, semilla=2)
    px, py, _ = r["jugadores"][-3]
    lz.numero(px + 12, py - 30, 1, ESTILOS["pave"]["stroke"])
    x += 250 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 250, fh, "tira_fotogramas(n=5)")
    lz.tira_fotogramas(cx + 4, cy, cw - 8, ch - 20, 5, "clip de 2 s = 50 fotogramas", semilla=3)
    x += 250 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 96, fh, "recorte")
    lz.recorte_jugador(cx + 8, cy + 4, 118, LOCAL)
    x += 96 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 345, fh, "tira_recortes(n=5, tam=90)")
    lz.tira_recortes(cx + 2, cy + 2, 5, 90, VISITA, etiqueta="tracklet: el mismo jugador, 5 instantes")
    x += 345 + g
    cx, cy, cw, ch = _celda(lz, x, fy, W - M - x, fh, "tabla_posiciones()")
    lz.tabla_posiciones(cx, cy + 2, cw, ch - 6, filas=5, semilla=4)
    # fila 2: táctico y red
    fy += fh + g
    fh = 212
    x = M
    cw0 = 330
    cx, cy, cw, ch = _celda(lz, x, fy, cw0, fh, "campo_cenital(atencion_desde=9, balon)")
    lz.campo_cenital(cx, cy, cw, ch, atencion_desde=9, balon=True, color_atencion=ESTILOS["pave"]["stroke"], semilla=5)
    x += cw0 + g
    cx, cy, cw, ch = _celda(lz, x, fy, cw0, fh, "campo_cenital(26, token_campo, roles)")
    lz.campo_cenital(cx, cy, cw, ch, jugadores=26, token_campo=True, etiquetas_rol=True, velocidades=False, semilla=6)
    x += cw0 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 190, fh, "cubo(dims=...)")
    lz.cubo(cx + 8, cy + 14, 110, 110, 44, "pave", "X3D-L", dims="[50, 192, 22, 40]", rejilla=True)
    x += 190 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 210, fh, "pila_capas(n=4)")
    lz.pila_capas(cx, cy + 4, cw, ch - 26, 4, "nuestro", "Transformer temporal", sub="d = 256 · 8 cabezas")
    x += 210 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 270, fh, "u_temporal(niveles)")
    lz.u_temporal(cx, cy + 2, cw, ch - 4, (100, 50, 25), "nuestro")
    x += 270 + g
    cx, cy, cw, ch = _celda(lz, x, fy, W - M - x, fh, "mapa_calor(picos)")
    lz.mapa_calor(cx + 16, cy + 2, cw - 18, ch - 24, 11, 40, 7, [(2, 8), (6, 22), (9, 33)], etiqueta_filas="jugadores",
                  etiqueta_cols="tiempo →")
    # fila 3: tokens y señal
    fy += fh + g
    fh = 182
    x = M
    cx, cy, cw, ch = _celda(lz, x, fy, 300, fh, "fila_tokens · rejilla_tokens")
    lz.fila_tokens(cx, cy + 4, 12, 16, "pave", resaltar=(3, 7))
    lz.rejilla_tokens(cx + 24, cy + 46, 6, 14, 14, "base", resaltar_fila=2, resaltar_col=9, etiqueta_filas="jugadores",
                      etiqueta_cols="tiempo →")
    x += 300 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 340, fh, "curvas(umbral=0.5)")
    lz.curvas(cx + 2, cy + 2, cw - 4, ch - 22, 3, 8, umbral=0.5, etiquetas_series=["pase", "tiro", "centro"])
    x += 340 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 330, fh, "linea_tiempo · llave")
    alto = lz.linea_tiempo(cx + 4, cy + 4, cw - 10, [(0.12, ESTILOS["pave"]["stroke"], "pase"), (0.18, LOCAL, "recepción"),
                                                      (0.5, ESTILOS["nuestro"]["stroke"], "tiro"), (0.83, VISITA, "falta")],
                           escala="0 … 30 s (750 fotogramas)")
    lz.llave(cx + 4, cy + alto + 26, cx + cw - 10, cy + alto + 26, 10, GRIS, etiqueta="ventana de 30 s", lado=-1)
    lz.llave(cx + 40, cy + alto + 66, cx + 90, cy + alto + 66, 7, GRIS, etiqueta="±12 fot.", lado=1, mono=True)
    x += 330 + g
    cx, cy, cw, ch = _celda(lz, x, fy, W - M - x, fh, "votacion(n_modelos=4)")
    lz.votacion(cx, cy, cw, ch, 4, 9)
    # fila 4: ventanas, tabla, barras
    fy += fh + g
    fh = 182
    x = M
    cx, cy, cw, ch = _celda(lz, x, fy, 300, fh, "ventanas_solapadas(n=4)")
    lz.ventanas_solapadas(cx, cy + 2, cw, ch - 4, 4, ESTILOS["nuestro"]["stroke"])
    x += 300 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 330, fh, "lista_eventos()")
    lz.lista_eventos(cx, cy + 4, cw, [("00:12,4", "pase", "L7", "0,91"), ("00:13,1", "recepción", "L9", "0,84"),
                                      ("00:19,8", "tiro", "L9", "0,77"), ("00:21,0", "despeje", "V4", "0,62"),
                                      ("…", "", "", "")], ("tiempo", "acción", "jugador", "conf."))
    x += 330 + g
    cx, cy, cw, ch = _celda(lz, x, fy, 520, fh, "barras_h(marca_ref, «aviso»)")
    lz.barras_h(cx, cy + 2, cw, [("PAVE (informe)", 58.9, "pave", "test"), ("Baseline TAAD + DST", 46.4, "base"),
                                  ("Nuestro, posiciones FOOTPASS", 67.2, "aviso", "fuga"),
                                  ("Nuestro, solo curvas", 61.9, "nuestro")], 0, 80, marca_ref=(46.4, "baseline"),
                alto_barra=20, sep=8)
    x += 520 + g
    cx, cy, cw, ch = _celda(lz, x, fy, W - M - x, fh, "flecha · flecha_codo · etiqueta")
    lz.cubo(cx, cy + 20, 50, 40, 14, "datos")
    lz.flecha(cx + 70, cy + 52, cx + 190, cy + 52, etiqueta="[B, T, 512]", etq_mono=True, etq_dy=-12)
    lz.flecha(cx + 70, cy + 92, cx + 190, cy + 92, ESTILOS["pave"]["stroke"], 2.2, etiqueta="discontinua", discont=True,
              etq_dy=-12)
    lz.flecha_codo([(cx + 210, cy + 30), (cx + 260, cy + 30), (cx + 260, cy + 120), (cx + 150, cy + 120)],
                   ESTILOS["nuestro"]["stroke"], 2, etiqueta="codo", tramo=1)
    lz.flecha(cx + 20, cy + 150, cx + 120, cy + 150, GRIS, 1.3, doble=True, etiqueta="doble", etq_dy=-11)
    lz.check(cx + cw - 46, cy + 150, 16)
    lz.cruz(cx + cw - 20, cy + 150, 16)
    lz.numero(cx + cw - 30, cy + 40, 3, DISTINTO)
    # fila 5: composición
    fy += fh + g
    fh = y_pie - 8 - fy
    x = M
    wcomp = 930
    cx, cy, cw, ch = _celda(lz, x, fy, wcomp, fh, "franja · cabecera_columna · chip_comparacion")
    hf = (ch - 40) / 2
    xi = lz.franja(cx, cy, cw, hf, "pave", "PAVE")
    colw = (cx + cw - xi - 20) / 3
    for k, (t, sub) in enumerate((("Entrada", "vídeo + cajas por jugador"), ("Etapa 1 · TAAD", "visión por jugador"),
                                  ("Etapa 2 · DST", "estado del juego"))):
        lz.cabecera_columna(xi + k * (colw + 10), cy + 10, colw, t, "pave", sub, paso=k + 1)
    yc = cy + hf + 6
    for k, (sg, t) in enumerate((("=", "**Igual:** mismo vídeo de entrada"),
                                 ("≠", "**Distinto:** imagen entera frente a recortes"),
                                 ("≈", "**Parecido:** atención entre jugadores"))):
        lz.chip_comparacion(xi + k * (colw + 10), yc, sg, t, colw)
    yn = cy + hf + 40
    xi2 = lz.franja(cx, yn, cw, hf, "nuestro", "NUESTRO")
    for k, (t, sub) in enumerate((("Entrada", "vídeo entero"), ("Etapa 1 · T-DEED", "imagen completa"),
                                  ("Etapa 2 · estado del juego", "curvas + posiciones"))):
        lz.cabecera_columna(xi2 + k * (colw + 10), yn + 10, colw, t, "nuestro", sub, paso=k + 1)
    x += wcomp + g
    wpan = 330
    cx, cy, cw, ch = _celda(lz, x, fy, wpan, fh, "panel_en_llano()")
    lz.panel_en_llano(cx, cy, cw, [(1, "Recortes", "PAVE sigue a cada jugador con su caja y mira solo ese trozo.",
                                    ESTILOS["pave"]["stroke"]),
                                   (2, "Imagen entera", "T-DEED mira el fotograma completo.", ESTILOS["nuestro"]["stroke"]),
                                   (3, "Estado del juego", "posiciones y velocidades de todos en cada instante.",
                                    DISTINTO)])
    x += wpan + g
    cx, cy, cw, ch = _celda(lz, x, fy, W - M - x, fh, "aviso · caja_texto · insignia")
    a = lz.aviso(cx, cy, cw, "el 67,2 se apoya en una fuga de la etiqueta en la imputación de FOOTPASS (§7.42).",
                 "Ojo:")
    a += lz.caja_texto(cx, cy + a + 8, cw, "Caja de texto", "Párrafo con **negrita** en línea y envoltura medida con "
                       "la fuente real.", "base", 12.5, 14, insignia=("v2", TINTA)) + 16
    wi = lz.insignia(cx, cy + a, "PCBAS 2026", ESTILOS["pave"]["stroke"])
    wi += lz.insignia(cx + wi + 8, cy + a, "solo informe de 2 páginas", ESTILOS["pave"]["stroke"], hueco=True) + 8
    lz.insignia(cx + wi + 8, cy + a, "SNB_tv3", ESTILOS["nuestro"]["stroke"])
    return guardar(lz, ruta_base)


if __name__ == "__main__":
    SCRATCH = Path("/tmp/claude-1000/-media-dd1-Projects-Vicen--Sports-Classification/"
                   "f2947577-6ad8-4452-bf09-ec1db6f8f089/scratchpad/previews")
    svg, png = muestrario(SCRATCH / "muestrario")
    pdf = pdf_de_svgs([svg], SCRATCH / "muestrario.pdf", "Muestrario de esquemas comparados")
    print("ok", svg, png, pdf)
