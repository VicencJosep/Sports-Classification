"""Esquemas técnicos de PAVE (ganador de PCBAS 2026) y de nuestra cadena equivalente (T-DEED `SNB_tv3` + «estado del juego»).

Es la v1 (18-12-2026), conservada tal cual; la v2 (4 láminas comparadas pieza a pieza, con explicación en llano) es
`scripts/esquema_comparado/` (generar con `scripts/esquema_comparado/generar.py`).

Dibuja dos láminas A3 apaisadas en SVG, las convierte a PDF y PNG con PyMuPDF y monta un Word con las dos. Fuentes de las
cifras: arXiv 2606.28389 (informe de PAVE, 2 páginas), `docs/estado_del_arte/pave_valoracion.md` §1,
`docs/comparativa_benchmark/7.41_estado_juego_footpass.md`, `scripts/estado_juego/modelo.py` y `models/tdeed/SNB_tv3/args.json`.

Salida en `docs/estado_del_arte/pave_esquema/v1/`: `1_pave.svg|png`, `2_nuestro.svg|png`, `esquemas_pave.pdf`, `esquemas_pave.docx`.
La figura 1 del paper (recorte) se lee de `pave_fig1_paper.png` en la carpeta padre (`pave_esquema/`).

Uso (host o contenedor; necesita `pymupdf` y `python-docx`, p. ej. `pip install --target /tmp/pylib pymupdf python-docx`):
    PYTHONPATH=/tmp/pylib python3 scripts/esquema_pave.py
"""
from __future__ import annotations

import base64
import textwrap
from pathlib import Path

import fitz  # PyMuPDF

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "docs/estado_del_arte/pave_esquema/v1"       # v1; la v2 escribe en la carpeta padre
FIG_PAPER = SALIDA.parent / "pave_fig1_paper.png"

W_SVG, H_SVG = 1680, 1188          # unidades del dibujo (A3 apaisado = 1190 × 842 pt → 1 unidad = 0,708 pt)
FONT = "Helvetica"
MONO = "Courier"

ESTILOS = {
    "base": dict(fill="#eef2f8", stroke="#4f6484", texto="#1c2a3a", badge=None),
    "pave": dict(fill="#fff1df", stroke="#d7822a", texto="#3a2410", badge=("PAVE", "#d7822a")),
    "data": dict(fill="#f4f4f4", stroke="#7a7a7a", texto="#222", badge=None),
    "out": dict(fill="#fdf6d6", stroke="#b8960c", texto="#3a3000", badge=None),
    "ours": dict(fill="#e4f3e8", stroke="#2e7d4f", texto="#12301d", badge=("NUESTRO", "#2e7d4f")),
    "off": dict(fill="#f6f6f6", stroke="#b5b5b5", texto="#8a8a8a", badge=("NO USADO", "#9a9a9a")),
    "nota": dict(fill="#ffffff", stroke="#cfcfcf", texto="#444", badge=None),
}


class Lienzo:
    """SVG mínimo con lo que MuPDF renderiza bien (sin `marker`, sin `stroke-dasharray`, sin CSS)."""

    def __init__(self) -> None:
        self.e: list[str] = [f'<rect width="{W_SVG}" height="{H_SVG}" fill="#ffffff"/>']

    # ---- primitivas -------------------------------------------------------------------------------------------
    def rect(self, x, y, w, h, fill, stroke, sw=1.6, rx=8, opacity=1.0) -> None:
        self.e.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
                      f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>')

    def text(self, x, y, s, size=12.5, color="#222", bold=False, italic=False, anchor="start", mono=False) -> None:
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        extra = (' font-weight="bold"' if bold else "") + (' font-style="italic"' if italic else "")
        fam = MONO if mono else FONT
        self.e.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" fill="{color}" '
                      f'text-anchor="{anchor}"{extra}>{s}</text>')

    def linea(self, x1, y1, x2, y2, color="#555", sw=1.4) -> None:
        self.e.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"/>')

    def discontinua(self, x1, y1, x2, y2, color="#999", sw=1.4, d=6, g=5) -> None:
        """Línea a trazos dibujada a mano (MuPDF ignora stroke-dasharray)."""
        import math
        L = math.hypot(x2 - x1, y2 - y1)
        if L == 0:
            return
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        t = 0.0
        while t < L:
            t2 = min(L, t + d)
            self.linea(x1 + ux * t, y1 + uy * t, x1 + ux * t2, y1 + uy * t2, color, sw)
            t = t2 + g

    def punta(self, x, y, dx, dy, color, tam=9) -> None:
        """Triángulo de flecha en (x, y) apuntando en la dirección (dx, dy) unitaria."""
        px, py = -dy, dx
        pts = [(x, y), (x - dx * tam + px * tam * 0.55, y - dy * tam + py * tam * 0.55),
               (x - dx * tam - px * tam * 0.55, y - dy * tam - py * tam * 0.55)]
        self.e.append('<polygon points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'" fill="{color}"/>')

    def flecha(self, puntos, color="#444", sw=2.0, etiqueta=None, etiqueta_pos=None, discont=False) -> None:
        """Polilínea con punta en el último tramo. `puntos` = [(x, y), ...]."""
        for (x1, y1), (x2, y2) in zip(puntos, puntos[1:]):
            (self.discontinua if discont else self.linea)(x1, y1, x2, y2, color, sw)
        (x1, y1), (x2, y2) = puntos[-2], puntos[-1]
        import math
        L = math.hypot(x2 - x1, y2 - y1) or 1
        self.punta(x2, y2, (x2 - x1) / L, (y2 - y1) / L, color)
        if etiqueta:
            ex, ey = etiqueta_pos or ((x1 + x2) / 2, (y1 + y2) / 2 - 6)
            self.text(ex, ey, etiqueta, 10.5, "#555", italic=True, anchor="middle")

    def imagen(self, x, y, w, h, ruta: Path) -> None:
        b64 = base64.b64encode(ruta.read_bytes()).decode()
        self.e.append(f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                      f'xlink:href="data:image/png;base64,{b64}"/>')

    # ---- caja con título y párrafos ------------------------------------------------------------------------------
    def caja(self, x, y, w, titulo, lineas, estilo="base", size=12.5, tsize=14, pad=10, badge=None, mono_lineas=()) -> float:
        """Dibuja la caja ajustando la altura al texto; devuelve la altura. `lineas` admite '' como separador y
        prefijos: '•' viñeta, '#' resaltado en negrita, '~' itálica gris."""
        st = ESTILOS[estilo]
        cpl = int((w - 2 * pad) / (size * 0.52))          # caracteres por línea
        filas: list[tuple[str, dict]] = []
        for ln in lineas:
            if ln == "":
                filas.append(("", {}))
                continue
            attrs: dict = {}
            sangria = ""
            if ln.startswith("•"):
                sangria = "  "
            elif ln.startswith("#"):
                ln, attrs = ln[1:].strip(), {"bold": True}
            elif ln.startswith("~"):
                ln, attrs = ln[1:].strip(), {"italic": True, "color": "#666"}
            partes = textwrap.wrap(ln, cpl, subsequent_indent=sangria) or [""]
            filas += [(p, attrs) for p in partes]
        lh = size * 1.32
        b = badge or st["badge"]
        bw = (len(b[0]) * 7.2 + 14) if b else 0
        tit = textwrap.wrap(titulo, int((w - 2 * pad - bw - 8) / (tsize * 0.56))) if titulo else []
        h = pad + len(tit) * tsize * 1.3 + len(filas) * lh + pad - (lh * 0.3)
        self.rect(x, y, w, h, st["fill"], st["stroke"])
        cy = y + pad
        for i, t in enumerate(tit):
            cy += tsize
            self.text(x + pad, cy, t, tsize, st["texto"], bold=True)
            cy += tsize * 0.3
        if b:
            etq, col = b
            self.rect(x + w - bw - 6, y + 5, bw, 17, col, col, rx=5)
            self.text(x + w - bw / 2 - 6, y + 17.3, etq, 10.5, "#fff", bold=True, anchor="middle")
        for p, attrs in filas:
            cy += lh
            if p == "":
                cy -= lh * 0.45
                continue
            self.text(x + pad, cy, p, size, attrs.get("color", st["texto"]), bold=attrs.get("bold", False),
                      italic=attrs.get("italic", False), mono=p.strip() in mono_lineas)
        return h

    def columna(self, x, w, y0, cajas, gap=22, color_flecha="#444") -> list[tuple[float, float]]:
        """Apila cajas con flechas verticales; cada caja = dict(titulo, lineas, estilo, ...). Devuelve (y, h) de cada una."""
        pos = []
        y = y0
        for i, c in enumerate(cajas):
            h = self.caja(x, y, w, c.get("titulo"), c.get("lineas", []), c.get("estilo", "base"), c.get("size", 12.5),
                          c.get("tsize", 14), badge=c.get("badge"))
            pos.append((y, h))
            if i < len(cajas) - 1:
                self.flecha([(x + w / 2, y + h), (x + w / 2, y + h + gap - 2)], color_flecha,
                            etiqueta=c.get("salida"), etiqueta_pos=(x + w / 2 + 8, y + h + gap / 2 + 4) if c.get("salida") else None)
                if c.get("salida"):
                    self.e.pop()  # quita la etiqueta centrada y la pone a la derecha de la flecha
                    self.text(x + w / 2 + 10, y + h + gap / 2 + 4, c["salida"], 10.5, "#555", italic=True)
            y += h + gap
        return pos

    def cabecera_columna(self, x, w, y, texto, sub=None, color="#1c2a3a") -> None:
        self.rect(x, y, w, 30, color, color, rx=6)
        self.text(x + w / 2, y + 20, texto, 15, "#fff", bold=True, anchor="middle")
        if sub:
            self.text(x + w / 2, y + 46, sub, 11.5, "#555", italic=True, anchor="middle")

    def guardar(self, ruta: Path) -> None:
        ruta.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                        f'width="1190pt" height="842pt" viewBox="0 0 {W_SVG} {H_SVG}">\n' + "\n".join(self.e) + "\n</svg>\n",
                        encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------------
# Geometría común a las dos láminas
XA, WA = 28, 285          # entrada
XB, WB = XA + WA + 46, 372    # etapa 1
XC, WC = XB + WB + 46, 478    # etapa 2
XD, WD = XC + WC + 46, 360    # ensemble / post-proceso
Y_CAB, Y0 = 96, 160


def titulo(c: Lienzo, t: str, sub: str, fuentes: str) -> None:
    c.rect(0, 0, W_SVG, 78, "#1c2a3a", "#1c2a3a", rx=0)
    c.text(28, 34, t, 25, "#fff", bold=True)
    c.text(28, 60, sub, 13.5, "#cfd8e3")
    c.text(W_SVG - 28, H_SVG - 14, fuentes, 10.5, "#777", italic=True, anchor="end")


def leyenda(c: Lienzo, x, y, items) -> None:
    c.text(x, y, "Leyenda", 12, "#333", bold=True)
    cx = x + 70
    for est, etq in items:
        st = ESTILOS[est]
        c.rect(cx, y - 11, 22, 13, st["fill"], st["stroke"], rx=3)
        c.text(cx + 28, y, etq, 11, "#333")
        cx += 28 + len(etq) * 6.2 + 26


def lamina_pave(c: Lienzo) -> None:
    titulo(c, "PAVE — Per-player Attention with agreement-based Voting Ensemble (TAHAKOM) · 1.º en PCBAS 2026",
           "Cadena de dos etapas del baseline de FOOTPASS (TAAD → DST) con tres retoques: transformer temporal por tracklet, "
           "atención entre jugadores en el DST y ensemble de 4 con filtro de acuerdo. Macro-F1: 60,9 val · 58,9 challenge.",
           "Fuentes: arXiv 2606.28389 (PAVE) · arXiv 2511.16183 (FOOTPASS) · pave_valoracion.md §1")

    c.cabecera_columna(XA, WA, Y_CAB, "ENTRADA · dataset FOOTPASS", "todo lo resuelto viene del dataset", "#555")
    c.cabecera_columna(XB, WB, Y_CAB, "ETAPA 1 · TAAD", "Track-Aware Action Detector (Singh et al., WACV 2023) · por tracklet")
    c.cabecera_columna(XC, WC, Y_CAB, "ETAPA 2 · DST", "Denoising Sequence Transduction (Ochin et al., ACIVS 2025) · ventana de 30 s")
    c.cabecera_columna(XD, WD, Y_CAB, "ENSEMBLE · 4 DST", "Weighted Event Fusion + filtro de acuerdo", "#d7822a")

    # ---- columna A: entradas
    pa = c.columna(XA, WA, Y0, [
        dict(titulo="Vídeo broadcast", estilo="data", lineas=[
            "352 × 640 px, 25 fps (versión reducida del dataset).",
            "Clips de 50 fotogramas (2 s) centrados en el tracklet.",
            "~96 mitades de entrenamiento (48 partidos), 6 de validación (game_18/24/47), 6 de challenge (game_0/36/50).",
        ]),
        dict(titulo="Datos tácticos certificados (FIFA EPTS)", estilo="data", lineas=[
            "Por fotograma: 26 huecos de rol fijos = 13 roles tácticos × 2 equipos (siempre 22 de 22 jugadores; huecos rellenados por el pipeline de los autores).",
            "Por jugador: x, y métricos en el campo, vx, vy, visibilidad → 5 canales de estado.",
            "Identidad: equipo (left_to_right), dorsal verificado contra la alineación, rol táctico; caja RoI en la imagen.",
            "~Sin balón. En inferencia PAVE exige esta misma entrada: no detecta ni sigue jugadores.",
        ]),
    ])

    # ---- columna B: TAAD
    pb = c.columna(XB, WB, Y0, [
        dict(titulo="X3D-L (CNN 3D)", lineas=[
            "Clip de 50 fotogramas × 352 × 640 → mapa de rasgos espacio-temporal.",
            "~Baseline de FOOTPASS; ≤ 500 clips por clase y época, con 4-5 tracklets de fondo por acción.",
        ], salida="rasgos (T, H', W', C)"),
        dict(titulo="RoI-Align por jugador y fotograma", lineas=[
            "La caja del tracklet recorta el mapa en cada fotograma → un vector por (jugador, fotograma).",
            "Los tracklets, cajas e identidades vienen de los datos tácticos.",
        ], salida="vector por jugador y fotograma"),
        dict(titulo="Transformer temporal por tracklet", estilo="pave", lineas=[
            "Proyección lineal → d = 256.",
            "L = 4 capas encoder, 8 cabezas, FFN 1024, GELU, pre-norm; posición aprendida (≤ 50 fotogramas).",
            "Proyección → 512 → cabeza lineal + softmax de 9 clases (8 acciones + fondo) por jugador y fotograma.",
            "~Sustituye a la TCN del baseline: clasifica con contexto en vez de fotograma a fotograma.",
        ], salida="logits (50, 9) por tracklet"),
        dict(titulo="Entrenamiento del TAAD", estilo="pave", tsize=13, size=11.5, lineas=[
            "• Peso de la clase fondo 0,05 en la pérdida.",
            "• 4 → 6 tracklets por clip a partir de la época 16.",
            "• Coseno para todo menos X3D (lr fija 5e-5 tras el warmup); ambos lr ÷ √8; warmup 100 pasos sin acumulación; bug del warmup arreglado.",
            "~No publican: pérdida, muestreo, nº de épocas, horas de GPU, código ni pesos.",
        ]),
        dict(titulo="Salida: logits TAAD congelados", estilo="out", lineas=[
            "9 logits por jugador y fotograma para todo el partido. Entrada fija de todos los DST.",
            "~Solo (baseline, test de FOOTPASS): Macro-F1 23,8.",
        ]),
    ])

    # ---- columna C: DST
    pc = c.columna(XC, WC, Y0, [
        dict(titulo="Entrada por fotograma (ventana de 750 fotogramas = 30 s)", lineas=[
            "26 huecos de rol × (5 canales de estado + 9 logits TAAD) = 364 canales por fotograma, + one-hot del fotograma dentro de la ventana.",
            "~El baseline los aplana en un solo vector por fotograma.",
        ], salida="(750, 26, 14)"),
        dict(titulo="Atención por jugador, orden espacial-primero", estilo="pave", lineas=[
            "Reshape a 26 tokens por fotograma. Solo entran los 5 canales de estado (x, y, vx, vy, visibilidad): meter también los logits TAAD rinde peor.",
            "#Stage 1 · espacial: 1 capa transformer encoder, d_p = 64, 4 cabezas, entre los 26 jugadores de cada fotograma.",
            "#Stage 2 · temporal: cada jugador a lo largo de la ventana, posición sinusoidal, otra capa encoder.",
            "Media entre jugadores ⊕ concat logits TAAD del fotograma → proyección → se suma a la entrada del codificador principal.",
            "~Espacial → temporal: +1,9 frente al orden inverso (54,9 → 56,7 en val).",
        ], salida="(750, 512)"),
        dict(titulo="Transformer codificador-decodificador (baseline DST)", lineas=[
            "Codificador: 6 capas, d = 512, 8 cabezas, dropout 0,1.",
            "Decodificador autorregresivo: 6 capas; genera la secuencia de tuplas (fotograma, acción, rol) de la ventana.",
            "Rol + datos tácticos → equipo y dorsal: evento = (fotograma, clase, equipo, dorsal).",
        ], salida="eventos por ventana"),
        dict(titulo="Entrenamiento e inferencia del DST", estilo="pave", tsize=13, size=11.5, lineas=[
            "• lr 2,5e-4 con decaimiento ×0,1 en las épocas 3, 6 y 8; 10 épocas; mejor época por barrido de checkpoints en val.",
            "• τ = 0: sin umbrales por clase (sobreajustan a las 6 mitades de val: 48,0 frente a 48,6 en challenge).",
            "~Un solo DST: 56,7 val · 55,1 challenge.",
        ]),
    ])

    # ---- columna D: ensemble
    pd = c.columna(XD, WD, Y0, [
        dict(titulo="4 DST con la misma atención espacial-primero", estilo="pave", lineas=[
            "A · base: d = 512, 1 capa de atención, d_p = 64 → 0,567",
            "B · d = 768 → 0,571",
            "C · 2 capas de atención, d_p = 128 → 0,572",
            "D · ramas espacial ‖ temporal en paralelo sobre la entrada cruda, sumadas → 0,569",
            "~Macro-F1 en val de cada uno; la diferencia entre ellos es ruido (6 mitades).",
        ], salida="4 listas de eventos por partido"),
        dict(titulo="Weighted Event Fusion", estilo="pave", lineas=[
            "1. Agrupar las predicciones por (equipo, dorsal, clase).",
            "2. Clústeres a ±12 fotogramas, asignación voraz al centro más cercano, por puntuación descendente.",
            "3. Puntuación del clúster = media de los n modelos que lo apoyan × √(n / N).",
            "4. min_models = 2: se descarta lo que solo predice un modelo.",
            "#Excepción: la entrada (tackle, 26 casos en 96 mitades) pasa aunque la vea un solo modelo.",
            "~Probaron NMS, media, máximo y fusión con todas las combinaciones: esta gana siempre.",
        ], salida="eventos finales"),
        dict(titulo="Salida", estilo="out", lineas=[
            "Lista de (fotograma, clase, equipo, dorsal, puntuación) por partido.",
            "Macro-F1 60,9 val · 58,9 challenge (+4,2 sobre el mejor DST solo). La distancia val → challenge baja de ~6 a ~2 puntos: el ensemble reduce varianza.",
        ]),
    ])

    # ---- flechas entre columnas
    ya, ha = pa[0]
    c.flecha([(XA + WA, ya + ha / 2), (XB - 4, ya + ha / 2)], "#444", etiqueta="clips", etiqueta_pos=(XA + WA + 23, ya + ha / 2 - 7))
    yt, ht = pa[1]
    y_bus = max(p[0] + p[1] for p in (pa[-1], pb[-1], pc[-1], pd[-1])) + 26
    xg = XC - 23
    c.flecha([(XA + WA, yt + ht / 2), (XA + WA + 20, yt + ht / 2), (XA + WA + 20, y_bus), (xg + 8, y_bus), (xg + 8, pc[0][0] + 44), (XC - 4, pc[0][0] + 44)],
             "#7a7a7a", etiqueta="datos tácticos (26 × 5 + identidad)", etiqueta_pos=((XA + WA + 20 + xg) / 2, y_bus - 7))
    yo, ho = pb[-1]
    c.flecha([(XB + WB, yo + ho / 2), (xg - 8, yo + ho / 2), (xg - 8, pc[0][0] + 22), (XC - 4, pc[0][0] + 22)], "#b8960c",
             etiqueta="logits TAAD (26 × 9)", etiqueta_pos=(xg - 8, yo + ho / 2 - 7))
    yo2, ho2 = pc[-1]
    c.flecha([(XC + WC, yo2 + ho2 / 2), (XD - 23, yo2 + ho2 / 2), (XD - 23, pd[0][0] + 30), (XD - 4, pd[0][0] + 30)], "#d7822a",
             etiqueta="×4 entrenamientos", etiqueta_pos=(XD - 23, yo2 + ho2 / 2 - 7))

    # ---- franja inferior
    yb = y_bus + 22
    c.linea(28, yb - 8, W_SVG - 28, yb - 8, "#ccc", 1)
    c.caja(28, yb, 520, "Progresión publicada (Macro-F1 val · challenge)", [
        "DST con el TAAD mejorado  ·····················  54,1 · 48,6",
        "+ atención por jugador  ·························  54,9 · —",
        "+ orden espacial-primero  ······················  56,7 · 55,1",
        "+ ensemble de 4 con filtro de acuerdo  ·······  60,9 · 58,9",
        "",
        "F1 por clase del ensemble en val: conducción 83,9 · pase 84,0 · centro 76,4 · banda 82,8 · tiro 67,7 · cabezazo 45,0 · entrada 12,3 · bloqueo 35,4.",
        "~Baselines de FOOTPASS en su test: TAAD solo 23,8 → + GNN de posiciones 34,5 → + DST 46,4: el estado del juego vale más que la visión por jugador.",
    ], "nota", size=11.5, tsize=13)
    c.caja(570, yb, 470, "Métrica y protocolo de PCBAS 2026", [
        "Macro-F1 sobre 8 clases (pase, conducción, cabezazo, centro, saque de banda, tiro, bloqueo, entrada), tolerancia ±12 fotogramas (0,48 s).",
        "Un acierto exige fotograma, clase, equipo y dorsal: la salida es «quién hace qué y cuándo».",
        "Val = 6 mitades (game_18/24/47); challenge = game_0/36/50 sin etiquetas públicas.",
        "",
        "#Lo que el informe no da: pérdidas, muestreo de clips, longitud de ventana del TAAD, horas de GPU, código y pesos (el baseline sí es público, sin pesos).",
    ], "nota", size=11.5, tsize=13)
    # figura del paper
    fx, fy, fw = 1062, yb, 590
    fh = fw * 743 / 950 * 0.50
    c.rect(fx, fy, fw, fh + 48, "#fff", "#cfcfcf")
    c.text(fx + 10, fy + 18, "Figura 1 del informe de PAVE (su único esquema): codificador del DST con atención espacial-primero", 11.5, "#333", bold=True)
    c.imagen(fx + (fw - fh * 950 / 743) / 2, fy + 26, fh * 950 / 743, fh, FIG_PAPER)
    c.text(fx + 10, fy + fh + 40, "El decodificador (no dibujado) genera autorregresivamente las tuplas (fotograma, acción, rol).", 10.5, "#666", italic=True)
    leyenda(c, 28, H_SVG - 14, [("data", "entrada del dataset"), ("base", "baseline de FOOTPASS que PAVE conserva"),
                                ("pave", "aportación de PAVE"), ("out", "salida de una etapa")])


def lamina_nuestra(c: Lienzo) -> None:
    titulo(c, "La misma cadena con nuestro T-DEED: SNB_tv3 en el papel del TAAD + segunda etapa «estado del juego» (§7.41)",
           "Lo verde sustituye a PAVE; lo gris tachado es de PAVE y no se usa. Mismos 3 partidos de validación y misma métrica (solo clase). "
           "Macro-F1@0,15: 66,7 (media de 2 semillas) frente a 60,9 de PAVE y 54,7 del spotter solo.",
           "Fuentes: 7.41_estado_juego_footpass.md · scripts/estado_juego/modelo.py · models/tdeed/SNB_tv3/args.json · T-DEED arXiv 2404.05392")

    c.cabecera_columna(XA, WA, Y_CAB, "ENTRADA", "vídeo nuestro; posiciones aún de FOOTPASS (techo)", "#555")
    c.cabecera_columna(XB, WB, Y_CAB, "ETAPA 1 · T-DEED SNB_tv3", "imagen completa, sin jugador · sustituye al TAAD", "#2e7d4f")
    c.cabecera_columna(XC, WC, Y_CAB, "ETAPA 2 · «ESTADO DEL JUEGO»", "scripts/estado_juego/modelo.py · sustituye al DST", "#2e7d4f")
    c.cabecera_columna(XD, WD, Y_CAB, "SIN ENSEMBLE · post-proceso", "un modelo + el arnés oficial", "#2e7d4f")

    pa = c.columna(XA, WA, Y0, [
        dict(titulo="Vídeo de TV", estilo="data", lineas=[
            "Full HD 1920 × 1080, 25 fps (FOOTPASS val / nuestros partidos).",
            "T-DEED lo lee al vuelo (PyAV), lo reescala a 796 × 448 y toma 1 de cada 2 fotogramas → 12,5 Hz.",
            "Partido entero, sin recortes por tracklet ni por jugador.",
        ]),
        dict(titulo="Posiciones de los 22 (FOOTPASS)", estilo="data", badge=("TECHO", "#555"), lineas=[
            "Por paso (12,5 Hz) y jugador: x, y (campo 0-1), vx, vy, equipo, en plano, centro y alto de la caja en la imagen, rol táctico (1-13) y máscara de hueco.",
            "Mismo h5 que usa PAVE; de los 22 solo 6-11 están en plano (media 7,9).",
            "~Después: degradarlas como nuestro tracking (degradar.py) y sustituirlas por él (BoT-SORT + OSNet, PnLCalib). Sin balón en §7.41; nuestro YOLO (balon.py) puede entrar como token.",
        ]),
    ])

    pb = c.columna(XB, WB, Y0, [
        dict(titulo="Clip de 100 fotogramas a paso 2 (8 s) → RegNetY-800MF + GSF", estilo="ours", lineas=[
            "100 × 796 × 448 RGB, ventanas deslizantes sobre todo el partido (8 s de imagen completa; PAVE: 2 s de un jugador recortado).",
            "Red 2D por fotograma con módulos Gate-Shift-Fuse en la mitad final (1/4 de los canales) para el contexto corto; pooling global → un token por fotograma, d = 768.",
        ], salida="(100, 768)"),
        dict(titulo="Codificador-decodificador temporal SGP", estilo="ours", lineas=[
            "Posición temporal aprendida. Encoder: B = 2 bloques SGP (ks = 9, r = 4) + max-pool k = 2 (100 → 50 → 25); SGP en el cuello.",
            "Decoder: 2 bloques SGP-Mixer que suben ×2 e integran los skips → vuelve a 100 tokens (precisión de fotograma).",
            "~Convoluciones que separan tokens vecinos, sin el rank-loss del transformer.",
        ], salida="(100, 768)"),
        dict(titulo="Cabezas", estilo="ours", lineas=[
            "#BAS: 12 acciones + fondo = 13 (softmax), afinada.  SoccerNet-v2: 17 + fondo = 18, congelada (challenge2).",
            "#Desplazamiento: 1 valor por fotograma (radio 4, MSE) que corrige el instante.",
        ], salida="(100, 13) + (100, 18) + (100, 1)"),
        dict(titulo="Receta de SNB_tv3", estilo="ours", tsize=13, size=11.5, badge=("AFINADO", "#2e7d4f"), lineas=[
            "• Parte de SoccerNetBall_challenge2 (T-DEED del reto 2024); clips al vuelo FOOTPASS 0,5 · SN-BAS 0,33 · SoccerTrack 0,17, p(evento) 0,6.",
            "• 4000 clips × 2 épocas, batch 4, lr 1e-4, 2 GPU (DDP); pérdida de conjunto en la cabeza BAS, MSE del desplazamiento, mixup.",
        ]),
        dict(titulo="Salida: caché <vídeo>.tdeed.SNB_tv3.npz", estilo="out", lineas=[
            "31 curvas de probabilidad por paso (13 BAS + 18 SN-v2) a 12,5 Hz, partido entero. Congelado para la etapa 2.",
            "~Solo (oficial, FOOTPASS val): 54,7 · sin «quién»: una curva global, no 9 logits por jugador.",
        ]),
    ])

    pc = c.columna(XC, WC, Y0, [
        dict(titulo="Entrada por paso (ventana W = 384 pasos = 30,7 s)", estilo="ours", lineas=[
            "Rama de posiciones: jug (W, 22, 9) + rol (W, 22) + máscara (W, 22).",
            "Rama del spotter: spot (W, 31) = las curvas de SNB_tv3.",
            "~El balón (cx, cy, conf) puede entrar como token 23 con rol 14 (opcional).",
        ]),
        dict(titulo="Rama de posiciones: atención entre los 22 + token «campo»", estilo="ours", lineas=[
            "Normalización (x, y → [−1, 1]; vx, vy ÷ σ medida; caja a cero si no está en plano) ⊕ embedding de rol (15 × 16) → lineal → d_p = 64. Token «campo» aprendido siempre presente; huecos vacíos enmascarados.",
            "#Transformer encoder: 2 capas, d_p = 64, 4 cabezas, FFN 128, pre-norm, sobre los 23 tokens de cada paso.",
            "concat(token campo, media de los jugadores) = 128 → lineal → d = 192.",
            "~Como el Stage 1 de PAVE, con 22 jugadores + campo en vez de 26 huecos de rol y sin etapa temporal por jugador.",
        ], salida="(W, 192)"),
        dict(titulo="Rama del spotter", estilo="ours", lineas=[
            "[p, log(p + 1e-3)] de las 31 curvas = 62 → lineal → d = 192.",
            "~Hace de «logits TAAD»: una sola curva por clase para todo el fotograma.",
        ], salida="(W, 192)"),
        dict(titulo="Fusión y transformer temporal", estilo="ours", lineas=[
            "Suma de las dos ramas → LayerNorm → + posición temporal aprendida (384 × 192).",
            "#Transformer encoder temporal: 4 capas, d = 192, 8 cabezas, FFN 768, pre-norm, dropout 0,1.",
            "Cabeza: LN → Dropout → lineal → 9 logits (fondo + 8 clases de PCBAS) por paso → softmax.",
            "2,6 M de parámetros. Sin decodificador autorregresivo ni salida de rol, equipo o dorsal.",
        ], salida="(W, 9)"),
        dict(titulo="Entrenamiento (entrenar.py)", estilo="ours", tsize=13, size=11.5, lineas=[
            "• 42 partidos de train; 6 de reserva fijos (game_10, 21, 23, 32, 38, 45) para parar y elegir época; val solo se mide (PAVE elige en val).",
            "• Etiqueta densa ±2 pasos; entropía cruzada sin pesos; AdamW 3e-4, 1 época de calentamiento + coseno; espejo izquierda-derecha.",
            "• Batch 32 ventanas, 30 épocas, paciencia 8; ~1 min por época en una 5060 Ti (25-45 min por carrera).",
        ]),
    ])

    pd = c.columna(XD, WD, Y0, [
        dict(titulo="4 DST + Weighted Event Fusion", estilo="off", lineas=[
            "Ensemble de variantes, filtro de acuerdo min_models = 2 y excepción de la entrada.",
            "~§7.33: trasladado a nuestros spotters no sale del ruido en TV (86,9 frente a 86,3) y el umbral por clase tampoco (82,1 frente a 82,3). Un solo modelo.",
        ]),
        dict(titulo="Inferencia por ventanas", estilo="ours", lineas=[
            "Ventanas de 384 pasos con solape de W/2; media de los logits en el solape → softmax → (T, 9).",
            "Se exporta en el formato de T-DEED: <vídeo>.tdeed.EJ_<nombre>.npz (13 clases BAS, stride 2, fps).",
        ], salida="caché EJ_ambas"),
        dict(titulo="Arnés oficial (el mismo que mide a SNB_tv3)", estilo="ours", lineas=[
            "eval_bas.py --dataset pcbas --merge-high-pass: pase + pase alto en una clase, máximos locales por clase (NMS ±6 pasos), umbral 0,15.",
            "oficial.py: Macro-F1@0,15 de PCBAS, ±12 fotogramas, solo clase; compara con SNB_tv3, SNB_tv3L y PAVE.",
            "~Diferencia con PAVE: no se exige equipo ni dorsal (nuestra salida no los tiene).",
        ], salida="Macro-F1 oficial"),
        dict(titulo="Salida", estilo="out", lineas=[
            "Lista de (paso, clase, puntuación) por partido.",
            "#66,7 Macro-F1@0,15 en FOOTPASS val (67,2 / 66,2 por semilla).",
        ]),
    ])

    ya, ha = pa[0]
    c.flecha([(XA + WA, ya + ha / 2), (XB - 4, ya + ha / 2)], "#444", etiqueta="vídeo", etiqueta_pos=(XA + WA + 23, ya + ha / 2 - 7))
    yt, ht = pa[1]
    y_bus = max(p[0] + p[1] for p in (pa[-1], pb[-1], pc[-1], pd[-1])) + 26
    xg = XC - 23
    c.flecha([(XA + WA, yt + ht / 2), (XA + WA + 20, yt + ht / 2), (XA + WA + 20, y_bus), (xg + 8, y_bus), (xg + 8, pc[0][0] + 24), (XC - 4, pc[0][0] + 24)],
             "#7a7a7a", etiqueta="posiciones (22 × 9) + rol + máscara", etiqueta_pos=((XA + WA + 20 + xg) / 2, y_bus - 7))
    yo, ho = pb[-1]
    c.flecha([(XB + WB, yo + ho / 2), (xg - 8, yo + ho / 2), (xg - 8, pc[0][0] + 46), (XC - 4, pc[0][0] + 46)], "#b8960c")
    yo2, ho2 = pc[-1]
    c.flecha([(XC + WC, yo2 + ho2 / 2), (XD - 23, yo2 + ho2 / 2), (XD - 23, pd[1][0] + 30), (XD - 4, pd[1][0] + 30)], "#2e7d4f",
             etiqueta="1 modelo", etiqueta_pos=(XD - 23, yo2 + ho2 / 2 - 7))
    # tachado de la caja «no usado»
    y_off, h_off = pd[0]
    c.linea(XD + 8, y_off + 8, XD + WD - 8, y_off + h_off - 8, "#c0392b", 2.2)
    c.linea(XD + WD - 8, y_off + 8, XD + 8, y_off + h_off - 8, "#c0392b", 2.2)

    yb = y_bus + 22
    c.linea(28, yb - 8, W_SVG - 28, yb - 8, "#ccc", 1)
    c.caja(28, yb, 560, "Correspondencia pieza a pieza (PAVE → nosotros)", [
        "TAAD: X3D-L + RoI-Align + transformer por tracklet, 9 logits por jugador  →  T-DEED SNB_tv3: imagen completa, 31 curvas globales.",
        "DST: 26 huecos de rol, atención espacial → temporal por jugador, enc-dec 6 + 6 capas d = 512 autorregresivo  →  atención entre 22 + campo (2 capas, d = 64) + transformer temporal (4 capas, d = 192), clasificación densa por paso.",
        "Ensemble de 4 DST + filtro de acuerdo  →  nada: un modelo, NMS y umbral del arnés.",
        "Salida (fotograma, clase, equipo, dorsal)  →  (paso, clase): falta el «quién» que exige PCBAS.",
    ], "nota", size=11, tsize=12.5)
    c.caja(610, yb, 560, "Resultados §7.41 (FOOTPASS val, Macro-F1@0,15, ±12 fotogramas, solo clase)", [
        "PAVE (ensemble, exige equipo y dorsal)  ···························  60,9",
        "SNB_tv3 solo (producción) · SNB_tv3L solo  ···················  54,7 · 57,5",
        "(ii) solo posiciones, sin imagen  ·······························  54,7",
        "(i) solo curvas de SNB_tv3 (control, mismo modelo)  ·······  61,9 / 60,6",
        "#(iii) curvas + posiciones (2 semillas)  ···························  67,2 / 66,2",
        "Las posiciones valen (iii) − (i) = +5,4; el control gana +6,6 a producción por calibrar las curvas y mirar 30 s. Por clase (producción → iii): banda 57 → 90, pase 74 → 88, conducción 64 → 84, centro 69 → 74, cabezazo 67 → 72; tiro 64-68 sin cambio; entrada ruido (26 casos).",
    ], "nota", size=11, tsize=12.5)
    c.caja(1192, yb, 460, "Salvedades y siguientes pasos", [
        "Techo, no producto: posiciones certificadas (22 de 22, equipo y rol correctos). Nuestro tracking ve 6-11 jugadores, acierta el equipo un 62-68 % en juveniles y calibra el 34-71 % de los fotogramas en TV. Sin balón; 2 semillas; una receta; en dominio.",
        "#Paso 2: degradar las posiciones como nuestro tracking. Paso 3: nuestro tracking real. Paso 4: mejorar el tracking donde la etapa 2 lo pida.",
    ], "nota", size=11, tsize=12.5)
    leyenda(c, 28, H_SVG - 14, [("data", "entrada"), ("ours", "sustituido por nosotros"), ("off", "pieza de PAVE no usada"),
                                ("out", "salida de una etapa")])


def docx(png1: Path, png2: Path, ruta: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Cm, Pt

    d = Document()
    s = d.sections[0]
    s.orientation = WD_ORIENT.LANDSCAPE
    s.page_width, s.page_height = Cm(42.0), Cm(29.7)      # A3 apaisado
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, m, Cm(1.2))
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)
    for png, cab, pie in (
        (png1, "1. PAVE: cómo funciona (ganador de PCBAS 2026)",
         "Cadena TAAD → DST → ensemble del informe arXiv 2606.28389 con el detalle del baseline de FOOTPASS. Naranja = aportación de PAVE."),
        (png2, "2. La misma cadena con nuestro T-DEED (§7.41)",
         "Verde = lo que sustituimos: SNB_tv3 en el papel del TAAD y la segunda etapa «estado del juego» en el del DST; gris tachado = ensemble de PAVE, no usado."),
    ):
        d.add_heading(cab, level=1)
        d.add_picture(str(png), width=Cm(39.4))
        p = d.add_paragraph(pie)
        p.runs[0].italic = True
        d.add_page_break()
    d.add_heading("Ficheros", level=2)
    d.add_paragraph("SVG editables y PDF en docs/estado_del_arte/pave_esquema/v1/; se regeneran con scripts/esquema_pave.py.")
    d.save(str(ruta))


def main() -> None:
    SALIDA.mkdir(parents=True, exist_ok=True)
    pdf = fitz.open()
    pngs = []
    for nombre, fn in (("1_pave", lamina_pave), ("2_nuestro", lamina_nuestra)):
        c = Lienzo()
        fn(c)
        svg = SALIDA / f"{nombre}.svg"
        c.guardar(svg)
        d = fitz.open(str(svg))
        pag = fitz.open("pdf", d.convert_to_pdf())
        pdf.insert_pdf(pag)
        png = SALIDA / f"{nombre}.png"
        pag[0].get_pixmap(dpi=200).save(str(png))
        pngs.append(png)
        print("ok", svg.name, png.name)
    pdf.set_metadata({"title": "Esquemas PAVE y nuestra cadena T-DEED + estado del juego", "author": "Sports-Classification"})
    pdf.save(str(SALIDA / "esquemas_pave.pdf"), deflate=True)
    docx(pngs[0], pngs[1], SALIDA / "esquemas_pave.docx")
    print("ok esquemas_pave.pdf esquemas_pave.docx")


if __name__ == "__main__":
    main()
