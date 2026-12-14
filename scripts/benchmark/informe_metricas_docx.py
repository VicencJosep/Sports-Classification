# -*- coding: utf-8 -*-
"""Recopila en un Word las métricas (P / R / F1 y umbral) de seis spotters en ocho conjuntos.

Fuentes: output/radiografia/<conjunto>/<conjunto>.md (§1 global y §2 por clase, umbral global óptimo) y
output/eventos_amateur/<partido>_tv3.eval.json (umbral cruzado por minutos y umbral trasladado desde Vandalia).
No calcula nada nuevo: solo lee y ordena. Ejecutar en el contenedor: python scripts/benchmark/informe_metricas_docx.py (necesita python-docx: pip install python-docx)
"""
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RAIZ = Path(__file__).resolve().parents[2]
RADIO = RAIZ / "output/radiografia"
AMATEUR = RAIZ / "output/eventos_amateur"
SALIDA = RAIZ / "output/informes/informe_metricas_spotters_2026-12-12.docx"

MODELOS = [  # (clave en la radiografía / JSON, nombre corto, nombre largo)
    ("SoccerNetBall_challenge2", "T-DEED grande", "T-DEED grande (`SoccerNetBall_challenge2`, producción)"),
    ("SoccerNetBall_test", "T-DEED pequeño", "T-DEED pequeño (`SoccerNetBall_test`, 200MF)"),
    ("AdaSpot_big", "AdaSpot-b", "AdaSpot-b (`SoccerNetBall_big`)"),
    ("AdaSpot_small", "AdaSpot-s", "AdaSpot-s (`SoccerNetBall_small`)"),
    ("SNB_tv3", "SNB_tv3", "SNB_tv3 (T-DEED afinado en TV, fase 1)"),
    ("SNB_pano1", "SNB_pano1", "SNB_pano1 (T-DEED afinado en panorámica)"),
]

CONJUNTOS_TV = [
    ("efl_val", "Middlesbrough–Preston", "SN-BAS val (EFL), 1 partido, 720p 25 fps"),
    ("efl_test", "Stoke + Reading", "SN-BAS test oficial (EFL), 2 partidos, 720p 25 fps"),
    ("pcbas", "FOOTPASS val", "SN-PCBAS 2026 val, 3 partidos, 1080p"),
    ("st2", "SoccerTrack v2 eval", "cámara virtual vcam796vl1 sobre panorámica fija, 2 partidos (4 partes)"),
]
CONJUNTOS_AMATEUR = [
    ("vandalia", "Vandalia–Colomera, 2.ª parte", "1.ª Andaluza sénior; 1080p a 29,97 fps; cámara elevada con operador que sigue el balón; anotado a ciegas; papel: ajuste"),
    ("la_roca", "La Roca–Montmeló, 1.ª parte", "3.ª Catalana; 1080p30 desde 4K60; cámara con operador, zum y paneos; anotado a ciegas; papel: evaluación"),
    ("mallorca", "Mallorca–Barcelona juvenil, 2.ª parte", "cámara baja tras cristal; verdad anotada corrigiendo la salida de producción (sesgada a su favor)"),
    ("espanyol", "Espanyol–Damm juvenil, 1.ª parte", "cámara elevada; 30 fps; verdad anotada corrigiendo la salida de producción (sesgada a su favor)"),
]
JSON_AMATEUR = {"vandalia": "vandalia_tv3", "la_roca": "la_roca_tv3", "mallorca": "mallorca_tv3", "espanyol": "espanyol_tv3"}

CLASES = [  # (etiqueta SN-BAS, nombre en castellano)
    ("PASS", "Pase"), ("DRIVE", "Conducción"), ("HIGH PASS", "Pase alto"), ("HEADER", "Cabezazo"), ("SHOT", "Tiro"),
    ("CROSS", "Centro"), ("THROW IN", "Saque de banda"), ("OUT", "Fuera"), ("FREE KICK", "Falta (libre directo)"),
    ("GOAL", "Gol"),
]
EXCLUIDAS = ["BALL PLAYER BLOCK (bloqueo)", "PLAYER SUCCESSFUL TACKLE (entrada)"]


# ----------------------------------------------------------------------------- lectura
def _celdas(linea):
    return [c.strip() for c in linea.strip().strip("|").split("|")]


def _modelo(celda):
    m = re.search(r"`([^`]+)`", celda)
    return m.group(1) if m else celda.strip()


def leer_radiografia(conjunto):
    """Devuelve (cabecera, global{modelo: dict}, por_clase{modelo: {clase: (P,R,F1)}}, gt{clase: n})."""
    texto = (RADIO / conjunto / f"{conjunto}.md").read_text(encoding="utf-8")
    cab = re.search(r"\((\d+) partido\(s\), ([\d.]+) h evaluadas\)", texto)
    partidos, horas = cab.group(1), cab.group(2).replace(".", ",")
    gt_line = re.search(r"Eventos anotados: (.*)\.", texto).group(1)
    gt = {k.strip(): int(v) for k, v in re.findall(r"([A-Z ]+?) (\d+)(?:,|$)", gt_line)}

    s1 = texto.split("## 1.")[1].split("## 2.")[0]
    glob = {}
    for ln in s1.splitlines():
        if not ln.startswith("| `"):
            continue
        c = _celdas(ln)
        glob[_modelo(c[0])] = dict(umbral=c[1], P=c[2], R=c[3], F1=c[4], macro=c[5], umbral_det=c[6],
                                   P_det=c[7], R_det=c[8], F1_det=c[9], clase_bien=c[10], fp_h=c[11])

    s2 = texto.split("## 2.")[1].split("## 3.")[0]
    filas = [ln for ln in s2.splitlines() if ln.startswith("|")]
    cabecera = [_modelo(c) for c in _celdas(filas[0])][2:]
    por_clase = {m: {} for m in cabecera}
    for ln in filas[2:]:
        c = _celdas(ln)
        clase = c[0].strip("*")
        for m, celda in zip(cabecera, c[2:]):
            if celda in ("—", "-", "–", ""):
                por_clase[m][clase] = None
                continue
            mm = re.match(r"(\d+) / (\d+) / (\d+)", celda)
            por_clase[m][clase] = tuple(mm.groups()) if mm else None
    return dict(partidos=partidos, horas=horas), glob, por_clase, gt


def leer_amateur(conjunto):
    """cv (umbral cruzado por minutos alternos) y transfer (umbral de Vandalia) por modelo, en %."""
    ruta = AMATEUR / f"{JSON_AMATEUR[conjunto]}.eval.json"
    if not ruta.exists():
        return {}
    d = json.loads(ruta.read_text())
    out = {}
    for m, v in d["models"].items():
        fila = {}
        if "cv" in v and v["cv"]:
            fila["cv"] = (v["cv"]["thresholds"], [round(x * 100) for x in v["cv"]["total"]])
        if "transfer" in v and v["transfer"] and conjunto != "vandalia":
            fila["transfer"] = (v["transfer"]["threshold"], [round(x * 100) for x in v["transfer"]["total"]])
        out[m] = fila
    return out


def umbral_txt(u):
    if u is None or u == "":
        return ""
    if isinstance(u, (list, tuple)):
        return " / ".join(umbral_txt(x) for x in u)
    return f"{float(u):.2f}".replace(".", ",")


# ----------------------------------------------------------------------------- Word
def sombrear(celda, color="D9E2F3"):
    tcPr = celda._tc.get_or_add_tcPr()
    for viejo in tcPr.findall(qn("w:shd")):
        tcPr.remove(viejo)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def repetir_cabecera(fila):
    trPr = fila._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def fusionar(t, r0, c0, r1, c1, texto, tam, negrita=True, cursiva=False, sombra="D9E2F3"):
    """Fusiona un rango y deja un único texto (python-docx concatena los párrafos al fusionar)."""
    celda = t.cell(r0, c0).merge(t.cell(r1, c1))
    for p in celda.paragraphs[1:]:
        p._element.getparent().remove(p._element)
    p = celda.paragraphs[0]
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run(texto)
    run.font.size = Pt(tam)
    run.bold = negrita
    run.italic = cursiva
    if sombra:
        sombrear(celda, sombra)
    return celda


def tabla(doc, filas, anchos_cm=None, tam=8, cabeceras=1, negrita_col0=True, centrar_desde=1):
    t = doc.add_table(rows=len(filas), cols=len(filas[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, fila in enumerate(filas):
        for j, val in enumerate(fila):
            celda = t.cell(i, j)
            celda.text = ""
            p = celda.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            if j >= centrar_desde:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run("" if val is None else str(val))
            run.font.size = Pt(tam)
            if i < cabeceras or (negrita_col0 and j == 0):
                run.bold = True
            if i < cabeceras:
                sombrear(celda)
        if i < cabeceras:
            repetir_cabecera(t.rows[i])
    if anchos_cm:
        for j, w in enumerate(anchos_cm):
            for fila in t.rows:
                fila.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


def parrafo(doc, texto, tam=10, cursiva=False, despues=6):
    p = doc.add_paragraph()
    r = p.add_run(texto)
    r.font.size = Pt(tam)
    r.italic = cursiva
    p.paragraph_format.space_after = Pt(despues)
    return p


def vinetas(doc, items, tam=10):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(it)
        r.font.size = Pt(tam)
        p.paragraph_format.space_after = Pt(2)


def main():
    datos = {c[0]: leer_radiografia(c[0]) for c in CONJUNTOS_TV + CONJUNTOS_AMATEUR}
    amateur = {c[0]: leer_amateur(c[0]) for c in CONJUNTOS_AMATEUR}

    doc = Document()
    est = doc.styles["Normal"]
    est.font.name = "Calibri"
    est.font.size = Pt(10)
    for nombre, tam in (("Title", 20), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)):
        s = doc.styles[nombre]
        s.font.name = "Calibri"
        s.font.size = Pt(tam)
        s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    for lado in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, lado, Cm(1.5))

    doc.add_heading("Métricas de los detectores de eventos: recopilación", level=0)
    parrafo(doc, "Sports-Classification · 9 de diciembre de 2026, actualizado el 12 · Precisión, recall y F1 de seis modelos en cuatro "
                 "conjuntos públicos de TV y cuatro verdades amateur propias. Recopilación de cifras ya medidas; el 12-12 se añadió "
                 "SNB_tv3 en Stoke + Reading y en SoccerTrack v2" + (" y SNB_pano1 en SoccerTrack v2" if "SNB_pano1" in datos["st2"][1]
                 else "") + " (cachés nuevas, mismo protocolo que los demás).", tam=10, cursiva=True)

    # ------------------------------------------------------------------ 1. alcance y clases
    doc.add_heading("1. Alcance y clases valoradas", level=1)
    parrafo(doc, "Se comparan los dos T-DEED originales (grande y pequeño), los dos AdaSpot públicos (b y s) y nuestros dos "
                 "afinados de T-DEED (SNB_tv3, en TV; SNB_pano1, en cámara panorámica). Los conjuntos son los de la radiografía "
                 "del 6 de diciembre, que midió todos los modelos con el mismo protocolo. Donde un modelo no se ha medido en un "
                 "conjunto, la celda queda en blanco.")
    parrafo(doc, "Clases valoradas (vocabulario de SN-BAS). Cada conjunto solo anota algunas; en cada tabla aparecen las que su "
                 "verdad contiene. Quedan fuera del informe, por funcionar mal en todos los modelos, " + " y ".join(EXCLUIDAS) + ".")
    filas = [["Clase", "Etiqueta SN-BAS", "Quién la anota"]]
    anota = {}
    for ck, _, _ in CONJUNTOS_TV + CONJUNTOS_AMATEUR:
        for cl in datos[ck][3]:
            anota.setdefault(cl, []).append(ck)
    nombre_c = {c[0]: c[1] for c in CONJUNTOS_TV + CONJUNTOS_AMATEUR}
    for et, es in CLASES:
        filas.append([es, et, ", ".join(nombre_c[c] for c in anota.get(et, []))])
    tabla(doc, filas, anchos_cm=[4, 4.5, 18], tam=9, centrar_desde=99)

    # ------------------------------------------------------------------ 2. protocolo
    doc.add_heading("2. Protocolo de medida", level=1)
    vinetas(doc, [
        "Script: scripts/benchmark/radiografia.py sobre las cachés de puntuaciones de cada modelo (CPU). Candidatos con "
        "confianza ≥ 0,01 y supresión de no máximos suave de 12 filas; emparejamiento 1 a 1 por confianza con la verdad a "
        "±0,5 s.",
        "Umbral global: el que maximiza el F1 micro del modelo en ese conjunto (oráculo: el mejor caso posible para cada modelo). "
        "Es el umbral que figura en la primera fila de cada tabla por clase y en las columnas «Umbral» de los resúmenes.",
        "P, R y F1 por clase se dan a ese umbral global, en %. La fila «Total» es el F1 micro sobre las clases comunes a todos "
        "los modelos (incluye bloqueo y entrada cuando el conjunto las anota; por eso puede diferir de la media de las filas).",
        "«Cualquier acción» mide solo detectar: el máximo por fotograma sobre todas las clases, emparejado con cualquier evento "
        "anotado, con su propio umbral óptimo. Separa el fallo de detección del de clasificación.",
        "En los partidos amateur se añaden dos cifras más honestas que el oráculo (scripts/benchmark/eval_gt_prf.py): el umbral "
        "cruzado por minutos alternos (elegido en una mitad del partido y aplicado a la otra; se dan los dos umbrales) y el "
        "umbral trasladado desde Vandalia (elegido en Vandalia y aplicado tal cual al otro partido). La cifra que damos por "
        "válida en amateur es la trasladada en La Roca.",
        "Las clases con pocos eventos (tiros, faltas, goles: entre 1 y 12 por partido amateur) orientan, no deciden.",
    ])

    # ------------------------------------------------------------------ 3. modelos
    doc.add_heading("3. Modelos", level=1)
    filas = [["Modelo", "Arquitectura", "Con qué se entrenó", "Observaciones"],
             ["T-DEED grande (SoccerNetBall_challenge2, producción)", "RegNetY-800MF + GSF, módulo temporal SGP-Mixer; dos cabezas "
              "(12 acciones de SN-BAS + 17 eventos de SoccerNet-v2); clips de 100 fotogramas a paso 2, 796×448",
              "SN-BAS: 6 partidos de la EFL (todos menos Middlesbrough) + SoccerNet-v2 (train y val)",
              "Es el spotter del pipeline. No queda ningún partido de SN-BAS test fuera de su entrenamiento: su cifra en Stoke + "
              "Reading no es limpia."],
             ["T-DEED pequeño (SoccerNetBall_test, 200MF)", "RegNetY-200MF + GSF, mismo módulo temporal y cabezas",
              "SN-BAS: los 4 partidos de train (Blackburn, Brentford, Hull, Leeds); época elegida en Middlesbrough; + SoccerNet-v2",
              "Checkpoint público del repositorio de T-DEED. Limpio en SN-BAS test."],
             ["AdaSpot-b (SoccerNetBall_big)", "AdaSpot (CVPR 2026, arXiv 2602.22073): rama de baja resolución sobre el "
              "fotograma entero (RegNetY) + rama de alta resolución sobre la región que elige un mapa de saliencia; 796×448",
              "SN-BAS, 10 clases (sin falta ni gol); pesos públicos (HF arturxe/AdaSpot)",
              "Se apaga en cámaras amateur por las estadísticas de BatchNorm (§7.17, §7.30); aquí se da sin AdaBN."],
             ["AdaSpot-s (SoccerNetBall_small)", "Misma arquitectura, backbone pequeño", "Igual que AdaSpot-b",
              "Solo medido en los cuatro partidos amateur con este protocolo."],
             ["SNB_tv3", "T-DEED grande, afinado entero (backbone + temporal + cabeza BAS)",
              "FOOTPASS train + SN-BAS train + SoccerTrack v2 train (detalle en §4.1)",
              "Mejor afinado medido en TV (FOOTPASS val F1 82,3) y mejor modelo suelto en amateur."],
             ["SNB_pano1", "T-DEED grande, afinado entero con el entrenador de T-DEED",
              "SoccerTrack v2 train con cámara virtual (detalle en §4.2)",
              "Único modelo que ve algo en la panorámica cerrada de Vandalia; en TV pierde frente a producción."]]
    tabla(doc, filas, anchos_cm=[4.6, 7.4, 7, 7.5], tam=8.5, centrar_desde=99)

    # ------------------------------------------------------------------ 4. afinados
    doc.add_heading("4. Configuración de los dos afinados", level=1)
    doc.add_heading("4.1 SNB_tv3 (fase 1, 4 de diciembre de 2026)", level=2)
    parrafo(doc, "Entrenador propio (scripts/spotter_tv/train_fase1.py) sobre etiquetas unificadas (build_labels.py): cada "
                 "dataset solo enseña las clases que anota, y sus eventos llevan un conjunto de objetivos (el «pase» de FOOTPASS "
                 "vale como pase o pase alto). Los clips se leen del vídeo al vuelo con PyAV, sin fotogramas en disco. "
                 "Sin SoccerNet-v2 (producción ya vio sus particiones) y sin entrenar la cabeza de 17 eventos, que el "
                 "pipeline toma siempre de producción.")
    filas = [["Parámetro", "Valor"],
             ["Punto de partida", "SoccerNetBall_challenge2 (RegNetY-800MF), checkpoint_best"],
             ["Fuentes y particiones", "FOOTPASS train (48 partidos, SN-PCBAS 2026); SN-BAS train (Blackburn, Brentford, Hull, Leeds); "
              "SoccerTrack v2 train (117092, 118575, 118576, 118577, 118578, 128058) con cámara virtual vcam796vl1"],
             ["Proporción de clips por fuente", "FOOTPASS 0,50 · SN-BAS 0,33 · SoccerTrack 0,17 (proporción natural de los datos: 83 / 6 / 11)"],
             ["Clips centrados en un evento", "p_event = 0,6 (el evento se elige con peso proporcional a 1/√frecuencia de su clase)"],
             ["Épocas y clips", "2 épocas × 4.000 clips; 1 época de calentamiento; validación con 400 clips fijos de 8 partidos"],
             ["Optimización", "lr 1e-4, coseno; batch 4; una GPU; checkpointing de gradiente; semilla 0; mejor checkpoint por pérdida de validación"],
             ["Clip y resolución", "100 fotogramas a paso 2 (50 vistos), 796×448, aumentos de T-DEED"],
             ["Pérdida", "Cabeza BAS: pérdida de conjunto (−log Σ p de las clases objetivo; sin evento, fondo + clases no anotadas por la fuente); "
              "MSE del desplazamiento (signo corregido el 04-12; los SNB_tv1* y tv2* anteriores tenían el signo invertido)"],
             ["Variantes medidas después", "SNB_tv3L (6 épocas): empata; AdaSpot-b con la misma receta: 6 puntos por debajo; medias con producción o AdaSpot: no suman (§7.25-7.27)"]]
    tabla(doc, filas, anchos_cm=[5.5, 21], tam=8.5, centrar_desde=99)

    doc.add_heading("4.2 SNB_pano1 (panorámica, octubre de 2026)", level=2)
    parrafo(doc, "Afinado con el entrenador original de T-DEED (scripts/shot_benchmark/tdeed_finetune*.py) sobre los partidos "
                 "de entrenamiento de SoccerTrack v2 vistos a través de nuestra cámara virtual (trayectoria Viterbi + L1 sobre la "
                 "panorámica fija, render de 796×448). Objetivo de entonces: tiros en cámara panorámica. Ningún modelo de TV vio "
                 "esos partidos.")
    filas = [["Parámetro", "Valor"],
             ["Punto de partida", "SoccerNetBall_challenge2 (RegNetY-800MF), checkpoint_best"],
             ["Datos", "SoccerTrack v2 train: 118575, 118576, 118577, 118578 y 128058 (el nocturno 117092 quedó fuera); vista vcam796vl1. "
              "Validación: 117093 y 132877. Evaluación: 128057 y 132831"],
             ["Etiquetas", "Las 12 acciones de SN-BAS tal como las anota SoccerTrack (sin «fuera» ni cabezazo propios)"],
             ["Épocas", "8 épocas × 200.000 fotogramas; 1 época de calentamiento; mejor época la 5 (mAP de validación 30,1 → 43,8)"],
             ["Optimización", "lr 1e-4, coseno; batch 2 con acumulación de gradiente 2; mixup activo; semilla 1; backbone no congelado"],
             ["Observación", "Dispara unos 0,24 s antes que los demás (ancla de SoccerTrack, §7.30): desplazar sus picos suma 2,9 de F1"]]
    tabla(doc, filas, anchos_cm=[5.5, 21], tam=8.5, centrar_desde=99)

    # ------------------------------------------------------------------ 5. conjuntos
    doc.add_heading("5. Conjuntos de evaluación", level=1)
    filas = [["Conjunto", "Descripción", "Partidos", "Horas", "Eventos anotados (clases valoradas)", "Modelos que lo vieron al entrenar"]]
    vieron = {"efl_val": "Ninguno (SNB_tv3 lo usa solo para validar; T-DEED pequeño eligió ahí la época)",
              "efl_test": "T-DEED grande y SNB_tv3 (vía producción) no están limpios; T-DEED pequeño y AdaSpot sí",
              "pcbas": "Ninguno (SNB_tv3 entrenó con FOOTPASS train, no con val)",
              "st2": "Ninguno (SNB_tv3 y SNB_pano1 usaron solo la partición train)",
              "vandalia": "Ninguno", "la_roca": "Ninguno", "mallorca": "Ninguno", "espanyol": "Ninguno"}
    for ck, nombre, desc in CONJUNTOS_TV + CONJUNTOS_AMATEUR:
        cab, _, _, gt = datos[ck]
        ev = "; ".join(f"{es} {gt[et]}" for et, es in CLASES if et in gt)
        filas.append([nombre, desc, cab["partidos"], cab["horas"], ev, vieron[ck]])
    tabla(doc, filas, anchos_cm=[4.2, 6.5, 1.5, 1.4, 7.4, 5.5], tam=8, centrar_desde=2)
    parrafo(doc, "En FOOTPASS el pase alto va fundido en pase y las clases raras tienen otra definición que en SN-BAS. En los dos "
                 "juveniles la verdad se anotó corrigiendo lo que producción ya había puesto, así que producción sale favorecida "
                 "con el oráculo; no sirven para elegir modelo ni umbral.", tam=9, cursiva=True)

    # ------------------------------------------------------------------ 6. resumen global
    doc.add_heading("6. Resumen global (clases comunes, umbral global óptimo de cada modelo)", level=1)

    def tabla_resumen(conjuntos, titulo):
        doc.add_heading(titulo, level=2)
        filas = [["Modelo"] + [c[1] for c in conjuntos for _ in range(4)],
                 [""] + ["Umbral", "P", "R", "F1"] * len(conjuntos)]
        for mk, mn, _ in MODELOS:
            fila = [mn]
            for ck, _, _ in conjuntos:
                g = datos[ck][1].get(mk)
                fila += [umbral_txt(g["umbral"]), g["P"], g["R"], g["F1"].replace(".", ",")] if g else ["", "", "", ""]
            filas.append(fila)
        t = tabla(doc, filas, anchos_cm=[3.8] + [1.5] * (4 * len(conjuntos)), tam=8, cabeceras=2)
        for i, c in enumerate(conjuntos):
            fusionar(t, 0, 1 + 4 * i, 0, 4 + 4 * i, c[1], 8)
        fusionar(t, 0, 0, 1, 0, "Modelo", 8)
        return t

    tabla_resumen(CONJUNTOS_TV, "6.1 Conjuntos públicos de TV y panorámica")
    tabla_resumen(CONJUNTOS_AMATEUR, "6.2 Verdades amateur (oráculo: mejor umbral dentro del propio partido)")

    doc.add_heading("6.3 Detectar frente a clasificar («cualquier acción», umbral propio)", level=2)
    todos = CONJUNTOS_TV + CONJUNTOS_AMATEUR
    filas = [["Modelo"] + [c[1] for c in todos for _ in range(4)], [""] + ["Umbral", "P", "R", "F1"] * len(todos)]
    for mk, mn, _ in MODELOS:
        fila = [mn]
        for ck, _, _ in todos:
            g = datos[ck][1].get(mk)
            fila += [umbral_txt(g["umbral_det"]), g["P_det"], g["R_det"], g["F1_det"].replace(".", ",")] if g else [""] * 4
        filas.append(fila)
    t = tabla(doc, filas, anchos_cm=[3.4] + [0.72] * 32, tam=7, cabeceras=2)
    for i, c in enumerate(todos):
        fusionar(t, 0, 1 + 4 * i, 0, 4 + 4 * i, c[1], 7)
    fusionar(t, 0, 0, 1, 0, "Modelo", 7)

    doc.add_heading("6.4 Amateur con umbral trasladado desde Vandalia (cifra válida) y con umbral cruzado por minutos", level=2)
    parrafo(doc, "Trasladado: umbral óptimo de cada modelo en Vandalia aplicado tal cual al otro partido (en Vandalia no "
                 "procede). Cruzado: elegido en los minutos pares y aplicado a los impares y viceversa; se dan los dos umbrales. "
                 "Clases comunes, ±0,5 s.", tam=9, cursiva=True)
    filas = [["Modelo"] + [c[1] for c in CONJUNTOS_AMATEUR for _ in range(4)],
             [""] + ["Umbral", "P", "R", "F1"] * len(CONJUNTOS_AMATEUR)]
    for etiqueta, bloque in (("Trasladado", "transfer"), ("Cruzado", "cv")):
        filas.append([etiqueta] + [""] * (4 * len(CONJUNTOS_AMATEUR)))
        for mk, mn, _ in MODELOS:
            fila = [mn]
            for ck, _, _ in CONJUNTOS_AMATEUR:
                b = amateur[ck].get(mk, {}).get(bloque)
                fila += [umbral_txt(b[0]), b[1][0], b[1][1], b[1][2]] if b else [""] * 4
            filas.append(fila)
    t = tabla(doc, filas, anchos_cm=[3.8] + [1.5] * 16, tam=8, cabeceras=2)
    for i, c in enumerate(CONJUNTOS_AMATEUR):
        fusionar(t, 0, 1 + 4 * i, 0, 4 + 4 * i, c[1], 8)
    fusionar(t, 0, 0, 1, 0, "Modelo", 8)
    for r, etiqueta in ((2, "Umbral trasladado desde Vandalia (en Vandalia no procede)"),
                        (3 + len(MODELOS), "Umbral cruzado por minutos alternos (dos umbrales: una mitad / la otra)")):
        fusionar(t, r, 0, r, 16, etiqueta, 8, cursiva=True, sombra="F2F2F2")

    # ------------------------------------------------------------------ 7. por conjunto
    doc.add_heading("7. Detalle por conjunto y clase (P / R / F1 al umbral global de cada modelo)", level=1)
    parrafo(doc, "Cada celda: precisión / recall / F1 en %. «—» cuando el modelo no tiene esa clase (AdaSpot no predice falta ni "
                 "gol). Celda vacía: modelo no medido en ese conjunto. N = eventos anotados.", tam=9, cursiva=True)
    for n, (ck, nombre, desc) in enumerate(todos, start=1):
        cab, glob, pc, gt = datos[ck]
        doc.add_heading(f"7.{n} {nombre}", level=2)
        parrafo(doc, f"{desc}. {cab['partidos']} partido(s), {cab['horas']} h evaluadas.", tam=9, cursiva=True)
        filas = [["Clase", "N"] + [m[1] for m in MODELOS]]
        filas.append(["Umbral global", ""] + [umbral_txt(glob[m[0]]["umbral"]) if m[0] in glob else "" for m in MODELOS])
        for et, es in CLASES:
            if et not in gt:
                continue
            fila = [es, str(gt[et])]
            for mk, _, _ in MODELOS:
                if mk not in pc:
                    fila.append("")
                else:
                    v = pc[mk].get(et)
                    fila.append("—" if v is None else f"{v[0]} / {v[1]} / {v[2]}")
            filas.append(fila)
        filas.append(["Total (clases comunes)", ""] + [f"{glob[m[0]]['P']} / {glob[m[0]]['R']} / {glob[m[0]]['F1'].replace('.', ',')}" if m[0] in glob else "" for m in MODELOS])
        filas.append(["Cualquier acción (umbral propio)", ""] + [f"{glob[m[0]]['P_det']} / {glob[m[0]]['R_det']} / {glob[m[0]]['F1_det'].replace('.', ',')}  (u. {umbral_txt(glob[m[0]]['umbral_det'])})" if m[0] in glob else "" for m in MODELOS])
        filas.append(["Falsas alarmas por hora", ""] + [glob[m[0]]["fp_h"] if m[0] in glob else "" for m in MODELOS])
        t = tabla(doc, filas, anchos_cm=[4.6, 1.2] + [3.45] * 6, tam=8.5)
        for j in range(2 + len(MODELOS)):
            for run in t.cell(1, j).paragraphs[0].runs:
                run.italic = True
        if ck in amateur and amateur[ck]:
            parrafo(doc, "Umbrales fuera del oráculo (clases comunes):", tam=9, despues=2)
            con_tr = ck != "vandalia"
            filas = [["Modelo"] + (["Umbral trasladado de Vandalia", "P", "R", "F1"] if con_tr else [])
                     + ["Umbral cruzado (una mitad / la otra)", "P", "R", "F1"]]
            for mk, mn, _ in MODELOS:
                a = amateur[ck].get(mk, {})
                tr, cv = a.get("transfer"), a.get("cv")
                fila = [mn]
                if con_tr:
                    fila += [umbral_txt(tr[0])] + [str(x) for x in tr[1]] if tr else [""] * 4
                fila += [umbral_txt(cv[0])] + [str(x) for x in cv[1]] if cv else [""] * 4
                filas.append(fila)
            tabla(doc, filas, anchos_cm=[4.6] + ([4.2, 1.4, 1.4, 1.4] if con_tr else []) + [4.2, 1.4, 1.4, 1.4], tam=8.5)

    # ------------------------------------------------------------------ 8. fuentes
    doc.add_heading("8. Fuentes de las cifras", level=1)
    vinetas(doc, [
        "output/radiografia/<conjunto>/<conjunto>.md (§1 y §2), generados por scripts/benchmark/radiografia.py el 06-12-2026 "
        "(efl_test y st2 rehechos el 12-12-2026 al añadir SNB_tv3, y st2 otra vez al añadir SNB_pano1; las cifras de los demás "
        "modelos no cambian); "
        "resumen en docs/comparativa_benchmark/7.30_radiografia_spotters.md.",
        "output/eventos_amateur/{vandalia,la_roca,mallorca,espanyol}_tv3.eval.json (umbral cruzado y trasladado), generados por "
        "scripts/benchmark/eval_gt_prf.py; resumen en docs/comparativa_benchmark/7.26_fase1_en_amateur.md.",
        "Configuración de los afinados: models/tdeed/SNB_tv3/args.json, models/tdeed/SNB_pano1/{finetune_args,loss}.json, "
        "docs/uso/spotter_tv.md, docs/comparativa_benchmark/7.25_fase1_snb_tv1.md, docs/archivo/estudio_deteccion_tiros.md §10.",
        "Particiones y papel de cada partido: docs/particion_datasets.md.",
    ], tam=9)

    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    doc.save(SALIDA)
    print("escrito", SALIDA)


if __name__ == "__main__":
    main()
