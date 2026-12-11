"""Decisor aprendido de tiro sobre las señales de ``senales_tiro.py``, medido dejando un partido fuera (sin GPU).

El usuario no anota más (ni paradas ni fueras) y no quiere reglas con umbral fijo elegido a mano. Lo que hay es la
verdad de tiros de cuatro partidos amateur y una tabla de candidatos con ~100 señales del pipeline (cuatro spotters,
cabeza SoccerNet-v2, tracking en la imagen, paradas, audio, ritmo). Aquí un clasificador aprende a decir «tiro» y se mide
con el protocolo más honesto que permiten cuatro partidos:

* **Un partido fuera** (4 pliegues): se entrena con tres y se mide en el cuarto. La cifra principal es La Roca
  (verdad a ciegas); Vandalia es de ajuste y Mallorca/Espanyol tienen verdad sesgada (anotada sobre el pipeline).
* **El umbral no se elige a mano**: dentro de los tres partidos de entrenamiento se hace una validación interna
  (dejando uno de los tres fuera, o bloques de tiempo si solo hay uno) y se toma el umbral que maximiza el F1 a ±1 s
  sobre esas predicciones fuera de muestra; ese umbral se aplica sin tocar al partido de evaluación.
* **Métricas sobre la verdad entera**: R = tiros de la verdad recuperados (no solo candidatos), P = declarados con un
  tiro a ±1 s / declarados, F1, falsos por hora; también a ±0,5 s; PR-AUC sobre candidatos. Antes de umbralizar se
  aplica un NMS de ±1 s sobre la probabilidad (un tiro = una declaración).

Modelos: HistGradientBoosting pequeño con peso de clase (hay ~40 positivos a ±0,5 s en total) y regresión logística
regularizada como control de sobreajuste. Líneas base en el mismo protocolo: p(SHOT) de SNB_tv3, de producción y de
SNB_pano1 con umbral elegido igual en los tres partidos de entrenamiento. Ablaciones por grupos de señales y «sin
SNB_pano1». Importancia por permutación (caída de PR-AUC en el partido fuera, media de los 4 pliegues).

Uso (contenedor)::

    python scripts/fase2/decisor_tiro.py                 # todo: tablas, ablaciones, importancias, análisis
    python scripts/fase2/decisor_tiro.py --quick         # sin ablaciones ni importancias
    python scripts/fase2/decisor_tiro.py --dev --tag _dev_x --label 1s --ensemble   # desarrollo: no mide La Roca

Etiqueta de entrenamiento (``--label``): «05s» (por defecto) = candidato a ±0,5 s del tiro, descartando del entrenamiento
los ambiguos a 0,5-1 s; «1s» = a ±1 s. ``--ensemble`` aplica la media de los modelos de la validación interna en vez de
reentrenar con los tres partidos. Las dos opciones se compararon en modo ``--dev`` (registros en ``dev/``). La sección
«Lectura» del resumen se escribe a mano y se conserva al volver a ejecutar; el resto se regenera. Tarda ~15 min (CPU).

Entrada: ``output/eventos_amateur/decisor_tiros/senales_<partido>.csv``. Salida en la misma carpeta: ``resumen.md``,
``predicciones_<partido>.csv`` (probabilidad de cada sistema y qué declaró) y ``resultados.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.benchmark.eval_gt_prf import load_gt

logger = logging.getLogger("decisor_tiro")

OUT = Path("output/eventos_amateur/decisor_tiros")
MATCHES = {
    "vandalia": dict(papel="ajuste", gt="backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv",
                     span=(2762.0, 5484.0)),
    "la_roca": dict(papel="EVALUACIÓN (verdad a ciegas)",
                    gt="backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv",
                    span=(194.0, 3193.0)),
    "mallorca": dict(papel="verdad sesgada", gt="backend/storage/outputs/433f62c92b727870/full/review/ground_truth_00m00-99m35.csv",
                     span=(2865.0, 5975.0)),
    "espanyol": dict(papel="verdad sesgada", gt="backend/storage/outputs/f2c9315d3394c6ee/full/review/ground_truth_00m00-136m15.csv",
                     span=(1118.0, 4052.0)),
}
ORDER = ("la_roca", "vandalia", "mallorca", "espanyol")
HELD = list(ORDER)   # partidos que se dejan fuera (--dev quita La Roca)
NO_FEAT = {"partido", "tiempo_s", "mmss", "origen", "origen_pico", "etiqueta_1s", "etiqueta_05s", "dist_tiro_s",
           "verdad_cercana_1s"}
LABEL = "etiqueta_1s"
CFG = {"label": "05s", "ensemble": False}   # se fija desde la CLI; «05s» elegido en modo --dev (F1 medio 0,39 frente a 0,35 con ±1 s)
TOL, TOL_FINE, NMS_S = 1.0, 0.5, 1.0
SEED = 0
RNG_REPEATS = 5

# Grupos de señales para las ablaciones (prefijo o nombre exacto de columna)
GROUPS = {
    "spotters": ("tv3_", "prod_", "pano1_", "adas_", "sn_", "pico_score", "n_origenes", "orig_tv3", "orig_prod", "orig_pano1"),
    "tracking": ("portero_en_plano", "d_balon_portero_05", "balon_frac_", "portero_poseedor_frac_0_3", "pasa_a_portero_0_3",
                 "hueco_sin_poseedor_s", "n_jugadores_", "altura_cajas_", "vel_balon_", "cambio_poseedor_0_2",
                 "rol_nuevo_poseedor", "frames_sin_tracking_05"),
    "paradas": ("parada_", "orig_parada"),
    "audio_ritmo": ("audio_", "ritmo_", "t_desde_pico_anterior", "t_hasta_pico_siguiente"),
}
ABLATIONS = {
    "solo spotters": ("spotters",),
    "spotters + tracking": ("spotters", "tracking"),
    "+ paradas": ("spotters", "tracking", "paradas"),
    "+ audio y ritmo (= todo)": ("spotters", "tracking", "paradas", "audio_ritmo"),
}
KEY_SIGNALS = ("tv3_SHOT", "prod_SHOT", "pano1_SHOT", "adas_SHOT", "d_balon_portero_05", "parada_m3_p8", "audio_rel_0_3",
               "balon_frac_2_4", "sn_Ball_out_of_play_0_4")


# ----------------------------------------------------------------------------- datos
def load_table(key: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / f"senales_{key}.csv")
    df["verdad_cercana_1s"] = df["verdad_cercana_1s"].fillna("")
    parts = df["origen"].fillna("").str.split("+")
    flags = pd.DataFrame({"orig_tv3": parts.apply(lambda p: int("tv3" in p)), "orig_prod": parts.apply(lambda p: int("prod" in p)),
                          "orig_pano1": parts.apply(lambda p: int("pano1" in p)),
                          "orig_parada": parts.apply(lambda p: int(any(x.startswith("parada") for x in p)))})
    df = pd.concat([df, flags], axis=1)
    return df.sort_values("tiempo_s").reset_index(drop=True)


def gt_shots(key: str) -> np.ndarray:
    """Instantes de tiro de la verdad (SHOT y GOAL; load_gt ya añade un SHOT a los goles sin tiro a ±1,5 s)."""
    rows, _ = load_gt(Path(MATCHES[key]["gt"]), MATCHES[key]["span"])
    return np.array(sorted({r["t"] for r in rows if r["cls"] in ("SHOT", "GOAL")}))


def feature_cols(df: pd.DataFrame, groups: tuple[str, ...], drop_prefix: tuple[str, ...] = ()) -> list[str]:
    pats = tuple(p for g in groups for p in GROUPS[g])
    cols = []
    for c in df.columns:
        if c in NO_FEAT or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if any(c == p or (p.endswith("_") and c.startswith(p)) for p in pats) and not any(c.startswith(d) for d in drop_prefix):
            cols.append(c)
    return cols


def hours(key: str) -> float:
    a, b = MATCHES[key]["span"]
    return (b - a) / 3600.0


# ----------------------------------------------------------------------------- modelos
def make_model(kind: str):
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05, min_samples_leaf=20, max_features=0.5,
                                              l2_regularization=1.0, class_weight="balanced", random_state=SEED)
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))
    raise ValueError(kind)


def train_xy(train: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Etiqueta de entrenamiento: ±1 s («1s») o ±0,5 s descartando los candidatos ambiguos a 0,5-1 s («05s»)."""
    if CFG["label"] == "05s":
        keep = (train["etiqueta_1s"] == 0) | (train["etiqueta_05s"] == 1)
        train = train[keep]
        return train[cols].to_numpy(float), train["etiqueta_05s"].to_numpy(int)
    return train[cols].to_numpy(float), train[LABEL].to_numpy(int)


def fit_predict(kind: str, cols: list[str], train: pd.DataFrame, tests: list[pd.DataFrame]) -> list[np.ndarray]:
    xtr, y = train_xy(train, cols)
    xtes = [t[cols].to_numpy(float) for t in tests]
    if kind == "lr":
        xtr, xtes = np.nan_to_num(xtr), [np.nan_to_num(x) for x in xtes]
    m = make_model(kind).fit(xtr, y)
    return [m.predict_proba(x)[:, 1] for x in xtes]


def inner_oof(kind: str, cols: list[str], trains: dict[str, pd.DataFrame], test: pd.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Validación interna del entrenamiento: deja un partido fuera si hay ≥ 2; si solo hay uno, tres bloques contiguos
    de tiempo. Devuelve las predicciones fuera de muestra por partido y la media de esos modelos sobre el partido de
    evaluación (para que la escala de probabilidad del umbral y la del modelo aplicado sean la misma)."""
    oof, p_test = {}, []
    if len(trains) >= 2:
        for k, df in trains.items():
            rest = pd.concat([d for kk, d in trains.items() if kk != k], ignore_index=True)
            oof[k], pt = fit_predict(kind, cols, rest, [df, test])
            p_test.append(pt)
    else:
        (k, df), = trains.items()
        p = np.zeros(len(df))
        for b in np.array_split(np.arange(len(df)), 3):
            mask = np.ones(len(df), bool)
            mask[b] = False
            p[b], pt = fit_predict(kind, cols, df[mask], [df.iloc[b], test])
            p_test.append(pt)
        oof[k] = p
    return oof, np.mean(p_test, axis=0)


# ----------------------------------------------------------------------------- métricas de evento
def nms(t: np.ndarray, s: np.ndarray, win: float = NMS_S) -> np.ndarray:
    """Máscara de los candidatos que sobreviven a un NMS codicioso de ±win s sobre la puntuación."""
    keep = np.zeros(len(t), bool)
    alive = np.ones(len(t), bool)
    for i in np.argsort(-s, kind="stable"):
        if not alive[i]:
            continue
        keep[i] = True
        alive &= np.abs(t - t[i]) > win
        alive[i] = False
    return keep


def nearest_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Para cada a, distancia al elemento más cercano de b (b ordenado); inf si b está vacío."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    return np.minimum(np.abs(a - b[j - 1]), np.abs(a - b[j]))


def event_metrics(t_decl: np.ndarray, shots: np.ndarray, tol: float, h: float) -> dict:
    t_decl = np.sort(np.asarray(t_decl, float))
    rec = int((nearest_dist(shots, t_decl) <= tol).sum())
    decl, ok = len(t_decl), int((nearest_dist(t_decl, shots) <= tol).sum())
    fp = decl - ok
    P = ok / decl if decl else 0.0
    R = rec / len(shots) if len(shots) else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return dict(k=rec, n=int(len(shots)), decl=decl, aciertos=ok, falsos=fp, P=P, R=R, F1=F1, fph=fp / h)


def pooled_f1(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], thr: float, tol: float = TOL) -> float:
    """parts = [(t, score_tras_nms, shots)]: F1 a ±tol con recall y precisión acumulados sobre los partidos."""
    rec = n = ok = decl = 0
    for t, s, shots in parts:
        d = t[s >= thr]
        m = event_metrics(d, shots, tol, 1.0)
        rec, n, ok, decl = rec + m["k"], n + m["n"], ok + m["aciertos"], decl + m["decl"]
    P = ok / decl if decl else 0.0
    R = rec / n if n else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


def choose_threshold(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> float:
    """Umbral que maximiza el F1 acumulado a ±1 s (empate: el más alto, menos declaraciones)."""
    allscores = np.concatenate([s[np.isfinite(s)] for _, s, _ in parts])
    grid = np.unique(np.quantile(allscores, np.linspace(0.0, 1.0, 400)))
    best, best_thr = -1.0, float(grid[-1])
    for thr in grid:
        f = pooled_f1(parts, float(thr))
        if f >= best:
            best, best_thr = f, float(thr)
    return best_thr


def scored_nms(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Puntuación tras el NMS: los suprimidos pasan a −1 (nunca se declaran)."""
    out = np.full(len(s), -1.0)
    k = nms(t, s)
    out[k] = s[k]
    return out


# ----------------------------------------------------------------------------- un sistema en el protocolo
def run_system(name: str, tables: dict[str, pd.DataFrame], shots: dict[str, np.ndarray], scorer, train_keys: dict | None = None) -> dict:
    """scorer(trains: dict, test_df) -> (prob_test, {k: prob_oof_train}). Devuelve métricas por partido fuera."""
    res = {}
    for held in HELD:
        tk = train_keys[held] if train_keys else [k for k in ORDER if k != held]
        trains = {k: tables[k] for k in tk}
        p_test, oof = scorer(trains, tables[held])
        parts = [(trains[k]["tiempo_s"].to_numpy(), scored_nms(trains[k]["tiempo_s"].to_numpy(), oof[k]), shots[k]) for k in tk]
        thr = choose_threshold(parts)
        t = tables[held]["tiempo_s"].to_numpy()
        s_nms = scored_nms(t, p_test)
        decl = t[s_nms >= thr]
        m1 = event_metrics(decl, shots[held], TOL, hours(held))
        m05 = event_metrics(decl, shots[held], TOL_FINE, hours(held))
        y = tables[held][LABEL].to_numpy(int)
        ap = float(average_precision_score(y, p_test)) if y.sum() else float("nan")
        res[held] = dict(thr=thr, m1=m1, m05=m05, ap=ap, prob=p_test, declared=(s_nms >= thr))
        logger.info("%-28s %-9s thr=%.3f  R=%d/%d P=%.0f%% F1=%.2f falsos/h=%.1f  AP=%.3f", name, held, thr, m1["k"], m1["n"],
                    100 * m1["P"], m1["F1"], m1["fph"], ap)
    return res


def model_scorer(kind: str, cols: list[str]):
    def scorer(trains, test):
        oof, p_ens = inner_oof(kind, cols, trains, test)
        if CFG["ensemble"]:
            return p_ens, oof
        full = pd.concat(trains.values(), ignore_index=True)
        return fit_predict(kind, cols, full, [test])[0], oof
    return scorer


def column_scorer(col: str):
    def scorer(trains, test):
        return test[col].to_numpy(float), {k: d[col].to_numpy(float) for k, d in trains.items()}
    return scorer


# ----------------------------------------------------------------------------- importancias
def permutation_importance(cols: list[str], tables: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Caída de PR-AUC en el partido fuera al permutar cada señal (media de RNG_REPEATS × 4 pliegues)."""
    drops = {c: [] for c in cols}
    for held in HELD:
        train = pd.concat([tables[k] for k in ORDER if k != held], ignore_index=True)
        test = tables[held]
        m = make_model("hgb").fit(*train_xy(train, cols))
        x, y = test[cols].to_numpy(float), test[LABEL].to_numpy(int)
        base = average_precision_score(y, m.predict_proba(x)[:, 1])
        for j, c in enumerate(cols):
            d = []
            for _ in range(RNG_REPEATS):
                xp = x.copy()
                xp[:, j] = rng.permutation(xp[:, j])
                d.append(base - average_precision_score(y, m.predict_proba(xp)[:, 1]))
            drops[c].append(np.mean(d))
    rows = [dict(senal=c, caida_ap=float(np.mean(v)), la_roca=float(v[HELD.index("la_roca")]) if "la_roca" in HELD else float("nan")) for c, v in drops.items()]
    return pd.DataFrame(rows).sort_values("caida_ap", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- análisis
def missed_and_false(tables: dict, shots: dict, res: dict) -> dict[str, dict]:
    out = {}
    for held in HELD:
        df = tables[held]
        t, prob, decl = df["tiempo_s"].to_numpy(), res[held]["prob"], res[held]["declared"]
        missed = []
        for s in shots[held]:
            if np.any(np.abs(t[decl] - s) <= TOL):
                continue
            near = np.where(np.abs(t - s) <= TOL)[0]
            i = int(near[np.argmax(prob[near])]) if len(near) else None
            row = dict(t=float(s), mmss=f"{int(s // 60):02d}:{int(s % 60):02d}", p_max=float(prob[i]) if i is not None else float("nan"))
            if i is not None:
                row.update({k: float(df[k].iloc[i]) for k in KEY_SIGNALS if k in df})
                row["origen"] = str(df["origen"].iloc[i])
            missed.append(row)
        fidx = [i for i in np.where(decl)[0] if not np.any(np.abs(shots[held] - t[i]) <= TOL)]
        fidx = sorted(fidx, key=lambda i: -prob[i])[:10]
        falses = [dict(t=float(t[i]), mmss=df["mmss"].iloc[i], p=float(prob[i]), verdad=str(df["verdad_cercana_1s"].iloc[i]) or "nada",
                       origen_pico=str(df["origen_pico"].iloc[i]), **{k: float(df[k].iloc[i]) for k in KEY_SIGNALS[:6] if k in df})
                  for i in fidx]
        out[held] = dict(perdidos=missed, falsos=falses)
    return out


# ----------------------------------------------------------------------------- informe
def fmt_row(name: str, r: dict) -> str:
    m1, m05 = r["m1"], r["m05"]
    return (f"| {name} | {m1['k']}/{m1['n']} | {100 * m1['P']:.0f} % | {m1['F1']:.2f} | {m1['fph']:.1f} | {m05['k']}/{m05['n']} | "
            f"{100 * m05['P']:.0f} % | {m05['F1']:.2f} | {r['ap']:.3f} | {r['thr']:.3f} | {m1['decl']} |")


def write_summary(systems: dict[str, dict], ablations: dict[str, dict], imp: pd.DataFrame | None, bias: dict[str, dict],
                  analysis: dict, shots: dict, n_feat: int) -> Path:
    L = ["# Decisor aprendido de tiro en amateur (un partido fuera)", "",
         "Script: `scripts/fase2/decisor_tiro.py`. Entrada: `senales_<partido>.csv` de `senales_tiro.py` (candidatos ≈ 2.200-2.600/h, "
         f"{n_feat} señales numéricas; etiqueta = tiro o gol de la verdad a ±1 s). Protocolo: se entrena con tres partidos y se mide en "
         "el cuarto; el umbral es el que maximiza el F1 a ±1 s en la validación interna de los tres de entrenamiento (dejando uno de ellos "
         "fuera) y se aplica sin tocar al cuarto. Antes de umbralizar, NMS de ±1 s sobre la probabilidad. R = tiros de la verdad recuperados "
         "sobre el total de tiros del partido; P = declarados con tiro a ±1 s / declarados; falsos/h = declarados sin tiro por hora de tramo; "
         "PR-AUC sobre candidatos. **La Roca es la evaluación (verdad a ciegas)**; Vandalia es de ajuste; Mallorca y Espanyol tienen verdad "
         "sesgada (anotada sobre la salida del pipeline), así que sus cifras son solo de apoyo.", ""]
    L += ["Tiros de la verdad por partido: " + ", ".join(f"{k} {len(shots[k])}" for k in ORDER) + " (SHOT + GOAL; el gol se anota ~2 s "
          "después del remate y cuenta como tiro en su instante).", ""]
    hdr = ("| Sistema | R ±1 s | P | F1 | falsos/h | R ±0,5 s | P ±0,5 s | F1 ±0,5 s | PR-AUC | umbral | decl. |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|")
    for held in HELD:
        L += [f"## {held} fuera ({MATCHES[held]['papel']}, {hours(held):.2f} h)", "", hdr]
        for name, r in systems.items():
            L.append(fmt_row(name, r[held]))
        L.append("")
    L += ["## Regla de `tiros_reglas.py` (7.29), misma verdad, citada de `output/eventos_amateur/tiros_reglas/resumen.md`", "",
          "| Partido | Regla ajustada (SNB_tv3) | Regla ajustada (producción) |", "|---|---|---|",
          "| vandalia (ajuste, donde se eligió) | 6/12 · 33 % · 16/h · F1 0,40 | 7/12 · 42 % · 15/h · F1 0,49 |",
          "| la_roca (evaluación) | 3/11 · 14 % · 22/h · F1 0,19 | 3/11 · 13 % · 24/h · F1 0,18 |",
          "", "La regla cuenta 12 y 11 tiros porque no añade el gol como tiro; aquí son 13 y 12 (load_gt añade un SHOT al gol sin tiro a ±1,5 s).", ""]
    if ablations:
        L += ["## Ablaciones (HistGradientBoosting, misma validación)", "",
              "| Señales | " + " | ".join(f"{k}: R · P · F1 · falsos/h" for k in HELD) + " | F1 medio |", "|---|" + "---|" * (len(HELD) + 1)]
        for name, r in ablations.items():
            cells = [f"{r[k]['m1']['k']}/{r[k]['m1']['n']} · {100 * r[k]['m1']['P']:.0f} % · {r[k]['m1']['F1']:.2f} · {r[k]['m1']['fph']:.1f}" for k in HELD]
            L.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean([r[k]['m1']['F1'] for k in HELD]):.2f} |")
        L.append("")
    if imp is not None:
        L += ["## Importancia por permutación (caída de PR-AUC en el partido fuera; media de los 4 pliegues y valor en La Roca)", "",
              "| # | Señal | caída media | La Roca |", "|---|---|---|---|"]
        for i, r in imp.head(15).iterrows():
            L.append(f"| {i + 1} | `{r['senal']}` | {r['caida_ap']:.3f} | {r['la_roca']:.3f} |")
        L.append("")
    if bias and "la_roca" in HELD:
        L += ["## La Roca fuera: entrenar con o sin las verdades sesgadas", "", hdr]
        for name, r in bias.items():
            L.append(fmt_row(name, r["la_roca"]))
        L.append("")
    L += ["## Tiros perdidos y falsos con más puntuación (HGB, todo)", ""]
    for held in HELD:
        a = analysis[held]
        L += [f"### {held}", ""]
        if a["perdidos"]:
            L += ["Perdidos (p_max = mayor probabilidad de un candidato a ±1 s):", "",
                  "| t | p_max | origen | tv3_SHOT | prod_SHOT | pano1_SHOT | d_balón-portero | parada | audio_rel_0_3 |", "|---|---|---|---|---|---|---|---|---|"]
            for r in a["perdidos"]:
                L.append(f"| {r['mmss']} ({r['t']:.1f}) | {r['p_max']:.2f} | {r.get('origen', '—')} | {r.get('tv3_SHOT', float('nan')):.2f} | "
                         f"{r.get('prod_SHOT', float('nan')):.2f} | {r.get('pano1_SHOT', float('nan')):.2f} | {r.get('d_balon_portero_05', float('nan')):.2f} | "
                         f"{r.get('parada_m3_p8', float('nan')):.0f} | {r.get('audio_rel_0_3', float('nan')):.1f} |")
            L.append("")
        else:
            L += ["Ningún tiro perdido.", ""]
        if a["falsos"]:
            L += ["Falsos con más puntuación:", "", "| t | p | verdad a ±1 s | pico | tv3_SHOT | prod_SHOT | pano1_SHOT | d_balón-portero | parada |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in a["falsos"]:
                L.append(f"| {r['mmss']} | {r['p']:.2f} | {r['verdad']} | {r['origen_pico']} | {r['tv3_SHOT']:.2f} | {r['prod_SHOT']:.2f} | "
                         f"{r['pano1_SHOT']:.2f} | {r['d_balon_portero_05']:.2f} | {r['parada_m3_p8']:.0f} |")
            L.append("")
    L += ["## Lectura", "", *previous_reading(), "", "## Salvedades", "",
          "- Cuatro partidos y ~100 positivos a ±1 s en total: las cifras por partido se mueven con un solo tiro (±8 puntos de R).",
          "- La verdad anota el gol al entrar el balón (~2 s tras el remate): un gol sin tiro anotado solo cuenta si se declara algo en la celebración.",
          "- Mallorca y Espanyol: verdad anotada sobre la salida del pipeline (sesgada hacia lo que el spotter ya veía).",
          "- Las paradas de Mallorca y Espanyol se calcularon con los parámetros por defecto de `paradas.py` (ajustados en Vandalia y La Roca).",
          "- SNB_pano1 es un modelo afinado en panorámica: la ablación «sin SNB_pano1» dice cuánto depende el decisor de él.",
          "- Sin homografía: las distancias son píxeles sobre la anchura y el rol «portero» del tracking es ruidoso.", ""]
    p = OUT / f"resumen{CFG.get('tag', '')}.md"
    p.write_text("\n".join(L))
    return p


def previous_reading() -> list[str]:
    """Conserva la «Lectura» escrita a mano en el resumen anterior (el resto del fichero se regenera)."""
    p = OUT / f"resumen{CFG.get('tag', '')}.md"
    if not p.exists():
        return ["(pendiente: la escribe quien ejecuta el script tras mirar las tablas)"]
    txt = p.read_text()
    if "## Lectura" not in txt:
        return ["(pendiente: la escribe quien ejecuta el script tras mirar las tablas)"]
    body = txt.split("## Lectura", 1)[1].split("\n## ", 1)[0]
    return body.strip().splitlines() or ["(pendiente)"]


def write_predictions(tables: dict, systems: dict) -> None:
    for held in HELD:
        df = tables[held][["partido", "tiempo_s", "mmss", "origen", "origen_pico", "etiqueta_1s", "etiqueta_05s", "dist_tiro_s", "verdad_cercana_1s"]].copy()
        for name, r in systems.items():
            tag = name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
            df[f"p_{tag}"] = np.round(r[held]["prob"], 4)
            df[f"decl_{tag}"] = r[held]["declared"].astype(int)
        df.to_csv(OUT / f"predicciones_{held}{CFG.get('tag', '')}.csv", index=False)


def to_json(systems: dict, ablations: dict, bias: dict, imp: pd.DataFrame | None, analysis: dict) -> None:
    def pack(res):
        return {k: dict(thr=v["thr"], ap=v["ap"], m1=v["m1"], m05=v["m05"]) for k, v in res.items()}
    data = dict(sistemas={n: pack(r) for n, r in systems.items()}, ablaciones={n: pack(r) for n, r in ablations.items()},
                sesgadas={n: pack(r) for n, r in bias.items()}, importancias=imp.head(20).to_dict("records") if imp is not None else None,
                analisis=analysis)
    (OUT / f"resultados{CFG.get('tag', '')}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=float))


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="sin ablaciones ni importancias")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="", help="sufijo de los ficheros de salida (p. ej. _dev)")
    ap.add_argument("--dev", action="store_true", help="desarrollo: no mide en La Roca (solo vandalia, mallorca, espanyol fuera)")
    ap.add_argument("--label", choices=("1s", "05s"), default="05s", help="etiqueta de entrenamiento: ±1 s, o ±0,5 s descartando 0,5-1 s")
    ap.add_argument("--ensemble", action="store_true", help="aplicar la media de los modelos de la validación interna en vez de reentrenar")
    args = ap.parse_args()
    CFG.update(label=args.label, ensemble=args.ensemble, tag=args.tag)
    if args.dev:
        HELD.remove("la_roca")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(args.seed)

    tables = {k: load_table(k) for k in ORDER}
    shots = {k: gt_shots(k) for k in ORDER}
    for k in ORDER:
        logger.info("%-9s candidatos %d, positivos ±1 s %d, tiros de la verdad %d", k, len(tables[k]), int(tables[k][LABEL].sum()), len(shots[k]))
    all_groups = tuple(GROUPS)
    cols_all = feature_cols(tables["la_roca"], all_groups)
    logger.info("%d señales", len(cols_all))

    systems = {
        "HGB, todo": run_system("HGB todo", tables, shots, model_scorer("hgb", cols_all)),
        "LogReg, todo (control)": run_system("LR todo", tables, shots, model_scorer("lr", cols_all)),
        "HGB, sin SNB_pano1": run_system("HGB sin pano1", tables, shots, model_scorer("hgb", feature_cols(tables["la_roca"], all_groups, ("pano1_", "orig_pano1")))),
        "base: SHOT SNB_tv3": run_system("base tv3", tables, shots, column_scorer("tv3_SHOT")),
        "base: SHOT producción": run_system("base prod", tables, shots, column_scorer("prod_SHOT")),
        "base: SHOT SNB_pano1": run_system("base pano1", tables, shots, column_scorer("pano1_SHOT")),
    }
    ablations, imp = {}, None
    if not args.quick:
        for name, groups in ABLATIONS.items():
            ablations[name] = run_system(f"abl {name}", tables, shots, model_scorer("hgb", feature_cols(tables["la_roca"], groups)))
        ablations["todo sin SNB_pano1"] = systems["HGB, sin SNB_pano1"]
        ablations["LogReg, todo"] = systems["LogReg, todo (control)"]
        imp = permutation_importance(cols_all, tables, rng)
    only_vandalia = {k: ["vandalia"] for k in ORDER}
    bias = {
        "HGB, entrena Vandalia + Mallorca + Espanyol": systems["HGB, todo"],
        "HGB, entrena solo Vandalia (umbral por bloques de tiempo)": run_system("HGB solo vandalia", tables, shots, model_scorer("hgb", cols_all), only_vandalia),
        "LogReg, entrena solo Vandalia": run_system("LR solo vandalia", tables, shots, model_scorer("lr", cols_all), only_vandalia),
    }
    analysis = missed_and_false(tables, shots, systems["HGB, todo"])
    write_predictions(tables, systems)
    to_json(systems, ablations, bias, imp, analysis)
    p = write_summary(systems, ablations, imp, bias, analysis, shots, len(cols_all))
    logger.info("resumen: %s", p)


if __name__ == "__main__":
    main()
