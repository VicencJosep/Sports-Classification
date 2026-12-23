"""¿Por qué valen tanto las posiciones de los 22? Dos análisis sin entrenar nada, con los modelos ya guardados.

``sensibilidad``: el modelo entrenado con posiciones perfectas (``ambas``, ``ambas_s1``) se evalúa en val con la entrada
  estropeada de una forma cada vez (solo en inferencia): quitar los de fuera de plano, quitar los de dentro, anular las
  velocidades, recalcularlas a partir de las posiciones (limpias, suavizadas o con ruido), ruido solo en la posición,
  sin cajas, sin equipo, sin posición, relleno de los de fuera de plano por interpolación o por última posición vista...
  Mide qué canales usa el modelo. Es más severo que reentrenar (el modelo no se adapta), así que una caída pequeña es
  concluyente y una grande solo orienta.
``eventos``: compara dos modelos (``ambas`` frente a ``solo_spot``) evento a evento en val, al umbral del reto, y reparte
  las ganancias por clase, por visibilidad del ejecutor (G1 con caja, G2 fotograma sin cajas, G3 ejecutor sin caja) y
  por número de jugadores en plano. Dice dónde se gana: cuando la cámara no enseña la acción o en juego normal.

Uso (contenedor, con o sin GPU):
  python scripts/estado_juego/sensibilidad.py sensibilidad [--modelos ambas ambas_s1]
  python scripts/estado_juego/sensibilidad.py eventos [--a ambas --b solo_spot]
Salida: output/estado_juego/sensibilidad_<parte>.md
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.estado_juego import degradar as D  # noqa: E402
from scripts.estado_juego.entrenar import SALIDA, TOL, UMBRAL, Partido, evaluar, eventos, inferir, particion  # noqa: E402
from scripts.estado_juego.modelo import Modelo  # noqa: E402
from scripts.estado_juego.preparar import CLASES, H5, LABELS  # noqa: E402

W = 384


# ----------------------------------------------------------------------------------------------------------------------
# utilidades sobre los rasgos crudos (T, 22, 9): x, y, vx, vy, equipo, en plano, cx, cy, alto
def _suavizar(x: np.ndarray, ventana: int) -> np.ndarray:
    """Media móvil centrada por columna (T, J) con bordes replicados."""
    if ventana <= 1:
        return x
    pad = ventana // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    c = np.cumsum(np.concatenate([np.zeros((1, x.shape[1]), xp.dtype), xp], 0), 0)
    return (c[ventana:] - c[:-ventana])[: x.shape[0]] / ventana


def _vel_desde_pos(x: np.ndarray, k: tuple[float, float], ventana: int = 1) -> np.ndarray:
    """vx, vy ≈ k · derivada central de las posiciones (suavizadas con ``ventana`` pasos)."""
    out = np.zeros_like(x[..., 0:2])
    for c in range(2):
        p = _suavizar(x[..., c], ventana)
        d = np.zeros_like(p); d[1:-1] = (p[2:] - p[:-2]) / 2
        out[..., c] = k[c] * d
    return out


def _interpolar_fuera(x: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """Posición de cada jugador: la real cuando está en plano; entre apariciones, interpolación lineal; en los extremos,
    la última/primera vista. (T, J, 2)."""
    T, J = vis.shape
    out = x[..., 0:2].copy()
    t = np.arange(T)
    for j in range(J):
        v = np.where(vis[:, j])[0]
        if len(v) == 0:
            continue
        for c in range(2):
            out[:, j, c] = np.interp(t, v, x[v, j, c])
    return out


def variantes(p: Partido) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Nombre → (jug, rol, mask) estropeados solo para inferir."""
    x0 = p.jug.numpy().astype(np.float32); rol0 = p.rol.numpy(); m0 = p.mask.numpy()
    vis = x0[..., 5] > 0
    k = (D._escala_velocidad(x0[..., 0], x0[..., 2], m0), D._escala_velocidad(x0[..., 1], x0[..., 3], m0))
    out: dict[str, tuple] = {}

    def add(nombre, x=None, rol=None, m=None):
        x = x0 if x is None else x; rol = rol0 if rol is None else rol; m = m0 if m is None else m
        x = x.copy(); rol = rol.copy(); x[~m] = 0.0; rol[~m] = 0
        out[nombre] = (x.astype(np.float16), rol, m)

    add("perfecta")
    # ¿quién aporta? dentro / fuera de plano
    add("solo en plano (como nuestro tracking)", m=m0 & vis)
    add("solo fuera de plano", m=m0 & ~vis)
    # velocidades
    x = x0.copy(); x[..., 2:4] = 0; add("sin velocidades", x)
    x = x0.copy(); x[..., 2:4] = _vel_desde_pos(x0, k); add("velocidad = derivada de la posición exacta", x)
    x = x0.copy(); x[..., 2:4] = _vel_desde_pos(x0, k, 13); add("velocidad = derivada suavizada 1 s", x)
    for m_ruido in (1.0, 3.0):
        xr, _, mr = D.aplicar(p.jug.numpy(), rol0, m0, f"ruido={m_ruido:g}", p.game); xr = xr.astype(np.float32)
        x = x0.copy(); x[..., 2:4] = xr[..., 2:4]; add(f"velocidad recalculada con ruido {m_ruido:g} m (posición exacta)", x)
        x = x0.copy(); x[..., 0:2] = xr[..., 0:2]; add(f"ruido {m_ruido:g} m solo en la posición (velocidad exacta)", x)
        x = x0.copy(); x[..., 0:2] = xr[..., 0:2]; x[..., 2:4] = _vel_desde_pos(xr, k, 13)
        add(f"ruido {m_ruido:g} m y velocidad derivada suavizada 1 s", x)
    # otros canales
    x = x0.copy(); x[..., 0:2] = 0.5; add("sin posición (todos en el centro, velocidad exacta)", x)
    x = x0.copy(); x[..., 4] = 0.5; add("sin equipo", x)
    x = x0.copy(); x[..., 6:9] = 0; add("sin cajas en la imagen (con bandera en plano)", x)
    x = x0.copy(); x[..., 5:9] = 0; add("sin bandera en plano ni cajas", x)
    add("sin rol", rol=np.zeros_like(rol0))
    # ¿se puede sobrellevar lo de fuera de plano?
    pos_i = _interpolar_fuera(x0, vis & m0)
    x = x0.copy(); x[..., 0:2] = pos_i; x[..., 2:4] = np.where(vis[..., None], x0[..., 2:4], _vel_desde_pos(x, k, 13))
    add("fuera de plano: interpolado entre apariciones (velocidad derivada)", x)
    x = x0.copy(); x[..., 0:2] = pos_i; x[..., 2:4] = np.where(vis[..., None], x0[..., 2:4], 0.0)
    add("fuera de plano: interpolado, velocidad 0", x)
    # última posición vista (en línea): interpolación «escalón»
    T = x0.shape[0]; ult = x0[..., 0:2].copy()
    for j in range(x0.shape[1]):
        idx = np.where(vis[:, j], np.arange(T), -1); idx = np.maximum.accumulate(idx)
        ok = idx >= 0; ult[ok, j] = x0[idx[ok], j, 0:2]
    x = x0.copy(); x[..., 0:2] = ult; x[..., 2:4] = np.where(vis[..., None], x0[..., 2:4], 0.0)
    add("fuera de plano: última posición vista, velocidad 0", x)
    for m_ruido in (3.0, 8.0):
        xr, _, _ = D.aplicar(p.jug.numpy(), rol0, m0, f"ruido={m_ruido:g}", p.game); xr = xr.astype(np.float32)
        x = x0.copy(); x[..., 0:2] = np.where(vis[..., None], x0[..., 0:2], xr[..., 0:2])
        x[..., 2:4] = np.where(vis[..., None], x0[..., 2:4], _vel_desde_pos(x, k, 13))
        add(f"fuera de plano: posición con ruido {m_ruido:g} m (velocidad derivada)", x)
    return out


def cargar(nombre: str, dev) -> Modelo:
    carpeta = SALIDA / nombre
    args = json.load(open(carpeta / "mejor.json"))["args"]
    modelo = Modelo(usar_pos=not args["sin_posiciones"], usar_spot=not args["sin_spotter"], d=args["d"],
                    capas_t=args["capas_t"], W=args["W"]).to(dev)
    sd = torch.load(carpeta / "mejor.pt", map_location=dev)
    if "rol.weight" in sd and sd["rol.weight"].shape[0] < modelo.rol.weight.shape[0]:   # modelos de antes del token balón
        sd["rol.weight"] = torch.cat([sd["rol.weight"], torch.zeros(modelo.rol.weight.shape[0] - sd["rol.weight"].shape[0],
                                                                    sd["rol.weight"].shape[1], device=dev)])
    modelo.load_state_dict(sd)
    return modelo.eval()


def parte_sensibilidad(nombres: list[str], dev) -> None:
    _, _, val_n = particion()
    val = [Partido(g, 2) for g in val_n]
    vars_por_partido = [variantes(p) for p in val]
    claves = list(vars_por_partido[0].keys())
    modelos = {n: cargar(n, dev) for n in nombres}
    L = ["# Sensibilidad del modelo «ambas» a la entrada (val, métrica interna macro-F1@0,15 ±6 pasos)", "",
         "Solo inferencia: el modelo se entrenó con posiciones perfectas y aquí se le estropea la entrada. Una caída",
         "pequeña = el modelo no depende de ese canal; una grande = lo usa (reentrenando podría recuperar parte).", "",
         "| Entrada | " + " | ".join(f"`{n}`" for n in nombres) + " | " + " · ".join(CLASES) + f" (`{nombres[0]}`) |",
         "|---|" + "---|" * len(nombres) + "---|"]
    for clave in claves:
        fila, f1s = [], None
        for n in nombres:
            ps = []
            for p, v in zip(val, vars_por_partido):
                q = copy.copy(p); jug, rol, m = v[clave]
                q.jug, q.rol, q.mask = torch.from_numpy(jug), torch.from_numpy(rol), torch.from_numpy(m)
                ps.append(q)
            mac, f1, _ = evaluar(modelos[n], ps, W, dev)
            fila.append(f"{mac:.1f}"); f1s = f1s or f1
        ocup = float(np.mean([v[clave][2].sum(1).mean() for v in vars_por_partido]))
        L.append(f"| {clave} ({ocup:.1f} jug.) | " + " | ".join(fila) + " | " + " · ".join(f"{f:.0f}" for f in f1s) + " |")
        print(L[-1], flush=True)
    ref = {n: json.load(open(SALIDA / n / "mejor.json"))["val_macro_interno"] for n in ("solo_spot", "solo_spot_s1")}
    L += ["", "Referencia sin posiciones (`solo_spot`, `solo_spot_s1`, val interno): "
          + " / ".join(f"{v:.1f}" for v in ref.values()) + ". Entre paréntesis, jugadores por instante en val."]
    (SALIDA / "sensibilidad_sensibilidad.md").write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------------------------------------
def _emparejar(probs: np.ndarray, ev_step: np.ndarray, ev_cls: np.ndarray, umbral: float):
    """Como ``f1_por_clase`` pero devuelve acertado[i] por evento y los FP (clase, paso)."""
    pred = eventos(probs, umbral)
    acertado = np.zeros(len(ev_step), bool); fps = []
    for c in range(8):
        idx_c = np.where(ev_cls == c)[0]; gt = ev_step[idx_c]; orden = np.argsort(gt); gt = gt[orden]; idx_c = idx_c[orden]
        usado = np.zeros(len(gt), bool)
        for s, _ in pred[c]:
            i = np.searchsorted(gt, s - TOL); j = np.searchsorted(gt, s + TOL, side="right")
            libres = [k for k in range(i, j) if not usado[k]]
            if libres:
                k = min(libres, key=lambda k: abs(gt[k] - s)); usado[k] = True; acertado[idx_c[k]] = True
            else:
                fps.append((c, s))
    return acertado, fps


def _grupos(p: Partido) -> tuple[np.ndarray, np.ndarray]:
    """Por evento: grupo G1/G2/G3 (visibilidad del ejecutor en el h5 en su fotograma) y jugadores en plano en su paso."""
    lab = json.loads((LABELS / f"{p.game}.json").read_text())
    evs = [e for e in lab["events"] if 0 <= e["frame"] // p.stride < p.T]
    assert len(evs) == len(p.ev_step)
    with h5py.File(ROOT / H5["valid"], "r") as h:
        a = np.concatenate([h[f"{p.game}_H{k}"][:] for k in (1, 2) if f"{p.game}_H{k}" in h])
    fr = a[:, 0].astype(np.int64); orden = np.argsort(fr, kind="stable"); a, fr = a[orden], fr[orden]
    grupo = np.empty(len(evs), object)
    for i, e in enumerate(evs):
        lo, hi = np.searchsorted(fr, e["frame"]), np.searchsorted(fr, e["frame"], side="right")
        filas = a[lo:hi]; caja = np.nan_to_num(filas[:, 11]) > 0
        if not caja.any():
            grupo[i] = "G2"
        elif (caja & (filas[:, 1] == e["player_id"])).any():
            grupo[i] = "G1"
        else:
            grupo[i] = "G3"
    n_vis = (p.jug.numpy()[p.ev_step, :, 5] > 0).sum(1)
    return grupo, n_vis


def parte_eventos(a: str, b: str, dev) -> None:
    _, _, val_n = particion()
    val = [Partido(g, 2) for g in val_n]
    ma, mb = cargar(a, dev), cargar(b, dev)
    filas = []   # por evento: clase, grupo, n_vis, acierto_a, acierto_b
    fp_a, fp_b = [], []
    for p in val:
        pa, pb = inferir(ma, p, W, dev), inferir(mb, p, W, dev)
        ok_a, f_a = _emparejar(pa, p.ev_step, p.ev_cls, UMBRAL); ok_b, f_b = _emparejar(pb, p.ev_step, p.ev_cls, UMBRAL)
        grupo, n_vis = _grupos(p)
        vis_t = (p.jug.numpy()[:, :, 5] > 0).sum(1)
        fp_a += [(c, int(vis_t[s])) for c, s in f_a]; fp_b += [(c, int(vis_t[s])) for c, s in f_b]
        # duración del tramo sin nadie en plano que contiene cada paso (s); 0 si hay alguien en plano
        cero = vis_t == 0; dur = np.zeros(p.T, np.float32); t = 0
        while t < p.T:
            if cero[t]:
                u = t
                while u < p.T and cero[u]:
                    u += 1
                dur[t:u] = (u - t) / 12.5; t = u
            else:
                t += 1
        for i in range(len(p.ev_step)):
            filas.append((int(p.ev_cls[i]), grupo[i], int(n_vis[i]), bool(ok_a[i]), bool(ok_b[i]), float(dur[p.ev_step[i]])))
    cls = np.array([f[0] for f in filas]); grp = np.array([f[1] for f in filas]); nv = np.array([f[2] for f in filas])
    oa = np.array([f[3] for f in filas]); ob = np.array([f[4] for f in filas])
    tramo = np.where(nv <= 4, "≤4 en plano", np.where(nv <= 8, "5-8 en plano", "≥9 en plano"))
    dur = np.array([f[5] for f in filas])
    sin_cajas = np.where(dur == 0, "con alguien en plano", np.where(dur <= 3, "nadie en plano ≤3 s",
                         np.where(dur <= 8, "nadie en plano 3-8 s", np.where(dur <= 20, "nadie en plano 8-20 s", "nadie en plano >20 s"))))

    def bloque(titulo: str, claves: np.ndarray, orden: list) -> list[str]:
        L = [f"**{titulo}**", "", "| Grupo | eventos | recall `" + a + "` | recall `" + b + "` | gana | pierde | ganancia neta (eventos) |",
             "|---|---|---|---|---|---|---|"]
        for k in orden:
            s = claves == k
            if not s.any():
                continue
            g, pierde = int((oa & ~ob & s).sum()), int((~oa & ob & s).sum())
            L.append(f"| {k} | {int(s.sum())} | {100 * oa[s].mean():.1f} | {100 * ob[s].mean():.1f} | {g} | {pierde} | {g - pierde:+d} |")
        return L + [""]

    L = [f"# Dónde gana `{a}` a `{b}` (val, umbral {UMBRAL}, ±{TOL} pasos, métrica interna)", "",
         f"Recall por grupo de eventos; FP: `{a}` {len(fp_a)}, `{b}` {len(fp_b)} "
         f"(en instantes con ≤4 en plano: {sum(1 for _, v in fp_a if v <= 4)} / {sum(1 for _, v in fp_b if v <= 4)}).", ""]
    L += bloque("Por clase", np.array([CLASES[c] for c in cls]), CLASES)
    L += bloque("Por visibilidad del ejecutor (h5)", grp, ["G1", "G2", "G3"])
    L += bloque("Por jugadores en plano en el instante del evento", tramo, ["≤4 en plano", "5-8 en plano", "≥9 en plano"])
    L += bloque("Por duración del tramo sin nadie en plano (corto = primer plano, largo = repetición)", sin_cajas,
                ["con alguien en plano", "nadie en plano ≤3 s", "nadie en plano 3-8 s", "nadie en plano 8-20 s", "nadie en plano >20 s"])
    for c in ("pass", "drive", "throw-in", "cross"):
        s = cls == CLASES.index(c)
        L += bloque(f"{c}: por visibilidad", np.where(s, grp, "—"), ["G1", "G2", "G3"])
    L += ["G1 = el ejecutor tiene caja; G2 = ningún jugador tiene caja (repetición o primer plano); G3 = hay cajas pero no la del ejecutor."]
    (SALIDA / f"sensibilidad_eventos_{a}_vs_{b}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("parte", choices=["sensibilidad", "eventos"])
    ap.add_argument("--modelos", nargs="+", default=["ambas", "ambas_s1"])
    ap.add_argument("--a", default="ambas"); ap.add_argument("--b", default="solo_spot")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if args.parte == "sensibilidad":
        parte_sensibilidad(args.modelos, dev)
    else:
        parte_eventos(args.a, args.b, dev)


if __name__ == "__main__":
    main()
