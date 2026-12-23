"""Entrena y evalúa la segunda etapa «estado del juego» (``modelo.py``) sobre los ficheros de ``preparar.py``.

- Entrena con 42 partidos de FOOTPASS train; 6 fijos (``RESERVA``) solo para parar a tiempo y elegir época; val
  (game_18/24/47) solo se mide, nunca elige.
- Etiqueta densa: la clase del evento en ±``radio`` pasos alrededor de su instante, fondo en el resto. Pérdida de
  entropía cruzada con peso del fondo ``--peso-fondo`` y, opcionalmente, pesos de clase por raíz de la frecuencia.
- Métrica de parada: macro-F1@0,15 de las 8 clases en la reserva, con un decodificador sencillo (máximo local en ±6
  pasos, emparejamiento voraz a ±6 pasos = ±12 fotogramas). La cifra oficial sale del arnés sobre la caché exportada.
- ``--exportar`` escribe ``<vídeo>.tdeed.EJ_<nombre>.npz`` para los 3 de val con el mejor punto, en el formato de las
  cachés de T-DEED (13 clases de BAS; HIGH PASS, OUT, FREE KICK y GOAL a cero), para ``evaluar_iteracion.py`` y
  ``comparacion_oficial.py``.

Uso (contenedor, una GPU):
  python scripts/estado_juego/entrenar.py --nombre ambas --exportar
  python scripts/estado_juego/entrenar.py --nombre solo_spot --sin-posiciones --exportar
  python scripts/estado_juego/entrenar.py --nombre solo_pos --sin-spotter --exportar
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.estado_juego import degradar as D  # noqa: E402
from scripts.estado_juego.modelo import ROL_BALON, Modelo, espejo  # noqa: E402
from scripts.estado_juego.preparar import BAS_DE, CLASES, OUT as DATOS  # noqa: E402

LABELS = ROOT / "datasets/spotter_tv/labels/footpass"
SALIDA = ROOT / "output/estado_juego"
BAS13 = ["background", "PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT", "BALL PLAYER BLOCK",
         "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]
TOL = 6          # ±12 fotogramas a stride 2
UMBRAL = 0.15    # el del reto PCBAS


def particion() -> tuple[list[str], list[str], list[str]]:
    """(entrenamiento, reserva, val) por nombre de partido; la reserva son 6 de train elegidos con semilla fija."""
    train, val = [], []
    for p in sorted(LABELS.glob("*.json")):
        lab = json.loads(p.read_text())
        (train if lab["split"] == "train" else val).append(lab["match"])
    rng = np.random.default_rng(0)
    reserva = sorted(rng.choice(sorted(train), 6, replace=False).tolist(), key=lambda s: int(s.split("_")[1]))
    return [g for g in train if g not in reserva], reserva, val


class Partido:
    def __init__(self, game: str, radio: int, degradar: str = "", balon: bool = False, datos: Path | None = None):
        z = np.load((datos or DATOS) / f"{game}.npz", allow_pickle=True)   # datos: otra carpeta (posiciones de nuestro tracking)
        self.game, self.T, self.stride, self.fps = game, int(z["T"]), int(z["stride"]), float(z["fps"])
        self.video = str(z["video"])
        jug, rol, mask = D.aplicar(z["jug"], z["rol"], z["mask"], degradar, game)
        if balon:   # token 23: el balón de nuestro detector (balon.py), sin degradar; siempre presente, «en plano» = detectado
            b = np.load(DATOS / f"{game}.balon.npz")["balon"].astype(np.float32)        # (T, 3): cx, cy, conf
            tok = np.zeros((self.T, 1, jug.shape[2]), np.float16)
            vis = b[:, 2] > 0
            tok[:, 0, 5] = vis; tok[:, 0, 6] = b[:, 0] * vis; tok[:, 0, 7] = b[:, 1] * vis; tok[:, 0, 8] = b[:, 2]
            jug = np.concatenate([jug, tok], 1)
            rol = np.concatenate([rol, np.full((self.T, 1), ROL_BALON, np.int8)], 1)
            mask = np.concatenate([mask, np.ones((self.T, 1), bool)], 1)
        self.jug = torch.from_numpy(jug)                 # float16 (T, 22[+1], 9)
        self.rol = torch.from_numpy(rol)                 # int8 (T, 22[+1])
        self.mask = torch.from_numpy(mask)               # bool (T, 22[+1])
        self.spot = torch.from_numpy(z["spot"])          # float16 (T, 31)
        self.ev_step, self.ev_cls = z["ev_step"].astype(np.int64), z["ev_cls"].astype(np.int64)
        y = np.zeros(self.T, np.int64)
        for s, c in zip(self.ev_step, self.ev_cls):      # la clase del evento en ±radio pasos; el último escribe
            y[max(0, s - radio): s + radio + 1] = c + 1
        self.y = torch.from_numpy(y)

    def ventana(self, s: int, W: int) -> tuple:
        e = s + W
        return self.jug[s:e], self.rol[s:e], self.mask[s:e], self.spot[s:e], self.y[s:e]


def lote(partidos: list[Partido], idx: list[tuple[int, int]], W: int, flip: bool, dev) -> tuple:
    piezas = [partidos[i].ventana(s, W) for i, s in idx]
    jug, rol, mask, spot, y = (torch.stack([p[k] for p in piezas]) for k in range(5))
    if flip:
        sel = torch.rand(len(idx)) < 0.5
        if sel.any():
            jug[sel] = espejo(jug[sel].float()).to(jug.dtype)
    return jug.to(dev), rol.to(dev), mask.to(dev), spot.to(dev), y.to(dev)


@torch.no_grad()
def inferir(modelo: Modelo, p: Partido, W: int, dev, batch: int = 64) -> np.ndarray:
    """Probabilidades (T, 9) por ventanas deslizantes con solape de W/2, promediando los logits."""
    modelo.eval()
    inicios = list(range(0, max(1, p.T - W + 1), W // 2))
    if inicios[-1] + W < p.T:
        inicios.append(p.T - W)
    logits = torch.zeros(p.T, 9, device=dev); cuenta = torch.zeros(p.T, 1, device=dev)
    for k in range(0, len(inicios), batch):
        idx = [(0, s) for s in inicios[k: k + batch]]
        jug, rol, mask, spot, _ = lote([p], idx, W, False, dev)
        out = modelo(jug, rol, mask, spot)
        for (_, s), o in zip(idx, out):
            logits[s: s + W] += o; cuenta[s: s + W] += 1
    return torch.softmax(logits / cuenta.clamp(min=1), -1).cpu().numpy()


def eventos(probs: np.ndarray, umbral: float) -> dict[int, list[tuple[int, float]]]:
    """Por clase, (paso, confianza) de los máximos locales en ±TOL pasos con probabilidad ≥ umbral."""
    out = {}
    for c in range(1, probs.shape[1]):
        p = probs[:, c]
        loc = np.ones(len(p), bool)
        for d in range(1, TOL + 1):
            loc[d:] &= p[d:] >= p[:-d]; loc[:-d] &= p[:-d] > p[d:]
        idx = np.where(loc & (p >= umbral))[0]
        out[c - 1] = sorted(zip(idx.tolist(), p[idx].tolist()), key=lambda t: -t[1])
    return out


def f1_por_clase(probs: np.ndarray, ev_step: np.ndarray, ev_cls: np.ndarray, umbral: float = UMBRAL) -> np.ndarray:
    """(8, 3): tp, fp, fn por clase con emparejamiento voraz por confianza a ±TOL pasos."""
    cnt = np.zeros((8, 3), np.int64)
    pred = eventos(probs, umbral)
    for c in range(8):
        gt = np.sort(ev_step[ev_cls == c]); usado = np.zeros(len(gt), bool)
        tp = 0
        for s, _ in pred[c]:
            i = np.searchsorted(gt, s - TOL); j = np.searchsorted(gt, s + TOL, side="right")
            libres = [k for k in range(i, j) if not usado[k]]
            if libres:
                k = min(libres, key=lambda k: abs(gt[k] - s)); usado[k] = True; tp += 1
        cnt[c] = tp, len(pred[c]) - tp, len(gt) - tp
    return cnt


def macro(cnt: np.ndarray) -> tuple[float, list[float]]:
    f1 = [2 * tp / max(1, 2 * tp + fp + fn) * 100 for tp, fp, fn in cnt]
    return float(np.mean([f for f, c in zip(f1, cnt) if c[0] + c[2] > 0])), f1


def evaluar(modelo: Modelo, partidos: list[Partido], W: int, dev) -> tuple[float, list[float], float]:
    cnt = np.zeros((8, 3), np.int64); perdida, n = 0.0, 0
    for p in partidos:
        probs = inferir(modelo, p, W, dev)
        cnt += f1_por_clase(probs, p.ev_step, p.ev_cls)
        perdida += float(F.nll_loss(torch.log(torch.from_numpy(probs) + 1e-6), p.y, reduction="sum")); n += p.T
    m, f1 = macro(cnt)
    return m, f1, perdida / n


def exportar(modelo: Modelo, partidos: list[Partido], W: int, dev, nombre: str) -> None:
    for p in partidos:
        probs = inferir(modelo, p, W, dev)
        out = np.zeros((p.T, len(BAS13)), np.float32)
        out[:, 0] = probs[:, 0]
        for k, c in enumerate(CLASES):
            out[:, BAS13.index(BAS_DE[c])] = probs[:, k + 1]
        v = Path(p.video)
        np.savez_compressed(v.with_name(f"{v.stem}.tdeed.EJ_{nombre}.npz"), probs=out, classes=np.array(BAS13),
                            stride=np.array(p.stride), fps=np.array(p.fps))
        print(f"  caché {v.stem}.tdeed.EJ_{nombre}.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--sin-posiciones", action="store_true")
    ap.add_argument("--sin-spotter", action="store_true")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--epocas", type=int, default=30)
    ap.add_argument("--paciencia", type=int, default=8)
    ap.add_argument("--W", type=int, default=384)
    ap.add_argument("--salto", type=int, default=192, help="ventanas por época = pasos / salto")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--radio", type=int, default=2)
    ap.add_argument("--peso-fondo", type=float, default=1.0)
    ap.add_argument("--pesos-clase", choices=["no", "sqrt"], default="no")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--capas-t", type=int, default=4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--exportar", action="store_true")
    ap.add_argument("--humo", action="store_true", help="prueba rápida: 3 partidos, 20 iteraciones")
    ap.add_argument("--degradar", default="", help="receta de degradar.py (p. ej. en_plano,equipo=0.15); vacía = perfecta")
    ap.add_argument("--balon", action="store_true", help="añade el balón de balon.py como token (hace falta <partido>.balon.npz)")
    args = ap.parse_args()

    torch.manual_seed(args.semilla); np.random.seed(args.semilla)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    carpeta = SALIDA / args.nombre; carpeta.mkdir(parents=True, exist_ok=True)
    log = open(carpeta / "log.md", "a")

    def escribe(s: str) -> None:
        print(s, flush=True); log.write(s + "\n"); log.flush()

    tr_n, res_n, val_n = particion()
    if args.humo:
        tr_n, res_n = tr_n[:2], res_n[:1]
    t0 = time.time()
    tr = [Partido(g, args.radio, args.degradar, args.balon) for g in tr_n if (DATOS / f"{g}.npz").exists()]
    res = [Partido(g, args.radio, args.degradar, args.balon) for g in res_n if (DATOS / f"{g}.npz").exists()]
    val = [Partido(g, args.radio, args.degradar, args.balon) for g in val_n]
    ocup = float(np.mean([p.mask.float().sum(1).mean().item() for p in val]))
    escribe(f"# {args.nombre}\n\n{vars(args)}\n\nentrenamiento {len(tr)} partidos, reserva {len(res)} "
            f"({', '.join(res_n)}), val {len(val)}; jugadores por instante en val {ocup:.1f}; carga {time.time() - t0:.0f} s")

    modelo = Modelo(usar_pos=not args.sin_posiciones, usar_spot=not args.sin_spotter, d=args.d, capas_t=args.capas_t,
                    W=args.W).to(dev)
    escribe(f"parámetros: {sum(p.numel() for p in modelo.parameters()) / 1e6:.2f} M")

    pesos = torch.ones(9)
    pesos[0] = args.peso_fondo
    if args.pesos_clase == "sqrt":
        n = np.bincount(np.concatenate([p.ev_cls for p in tr]), minlength=8).astype(np.float64)
        pesos[1:] = torch.from_numpy(np.clip(np.sqrt(np.median(n) / n), 0.5, 5.0)).float()
    escribe(f"pesos de clase: {[round(float(w), 2) for w in pesos]}")
    criterio = nn.CrossEntropyLoss(weight=pesos.to(dev))

    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=0.01)
    ventanas_epoca = sum(max(1, (p.T - args.W) // args.salto) for p in tr)
    iters = 20 if args.humo else max(1, ventanas_epoca // args.batch)
    calent = max(1, iters)                                    # 1 época de calentamiento lineal, luego coseno
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, calent),
              torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, iters * args.epocas - calent), 1e-6)], [calent])
    escribe(f"{iters} iteraciones por época de {args.batch} ventanas de {args.W} pasos")

    mejor, mejor_ep, sin_mejora = -1.0, -1, 0
    escribe("\n| época | pérdida | reserva macro | reserva pérdida | val macro (solo informa) | lr | min |\n|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(args.semilla)
    for ep in range(1, args.epocas + 1):
        modelo.train(); t0 = time.time(); acum = 0.0
        for it in range(iters):
            idx = []
            for _ in range(args.batch):
                i = int(rng.integers(len(tr))); s = int(rng.integers(0, max(1, tr[i].T - args.W)))
                idx.append((i, s))
            jug, rol, mask, spot, y = lote(tr, idx, args.W, True, dev)
            out = modelo(jug, rol, mask, spot)
            perdida = criterio(out.reshape(-1, 9), y.reshape(-1))
            opt.zero_grad(set_to_none=True); perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step(); sched.step(); acum += perdida.item()
        m_res, f1_res, l_res = evaluar(modelo, res, args.W, dev)
        m_val, f1_val, _ = evaluar(modelo, val, args.W, dev)
        escribe(f"| {ep} | {acum / iters:.4f} | {m_res:.1f} | {l_res:.4f} | {m_val:.1f} | {sched.get_last_lr()[0]:.1e} "
                f"| {(time.time() - t0) / 60:.1f} |")
        if m_res > mejor:
            mejor, mejor_ep, sin_mejora = m_res, ep, 0
            torch.save(modelo.state_dict(), carpeta / "mejor.pt")
            json.dump({"epoca": ep, "reserva_macro": m_res, "reserva_f1": dict(zip(CLASES, f1_res)),
                       "val_macro_interno": m_val, "val_f1_interno": dict(zip(CLASES, f1_val)), "args": vars(args)},
                      open(carpeta / "mejor.json", "w"), indent=1, ensure_ascii=False)
        else:
            sin_mejora += 1
            if sin_mejora >= args.paciencia:
                escribe(f"\nsin mejora en {args.paciencia} épocas: paro"); break
    escribe(f"\nmejor época {mejor_ep}: reserva macro {mejor:.1f}")
    if args.exportar:
        modelo.load_state_dict(torch.load(carpeta / "mejor.pt", map_location=dev))
        exportar(modelo, val, args.W, dev, args.nombre)


if __name__ == "__main__":
    main()
