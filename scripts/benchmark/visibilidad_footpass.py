"""Cinco cajas de FOOTPASS val según la visibilidad del ejecutor (§7.38 §2.1b), a partir de
output/radiografia_clases/pcbas/eventos.csv y del h5 táctico de val (columnas 0 frame, 9-12 caja, 13 clase).
G1 ejecutor con caja · G2 fotograma sin ninguna caja (repetición / primer plano) · G3 ejecutor sin caja, otros con caja.
Uso (contenedor): python -m scripts.benchmark.visibilidad_footpass SoccerNetBall_challenge2 AdaSpot_big SNB_tv3

`cargar()` y `grupo()` son la misma lógica en forma de funciones: `radiografia_clases.py` las importa para la columna
de visibilidad de pcbas y para quitar del fondo los tramos sin cajas (`con_caja`).
"""
import collections
import csv
import sys

import numpy as np

ROOT = '/app'
H5 = f'{ROOT}/datasets/SoccerNet/pcbas-2026/labels/val_tactical_data.h5'
FPS = 25  # el h5 y Labels-ball de FOOTPASS van a 25 fps


def cargar(h5: str = H5):
    """(grupo de cada evento del h5 por (partido, fotograma), fotogramas con alguna caja por partido).
    El segundo es un vector booleano por fotograma del partido: False donde ningún jugador tiene caja (G2) y en los
    fotogramas que el h5 no cubre (antes del primero, entre las dos partes y después del último)."""
    import h5py
    ev, con_caja = {}, {}
    with h5py.File(h5, 'r') as f:
        for k in f.keys():
            a = f[k][:]; g = k.rsplit('_', 1)[0]
            fr = a[:, 0].astype(np.int64); box = ~np.isnan(a[:, 9]) & (np.nan_to_num(a[:, 11]) > 0)
            anybox = np.zeros(int(fr.max()) + 1, bool)
            anybox[fr[box]] = True
            for i in np.where(a[:, 13] > 0)[0]:
                ev[(g, int(fr[i]))] = 'G1' if box[i] else ('G3' if anybox[int(fr[i])] else 'G2')
            v = con_caja.get(g, np.zeros(0, bool))
            if len(v) < len(anybox):
                v = np.concatenate([v, np.zeros(len(anybox) - len(v), bool)])
            v[: len(anybox)] |= anybox
            con_caja[g] = v
    return ev, con_caja


def grupo(ev, partido: str, t_s) -> str:
    """Grupo del evento de la verdad en t_s (el del h5 a ±2 fotogramas). t_s como en eventos.csv (2 decimales)."""
    fr = round(float(t_s) * FPS)
    for d in (0, -1, 1, -2, 2):
        if (partido, fr + d) in ev: return ev[(partido, fr + d)]
    return '?'


def caja(r, m):
    c = r[f'{m}:categoria']
    if c == 'acierto': return 'ok'
    if c in ('a destiempo', 'fundido'): return 'inst'
    if c == 'otra clase': return 'tipo'
    if float(r[f'{m}:su_clase'] or 0) >= 0.2: return 'conf'
    if float(r[f'{m}:otra_accion'] or 0) >= 0.2: return 'tipo'
    return 'det'


def main() -> None:
    ev, _ = cargar()
    rows = list(csv.DictReader(open(f'{ROOT}/output/radiografia_clases/pcbas/eventos.csv')))
    models = sys.argv[1:]
    K = ['ok', 'conf', 'tipo', 'inst', 'det']
    tab = collections.defaultdict(collections.Counter); n = collections.Counter(); ncls = collections.Counter()
    for r in rows:
        g = grupo(ev, r['partido'], r['t_s']); n[g] += 1; ncls[(r['clase'], g)] += 1
        for m in models:
            tab[(g, m)][caja(r, m)] += 1; tab[(r['clase'] + '|' + g, m)][caja(r, m)] += 1
    short = {'SoccerNetBall_challenge2': 'T-DEED', 'AdaSpot_big': 'AdaSpot-b', 'AdaSpot_small': 'AdaSpot-s'}
    print('grupos:', dict(n))
    print('| Grupo (n) | ' + ' | '.join(short.get(m, m) for m in models) + ' |'); print('|---|' + '---|' * len(models))
    for g in ('G1', 'G2', 'G3', '?'):
        if not n[g]: continue
        cells = []
        for m in models:
            t = tab[(g, m)]; tot = sum(t.values()); cells.append(' · '.join(str(round(100 * t[k] / tot)) for k in K))
        print(f'| {g} ({n[g]}) | ' + ' | '.join(cells) + ' |')
    print('\npor clase (acierto · det) G1 / G2+G3:')
    for c in sorted({k[0] for k in ncls}, key=lambda c: -sum(v for (cc, g), v in ncls.items() if cc == c)):
        parts = []
        for m in models:
            t1 = tab[(c + '|G1', m)]; tot1 = sum(t1.values()) or 1
            t2 = tab[(c + '|G2', m)] + tab[(c + '|G3', m)]; tot2 = sum(t2.values()) or 1
            parts.append(f"{short.get(m, m)} {round(100*t1['ok']/tot1)}·{round(100*t1['det']/tot1)} / {round(100*t2['ok']/tot2)}·{round(100*t2['det']/tot2)}")
        print(f"{c} (G1 {ncls[(c,'G1')]}, G2+G3 {ncls[(c,'G2')]+ncls[(c,'G3')]}): " + ' | '.join(parts))

    print('\ncinco cajas solo G1 (ejecutor visible), por clase:')
    print('| Clase (n) | ' + ' | '.join(short.get(m, m) for m in models) + ' |'); print('|---|' + '---|' * len(models))
    for c in sorted({k[0] for k in ncls}, key=lambda c: -ncls[(c, 'G1')]):
        cells = []
        for m in models:
            t = tab[(c + '|G1', m)]; tot = sum(t.values()) or 1
            v = [round(100 * t[k] / tot) for k in K]; worst = max(range(1, 5), key=lambda i: v[i])
            cells.append(' · '.join((f'**{x}**' if i == worst and x > 0 else str(x)) for i, x in enumerate(v)))
        print(f"| {c} ({ncls[(c, 'G1')]}) | " + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
