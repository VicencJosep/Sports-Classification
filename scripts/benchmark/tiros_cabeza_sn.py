"""Tiros amateur (§7.38): cabeza SN de T-DEED (Shots on/off target, SoccerNet-v2) frente a la clase SHOT de BAS, con la
verdad limpia de output/auditoria_gt. Aciertos a ±1 s con un presupuesto fijo de candidatos por hora (NMS de ±1 s).
Uso (contenedor): python -m scripts.benchmark.tiros_cabeza_sn
"""
import csv, numpy as np
M = {'vandalia': ('backend/storage/videos/44ce7cc16ec49134/source', 'output/auditoria_gt/vandalia', (2762, 5484), 29.97002997),
     'la_roca': ('backend/storage/videos/95cc859503cca46f/source', 'output/auditoria_gt/la_roca', (194, 3193), 30.0)}
MODELS = ['SoccerNetBall_challenge2', 'SNB_tv3', 'SNB_pano1']
BUDGETS = [5, 10, 20, 40]
def secs(s):
    p = [float(x) for x in s.split(':')]; return sum(v * 60 ** i for i, v in enumerate(reversed(p)))
def peaks(t, y, win=1.0):
    order = np.argsort(-y); taken = np.zeros(len(y), bool); out = []
    for i in order:
        if y[i] < 0.01: break
        if taken[i]: continue
        out.append((t[i], y[i])); taken[np.abs(t - t[i]) <= win] = True
    return out
def hits(pk, shots, thr, tol):
    used = set(); h = 0
    for s in shots:
        c = [(abs(pt - s), j) for j, (pt, py) in enumerate(pk) if py >= thr and abs(pt - s) <= tol and j not in used]
        if c: used.add(min(c)[1]); h += 1
    return h
for name, (stem, aud, (a, b), fps) in M.items():
    dud = {round(float(r['t_s']), 1) for r in csv.DictReader(open(f'{aud}/dudosos.csv'))}
    shots = [secs(r['tiempo']) for r in csv.DictReader(open(f'{aud}/verdad_limpia.csv')) if r['etiqueta'] == 'shot']
    shots = [s for s in shots if a <= s <= b]
    sure = [s for s in shots if not any(abs(s - d) < 0.6 for d in dud)]
    hours = (b - a) / 3600
    print(f'\n### {name}: {len(shots)} tiros en la verdad limpia ({len(sure)} sin dudosos), {hours:.2f} h')
    print('| Modelo · señal | máx. en ±1 s de cada tiro | aciertos ±1 s con 5 / 10 / 20 / 40 candidatos por hora |')
    print('|---|---|---|')
    for m in MODELS:
        d = np.load(f'{stem}.tdeed.{m}.npz', allow_pickle=True)
        n = d['probs'].shape[0]; t = np.arange(n) * int(d['stride']) / fps
        sel = (t >= a) & (t <= b)
        cb = list(d['classes']); cs = list(d['classes_sn'])
        sig = {'BAS SHOT': d['probs'][:, cb.index('SHOT')],
               'SN a puerta': d['probs_sn'][:, cs.index('Shots on target')],
               'SN fuera': d['probs_sn'][:, cs.index('Shots off target')]}
        sig['SN tiro (a puerta + fuera)'] = sig['SN a puerta'] + sig['SN fuera']
        for k, y in sig.items():
            tt, yy = t[sel], y[sel]
            pk = peaks(tt, yy)
            mx = [float(yy[np.abs(tt - s) <= 1.0].max()) for s in shots]
            cells = []
            for B in BUDGETS:
                k_ = int(B * hours)
                thr = sorted([p[1] for p in pk], reverse=True)[k_ - 1] if len(pk) >= k_ else 0.01
                cells.append(f'{hits(pk, shots, thr, 1.0)}/{len(shots)}')
            short = {'SoccerNetBall_challenge2': 'challenge2'}.get(m, m)
            print(f'| {short} · {k} | ' + ' '.join(f'{x:.2f}' for x in mx) + ' | ' + ' · '.join(cells) + ' |')
