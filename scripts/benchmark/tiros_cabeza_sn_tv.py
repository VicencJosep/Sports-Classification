"""Tiros en TV (§7.38): cabeza SN de T-DEED (a puerta + fuera) frente a SHOT de BAS en Middlesbrough y FOOTPASS val.
AP a ±1 s y aciertos con un presupuesto fijo de candidatos por hora. Uso: python -m scripts.benchmark.tiros_cabeza_sn_tv"""
import numpy as np
from scripts.benchmark.radiografia import load_dataset
from scripts.benchmark.eval_gt_prf import load_cache
MODELS = ['SoccerNetBall_challenge2', 'SNB_tv3', 'SNB_pano1']
BUDGETS = [2, 5, 10, 20]
def peaks(t, y, win=1.0):
    order = np.argsort(-y); taken = np.zeros(len(y), bool); out = []
    for i in order:
        if y[i] < 0.01: break
        if taken[i]: continue
        out.append((t[i], y[i])); taken[np.abs(t - t[i]) <= win] = True
    return out
def hits(pk, shots, thr, tol=1.0):
    used = set(); h = 0
    for s in shots:
        c = [(abs(pt - s), j) for j, (pt, py) in enumerate(pk) if py >= thr and abs(pt - s) <= tol and j not in used]
        if c: used.add(min(c)[1]); h += 1
    return h
def ap(pk_all, shots_all, tol=1.0):  # AP con emparejamiento greedy por confianza, todos los partidos juntos
    items = sorted([(py, gi, pt) for gi, pk in enumerate(pk_all) for pt, py in pk], reverse=True)
    used = [set() for _ in shots_all]; tp = []; n = sum(len(s) for s in shots_all)
    for py, gi, pt in items:
        c = [(abs(s - pt), k) for k, s in enumerate(shots_all[gi]) if abs(s - pt) <= tol and k not in used[gi]]
        if c: used[gi].add(min(c)[1]); tp.append(1)
        else: tp.append(0)
    tp = np.array(tp); ctp = np.cumsum(tp); prec = ctp / np.arange(1, len(tp) + 1)
    return float(np.sum(prec * tp) / max(n, 1))
for ds in ['efl_val', 'pcbas']:
    games, vocab, merge = load_dataset(ds)
    hours = sum((g.span[1] - g.span[0]) for g in games) / 3600
    nshots = sum(len(g.gt.get('SHOT', [])) for g in games)
    print(f'\n### {ds}: {nshots} tiros, {hours:.2f} h')
    print('| Modelo · señal | AP ±1 s | aciertos con 2 / 5 / 10 / 20 candidatos por hora |'); print('|---|---|---|')
    for m in MODELS:
        caches = [load_cache(g.stem.with_name(f'{g.stem.name}.tdeed.{m}.npz'), g.fps) for g in games]
        for k in ['BAS SHOT', 'SN tiro (a puerta + fuera)', 'máx(BAS SHOT, SN tiro)']:
            pk_all, shots_all = [], []
            for g, c in zip(games, caches):
                t = np.arange(c.probs.shape[0]) * c.stride / c.fps
                bas = c.probs[:, c.classes.index('SHOT')]
                sn = c.probs_sn[:, c.classes_sn.index('Shots on target')] + c.probs_sn[:, c.classes_sn.index('Shots off target')]
                y = {'BAS SHOT': bas, 'SN tiro (a puerta + fuera)': sn, 'máx(BAS SHOT, SN tiro)': np.maximum(bas, sn)}[k]
                sel = (t >= g.span[0]) & (t <= g.span[1])
                pk_all.append(peaks(t[sel], y[sel])); shots_all.append(list(g.gt.get('SHOT', [])))
            allp = sorted([p[1] for pk in pk_all for p in pk], reverse=True)
            cells = []
            for B in BUDGETS:
                kk = int(B * hours); thr = allp[kk - 1] if len(allp) >= kk else 0.01
                cells.append(f'{sum(hits(pk, s, thr) for pk, s in zip(pk_all, shots_all))}/{nshots}')
            name = {'SoccerNetBall_challenge2': 'challenge2'}.get(m, m)
            print(f'| {name} · {k} | {100 * ap(pk_all, shots_all):.1f} | ' + ' · '.join(cells) + ' |')
