import numpy as np, glob, json, re
exec(open('extraer.py').read())

def periodo_filas(B, tol=0.95):
    n = B.shape[0]
    for p in range(1, n // 2 + 1):
        a, b = B[:-p], B[p:]
        if (a == b).mean() >= tol:
            return p
    return None

def periodo_cols(B, tol=0.97):
    return periodo_filas(B.T, tol)

res = []
for ruta in sorted(glob.glob('pags/p-*.png')):
    pag = int(re.search(r'p-(\d+)', ruta).group(1))
    try:
        G, pc, pf, xs, ys = extraer_pagina(ruta)
    except Exception as e:
        print(pag, 'error', e); continue
    if not (20 <= pc <= 60 and 20 <= pf <= 60):
        print(pag, 'sin cuadrícula clara', pc, pf); continue
    for k, B in enumerate(bloques(G)):
        if B.shape[0] < 8 or B.shape[1] < 8 or B.mean() < 0.05:
            continue
        res.append(dict(id=f"CK-p{pag:03d}-{k}", pagina_pdf=pag, alto=B.shape[0], ancho=B.shape[1],
                        periodo_filas=periodo_filas(B), periodo_puntos=periodo_cols(B),
                        filas=["".join('#' if v else '.' for v in fila) for fila in B]))
print(len(res), 'diagramas')
json.dump(res, open('fairisle_extraidos.json', 'w'), indent=0)
import collections
print(collections.Counter(r['periodo_filas'] for r in res).most_common(20))
print(collections.Counter(r['pagina_pdf'] for r in res).most_common(5))
