import json, numpy as np, collections
r = json.load(open('fairisle_extraidos.json'))

def periodo(B, tol=0.95, min_rep=2):
    n = B.shape[0]
    for p in range(2, n // min_rep + 1):
        if (B[:-p] == B[p:]).mean() >= tol:
            return p
    return None

def partir_columnas(B, hueco=2):
    vacias = ~B.any(0); out = []; ini = None; vac = 0
    for c, v in enumerate(vacias):
        if not v:
            if ini is None: ini = c
            vac = 0; fin = c
        elif ini is not None:
            vac += 1
            if vac >= hueco: out.append(B[:, ini:fin + 1]); ini = None
    if ini is not None: out.append(B[:, ini:fin + 1])
    return out

limpios = []
for x in r:
    B = np.array([[c == '#' for c in f] for f in x['filas']])
    for k, P in enumerate(partir_columnas(B)):
        filas = np.where(P.any(1))[0]
        P = P[filas.min():filas.max() + 1]
        if P.shape[0] < 5 or P.shape[1] < 12 or not (0.08 <= P.mean() <= 0.75):
            continue
        pp = periodo(P.T)          # repetición horizontal (puntos)
        pf = periodo(P)            # repetición vertical (filas)
        if pp is None and pf is None:
            continue               # sin repetición clara: probablemente ruido o motivo suelto
        limpios.append(dict(id=f"{x['id']}-{k}", pagina_pdf=x['pagina_pdf'], alto=P.shape[0], ancho=P.shape[1],
                            periodo_puntos=pp, periodo_filas=pf,
                            filas=["".join('#' if v else '.' for v in f) for f in P]))
print(len(limpios), 'diagramas con repetición clara')
print('periodo_puntos', sorted(collections.Counter(l['periodo_puntos'] for l in limpios).items(), key=lambda t: (t[0] is None, t[0] or 0)))
print('periodo_filas', sorted(collections.Counter(l['periodo_filas'] for l in limpios).items(), key=lambda t: (t[0] is None, t[0] or 0)))
print('páginas', len({l['pagina_pdf'] for l in limpios}))
json.dump(limpios, open('fairisle_limpios.json', 'w'), indent=0)
