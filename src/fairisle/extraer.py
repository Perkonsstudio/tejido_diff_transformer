import numpy as np, sys
from PIL import Image
from scipy.signal import find_peaks

def lineas(perfil, paso):
    picos,_ = find_peaks(perfil, distance=int(paso*0.7), prominence=perfil.std()*0.5)
    return picos

def extraer_pagina(ruta):
    im = np.array(Image.open(ruta).convert('L')).astype(float)
    lin = (im < 215) & (im > 60)          # líneas de la cuadrícula (gris)
    col, fil = lin.mean(0), lin.mean(1)
    def periodo(p):
        p = p - p.mean(); ac = np.correlate(p, p, 'full')[len(p)-1:]; ac /= ac[0]
        return int(np.arange(len(ac))[25:40][np.argmax(ac[25:40])])
    pc, pf = periodo(col), periodo(fil)
    xs, ys = lineas(col, pc), lineas(fil, pf)
    oscuro = im < 90                     # puntos negros
    G = np.zeros((len(ys)-1, len(xs)-1), dtype=bool)
    for i in range(len(ys)-1):
        for j in range(len(xs)-1):
            y0, y1, x0, x1 = ys[i], ys[i+1], xs[j], xs[j+1]
            if y1 - y0 > 1.6*pf or x1 - x0 > 1.6*pc: continue
            my, mx = (y1-y0)//4, (x1-x0)//4
            G[i, j] = oscuro[y0+my:y1-my, x0+mx:x1-mx].mean() > 0.25
    return G[::-1], pc, pf, xs, ys     # fila 0 = abajo

def bloques(G, hueco=2):
    """separa diagramas: tramos de filas con puntos separados por >= hueco filas vacías"""
    activas = G.any(1)
    out, ini, vac = [], None, 0
    for r, a in enumerate(activas):
        if a:
            if ini is None: ini = r
            vac = 0; fin = r
        elif ini is not None:
            vac += 1
            if vac >= hueco:
                out.append((ini, fin)); ini = None
    if ini is not None: out.append((ini, fin))
    res = []
    for a, b in out:
        B = G[a:b+1]
        cols = np.where(B.any(0))[0]
        res.append(B[:, cols.min():cols.max()+1])
    return res
