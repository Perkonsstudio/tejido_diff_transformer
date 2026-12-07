# %% [markdown]
# ## 1. Diagramas de tejido como secuencias
#
# Cada celda del diagrama es un punto. Uso los símbolos como se ven en el diagrama (por el derecho del tejido):
#
# | token | punto |
# |---|---|
# | `K` | derecho |
# | `P` | revés |
# | `O` | lazada / hebra (yo) |
# | `/` | 2 juntos de derecho (k2tog) |
# | `\` | deslizado (ssk) |
# | `A` | doble disminución (sk2p) |
# | `X` | cruce de ocho (cada celda del cruce) |
#
# El diagrama se lee en el orden en que se teje: la fila 1 está abajo y se lee de derecha a izquierda,
# la fila 2 de izquierda a derecha, y así (zigzag). Al final de cada fila pongo un token `|`.
# Por eso, para predecir un punto, la celda "de arriba" en la fila anterior no está a una distancia fija
# en la secuencia; el modelo tiene que encontrarla.

# %%
import numpy as np

PUNTOS = ["K", "P", "O", "/", "\\", "A", "X"]
ESPECIALES = ["<pad>", "<bos>", "<eos>", "|"]
VOCAB = ESPECIALES + PUNTOS
STOI = {s: i for i, s in enumerate(VOCAB)}
PAD, BOS, EOS, FIN_FILA = 0, 1, 2, 3
ID_PUNTOS = [STOI[s] for s in PUNTOS]

FAMILIAS = ["jersey", "elastico_1x1", "elastico_2x2", "musgo", "arroz",
            "canasta", "diagonal", "ochos", "calado"]


def generar_diagrama(familia, ancho, alto, rng):
    """Regresa una cuadrícula (alto x ancho) de símbolos. Fila 0 = fila 1 del diagrama (abajo)."""
    g = np.full((alto, ancho), "K", dtype=object)
    fase = rng.integers(0, 4)
    for r in range(alto):
        for c in range(ancho):
            if familia == "jersey":
                g[r, c] = "K"
            elif familia == "elastico_1x1":
                g[r, c] = "K" if (c + fase) % 2 == 0 else "P"
            elif familia == "elastico_2x2":
                g[r, c] = "K" if (c + fase) % 4 < 2 else "P"
            elif familia == "musgo":      # visto por el derecho: una fila K, una fila P
                g[r, c] = "K" if r % 2 == 0 else "P"
            elif familia == "arroz":
                g[r, c] = "K" if (r + c + fase) % 2 == 0 else "P"
    if familia == "canasta":
        b = rng.integers(2, 5)  # tamaño del bloque
        for r in range(alto):
            for c in range(ancho):
                g[r, c] = "K" if ((r // b) + ((c + fase) // b)) % 2 == 0 else "P"
    elif familia == "diagonal":
        w = rng.integers(2, 4)  # ancho de la franja
        d = rng.choice([-1, 1])  # hacia dónde se mueve
        for r in range(alto):
            for c in range(ancho):
                g[r, c] = "K" if (c + d * r + fase) % (2 * w) < w else "P"
    elif familia == "ochos":
        # panel: P2 K4 P2 ... y cada `periodo` filas se cruzan los 4 derechos
        periodo = rng.choice([4, 6, 8])
        inicio = rng.integers(0, periodo)
        for c in range(ancho):
            k = (c + fase) % 8
            es_ocho = 2 <= k < 6
            for r in range(alto):
                if not es_ocho:
                    g[r, c] = "P"
                elif r % periodo == inicio:
                    g[r, c] = "X"
                else:
                    g[r, c] = "K"
    elif familia == "calado":
        # ojales: "O /" cada `sep` puntos, desplazados a la mitad cada 4 filas
        sep = rng.choice([4, 6])
        par = ("O", "/") if rng.random() < 0.5 else ("\\", "O")  # O+k2tog o ssk+O
        for r in range(alto):
            if r % 4 != 0:
                continue
            despl = 0 if (r // 4) % 2 == 0 else sep // 2
            for c in range(ancho - 1):
                if (c + despl + fase) % sep == 0:
                    g[r, c], g[r, c + 1] = par
    return g


def a_tokens(g):
    """Cuadrícula -> lista de ids en orden de tejido (zigzag), con | al final de cada fila.
    También regresa (fila, columna) de cada token para poder analizar la atención."""
    alto, ancho = g.shape
    ids, pos = [BOS], [(-1, -1)]
    for r in range(alto):
        cols = range(ancho - 1, -1, -1) if r % 2 == 0 else range(ancho)  # fila 1 de derecha a izq.
        for c in cols:
            ids.append(STOI[g[r, c]])
            pos.append((r, c))
        ids.append(FIN_FILA)
        pos.append((r, -1))
    ids.append(EOS)
    pos.append((-1, -1))
    return ids, pos


def ensuciar(ids, p, rng):
    """Cambia una fracción p de los puntos por otro símbolo al azar (errores de transcripción / de tejido)."""
    ids = list(ids)
    malos = []
    for i, t in enumerate(ids):
        if t in ID_PUNTOS and rng.random() < p:
            ids[i] = int(rng.choice([x for x in ID_PUNTOS if x != t]))
            malos.append(i)
    return ids, malos


def recorte_real(patron, rng, tam_ancho, tam_alto):
    """Un pedazo de un patrón real: ventana de columnas al azar y filas repetidas hacia arriba
    (los patrones del libro se repiten cada N filas)."""
    P = patron["grid"]
    N, Wp = P.shape
    ancho = min(Wp, rng.integers(tam_ancho[0], tam_ancho[1] + 1))
    alto = rng.integers(tam_alto[0], tam_alto[1] + 1)
    x0 = rng.integers(0, Wp - ancho + 1)
    r0 = 2 * rng.integers(0, max(1, N // 2))  # empiezo en una fila del derecho
    filas = [(r0 + i) % N for i in range(alto)]
    return P[filas][:, x0:x0 + ancho]


def muestra(rng, tam=(6, 12), p_ruido=0.0, familia=None, distractor=False,
            reales=None, p_real=0.0, tam_alto=(8, 16), patron=None):
    """Un ejemplo: entrada (con ruido) y objetivo (limpio).
    Con probabilidad p_real el diagrama sale de un patrón real (lista `reales`), si no, del generador."""
    if patron is None and reales and rng.random() < p_real:
        patron = reales[rng.integers(len(reales))]
    if patron is not None:
        fam = "real"
        g = recorte_real(patron, rng, tam, tam_alto)
        alto, ancho = g.shape
        n_rep = patron["grid"].shape[0]
    else:
        fam = familia or FAMILIAS[rng.integers(len(FAMILIAS))]
        ancho, alto = rng.integers(tam[0], tam[1] + 1, size=2)
        g = generar_diagrama(fam, ancho, alto, rng)
        n_rep = None
    limpio, pos = a_tokens(g)
    sucio, malos = ensuciar(limpio, p_ruido, rng)
    if distractor:
        # 4 filas de otro patrón metidas a la mitad (como si alguien mezclara dos diagramas)
        otra = FAMILIAS[rng.integers(len(FAMILIAS))]
        gd = generar_diagrama(otra, ancho, 4, rng)  # 4 filas (par) para no romper el zigzag
        dist, _ = a_tokens(gd)
        dist = dist[1:-1]  # sin bos/eos
        corte = 1 + (alto // 2) * (ancho + 1)
        n = len(dist)
        sucio = sucio[:corte] + dist + sucio[corte:]
        limpio = limpio[:corte] + dist + limpio[corte:]
        pos = pos[:corte] + [(-2, -2)] * n + pos[corte:]
        malos = [m if m < corte else m + n for m in malos] + list(range(corte, corte + n))
    return dict(familia=fam, entrada=sucio, objetivo=limpio, pos=pos, malos=malos, grid=g, n_rep=n_rep)
