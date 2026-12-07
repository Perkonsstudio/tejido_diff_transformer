# %% [markdown]
# ## Apéndice: lector de instrucciones escritas → cuadrícula
# Convierte instrucciones tipo "1st row (right side of work): K1 (edge), *P1, K7*; repeat from * to * to last 2 sts,
# P1, then K1 (edge)" en una cuadrícula de símbolos vista por el derecho. Si algo no lo entiende (ochos, colores,
# puntos deslizados, aumentos), descarta el patrón completo en vez de adivinar.

# %%
import re

# símbolo de cada operación, cuántos puntos consume y cuántas celdas ocupa en el diagrama
OPS = {"X": ("X", 1, 1), "K": ("K", 1, 1), "P": ("P", 1, 1), "YO": ("O", 0, 1), "K2TOG": ("/", 2, 1),
       "SSK": ("\\", 2, 1), "SK2P": ("A", 3, 1), "K3TOG": ("A", 3, 1), "P2TOG": ("/", 2, 1)}
CAMBIO_REVES = {"X": "X", "K": "P", "P": "K", "O": "O", "/": "/", "\\": "\\", "A": "A"}


def limpiar(t):
    t = t.replace("°", "*").replace("®", "").replace("”", '"').replace("“", '"')
    t = re.sub(r"-\s*\n\s*", "", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\b([KP])[lI!|]\b", r"\g<1>1", t)            # Kl -> K1 (error típico del OCR)
    t = re.sub(r"\b([KP]) (\d)\b", r"\1\2", t)
    t = t.replace("Pur!", "Purl").replace("Ist ", "1st ").replace(" sis", " sts")
    t = re.sub(r"\brep from", "repeat from", t)
    return t


def normalizar_ops(s):
    s = re.sub(r"\(edge\)", "", s)
    s = re.sub(r"\bthen\b", "", s)
    s = re.sub(r"[Ss]lip 1 knitwise,? K2 together,? pass (the )?slipped st over", " SK2P ", s)
    s = re.sub(r"[Ss]lip 1 knitwise,? K1,? pass (the )?slipped st over", " SSK ", s)
    s = re.sub(r"K3 together", " K3TOG ", s)
    s = re.sub(r"K2 together", " K2TOG ", s)
    s = re.sub(r"P2 together", " P2TOG ", s)
    s = re.sub(r"yarn (forward|round needle|over needle)", " YO ", s)
    # ochos y cruces: N celdas marcadas como cruce (X), sin importar si es adelante o atrás
    s = re.sub(r'"? ?(?:Cable|Cross|Twist) (\d+) (?:back|front|left|right) \([^)]*\)"?', lambda m: " " + " ".join(["X"] * int(m.group(1))) + " ", s)
    s = re.sub(r"X\s*\((?:slip|sl)[^()]*\)", "X ", s)   # quito la explicación del ocho
    return s


def ops_de(texto):
    """'K1, P2, YO, K2TOG' -> lista de símbolos de operación. None si hay algo raro."""
    ops = []
    for pieza in re.split(r"[,\s]+", texto.strip(" ,;.")):
        if not pieza:
            continue
        m = re.fullmatch(r"([KP])(\d+)", pieza)
        if m:
            ops += [m.group(1)] * int(m.group(2))
        elif pieza in OPS:
            ops.append(pieza)
        else:
            return None
    return ops


def consumo(ops):
    return sum(OPS[o][1] for o in ops)


def expandir_fila(cuerpo, W):
    """Una instrucción de fila -> lista de operaciones para W puntos (en orden de tejido)."""
    c = normalizar_ops(cuerpo).strip(" .;")
    if re.fullmatch(r"Knit all sts", c):
        return "ALLK"
    if re.fullmatch(r"Purl all sts", c):
        return "ALLP"
    if re.search(r"manner that (it|they) presents?|as (it|they) presents?|as they appear", c):
        return "ASIS"
    m = re.fullmatch(r"(?P<pre>.*?)\*(?P<rep>.*?)\*;? ?repeat from \*(?: to \*)?(?: to last (?:\w+ )?sts?| to end(?: of row)?)?,?(?P<post>.*)", c)
    if m:
        pre, rep, post = ops_de(m.group("pre")), ops_de(m.group("rep")), ops_de(m.group("post"))
        if pre is None or rep is None or post is None or consumo(rep) == 0:
            return None
        resto = W - consumo(pre) - consumo(post)
        if resto <= 0 or resto % consumo(rep):
            return None
        return pre + rep * (resto // consumo(rep)) + post
    ops = ops_de(c)
    if ops is None or consumo(ops) != W:
        return None
    return ops


ORD = r"\d+(?:st|nd|rd|th)"
CABEZA = re.compile(
    rf"((?:{ORD}(?: \(right side of work\))?(?:,? and |, )?)+"
    r" ?(?:every alternate |all (?:the )?(?:following |foll )?(?:even |alternate )?)?rows?(?: \(right side of work\))?|"
    rf"{ORD} \(right side of work\)(?: row)?):")


def leer_patron(bloque, n_rep=2):
    """Bloque de texto de un patrón -> cuadrícula (filas x W), vista por el derecho. None si no se puede."""
    m = re.search(r"multiple of (\d+)(?: \+ (\d+))? ?sts?(,? \+ ?1 edge st)?", bloque)
    if not m:
        return None, "sin múltiplo"
    A, B = int(m.group(1)), int(m.group(2) or 0)
    W = n_rep * A + B + (2 if m.group(3) else 0)
    m_tot = re.search(r"(\d+) rows form", bloque)
    if not m_tot:
        return None, "sin total de filas"
    N = int(m_tot.group(1))
    corte = bloque.rfind("These last")
    corte = corte if corte != -1 else m_tot.start()
    cabezas = list(CABEZA.finditer(bloque))
    if not cabezas:
        return None, "sin filas"
    filas = {}
    alternas = None
    for i, cab in enumerate(cabezas):
        fin = cabezas[i + 1].start() if i + 1 < len(cabezas) else corte
        cuerpo = bloque[cab.end():fin]
        if "right side of work" in cab.group(1) and not cab.group(1).startswith("1st"):
            pass
        nums = [int(x) for x in re.findall(r"(\d+)(?:st|nd|rd|th)", cab.group(1))]
        m_as = re.fullmatch(r" ?[Aa]s for (\d+)(?:st|nd|rd|th) row\.? ?", cuerpo)
        if m_as and int(m_as.group(1)) in filas:
            ops = filas[int(m_as.group(1))]
        else:
            ops = expandir_fila(cuerpo, W)
        if ops is None:
            return None, f"no entendí: {cuerpo.strip()[:60]}"
        for n in nums:
            filas[n] = ops
        if re.search(r"every alternate|all .*rows", cab.group(1)):
            alternas = ops
    if alternas is not None:
        for n in range(2, N + 1, 2):
            filas.setdefault(n, alternas)
    if sorted(filas) != list(range(1, N + 1)):
        return None, "faltan filas"
    # construir la cuadrícula vista por el derecho (fila 1 = derecho del trabajo)
    g = []
    for n in range(1, N + 1):
        ops = filas[n]
        derecho = (n % 2 == 1)
        if ops == "ALLK":
            fila = ["K" if derecho else "P"] * W
        elif ops == "ALLP":
            fila = ["P" if derecho else "K"] * W
        elif ops == "ASIS":
            if not g:
                return None, "ASIS en la primera fila"
            fila = [s if s in "KP" else "K" for s in g[-1]]
        else:
            simb = [OPS[o][0] for o in ops]
            if derecho:
                fila = simb[::-1]                       # en derecho se teje de derecha a izquierda
            else:
                fila = [CAMBIO_REVES[s] for s in simb]  # en revés se ve al contrario
        if len(fila) != W:
            return None, "fila con número de celdas distinto (aumentos/disminuciones)"
        g.append(fila)
    return np.array(g, dtype=object), "ok"


def bloques_400(texto):
    t = limpiar(texto)
    return re.findall(r"((?:For symmetry|[Ww]ork on a multiple).*?form(?:s)? (?:the )?pattern)", t)


# %% [markdown]
# Así se generó `patrones_reales.json` (necesita el texto del libro, `libros/s400.txt`, sacado con
# `pdftotext -f 13 -l 230 libro.pdf libros/s400.txt`):

# %%
if os.path.exists("libros/s400.txt"):
    bl = bloques_400(open("libros/s400.txt", encoding="utf-8").read())
    n_ok = sum(leer_patron(b, n_rep=3)[0] is not None for b in bl)
    print(f"{len(bl)} bloques de instrucciones, {n_ok} convertidos a cuadrícula")
