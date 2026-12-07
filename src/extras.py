# %% [markdown]
# ## 9. Extras: otras cosas que se pueden hacer con los mismos modelos
# Ninguna de estas pruebas vuelve a entrenar: uso los modelos que ya tengo.
#
# ### 9.1 Detectar errores en un diagrama
# Si el modelo le da muy poca probabilidad al símbolo que está escrito en una celda, esa celda probablemente
# está mal. Meto 10 % de errores en los patrones reales de prueba y veo si el modelo los encuentra.
# - **AUC**: qué tan bien separa celdas con error de celdas buenas (0.5 = al azar, 1 = perfecto).
# - **Recall@k**: si marco las k celdas más sospechosas (k = número real de errores), cuántos errores atrapé.
# - **Corrección**: en los errores atrapados, cuántas veces el símbolo que propone el modelo es el correcto.

# %%
def auc(puntajes, etiquetas):
    # AUC sin sklearn: probabilidad de que un error tenga más puntaje que una celda buena
    puntajes, etiquetas = np.asarray(puntajes), np.asarray(etiquetas).astype(bool)
    orden = puntajes.argsort().argsort() + 1  # rangos
    n1, n0 = etiquetas.sum(), (~etiquetas).sum()
    return (orden[etiquetas].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


@torch.no_grad()
def detectar_errores(modelo, m):
    """Para cada celda (fila 2 en adelante): sospecha = 1 - P(símbolo escrito)."""
    modelo.eval()
    x = torch.tensor(m["entrada"][:-1]).unsqueeze(0).to(DISP)
    probs = F.softmax(modelo(x)[0], -1).cpu()
    celdas = []
    for j in range(1, len(m["entrada"])):
        r, c = m["pos"][j]
        if r < 1 or c < 0:
            continue
        escrito = m["entrada"][j]
        celdas.append(dict(j=j, sospecha=1 - probs[j - 1, escrito].item(),
                           error=j in m["malos"], propuesta=int(probs[j - 1].argmax()),
                           correcto=m["objetivo"][j]))
    modelo.train()
    return celdas


def evaluar_detector(modelo, semilla=5000, n_por_patron=10, p=0.1):
    rng = np.random.default_rng(semilla)
    puntajes, etiquetas, recalls, correcciones = [], [], [], []
    for p_real in reales_test:
        for _ in range(n_por_patron):
            m = muestra(rng, CFG["tam"], p, patron=p_real)
            celdas = detectar_errores(modelo, m)
            k = sum(c["error"] for c in celdas)
            if k == 0:
                continue
            puntajes += [c["sospecha"] for c in celdas]
            etiquetas += [c["error"] for c in celdas]
            top = sorted(celdas, key=lambda c: -c["sospecha"])[:k]
            atrapados = [c for c in top if c["error"]]
            recalls.append(len(atrapados) / k)
            correcciones += [c["propuesta"] == c["correcto"] for c in atrapados]
    return auc(puntajes, etiquetas), np.mean(recalls), np.mean(correcciones)


res_det = {n: evaluar_detector(m) for n, m in modelos.items()}
print(f"{'modelo':>9} | {'AUC':>6} | {'Recall@k':>8} | {'corrección':>10}")
for n, (a, r, c) in res_det.items():
    print(f"{n:>9} | {a:.3f}  | {r:.3f}    | {c:.3f}")
for t in ["normal", "dif"]:
    v = np.array([res_det[f"{t}_{s}"] for s in SEMILLAS])
    print(f"promedio {t:>6}: AUC {v[:, 0].mean():.3f} | Recall@k {v[:, 1].mean():.3f} | corrección {v[:, 2].mean():.3f}")

# %% [markdown]
# Un ejemplo: a la izquierda el diagrama con errores (×), a la derecha las celdas que el modelo marca como
# más sospechosas (las k de mayor sospecha), con lo que propone poner ahí.

# %%
def figura_detector(m, nombre_modelo, ax_in, ax_out):
    celdas = detectar_errores(modelos[nombre_modelo], m)
    k = sum(c["error"] for c in celdas)
    top = sorted(celdas, key=lambda c: -c["sospecha"])[:k]
    alto, ancho = m["grid"].shape
    sucia = np.full((alto, ancho), "K", dtype=object)
    for j, (r, c) in enumerate(m["pos"]):
        if r >= 0 and c >= 0:
            sucia[r, c] = VOCAB[m["entrada"][j]]
    dibujar(sucia, "entrada con errores (× = error real)", ax_in)
    for j in m["malos"]:
        r, c = m["pos"][j]
        ax_in.text(c, r, "×", ha="center", va="center", color="red", fontsize=12, fontweight="bold")
    corregida = sucia.copy()
    for cel in top:
        r, c = m["pos"][cel["j"]]
        corregida[r, c] = VOCAB[cel["propuesta"]]
    dibujar(corregida, f"{nombre_modelo}: {k} celdas más sospechosas, corregidas", ax_out)
    for cel in top:
        r, c = m["pos"][cel["j"]]
        ax_out.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                                       ec="green" if cel["error"] else "orange", lw=2.5))

p_ej = [p for p in reales_test if p["grid"].shape[1] >= 12 and p["grid"].shape[0] >= 8][1]
ej = muestra(np.random.default_rng(7), (12, 12), 0.1, patron=p_ej, tam_alto=(14, 14))
fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
figura_detector(ej, "normal_0", axs[0], axs[1])
figura_detector(ej, "dif_0", axs[0], axs[2])
plt.suptitle("verde = error encontrado, naranja = falsa alarma", y=1.02); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 9.2 Buscar patrones parecidos
# Saco una "huella" de cada patrón real: el promedio de la última capa en varios recortes sin errores.
# Luego busco los patrones más cercanos (similitud coseno). Si la huella sirve, los vecinos deberían
# parecerse a simple vista. Como medida, veo cuántas veces el vecino más cercano es del mismo tipo
# (derecho/revés, ochos o calado).

# %%
@torch.no_grad()
def huella(modelo, p, n=8, semilla=0):
    modelo.eval()
    rng = np.random.default_rng(semilla)
    x, _, _, _ = lote(rng, n, CFG["tam"], p_fijo=0.0, distractor=False, patrones=[p] * n)
    _, h = modelo(x.to(DISP), devolver_h=True)
    msk = (x != PAD).unsqueeze(-1).float().to(DISP)
    v = ((h * msk).sum(1) / msk.sum(1)).mean(0)
    modelo.train()
    return F.normalize(v, dim=0).cpu()

def vecinos(modelo):
    H = torch.stack([huella(modelo, p) for p in reales])
    S = H @ H.T
    S.fill_diagonal_(-1)  # que no se encuentre a sí mismo
    return S

tipos = [tipo(p) for p in reales]
azar = sum((tipos.count(t) / len(tipos)) * ((tipos.count(t) - 1) / (len(tipos) - 1)) for t in set(tipos))
print(f"si el vecino fuera al azar: mismo tipo en {azar:.0%}")
for n in ["normal_0", "dif_0"]:
    S = vecinos(modelos[n])
    mismo = np.mean([tipo(reales[i]) == tipo(reales[int(S[i].argmax())]) for i in range(len(reales))])
    print(f"{n}: el vecino más cercano es del mismo tipo en {mismo:.0%} de los patrones")

# %%
S = vecinos(modelos["dif_0"])
consultas = [p for p in reales_test if p["grid"].shape[0] >= 4][:3]
fig, axs = plt.subplots(len(consultas), 4, figsize=(14, 3.4 * len(consultas)))
for i, q in enumerate(consultas):
    iq = reales.index(q)
    dibujar(np.vstack([q["grid"]] * 2)[:16, :14], f"buscado: {q['id']}", axs[i, 0])
    for j, iv in enumerate(S[iq].argsort(descending=True)[:3].tolist()):
        v = reales[iv]
        dibujar(np.vstack([v["grid"]] * 2)[:16, :14], f"{v['id']} (sim. {S[iq, iv]:.2f})", axs[i, j + 1])
plt.suptitle("Patrones más parecidos según la huella del Diff Transformer", y=1.0)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 9.3 Inventar patrones nuevos
# Ahora no le doy ninguna fila: el modelo empieza de cero y muestrea cada punto con temperatura
# (más temperatura = más variedad). Un diagrama "se puede tejer" si todas sus filas tienen el mismo número de
# celdas, tiene al menos 6 filas y sus ochos son de 2 a 6 celdas seguidas (un "ocho" de toda la fila no existe).
# También reviso que no sea solo jersey (todo derecho).

# %%
@torch.no_grad()
def inventar(modelo, temperatura=0.9, semilla=0, max_filas=12, max_tokens=220):
    modelo.eval()
    g = torch.Generator().manual_seed(semilla)
    ids = [BOS]
    while len(ids) < max_tokens and ids.count(FIN_FILA) < max_filas:
        logits = modelo(torch.tensor(ids).unsqueeze(0).to(DISP))[0, -1].cpu()
        logits[PAD] = -1e9; logits[BOS] = -1e9
        sig = int(torch.multinomial(F.softmax(logits / temperatura, -1), 1, generator=g))
        if sig == EOS:
            break
        ids.append(sig)
    modelo.train()
    filas, actual = [], []
    for t in ids[1:]:
        if t == FIN_FILA:
            filas.append(actual); actual = []
        elif VOCAB[t] in PUNTOS:
            actual.append(VOCAB[t])
    return filas

def a_grid(filas):
    ancho = max(len(f) for f in filas)
    g = np.full((len(filas), ancho), "O", dtype=object)
    for r, f in enumerate(filas):
        f = f + ["O"] * (ancho - len(f))
        g[r] = f[::-1] if r % 2 == 0 else f   # deshago el zigzag
    return g

def ochos_validos(filas):
    for f in filas:
        for tramo in "".join("X" if s == "X" else "." for s in f).split("."):
            if tramo and not 2 <= len(tramo) <= 6:
                return False
    return True

def se_puede_tejer(filas):
    return len(filas) >= 6 and len({len(f) for f in filas}) == 1 and ochos_validos(filas)

for n in ["normal_0", "dif_0"]:
    for T in [0.7, 1.0]:
        inv = [inventar(modelos[n], T, semilla=s) for s in range(30)]
        ok = [f for f in inv if se_puede_tejer(f)]
        no_jersey = [f for f in ok if any(s != "K" for fila in f for s in fila)]
        print(f"{n}, temperatura {T}: {len(ok)}/30 se pueden tejer, {len(no_jersey)} con textura (no solo jersey)")

# %%
fig, axs = plt.subplots(2, 4, figsize=(14, 7))
for fila_ax, n in zip(axs, ["normal_0", "dif_0"]):
    hechos = 0
    for s in range(200):
        f = inventar(modelos[n], 0.9, semilla=s)
        if se_puede_tejer(f) and any(x != "K" for fila in f for x in fila):
            dibujar(a_grid(f), f"{n}, invento #{s}", fila_ax[hechos]); hechos += 1
        if hechos == 4:
            break
plt.suptitle("Patrones inventados desde cero (temperatura 0.9)", y=1.0); plt.tight_layout(); plt.show()
