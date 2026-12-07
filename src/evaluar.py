# %% [markdown]
# ## 5. Evaluación
# Todas las evaluaciones usan diagramas de prueba fijos (semilla aparte), iguales para los dos modelos.
# La métrica principal es el acierto en los puntos de la fila 2 en adelante (la fila 1 casi no se puede adivinar).

# %%
@torch.no_grad()
def acierto(modelo, semilla, n, tam, p, distractor=False, dispositivo="cpu", reales=None, detalle=False):
    """Acierto en los puntos de la fila 2 en adelante.
    Si paso `reales`, los diagramas salen de esos patrones (todos el mismo número de veces).
    Con patrones reales también calculo el acierto después de una repetición completa del patrón
    (ahí la respuesta ya apareció N filas antes, como en las pruebas de "recuperar" del artículo)."""
    modelo.eval()
    rng = np.random.default_rng(semilla)
    b_tot = t_tot = b_rep = t_rep = 0
    por_patron = {}
    for k in range(n // 50):
        pats = None
        if reales is not None:
            pats = [reales[(k * 50 + i) % len(reales)] for i in range(50)]
        x, y, ev, ms = lote(rng, 50, tam, p_fijo=p, distractor=distractor, patrones=pats)
        pred = modelo(x.to(dispositivo)).argmax(-1).cpu()
        for i, m in enumerate(ms):
            pos = m["pos"][1:]
            L = len(pos)
            filas = torch.tensor([pp[0] for pp in pos])
            ev_i = ev[i, :L].clone()
            if distractor:
                ev_i &= filas >= m["grid"].shape[0] // 2   # solo lo que va después del distractor
            ok = (pred[i, :L] == y[i, :L]) & ev_i
            b_tot += ok.sum().item(); t_tot += ev_i.sum().item()
            if m["n_rep"]:
                rep = ev_i & (filas >= m["n_rep"])
                b_rep += (ok & rep).sum().item(); t_rep += rep.sum().item()
            if pats is not None:
                pid = pats[i]["id"]
                a, b = por_patron.get(pid, (0, 0))
                por_patron[pid] = (a + ok.sum().item(), b + ev_i.sum().item())
    modelo.train()
    res = b_tot / max(t_tot, 1)
    if detalle:
        return res, (b_rep / t_rep if t_rep else float("nan")), {k: a / max(b, 1) for k, (a, b) in por_patron.items()}
    return res


@torch.no_grad()
def analizar_atencion(modelo, semilla, n, tam, p, dispositivo="cpu", reales=None):
    """Para cada punto a predecir en (fila r, columna c), cuánta atención va a:
    - 'relevante': las celdas de la misma columna en filas anteriores (ahí está la respuesta),
    - 'errores': las celdas que yo ensucié.
    Se mide en cada capa, promediando cabezas. En el diferencial, divido entre la suma del renglón
    (que es 1 - lambda) para que sea comparable con el softmax normal."""
    modelo.eval()
    modelo.guardar_atencion(True)
    rng = np.random.default_rng(semilla)
    capas = len(modelo.bloques)
    rel = np.zeros(capas); ruido = np.zeros(capas); cuenta = 0
    rel_azar = 0.0; ruido_azar = 0.0
    for k in range(n):
        pat = reales[k % len(reales)] if reales is not None else None
        m = muestra(rng, tam, p, patron=pat)
        x = torch.tensor(m["entrada"][:-1]).unsqueeze(0).to(dispositivo)
        modelo(x)
        pos = m["pos"]
        malos = set(m["malos"])
        mapas = [b.att.mapa[0].mean(0).cpu().numpy() for b in modelo.bloques]  # (T, T) por capa
        for t in range(x.shape[1]):
            r, c = pos[t + 1]
            if r < 1 or c < 0:
                continue
            claves_rel = [j for j in range(t + 1) if pos[j][1] == c and 0 <= pos[j][0] < r]
            claves_mal = [j for j in range(t + 1) if j in malos]
            for l, A in enumerate(mapas):
                fila = A[t, : t + 1]
                s = fila.sum()
                rel[l] += fila[claves_rel].sum() / s
                ruido[l] += fila[claves_mal].sum() / s if claves_mal else 0
            rel_azar += len(claves_rel) / (t + 1)
            ruido_azar += len(claves_mal) / (t + 1)
            cuenta += 1
    modelo.guardar_atencion(False)
    modelo.train()
    return rel / cuenta, ruido / cuenta, rel_azar / cuenta, ruido_azar / cuenta


@torch.no_grad()
def rasgos(modelo, semilla, n, tam, p, dispositivo="cpu"):
    """Promedio de las representaciones de la última capa (para la sonda lineal de familia)."""
    modelo.eval()
    rng = np.random.default_rng(semilla)
    X, Y = [], []
    for _ in range(n // 50):
        x, y, _, ms = lote(rng, 50, tam, p_fijo=p, distractor=False)
        _, h = modelo(x.to(dispositivo), devolver_h=True)
        msk = (x != PAD).unsqueeze(-1).float().to(dispositivo)
        X.append(((h * msk).sum(1) / msk.sum(1)).cpu())
        Y += [FAMILIAS.index(m["familia"]) for m in ms]
    modelo.train()
    return torch.cat(X), torch.tensor(Y)


def sonda_lineal(Xtr, Ytr, Xte, Yte, epocas=300):
    torch.manual_seed(0)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    w = torch.nn.Linear(Xtr.shape[1], len(FAMILIAS))
    opt = torch.optim.Adam(w.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(epocas):
        opt.zero_grad()
        F.cross_entropy(w(Xtr), Ytr).backward()
        opt.step()
    return (w(Xte).argmax(-1) == Yte).float().mean().item()


@torch.no_grad()
def tejer(modelo, filas_prompt, ancho, alto_total, temperatura=0.0, semilla=0, dispositivo="cpu"):
    """Le doy las primeras filas de un diagrama y el modelo 'teje' el resto, punto por punto."""
    modelo.eval()
    g = torch.Generator().manual_seed(semilla)
    ids, _ = a_tokens(filas_prompt)
    ids = ids[:-1]  # sin <eos>
    while True:
        logits = modelo(torch.tensor(ids).unsqueeze(0).to(dispositivo))[0, -1].cpu()
        if temperatura == 0:
            sig = int(logits.argmax())
        else:
            sig = int(torch.multinomial(F.softmax(logits / temperatura, -1), 1, generator=g))
        if sig == EOS or ids.count(FIN_FILA) >= alto_total or len(ids) > alto_total * (ancho + 1) + 5:
            break
        ids.append(sig)
    modelo.train()
    # de tokens a cuadrícula (deshaciendo el zigzag)
    filas, actual = [], []
    for t in ids[1:]:
        if t == FIN_FILA:
            filas.append(actual); actual = []
        elif VOCAB[t] in PUNTOS:
            actual.append(VOCAB[t])
    g_out = np.full((len(filas), ancho), "O", dtype=object)  # celdas que falten quedan en blanco
    for r, f in enumerate(filas):
        f = f[:ancho] + ["O"] * (ancho - len(f))
        g_out[r] = f[::-1] if r % 2 == 0 else f
    return g_out
