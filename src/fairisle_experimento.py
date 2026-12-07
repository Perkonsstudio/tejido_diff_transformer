# %% [markdown]
# ## 10. Fair Isle: ¿encuentra la respuesta cuando está lejos?
# 148 diagramas reales de Fair Isle y escandinavos, extraídos del PDF *Colour Knitting* (páginas 32–143)
# detectando la cuadrícula y leyendo qué celdas tienen punto. Los modelos nunca vieron este tipo de diagrama.
# Fondo = K, contraste = P.
#
# Casi todos son cenefas que se repiten **a lo ancho** cada *p* puntos. Entonces cada celda es igual a la que
# está *p* lugares antes **en la misma fila**: la respuesta está a una distancia conocida en la secuencia.
# Mido el acierto según esa distancia (repeticiones chicas contra grandes), y también cuánta atención va
# justo a esa celda. Es la pregunta del artículo: ¿encuentra la información relevante cuando está lejos?
# Además los diagramas son más anchos que los de entrenamiento (secuencias de hasta ~600 tokens contra ~210).

# %%
with open("fairisle_limpios.json", encoding="utf-8") as f:
    fairisle = [d for d in json.load(f) if d["periodo_puntos"]]
for d in fairisle:
    d["grid"] = np.array([["P" if c == "#" else "K" for c in fila] for fila in d["filas"]], dtype=object)
print(len(fairisle), "diagramas con repetición a lo ancho")

def grupo(p):
    return "≤ 8" if p <= 8 else "9–16" if p <= 16 else "17–24" if p <= 24 else "≥ 25"
GRUPOS = ["≤ 8", "9–16", "17–24", "≥ 25"]
print({g: sum(grupo(d["periodo_puntos"]) == g for d in fairisle) for g in GRUPOS})

fig, axs = plt.subplots(2, 3, figsize=(14, 5))
for ax, d in zip(axs.flat, fairisle[::25]):
    dibujar(d["grid"][:, :48], f"{d['id']} (se repite cada {d['periodo_puntos']} puntos)", ax)
plt.tight_layout(); plt.show()

# %%
def recorte_fi(d, max_ancho=48, max_alto=12):
    """Ancho: dos repeticiones y un poco más (máx. 48); alto: hasta 12 filas."""
    p = d["periodo_puntos"]
    ancho = min(d["grid"].shape[1], max_ancho, 2 * p + 4)
    return d["grid"][:max_alto, :ancho]

@torch.no_grad()
def prueba_fairisle(modelo, d, p_ruido=0.0, semilla=0):
    """Acierto en celdas cuya pareja (p puntos antes en la misma fila) ya se leyó,
    y fracción de atención (última capa) que cae justo en esa pareja."""
    modelo.eval()
    rng = np.random.default_rng(semilla)
    g = recorte_fi(d)
    p = d["periodo_puntos"]
    ids, pos = a_tokens(g)
    entrada, malos = ensuciar(ids, p_ruido, rng)
    indice = {pp: i for i, pp in enumerate(pos)}
    modelo.guardar_atencion(True)
    x = torch.tensor(entrada[:-1]).unsqueeze(0).to(DISP)
    pred = modelo(x)[0].argmax(-1).cpu().numpy()
    A = modelo.bloques[-1].att.mapa[0].mean(0).cpu().numpy()
    modelo.guardar_atencion(False); modelo.train()
    bien = total = 0; att_pareja = []; copia_ok = 0
    for j in range(1, len(ids) - 1):
        r, c = pos[j]
        if c < 0:
            continue
        pareja = (r, c + p) if r % 2 == 0 else (r, c - p)   # en zigzag: lo ya leído de esa fila
        if pareja not in indice or indice[pareja] >= j:
            continue
        total += 1
        bien += pred[j - 1] == ids[j]
        copia_ok += ids[indice[pareja]] == ids[j]
        fila = A[j - 1, :j]
        att_pareja.append(fila[indice[pareja]] / fila.sum())
    return dict(bien=bien, total=total, att=np.mean(att_pareja) if att_pareja else np.nan,
                copia=copia_ok, largo=len(ids))

def resumen_fairisle(nombre, p_ruido=0.0):
    filas = []
    for i, d in enumerate(fairisle):
        r = prueba_fairisle(modelos[nombre], d, p_ruido, semilla=i)
        if r["total"]:
            filas.append(dict(grupo=grupo(d["periodo_puntos"]), **r))
    out = {}
    for g in GRUPOS:
        fs = [f for f in filas if f["grupo"] == g]
        out[g] = dict(acierto=sum(f["bien"] for f in fs) / sum(f["total"] for f in fs),
                      atencion=np.nanmean([f["att"] for f in fs]),
                      copiar=sum(f["copia"] for f in fs) / sum(f["total"] for f in fs),
                      n=len(fs), largo=np.mean([f["largo"] for f in fs]))
    return out

res_fi = {n: resumen_fairisle(n) for n in modelos}
print("sin errores en la entrada")
print(f"{'repetición':>10} | {'diagramas':>9} | {'tokens':>6} | {'copiar':>6} | {'Normal':>7} | {'Diff':>7} | {'atención Normal':>15} | {'atención Diff':>13}")
for g in GRUPOS:
    an = np.mean([res_fi[f"normal_{s}"][g]["acierto"] for s in SEMILLAS])
    ad = np.mean([res_fi[f"dif_{s}"][g]["acierto"] for s in SEMILLAS])
    tn = np.mean([res_fi[f"normal_{s}"][g]["atencion"] for s in SEMILLAS])
    td = np.mean([res_fi[f"dif_{s}"][g]["atencion"] for s in SEMILLAS])
    r0 = res_fi["normal_0"][g]
    print(f"{g:>10} | {r0['n']:>9} | {r0['largo']:>6.0f} | {r0['copiar']:>6.3f} | {an:>7.3f} | {ad:>7.3f} | {tn:>15.3f} | {td:>13.3f}")

# %% [markdown]
# "copiar" = qué tanto acertaría la regla de copiar la celda de *p* puntos antes (el techo práctico).
# "atención" = fracción de la atención de la última capa que va justo a esa celda.

# %%
res_fi_ruido = {n: resumen_fairisle(n, p_ruido=0.1) for n in modelos}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
x = np.arange(len(GRUPOS))
for ax, res, tit in [(axs[0], res_fi, "sin errores"), (axs[1], res_fi_ruido, "con 10 % de errores")]:
    for k, (t_m, col, et) in enumerate([("normal", "C0", "Transformer"), ("dif", "C3", "Diff Transformer")]):
        mu = [np.mean([res[f"{t_m}_{s}"][g]["acierto"] for s in SEMILLAS]) for g in GRUPOS]
        ax.bar(x + (k - 0.5) * 0.38, mu, 0.38, color=col, label=et)
    techo = [res["normal_0"][g]["copiar"] for g in GRUPOS]
    ax.plot(x, techo, "k_", markersize=30, label="regla de copiar")
    ax.set_xticks(x); ax.set_xticklabels([f"{g} puntos" for g in GRUPOS]); ax.set_ylim(0, 1)
    ax.set_xlabel("distancia a la respuesta (repetición de la cenefa)"); ax.set_title(tit)
axs[0].set_ylabel("acierto"); axs[0].legend(fontsize=8)
plt.suptitle("Fair Isle: acierto según qué tan lejos está la celda que tiene la respuesta", y=1.02)
plt.tight_layout(); plt.show()
for g in GRUPOS:
    an = np.mean([res_fi_ruido[f"normal_{s}"][g]["acierto"] for s in SEMILLAS])
    ad = np.mean([res_fi_ruido[f"dif_{s}"][g]["acierto"] for s in SEMILLAS])
    print(f"10 % errores, {g:>6} puntos: Normal {an:.3f} | Diff {ad:.3f}")

# %% [markdown]
# Sin entrenar con Fair Isle, los dos modelos fallan (≈0.6 contra 0.98 de la regla de copiar) y casi no miran la
# celda correcta: los entrené con diagramas de máximo 12 columnas, así que nunca necesitaron buscar más lejos.
# Para que la prueba sea justa, **entreno modelos nuevos con el 70 % de los diagramas Fair Isle** (recortes de
# 16 a 48 columnas, con errores y distractores como antes) y pruebo con el 30 % restante, que nunca ven.

# %%
ENTRENAR_FI = True
CFG_FI = dict(d=64, capas=4, cabezas=4, lr=2e-3, batch=32, tam=(16, 48), pasos=3000, p_real=1.0)

rng_fi = np.random.default_rng(7)
fi_train, fi_test = [], []
for g in GRUPOS:
    grupo_g = [d for d in fairisle if grupo(d["periodo_puntos"]) == g]
    rng_fi.shuffle(grupo_g)
    corte = int(round(0.7 * len(grupo_g)))
    fi_train += grupo_g[:corte]; fi_test += grupo_g[corte:]
print(f"Fair Isle: {len(fi_train)} entrenamiento, {len(fi_test)} prueba")

modelos_fi, historias_fi = {}, {}
for s in SEMILLAS:
    for dif in [False, True]:
        nombre = f"fi_{'dif' if dif else 'normal'}_{s}"
        if ENTRENAR_FI:
            m, h = entrenar(dif, CFG_FI, fi_train, semilla=s, dispositivo=DISP, log_cada=500)
            torch.save(m.state_dict(), f"pesos/m_{nombre}.pt")
            pickle.dump(h, open(f"pesos/h_{nombre}.pkl", "wb"))
        else:
            m = ModeloTejido(len(VOCAB), CFG_FI["d"], CFG_FI["capas"], CFG_FI["cabezas"], dif).to(DISP)
            m.load_state_dict(torch.load(f"pesos/m_{nombre}.pt", map_location=DISP))
            h = pickle.load(open(f"pesos/h_{nombre}.pkl", "rb"))
        modelos_fi[nombre], historias_fi[nombre] = m, h

plt.figure(figsize=(6, 3.5))
for nombre, h in historias_fi.items():
    plt.plot(suavizar(h), label=nombre, color="C0" if "normal" in nombre else "C3",
             ls="-" if nombre.endswith("0") else "--", lw=1)
plt.yscale("log"); plt.xlabel("paso"); plt.ylabel("pérdida"); plt.legend(); plt.title("Entrenamiento con Fair Isle")
plt.tight_layout(); plt.show()

# %%
def resumen_fi_test(modelo, p_ruido=0.0):
    filas = []
    for i, d in enumerate(fi_test):
        r = prueba_fairisle(modelo, d, p_ruido, semilla=100 + i)
        if r["total"]:
            filas.append(dict(grupo=grupo(d["periodo_puntos"]), **r))
    out = {}
    for g in GRUPOS:
        fs = [f for f in filas if f["grupo"] == g]
        out[g] = dict(acierto=sum(f["bien"] for f in fs) / max(1, sum(f["total"] for f in fs)),
                      atencion=np.nanmean([f["att"] for f in fs]) if fs else np.nan,
                      copiar=sum(f["copia"] for f in fs) / max(1, sum(f["total"] for f in fs)), n=len(fs))
    return out

res_fit = {(n, p): resumen_fi_test(m, p) for n, m in modelos_fi.items() for p in [0.0, 0.1]}

for p in [0.0, 0.1]:
    print(f"\nFair Isle de prueba (nunca vistos), {int(p * 100)} % de errores")
    print(f"{'repetición':>10} | {'diagramas':>9} | {'copiar':>6} | {'Normal':>13} | {'Diff':>13} | {'atención N':>10} | {'atención D':>10}")
    for g in GRUPOS:
        an = [res_fit[(f"fi_normal_{s}", p)][g]["acierto"] for s in SEMILLAS]
        ad = [res_fit[(f"fi_dif_{s}", p)][g]["acierto"] for s in SEMILLAS]
        tn = np.mean([res_fit[(f"fi_normal_{s}", p)][g]["atencion"] for s in SEMILLAS])
        td = np.mean([res_fit[(f"fi_dif_{s}", p)][g]["atencion"] for s in SEMILLAS])
        r0 = res_fit[("fi_normal_0", p)][g]
        print(f"{g:>10} | {r0['n']:>9} | {r0['copiar']:>6.3f} | {np.mean(an):.3f} ± {np.std(an):.3f} | "
              f"{np.mean(ad):.3f} ± {np.std(ad):.3f} | {tn:>10.3f} | {td:>10.3f}")

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, p in zip(axs, [0.0, 0.1]):
    for k, (t_m, col, et) in enumerate([("normal", "C0", "Transformer"), ("dif", "C3", "Diff Transformer")]):
        vals = np.array([[res_fit[(f"fi_{t_m}_{s}", p)][g]["acierto"] for g in GRUPOS] for s in SEMILLAS])
        ax.bar(x + (k - 0.5) * 0.38, vals.mean(0), 0.38, yerr=vals.std(0), color=col, label=et, capsize=3)
    ax.plot(x, [res_fit[("fi_normal_0", p)][g]["copiar"] for g in GRUPOS], "k_", markersize=30, label="regla de copiar")
    ax.set_xticks(x); ax.set_xticklabels([f"{g} puntos" for g in GRUPOS]); ax.set_ylim(0, 1)
    ax.set_xlabel("distancia a la respuesta"); ax.set_title(f"{int(p * 100)} % de errores")
axs[0].set_ylabel("acierto"); axs[0].legend(fontsize=8)
plt.suptitle("Fair Isle de prueba, después de entrenar con Fair Isle", y=1.02); plt.tight_layout(); plt.show()
