# %% [markdown]
# ## 4. Entrenamiento
#
# Tarea: predecir el siguiente punto **limpio** a partir de un diagrama **con errores**.
# - La mitad de los diagramas salen del generador y la otra mitad de los patrones reales de entrenamiento
#   (recortes al azar: distinto ancho, alto y posición).
# - En cada lote meto entre 0 % y 15 % de puntos cambiados al azar, y en el 30 % de los diagramas
#   meto 4 filas de otro patrón a la mitad (distractor).
# - La pérdida solo cuenta las posiciones del diagrama real (no el distractor).

# %%
import time
import numpy as np
import torch
import torch.nn.functional as F


def lote(rng, n, tam, p_max=0.15, p_dist=0.3, p_fijo=None, distractor=None,
         reales=None, p_real=0.0, patrones=None):
    ms = []
    for i in range(n):
        p = p_fijo if p_fijo is not None else rng.uniform(0, p_max)
        d = distractor if distractor is not None else (rng.random() < p_dist)
        pat = patrones[i] if patrones is not None else None
        ms.append(muestra(rng, tam, p, distractor=d, reales=reales, p_real=p_real, patron=pat))
    T = max(len(m["entrada"]) for m in ms)
    x = torch.full((n, T - 1), PAD)
    y = torch.full((n, T - 1), -100)          # -100 = no cuenta en la pérdida
    eval_m = torch.zeros((n, T - 1), dtype=torch.bool)  # puntos de la fila 2 en adelante
    for i, m in enumerate(ms):
        e, o, pos = m["entrada"], m["objetivo"], m["pos"]
        L = len(e) - 1
        x[i, :L] = torch.tensor(e[:-1])
        obj = torch.tensor(o[1:])
        real = torch.tensor([p != (-2, -2) for p in pos[1:]])
        obj[~real] = -100
        y[i, :L] = obj
        eval_m[i, :L] = torch.tensor([(p[0] >= 1 and p[1] >= 0) for p in pos[1:]])
    return x, y, eval_m, ms


def entrenar(dif, cfg, reales_train, semilla=0, dispositivo="cpu", log_cada=200):
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    modelo = ModeloTejido(len(VOCAB), cfg["d"], cfg["capas"], cfg["cabezas"], dif).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], weight_decay=0.05, betas=(0.9, 0.98))
    pasos = cfg["pasos"]
    calent = max(1, pasos // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / calent) * 0.5 * (1 + np.cos(np.pi * min(s, pasos) / pasos)))
    hist = []
    t0 = time.time()
    for paso in range(1, pasos + 1):
        x, y, _, _ = lote(rng, cfg["batch"], cfg["tam"], reales=reales_train, p_real=cfg["p_real"])
        x, y = x.to(dispositivo), y.to(dispositivo)
        perdida = F.cross_entropy(modelo(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        perdida.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        sched.step()
        hist.append(perdida.item())
        if paso % log_cada == 0 or paso == pasos:
            print(f"{'Diff' if dif else 'Normal'} paso {paso}/{pasos}  pérdida {np.mean(hist[-log_cada:]):.4f}"
                  f"  ({time.time() - t0:.0f}s)")
    return modelo, hist
