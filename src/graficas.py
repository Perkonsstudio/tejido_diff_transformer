# %% [markdown]
# Función para dibujar los diagramas como en papel (fila 1 abajo).

# %%
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

COLORES = {"K": 0, "P": 1, "O": 2, "/": 3, "\\": 3, "A": 3, "X": 4}
CMAP = ListedColormap(["#f4efe6", "#8c6d5a", "#ffffff", "#c95d63", "#4a7c8c"])


def dibujar(g, titulo="", ax=None):
    """Dibuja el diagrama como se ve en papel: fila 1 abajo, número de fila a los lados."""
    if ax is None:
        _, ax = plt.subplots(figsize=(g.shape[1] * 0.3 + 1, g.shape[0] * 0.3 + 0.6))
    alto, ancho = g.shape
    m = np.vectorize(lambda s: COLORES.get(s, 2))(g)
    ax.imshow(m, cmap=CMAP, vmin=0, vmax=4, origin="lower")
    for r in range(alto):
        for c in range(ancho):
            s = g[r, c]
            txt = {"K": "", "P": "•", "O": "o", "/": "/", "\\": "\\", "A": "Λ", "X": "×"}.get(s, s)
            ax.text(c, r, txt, ha="center", va="center", fontsize=7,
                    color="white" if s in ("P", "X") else "black")
    ax.set_xticks(np.arange(-0.5, ancho), minor=True)
    ax.set_yticks(np.arange(-0.5, alto), minor=True)
    ax.grid(which="minor", color="#bbbbbb", lw=0.5)
    ax.set_xticks([])
    ax.set_yticks(range(alto))
    ax.set_yticklabels(range(1, alto + 1), fontsize=6)
    ax.tick_params(which="minor", length=0)
    ax.set_title(titulo, fontsize=9)
    return ax
