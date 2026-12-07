# %% [markdown]
# ## 3. Modelos: Transformer normal vs Transformer diferencial
#
# Los dos son iguales (pre-norm, RoPE, misma dimensión, mismas capas) y solo cambia la atención.
#
# **Atención diferencial** (Ye et al., 2024): Q y K se parten en dos, se calculan dos mapas softmax y se restan:
#
# $$\text{DiffAttn}(X) = \big(\text{softmax}(Q_1K_1^\top/\sqrt d) - \lambda\,\text{softmax}(Q_2K_2^\top/\sqrt d)\big)V$$
#
# con $\lambda = e^{\lambda_{q1}\cdot\lambda_{k1}} - e^{\lambda_{q2}\cdot\lambda_{k2}} + \lambda_{init}$ y
# $\lambda_{init} = 0.8 - 0.6\,e^{-0.3(l-1)}$. Cada cabeza se normaliza (RMSNorm) y se multiplica por $(1-\lambda_{init})$.
# Como en el artículo, el diferencial usa la mitad de cabezas para tener los mismos parámetros.

# %%
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope(x, pos0=0):
    # x: (B, H, T, d)
    B, H, T, d = x.shape
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device).float() / d))
    t = torch.arange(pos0, pos0 + T, device=x.device).float()
    ang = torch.outer(t, inv)  # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class AtencionNormal(nn.Module):
    def __init__(self, d, n_cabezas, capa):
        super().__init__()
        self.h, self.dh = n_cabezas, d // n_cabezas
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.guardar = False
        self.mapa = None

    def forward(self, x, mascara):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = rope(q), rope(k)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        a = F.softmax(s.masked_fill(~mascara, float("-inf")), dim=-1)
        if self.guardar:
            self.mapa = a.detach()
        y = (a @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(y)


class AtencionDiferencial(nn.Module):
    def __init__(self, d, n_cabezas, capa):
        super().__init__()
        # n_cabezas aquí ya es la mitad que en el modelo normal
        self.h = n_cabezas
        self.dh = d // n_cabezas // 2          # dimensión de cada Q1/Q2, K1/K2
        self.q = nn.Linear(d, d, bias=False)    # da Q1 y Q2
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)    # V de dimensión 2*dh por cabeza
        self.out = nn.Linear(d, d, bias=False)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * (capa - 1))
        self.lq1 = nn.Parameter(torch.randn(self.dh) * 0.1)
        self.lk1 = nn.Parameter(torch.randn(self.dh) * 0.1)
        self.lq2 = nn.Parameter(torch.randn(self.dh) * 0.1)
        self.lk2 = nn.Parameter(torch.randn(self.dh) * 0.1)
        self.norma = nn.RMSNorm(2 * self.dh, elementwise_affine=False)
        self.guardar = False
        self.mapa = None

    def lam(self):
        return (torch.exp((self.lq1 * self.lk1).sum()) - torch.exp((self.lq2 * self.lk2).sum())
                + self.lambda_init)

    def forward(self, x, mascara):
        B, T, D = x.shape
        q = self.q(x).view(B, T, 2 * self.h, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, 2 * self.h, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, 2 * self.dh).transpose(1, 2)
        q, k = rope(q), rope(k)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        a = F.softmax(s.masked_fill(~mascara, float("-inf")), dim=-1)
        a = a.view(B, self.h, 2, T, T)
        lam = self.lam()
        a = a[:, :, 0] - lam * a[:, :, 1]
        if self.guardar:
            self.mapa = a.detach()
        y = self.norma(a @ v) * (1 - self.lambda_init)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.out(y)


class Bloque(nn.Module):
    def __init__(self, d, n_cabezas, capa, dif):
        super().__init__()
        self.n1 = nn.RMSNorm(d)
        self.n2 = nn.RMSNorm(d)
        Att = AtencionDiferencial if dif else AtencionNormal
        self.att = Att(d, n_cabezas // 2 if dif else n_cabezas, capa)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mascara):
        x = x + self.att(self.n1(x), mascara)
        return x + self.ff(self.n2(x))


class ModeloTejido(nn.Module):
    def __init__(self, vocab, d=128, capas=4, cabezas=8, dif=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.bloques = nn.ModuleList([Bloque(d, cabezas, l + 1, dif) for l in range(capas)])
        self.norma = nn.RMSNorm(d)
        self.cabeza = nn.Linear(d, vocab, bias=False)
        self.dif = dif

    def forward(self, ids, devolver_h=False):
        T = ids.shape[1]
        mascara = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
        x = self.emb(ids)
        for b in self.bloques:
            x = b(x, mascara)
        h = self.norma(x)
        return (self.cabeza(h), h) if devolver_h else self.cabeza(h)

    def guardar_atencion(self, si=True):
        for b in self.bloques:
            b.att.guardar = si
