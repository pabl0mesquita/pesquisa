"""Plota a infidelidade x N com osciladores b^dag b termicos a partir de ./data/infidelidade_N.npz
(gerado por calcular_infidelidade_N.py). Nao faz calculo: ajuste o estilo na secao ESTILO.
Mesmo formato da fig. I1 de 2foton-Nsitio-termico/infidelidade_N.

I1  1 - F_max x N para g fixo (nbar fixo), com kappa_ef = 16 g^2 nbar (nbar + 1) / gamma^2.
    Opcional (COMPARAR_LINEAR): pontilhado = acoplamento linear lento com o mesmo kappa
    (lido de ../../2foton-Nsitio-termico/infidelidade_N/data/infidelidade_N.npz).

Uso:
    python plotar_infidelidade_N.py
    python plotar_infidelidade_N.py --show
"""
import os
import sys
import glob
import argparse
import numpy as np

# =====================================================================
#  ESTILO (edite aqui)
# =====================================================================
DADOS = os.path.join('data', 'infidelidade_N.npz')   # relativo ao diretorio corrente
DADOS_LINEAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                            '2foton-Nsitio-termico', 'infidelidade_N', 'data', 'infidelidade_N.npz')
FORMATOS = [                   # ex.: 'png', 'svg', 'pdf'
    # 'svg',
    'png',
]
DPI = 300
ARQUIVO = 'figI1_inf_N_g_fixo'
MOSTRAR_TITULO = True
MOSTRAR_AJUSTE = True          # reta tracejada do ajuste ideal A N^-p
COMPARAR_LINEAR = True         # pontilhado: acoplamento linear (regime lento) com o mesmo kappa

RC = {
    'font.size': 10,
    'font.family': 'serif',
    'font.serif': ['Latin Modern Roman', 'CMU Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'axes.linewidth': 0.8,
    'axes.unicode_minus': False,
    'axes.formatter.use_mathtext': True,
    'svg.fonttype': 'path',
    'lines.linewidth': .9,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'legend.frameon': False,
}
FONTES_EXTRA = '/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf'

# Paleta (Mathematica ColorData[97], como no original)
CORES = ['#5E81B5', '#E19C24', '#8FB032', '#EB6235', '#8778B3', '#C56E1A', '#5D9EC7']
COR_IDEAL = 'black'
MS = 1.2                       # tamanho dos marcadores
TITULO_FS = 9
ESTILO_IDEAL = dict(fmt='o', ms=MS)
ESTILO_AJUSTE = dict(fmt='--', lw=0.8)
ESTILO_CURVA = dict(fmt='o-', ms=MS, mfc='white', lw=.8)
ESTILO_LINEAR = dict(fmt=':', lw=0.9)
LEGENDA = dict(fontsize=7, loc='lower left', ncol=2)
XLABEL_N = r'Número de sítios de interação ($N$)'
YLABEL_INF = r'Infidelidade ($1-\bar F_{\max}$)'
FIGSIZE = (5.4, 4.0)
FAIXA_AJUSTE = (5, 30)         # N do ajuste ideal A N^-p


# =====================================================================
#  Infraestrutura
# =====================================================================
def _plt(show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in glob.glob(FONTES_EXTRA):      # Latin Modern do TeX nao esta no caminho do matplotlib
        font_manager.fontManager.addfont(f)
    plt.rcParams.update(RC)
    return plt


def _salvar(fig):
    for ext in FORMATOS:
        caminho = os.path.join(os.getcwd(), f'{ARQUIVO}.{ext}')
        fig.savefig(caminho, dpi=DPI, bbox_inches='tight')
        print(f"salvo: {caminho}")


def ajuste(N, y, faixa):
    """y = C N^-p em log-log na faixa de N. Devolve (C, p)."""
    m = (N >= faixa[0]) & (N <= faixa[1])
    a, b = np.polyfit(np.log(N[m]), np.log(y[m]), 1)
    return np.exp(b), -a


def _plot(ax, x, y, estilo, **kw):
    e = dict(estilo)
    ax.loglog(x, y, e.pop('fmt'), **e, **kw)


def _pot10(v):
    """Texto mathtext de v: 10^k se for potencia de 10, senao a x 10^k."""
    if v == 0:
        return '0'
    e = int(np.floor(np.log10(v) + 1e-9)); m = v / 10 ** e
    if np.isclose(m, 1, atol=1e-3):
        return fr'10^{{{e}}}'
    return fr'{m:.2g}\times10^{{{e}}}' if e not in (-1, 0) else f'{v:.3g}'


# =====================================================================
#  Figura
# =====================================================================
def fig1(plt, d):
    NS, GS, KE = d['NS'], d['GS'], d['KAPS_EF']
    A, p = ajuste(NS, 1 - d['F0'], FAIXA_AJUSTE)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    _plot(ax, NS, 1 - d['F0'], ESTILO_IDEAL, color=COR_IDEAL, label=r'$g=0$')
    if MOSTRAR_AJUSTE:
        _plot(ax, NS, A * NS ** -p, ESTILO_AJUSTE, color=COR_IDEAL, label=fr'${A:.3f}\,N^{{-{p:.2f}}}$')
    lin = None
    if COMPARAR_LINEAR and os.path.exists(DADOS_LINEAR):
        lin = dict(np.load(DADOS_LINEAR))
    for c, j in zip(CORES, range(1, len(GS))):
        rot = fr'$g={_pot10(GS[j])}\gamma$ ($\kappa_{{\rm ef}}={_pot10(float(f"{KE[j]:.2g}"))}$)'
        _plot(ax, NS, 1 - d['F_grade'][:, j], ESTILO_CURVA, color=c, label=rot)
        if lin is not None:
            k = np.flatnonzero(np.isclose(lin['KAPS'], KE[j], rtol=1e-3))
            if len(k):
                _plot(ax, lin['NS'], 1 - lin['F_grade'][:, k[0]], ESTILO_LINEAR, color=c)
    ax.set_xlabel(XLABEL_N); ax.set_ylabel(YLABEL_INF)
    ax.legend(**LEGENDA)
    if MOSTRAR_TITULO:
        txt = (fr'$g(1-A_z)\,b^\dagger b$, $g$ fixo, $\kappa_{{\rm ef}}=16g^2\bar n(\bar n+1)/\gamma^2$' + '\n'
               + fr'$\omega_b={float(d["WB"]):g}\gamma$, $k_BT={float(d["KT"]):g}\hbar\gamma$ '
               fr'($\bar n={float(d["NBAR"]):.2f}$), $\omega_c=\Delta_{{\rm ref}}(g)$, '
               fr'$\sigma=\sigma_{{\rm ót}}(N,g)$, $M={int(d["M"])}$')
        if lin is not None:
            txt += '\n' + r'pontilhado: acoplamento linear, regime lento, mesmo $\kappa$'
        ax.set_title(txt, fontsize=TITULO_FS)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Plota 1 - F_max x N (b^dag b) a partir de data/.")
    ap.add_argument('--show', action='store_true', help="mostra a figura na tela")
    a = ap.parse_args()
    if not os.path.exists(DADOS):
        sys.exit(f"{DADOS} nao existe: rode antes  python calcular_infidelidade_N.py")
    d = dict(np.load(DADOS))
    plt = _plt(a.show)
    A, p = ajuste(d['NS'], 1 - d['F0'], FAIXA_AJUSTE)
    print(f"ideal: 1-F = {A:.3f} N^-{p:.3f}  (BC, chi->inf: 0.537 N^-1.61)")
    fig = fig1(plt, d)
    _salvar(fig)
    if a.show:
        plt.show()
