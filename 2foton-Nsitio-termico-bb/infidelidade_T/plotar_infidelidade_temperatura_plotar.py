"""Plota a infidelidade x temperatura (nbar) a partir de ./data/infidelidade_temperatura.npz
(gerado por calcular_infidelidade_temperatura.py). Nao faz calculo: ajuste o estilo na secao ESTILO.

Uma figura (um unico painel) por valor de g salvo nos dados; o nome do arquivo leva a potencia
de g, por exemplo figT1_inf_temperatura_g3e-5.png.

T1  1 - F_max x nbar. Cores = N; cheio = b^dag b; tracejado = linear lento; pontilhado = ideal g = 0.
    Eixo de baixo: nbar; eixo de cima: k_B T / hbar omega_b = 1/ln(1 + 1/nbar).
T2  sigma_max / sigma_max^ideal x nbar.

Uso:
    python plotar_infidelidade_temperatura_plotar.py
    python plotar_infidelidade_temperatura_plotar.py --figs 1
    python plotar_infidelidade_temperatura_plotar.py --show
"""
import os
import sys
import glob
import argparse
import numpy as np

# =====================================================================
#  ESTILO (edite aqui)
# =====================================================================
DADOS = os.path.join('data', 'infidelidade_temperatura.npz')   # relativo ao diretorio corrente
FORMATOS = [                   # ex.: 'png', 'svg', 'pdf'
    # 'svg',
    'png',
]
DPI = 300
ARQUIVOS = {1: 'figT1_inf_temperatura', 2: 'figT2_sigma_temperatura'}   # + _g<potencia>
G_PLOT = None                  # None: uma figura para cada g dos dados; ou lista, ex.: [3e-5]
MOSTRAR_TITULO = True
MOSTRAR_IDEAL = True           # linha horizontal pontilhada do ideal g = 0 (linha de cima de T1)
MOSTRAR_ERRO = True            # barras de erro do QMC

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
    'xtick.top': False, 'ytick.right': True,      # topo ocupado pelo eixo de temperatura
    'legend.frameon': False,
}
FONTES_EXTRA = '/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf'

# Paleta (Mathematica ColorData[97], como em infidelidade_n/)
CORES = ['#5E81B5', '#E19C24', '#8FB032', '#EB6235', '#8778B3', '#C56E1A', '#5D9EC7']
MS = 2.0
TITULO_FS = 9
ESTILO = {
    'bb':  dict(ls='-', marker='o', ms=MS, mfc='white', lw=.9),
    'lin': dict(ls='--', marker='s', ms=MS, lw=.9),
}
ROTULO = {'bb': r'$g(1-A_z)\,b^\dagger b$', 'lin': r'linear, lento'}
ESTILO_IDEAL = dict(ls=':', lw=.7)
LEGENDA = dict(fontsize=7, loc='best')
XLABEL = r'$\bar n$'
XLABEL_T = r'$k_BT/\hbar\omega_b$'
YLABEL_INF = r'$1-\bar F_{\max}$'
YLABEL_SIG = r'$\sigma_{\max}/\sigma_{\max}^{(g=0)}$'
FIGSIZE = (4.6, 3.6)           # polegadas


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


def _salvar(fig, nome):
    for ext in FORMATOS:
        caminho = os.path.join(os.getcwd(), f'{nome}.{ext}')
        fig.savefig(caminho, dpi=DPI, bbox_inches='tight')
        print(f"salvo: {caminho}")


def _pot10(v):
    """Texto mathtext de v: 10^k se for potencia de 10, senao a x 10^k."""
    if v == 0:
        return '0'
    e = int(np.floor(np.log10(v) + 1e-9)); m = v / 10 ** e
    if np.isclose(m, 1, atol=1e-3):
        return fr'10^{{{e}}}'
    return fr'{m:.2g}\times10^{{{e}}}' if e not in (-1, 0) else f'{v:.3g}'


def _tag_g(g):
    """Potencia de g para o nome do arquivo: 3e-05 -> 'g3e-5', 0.003 -> 'g3e-3', 1e-4 -> 'g1e-4'."""
    e = int(np.floor(np.log10(g) + 1e-9)); m = g / 10 ** e
    return f'g{m:.3g}e{e}'


def _eixo_T(ax):
    """Eixo superior em k_B T / hbar omega_b (funcao monotona de nbar)."""
    ida = lambda n: 1 / np.log1p(1 / np.clip(n, 1e-300, None))
    volta = lambda k: 1 / np.expm1(1 / np.clip(k, 1e-300, None))
    sec = ax.secondary_xaxis('top', functions=(ida, volta))
    sec.set_xscale('log')
    sec.tick_params(direction='in', which='both')
    return sec


def _curva(ax, x, y, e, estilo, cor, positivo=True, **kw):
    """Plota y(x) (com erro e) em log; com positivo=True omite pontos <= 0 (excesso no ruido)."""
    x, y, e = np.asarray(x), np.asarray(y), np.asarray(e)
    m = y > 0 if positivo else np.ones_like(y, bool)
    if MOSTRAR_ERRO and e is not None:
        ax.errorbar(x[m], y[m], yerr=e[m], color=cor, capsize=0, elinewidth=.5, **estilo, **kw)
    else:
        ax.plot(x[m], y[m], color=cor, **estilo, **kw)


def _legendas(ax, NS, modelos):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.2, label=fr'$N={int(N)}$') for c, N in zip(CORES, NS)]
    h += [Line2D([], [], color='gray', **{k: v for k, v in ESTILO[m].items()}, label=ROTULO[m])
          for m in modelos]
    ax.legend(handles=h, **LEGENDA)


def _titulo(d, g):
    M = int(d['M'])
    return (fr'CZ de Brod-Combes, $\chi\to\infty$, $g={_pot10(g)}\gamma$, '
            r'$\sigma=\sigma_{\rm ót}(N,g,\bar n)$, ' fr'$M={M}$' + '\n'
            r'$b^\dagger b$: $\Delta+2gn$, $n\sim$ Bose; linear lento: $\Delta+2gx$, '
            r'$x\sim\mathcal{N}(0,2\bar n+1)$')


# =====================================================================
#  Figuras
# =====================================================================
def fig1(plt, d, jg):
    """1 - F_max x nbar para g = GS[jg] (um painel)."""
    MODS = [str(m) for m in d['MODELOS']]
    NS, g, NB = d['NS'], float(d['GS'][jg]), d['NBARS']
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for iN, (N, c) in enumerate(zip(NS, CORES)):
        if MOSTRAR_IDEAL:
            ax.axhline(1 - d['F0'][iN], color=c, **ESTILO_IDEAL)
        for im, m in enumerate(MODS):
            _curva(ax, NB, 1 - d['F'][im, iN, jg], d['erro'][im, iN, jg], ESTILO[m], c)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(XLABEL); ax.set_ylabel(YLABEL_INF)
    _eixo_T(ax).set_xlabel(XLABEL_T)
    _legendas(ax, NS, MODS)
    if MOSTRAR_TITULO:
        ax.set_title(_titulo(d, g), fontsize=TITULO_FS)
    fig.tight_layout()
    return fig


def fig2(plt, d, jg):
    """sigma_max / sigma_max^ideal x nbar para g = GS[jg] (um painel)."""
    MODS = [str(m) for m in d['MODELOS']]
    NS, g, NB = d['NS'], float(d['GS'][jg]), d['NBARS']
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for iN, (N, c) in enumerate(zip(NS, CORES)):
        for im, m in enumerate(MODS):
            y = d['sig'][im, iN, jg] / d['sig0'][iN]
            ax.plot(NB, y, color=c, **ESTILO[m])
            b = d['borda'][im, iN, jg] > 0               # otimo na borda da grade: marca com x
            if b.any():
                ax.plot(NB[b], y[b], 'x', color=c, ms=4)
    ax.axhline(1, color='k', **ESTILO_IDEAL)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(XLABEL); ax.set_ylabel(YLABEL_SIG)
    _eixo_T(ax).set_xlabel(XLABEL_T)
    _legendas(ax, NS, MODS)
    if MOSTRAR_TITULO:
        ax.set_title(fr'$g={_pot10(g)}\gamma$', fontsize=TITULO_FS)
    fig.tight_layout()
    return fig


FIGS = {1: fig1, 2: fig2}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Plota 1 - F_max x nbar (b^dag b x linear lento) de data/.")
    ap.add_argument('--figs', type=int, nargs='*', default=sorted(FIGS), help="quais figuras (1, 2)")
    ap.add_argument('--show', action='store_true', help="mostra as figuras na tela")
    a = ap.parse_args()
    if not os.path.exists(DADOS):
        sys.exit(f"{DADOS} nao existe: rode antes  python calcular_infidelidade_temperatura.py")
    d = dict(np.load(DADOS))
    plt = _plt(a.show)
    GS = [float(g) for g in d['GS']]
    alvo = GS if G_PLOT is None else G_PLOT
    for g in alvo:
        jg = int(np.argmin(np.abs(np.log(np.array(GS) / g))))
        if not np.isclose(GS[jg], g, rtol=1e-6):
            print(f"g = {g:g} nao esta nos dados (g calculados: {GS}); pulando")
            continue
        for k in a.figs:
            _salvar(FIGS[k](plt, d, jg), f'{ARQUIVOS[k]}_{_tag_g(GS[jg])}')
    if a.show:
        plt.show()
