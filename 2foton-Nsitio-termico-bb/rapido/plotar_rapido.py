"""Plota F x sigma (regime rapido, acoplamento b^dag b) a partir de ./data/F_sigma_rapido.npz
(gerado por calcular_rapido.py). Nao faz calculo: ajuste livremente o estilo na secao ESTILO.

Cores e rotulos como na Fig. 3(a) de Brod & Combes, PRL 117, 080502 (2016) (daniel2016.pdf):
paleta padrao do Mathematica (ColorData[97]) na ordem das curvas e rotulos "N = k" em caixas
cinza sobre as curvas.

Uso:
    python plotar_rapido.py
    python plotar_rapido.py --show
"""
import os
import sys
import glob
import argparse
import numpy as np

# =====================================================================
#  ESTILO (edite aqui)
# =====================================================================
DADOS = os.path.join('data', 'F_sigma_rapido.npz')   # relativo ao diretorio corrente
FORMATOS = [                   # ex.: 'png', 'svg', 'pdf'
    # 'svg',
    'png',
]
DPI = 300
ARQUIVO = 'figR1_F_sigma_rapido'
MOSTRAR_TITULO = True
MOSTRAR_BC = True              # tracejado: mesma cadeia sem oscilador (Brod-Combes)
MOSTRAR_ERRO = True            # faixa +- erro do quase-Monte Carlo (em geral menor que a linha)

RC = {
    'font.size': 10,
    'font.family': 'serif',
    'font.serif': ['Latin Modern Roman', 'CMU Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'axes.linewidth': 1.0,
    'axes.unicode_minus': False,
    'axes.formatter.use_mathtext': True,
    'svg.fonttype': 'path',
    'lines.linewidth': 1.2,
}
FONTES_EXTRA = '/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf'

# BC Fig. 3(a): N = 1, 2, 3, 4, 5, 10, 20 com ColorData[97] na ordem
# (azul, laranja, verde, vermelho, roxo, marrom, ciano). Mesmas cores por N aqui.
COR_N = {1: '#5E81B5', 2: '#E19C24', 3: '#8FB032', 4: '#EB6235', 5: '#8778B3',
         10: '#C56E1A', 20: '#5D9EC7'}
LW = 1.4                       # curvas termicas
LW_BC = 0.9                    # curvas sem oscilador
COR_MOLDURA = '#888888'
TICK_FS = 9
FIGSIZE = (5.6, 4.2)
XLIM = (0.01, 1.0)
YLIM = (0.38, 1.0)
XTICKS = [0.01, 0.05, 0.1, 0.5, 1]
# rotulo "N = k": por padrao, logo acima do pico da curva termica; SIGMA_ROTULO fixa o sigma
SIGMA_ROTULO = {}              # ex.: {1: 0.17, 2: 0.07}
DY_ROTULO = 0.03               # distancia vertical do rotulo acima da curva
CAIXA = dict(boxstyle='round,pad=0.25', fc='#DDDDDD', ec='none', alpha=0.9)
ROTULO_FS = 7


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


def _moldura(a):
    a.tick_params(direction='in', which='both', top=True, right=True, labelsize=TICK_FS)
    for sp in a.spines.values():
        sp.set_color(COR_MOLDURA)


# =====================================================================
#  Figura
# =====================================================================
def fig1(plt, d):
    NS, S = [int(n) for n in d['NS']], d['SIGS']
    fig, a = plt.subplots(figsize=FIGSIZE)
    for i, N in enumerate(NS):
        c = COR_N[N]
        if MOSTRAR_BC:
            a.plot(S, d['F_BC'][i], color=c, lw=LW_BC, ls='--', alpha=0.7)
        if MOSTRAR_ERRO:
            a.fill_between(S, d['F'][i] - d['erro'][i], d['F'][i] + d['erro'][i], color=c, alpha=0.3, lw=0)
        a.plot(S, d['F'][i], color=c, lw=LW)
        sr = SIGMA_ROTULO.get(N, S[np.argmax(d['F'][i])])
        yr = np.interp(np.log(sr), np.log(S), d['F'][i]) + DY_ROTULO
        a.text(sr, yr, fr'$N = {N}$', fontsize=ROTULO_FS, ha='center', va='center', bbox=CAIXA, zorder=5)
    a.set_xscale('log'); a.set_xlim(*XLIM); a.set_ylim(*YLIM)
    a.set_xticks(XTICKS); a.set_xticklabels([f'{x:g}' for x in XTICKS])
    a.set_xlabel(r'Largura do pacote ($\sigma/\gamma$)'); a.set_ylabel(r'Fidelidade ($\bar F$)')
    _moldura(a)
    if MOSTRAR_TITULO:
        txt = (fr'Regime rápido, $g(1-A_z)\,b^\dagger b$: $\omega_b={float(d["wb"]):g}\gamma$, '
               fr'$g={float(d["g"]):g}\gamma$, $k_BT={float(d["kT"]):.1f}\hbar\gamma$ '
               fr'($\bar n={float(d["nbar"]):.2f}$), $\Delta_{{\rm ref}}={float(d["Dref"]):.3f}\gamma$')
        if MOSTRAR_BC:
            txt += '\n(tracejado: sem oscilador, Brod–Combes)'
        a.set_title(txt, fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Plota F x sigma do regime rapido a partir de data/.")
    ap.add_argument('--show', action='store_true', help="mostra a figura na tela")
    a = ap.parse_args()
    if not os.path.exists(DADOS):
        sys.exit(f"{DADOS} nao existe: rode antes  python calcular_rapido.py")
    d = dict(np.load(DADOS))
    plt = _plt(a.show)
    fig = fig1(plt, d)
    _salvar(fig)
    if a.show:
        plt.show()
