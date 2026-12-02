"""Modulo COMUM de plot: plotar_rapido.py, plotar_intermediario.py e plotar_lento.py chamam
main(regime). Nesta pasta (lento/) ele tambem roda direto e plota o regime lento:
    python plotar_omegab.py            # = main('lento'), figura salva nesta pasta
Le ./data/inf_N_{regime}_nbar{NBAR}.npz (gerado por
calcular_{regime}.py) e salva figI1_inf_N_kappa_fixo_{regime}_nbar{NBAR}.png. So a figura I1 esta ativa. Nao faz calculo pesado: ajuste o estilo na
secao ESTILO abaixo.

Modelo linear em kappa (validado em I5):  1 - F_max ~ A N^-p + c(N) kappa,  c(N) -> (8/5) N.

I1  1 - F_max x N para kappa fixo            (com kappa fixo existe um N otimo)
(comentado) I2  1 - F_max x N com kappa = kappa0 N^-alpha (resposta direta: que alpha e preciso)
(comentado) I3  expoente efetivo p_eff x alpha           (previsao: min(p, alpha - 1))
(comentado) I4  tolerancia kappa*(N) (e g*/gamma)        (previsao: kappa* ~ A N^-(p+1) / (8/5))
(comentado) I5  c(N)/N x N                               (convergencia para 8/5)

Uso:
    python plotar_rapido.py                    # (idem intermediario, lento)
    python plotar_rapido.py --nbar 1           # outro nbar
    python plotar_rapido.py --show             # mostra na tela

Ativa: so I1. O codigo de I2-I5 esta comentado (descomente as funcoes, as constantes
e a linha FIGS para reativar).
"""
import os
import sys
import glob
import argparse
import numpy as np

# =====================================================================
#  ESTILO (edite aqui)
# =====================================================================
REGIME = None                  # definido por main(regime)
NBAR = 0.0                     # ocupacao termica do caso a plotar; ou --nbar
PASTA_DADOS = 'data'           # relativa ao diretorio corrente
FORMATOS = [                   # ex.: 'png', 'svg', 'pdf'
    # 'svg',
    'png',
]
DPI = 300
MOSTRAR_TITULO = False         # sem titulo: os parametros vao na legenda LaTeX dos notebooks
MOSTRAR_MODELO = False         # curvas pontilhadas do modelo A N^-p + c(N) kappa

# Estilo LaTeX sem text.usetex (o PNG exigiria o dvipng, que nao esta instalado):
# matematica em Computer Modern via mathtext e texto em Latin Modern Roman.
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

# Paleta (Mathematica ColorData[97], como em infidelidade/)
CORES = ['#5E81B5', '#E19C24', '#8FB032', '#EB6235', '#8778B3', '#C56E1A', '#5D9EC7']
COR_IDEAL = 'black'
MS = 1.2                      # tamanho dos marcadores
TITULO_FS = 9                  # fonte do titulo
MOSTRAR_AJUSTE = True          # reta tracejada do ajuste ideal A N^-p (fig. I1)

# Estilo de cada tipo de curva (argumentos de ax.loglog; a cor vem de CORES/COR_IDEAL)
ESTILO_IDEAL = dict(fmt='o', ms=MS)                               # pontos de kappa = 0
ESTILO_AJUSTE = dict(fmt='--', lw=0.8)                            # ajuste A N^-p
ESTILO_CURVA = dict(fmt='o-', ms=MS, mfc='white', lw=.8)         # curvas com oscilador
ESTILO_MODELO = dict(fmt=':', lw=0.8)                             # modelo (se MOSTRAR_MODELO)

# Legenda (argumentos de ax.legend)
LEGENDA = dict(fontsize=8, loc='lower left', ncol=2)
XLABEL_N = r'Número de sítios de interação ($N$)'
YLABEL_INF = r'Infidelidade ($1-\bar F_{\max}$)'

FIGSIZE = {1: (5.4, 4.0), 2: (5.4, 4.0), 3: (5.0, 3.8), 4: (5.4, 4.0), 5: (5.0, 3.6)}
PREFIXO = 'NOVO_'              # prefixo dos arquivos de figura gerados
ARQUIVO = {1: 'figI1_inf_N_kappa_fixo', 2: 'figI2_inf_N_kappa_alpha', 3: 'figI3_p_eff_alpha',
           4: 'figI4_kappa_tolerancia', 5: 'figI5_coef_c'}

KAPS_FIXOS = [1e-5, 1e-4, 1e-3, 1e-2]   # curvas da fig. I1 (precisam estar na grade de kappa)
FAIXA_AJUSTE = (5, 30)                  # N do ajuste ideal A N^-p
# FAIXA_PEFF = (10, 30)                   # N do ajuste do expoente efetivo (fig. I3)
# RAZAO_TOL = 1.0                         # kappa*: o oscilador acrescenta RAZAO_TOL x a infidelidade ideal
# C_INF = 8 / 5                           # limite de c(N)/N
# NBARS_G = [0, 1]                        # eixos g*/gamma da fig. I4 (kappa = (4g)^2 (2 nbar + 1))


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


def _dados():
    return os.path.join(PASTA_DADOS, f'inf_N_{REGIME}_nbar{NBAR:g}.npz')


def _salvar(fig, k):
    for ext in FORMATOS:
        caminho = os.path.join(os.getcwd(), f'{PREFIXO}{ARQUIVO[k]}_{REGIME}_nbar{NBAR:g}.{ext}')
        fig.savefig(caminho, dpi=DPI, bbox_inches='tight')
        print(f"salvo: {caminho}")


def _titulo(ax, texto):
    if MOSTRAR_TITULO:
        ax.set_title(texto, fontsize=TITULO_FS)


def ajuste(N, y, faixa):
    """y = C N^-p em log-log na faixa de N. Devolve (C, p)."""
    m = (N >= faixa[0]) & (N <= faixa[1])
    a, b = np.polyfit(np.log(N[m]), np.log(y[m]), 1)
    return np.exp(b), -a


NOME_REGIME = {'rapido': 'rápido', 'intermediario': 'intermediário', 'lento': 'lento',
               'rapido_wc01': 'rápido', 'rapido_wc2': 'rápido',
               'intermediario_wc01': 'intermediário', 'intermediario_wc2': 'intermediário',
               'lento_wc01': 'lento', 'lento_wc2': 'lento'}


FREQUENCIAS = None             # texto das frequencias (Delta, omega_c, omega_id) no titulo; definido
                               # por plotar_{regime}.py; None usa o que esta salvo no .npz


def _freqs(d):
    """Texto de Delta, omega_c e omega_id (ressonancia de t0 no pacote ideal) para o titulo."""
    if FREQUENCIAS is not None:
        return FREQUENCIAS
    if bool(d['CALIBRAR_POLARON']):          # Delta = 4g^2/omega_b: pacote e referencia em 0
        return r'$\Delta=4g^2/\omega_b$, $\omega_c=\Delta_{\rm ref}=0$'
    w0 = float(d['OMEGA0']) if 'OMEGA0' in d else 0.0
    return (fr'$\Delta={float(d["DELTA"]):g}$, $\omega_c=\Delta-4g^2/\omega_b'
            + ('' if w0 == 0 else f'{w0:+g}') + r'$, $\Delta_{\rm ref}=\Delta-4g^2/\omega_b$')


def _params(d):
    """Parametros usados no calculo (ver nucleo_omegab.py)."""
    wb = float(d['WB_NOMINAL'])
    reg = NOME_REGIME.get(str(d['REGIME']), str(d['REGIME']))
    if float(d['WB']) == 0:      # lento: limite estatico, so kappa importa
        return (fr'regime {reg}: $\omega_b={wb:g}\gamma$ (limite estático $\omega_b\to0$), '
                fr'$\omega_c=\Delta=0$, $\gamma={float(d["gam"]):g}$, '
                fr'$\sigma=\sigma_{{\rm ót}}(N,\kappa)$, $M={int(d["M"])}$')
    mc = fr', $M={int(d["M"])}$' if float(d['NBAR']) > 0 else ''
    return (fr'regime {reg}: $\omega_b={wb:g}\gamma$, $\bar n={float(d["NBAR"]):g}$, {_freqs(d)}, '
            fr'$\gamma={float(d["gam"]):g}$, $\sigma=\sigma_{{\rm ót}}(N,\kappa)${mc}')


def _plot(ax, x, y, estilo, **kw):
    """ax.loglog com um dos dicionarios ESTILO_* (a chave 'fmt' e o formato posicional)."""
    e = dict(estilo)
    ax.loglog(x, y, e.pop('fmt'), **e, **kw)


def _rot_k(k):
    e = int(np.round(np.log10(k)))
    return fr'$\kappa=10^{{{e}}}$' if np.isclose(k, 10.0 ** e) else fr'$\kappa={k:g}$'


# def kappa_estrela(d):
#     """kappa*(N): onde (1-F_max) - (1-F0) = RAZAO_TOL (1-F0), interpolando em log-log na grade."""
#     K = d['KAPS']; m = K > 0
#     out = []
#     for i in range(len(d['NS'])):
#         I0 = 1 - d['F0'][i]
#         dI = (1 - d['F_grade'][i, m]) - I0
#         alvo = RAZAO_TOL * I0
#         ok = dI > 0
#         x, y = np.log(K[m][ok]), np.log(dI[ok])
#         j = np.searchsorted(y, np.log(alvo))
#         if j == 0 or j >= len(y):
#             out.append(np.nan)
#         else:
#             out.append(np.exp(np.interp(np.log(alvo), y[j - 1:j + 1], x[j - 1:j + 1])))
#     return np.array(out)


# =====================================================================
#  Figuras
# =====================================================================
def fig1(plt, d):
    NS, K = d['NS'], d['KAPS']
    A, p = ajuste(NS, 1 - d['F0'], FAIXA_AJUSTE)
    fig, ax = plt.subplots(figsize=FIGSIZE[1])
    _plot(ax, NS, 1 - d['F0'], ESTILO_IDEAL, color=COR_IDEAL, label=r'$\kappa=0$')
    if MOSTRAR_AJUSTE:
        _plot(ax, NS, A * NS ** -p, ESTILO_AJUSTE, color=COR_IDEAL, label=fr'${A:.3f}\,N^{{-{p:.2f}}}$')
    for c, kf in zip(CORES, KAPS_FIXOS):
        j = int(np.argmin(abs(np.log(K + 1e-300) - np.log(kf))))
        y = 1 - d['F_grade'][:, j]
        _plot(ax, NS, y, ESTILO_CURVA, color=c, label=_rot_k(K[j]))
        if MOSTRAR_MODELO and 'c' in d:     # c(N) so existe se a etapa 4 do calculo rodar
            _plot(ax, NS, 1 - d['F0'] + d['c'] * K[j], ESTILO_MODELO, color=c)
    ax.set_xlabel(XLABEL_N); ax.set_ylabel(YLABEL_INF)
    ax.legend(**LEGENDA)
    _titulo(ax, r'$\kappa=(4g/\gamma)^2(2\bar n+1)$ fixo' + '\n' + _params(d))
    return fig


# def fig2(plt, d):
#     NS, al, k0 = d['NS'], d['ALPHAS'], float(d['KAPPA0'])
#     A, p = ajuste(NS, 1 - d['F0'], FAIXA_AJUSTE)
#     fig, ax = plt.subplots(figsize=FIGSIZE[2])
#     _plot(ax, NS, 1 - d['F0'], ESTILO_IDEAL, color=COR_IDEAL, label=r'$\kappa=0$')
#     for c, a, F in zip(CORES, al, d['F_alpha']):
#         _plot(ax, NS, 1 - F, ESTILO_CURVA, color=c, label=fr'$\alpha={a:g}$')
#         if MOSTRAR_MODELO:
#             _plot(ax, NS, 1 - d['F0'] + d['c'] * k0 * NS ** -a, ESTILO_MODELO, color=c)
#     ax.set_xlabel(XLABEL_N); ax.set_ylabel(YLABEL_INF)
#     ax.legend(**LEGENDA)
#     _titulo(ax, fr'$\kappa=\kappa_0 N^{{-\alpha}}$, $\kappa_0={k0:g}$; ideal: $p={p:.2f}$' + '\n' + _params(d))
#     return fig


# def fig3(plt, d):
#     NS, al, k0 = d['NS'], d['ALPHAS'], float(d['KAPPA0'])
#     A, p = ajuste(NS, 1 - d['F0'], FAIXA_AJUSTE)
#     pe = [ajuste(NS, 1 - F, FAIXA_PEFF)[1] for F in d['F_alpha']]
#     af = np.linspace(al.min(), al.max(), 200)
#     pm = [ajuste(NS, 1 - d['F0'] + d['c'] * k0 * NS ** -a, FAIXA_PEFF)[1] for a in af]
#     fig, ax = plt.subplots(figsize=FIGSIZE[3])
#     ax.plot(af, np.minimum(p, af - 1), ':', color='gray', lw=1.0, label=r'$\min(p,\ \alpha-1)$')
#     ax.plot(af, pm, '-', color=CORES[0], lw=1.0, label=r'modelo $A N^{-p}+c(N)\kappa$')
#     ax.plot(al, pe, 'o', color=CORES[1], ms=5, label='numérico')
#     ax.axhline(p, color=COR_IDEAL, ls='--', lw=0.7)
#     ax.axhline(0, color='#BBBBBB', lw=0.6)
#     ax.set_xlabel(r'$\alpha$  ($\kappa=\kappa_0 N^{-\alpha}$)')
#     ax.set_ylabel(r'expoente efetivo $p_{\rm ef}$  ($1-\bar F\propto N^{-p_{\rm ef}}$)')
#     ax.legend(fontsize=LEGENDA['fontsize'], loc='lower right')
#     _titulo(ax, fr'ajuste em $N\in[{FAIXA_PEFF[0]},{FAIXA_PEFF[1]}]$; tracejado: ideal $p={p:.2f}$')
#     return fig


# def fig4(plt, d):
#     NS = d['NS']
#     A, p = ajuste(NS, 1 - d['F0'], FAIXA_AJUSTE)
#     ks = kappa_estrela(d)
#     klin = RAZAO_TOL * (1 - d['F0']) / d['c']
#     kas = RAZAO_TOL * A * NS ** -p / (C_INF * NS)
#     m = np.isfinite(ks)
#     B, q = ajuste(NS[m], ks[m], FAIXA_AJUSTE)
#     fig, ax = plt.subplots(figsize=FIGSIZE[4])
#     ax.loglog(NS[m], ks[m], 'o', color=CORES[1], ms=MS + 0.5, label=r'numérico')
#     ax.loglog(NS, klin, '-', color=CORES[0], lw=1.0, label=r'linear: $(1-\bar F_0)/c(N)$')
#     ax.loglog(NS, kas, '--', color='gray', lw=0.9,
#               label=fr'$A N^{{-p}}/(\frac{{8}}{{5}}N)\propto N^{{-{p + 1:.2f}}}$')
#     ax.set_xlabel(XLABEL_N); ax.set_ylabel(r'tolerância $\kappa^*$')
#     for j, nb in enumerate(NBARS_G):
#         fator = 2 * nb + 1
#         sec = ax.secondary_yaxis(1.0 + 0.16 * j, functions=(lambda k, f=fator: np.sqrt(np.clip(k, 1e-30, None) / f) / 4,
#                                                            lambda g, f=fator: f * (4 * g) ** 2))
#         sec.set_ylabel(fr'$g^*/\gamma$ ($\bar n={nb}$)', fontsize=8)
#         sec.tick_params(labelsize=7)
#     ax.legend(fontsize=LEGENDA['fontsize'], loc='lower left')
#     _titulo(ax, fr'$\kappa^*$: oscilador $=$ {RAZAO_TOL:g}$\times$ a infidelidade ideal; '
#                 fr'ajuste $\kappa^*\approx{B:.2f}\,N^{{-{q:.2f}}}$')
#     return fig


# def fig5(plt, d):
#     NS = d['NS']
#     fig, ax = plt.subplots(figsize=FIGSIZE[5])
#     ax.semilogx(NS, d['c'] / NS, 'o-', color=CORES[0], ms=MS, lw=1.0)
#     ax.axhline(C_INF, color='gray', ls='--', lw=0.9)
#     ax.text(NS[0], C_INF + 0.04, r'$8/5$: porta ideal $+$ fases aleatórias', fontsize=8, color='#555555')
#     ax.set_xlabel(XLABEL_N)
#     ax.set_ylabel(r'$c(N)/N=-\frac{1}{N}\,\partial\bar F_{\max}/\partial\kappa|_0$')
#     _titulo(ax, r'coeficiente no $\sigma$ ótimo de $\kappa=0$')
#     return fig


FIGS = {1: fig1}
# FIGS = {1: fig1, 2: fig2}
# FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5}


def _conferir(d, delta, omega0, fator_c=1.0):
    """Confere se o .npz foi calculado com as frequencias pedidas pelo plotar_{regime}.py."""
    fc = float(d['FATOR_C']) if 'FATOR_C' in d else 1.0
    if fc != fator_c:
        sys.exit(f"o .npz tem FATOR_C = {fc:g}; o plot pede FATOR_C = {fator_c:g}")
    if delta is None:
        return
    if bool(d['CALIBRAR_POLARON']):
        # calibracao antiga (Delta = 4g^2/omega_b, omega_c = 0): so equivale a Delta qualquer
        # com o pacote na linha de fonon zero (omega0 = 0), por translacao das frequencias
        if omega0 != 0:
            sys.exit(f"o .npz foi calculado com omega0 = 0; rode calcular_{REGIME}.py com OMEGA0 = {omega0:g}")
        print("aviso: dados calculados com Delta = 4g^2/omega_b e omega_c = 0, equivalentes (translacao "
              f"das frequencias) a Delta = {delta:g}, omega_c = Delta - 4g^2/omega_b: mesmo F")
        return
    dd, w0 = float(d['DELTA']), float(d['OMEGA0']) if 'OMEGA0' in d else 0.0
    if w0 != omega0 or (dd != delta and omega0 != 0):
        sys.exit(f"o .npz tem Delta = {dd:g}, omega0 = {w0:g}; o plot pede Delta = {delta:g}, omega0 = {omega0:g}")


def main(regime, frequencias=None, delta=None, omega0=0.0, fator_c=1.0):
    """frequencias: texto de Delta, omega_c, omega_id no titulo (None: usa o .npz).
    delta, omega0: valores usados no calculo, conferidos contra o .npz."""
    global REGIME, NBAR, FREQUENCIAS
    REGIME, FREQUENCIAS = regime, frequencias
    ap = argparse.ArgumentParser(description=f"Plota infidelidade x N, regime {regime}.")
    ap.add_argument('--nbar', type=float, default=None, help=f"ocupacao termica (padrao: NBAR = {NBAR:g})")
    ap.add_argument('--figs', type=int, nargs='+', default=list(FIGS), choices=list(FIGS))
    ap.add_argument('--show', action='store_true', help="mostra as figuras na tela")
    a = ap.parse_args()
    NBAR = NBAR if a.nbar is None else a.nbar
    DADOS = _dados()
    if not os.path.exists(DADOS):
        sys.exit(f"{DADOS} nao existe: rode antes  python calcular_{regime}.py --nbar {NBAR:g}")
    d = dict(np.load(DADOS))
    _conferir(d, delta, omega0, fator_c)
    plt = _plt(a.show)
    A, p = ajuste(d['NS'], 1 - d['F0'], FAIXA_AJUSTE)
    print(f"ideal: 1-F = {A:.3f} N^-{p:.3f}  (BC, chi->inf: 0.537 N^-1.61)")
    for k in a.figs:
        fig = FIGS[k](plt, d)
        fig.tight_layout()
        _salvar(fig, k)
        if not a.show:
            plt.close(fig)
    if a.show:
        plt.show()


if __name__ == '__main__':
    # rodado direto (lento/): le ./data/inf_N_lento_nbar{NBAR}.npz e salva a figura nesta pasta,
    # qualquer que seja o diretorio de onde o comando e chamado
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main('lento')
