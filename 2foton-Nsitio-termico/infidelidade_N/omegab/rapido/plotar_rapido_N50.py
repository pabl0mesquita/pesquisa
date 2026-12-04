"""Plota o regime rapido com N ate 50: le data/inf_N_rapido_N50_nbar0.npz (gerado por
calcular_rapido_N50.py) e salva duas figuras nesta pasta:
    novo_figI1_inf_N_kappa_fixo_rapido_N50_nbar0.png        so a CZ (chi -> inf), como a fig. I1 original
    novo_figI1_inf_N_kappa_fixo_rapido_N50_chi0_nbar0.png   CZ (linha cheia) e chi = 0 x identidade (tracejada)
Com chi = 0 e kappa = 0 a infidelidade e zero e nao aparece no eixo log. O estilo geral vem de
plotar_omegab.py.

Uso:
    python plotar_rapido_N50.py
"""
import os
import sys
import numpy as np
import plotar_omegab as po

DADOS = os.path.join(po.PASTA_DADOS, 'inf_N_rapido_N50_nbar0.npz')

# =====================================================================
#  ESTILO (edite aqui)
# =====================================================================
MOSTRAR_LEGENDA = True
po.FAIXA_AJUSTE = (5, 30)                                          # N do ajuste A N^-p (igual as figuras ate N = 30)
FIGSIZE = (5.4, 4.6)                                               # figura com chi = 0
ESTILO_CZ = dict(po.ESTILO_CURVA)                                  # chi -> inf
ESTILO_CHI0 = dict(po.ESTILO_CURVA, fmt='o--')                     # chi = 0
ESTILO_AJUSTE = dict(po.ESTILO_AJUSTE, fmt=':')                    # pontilhado: tracejado e chi = 0
LEGENDA = dict(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4)   # acima do grafico

# Curva que liga os primeiros pontos em que CZ e chi = 0 coincidem, um por kappa (None: nao desenha)
TOL_COINC = 0.05                                                   # coincidem se |CZ/(chi = 0) - 1| <= TOL_COINC
ESTILO_COINC = dict(fmt='o--', color='gray', ms=3.5, lw=1.1, zorder=5)      # circulos preenchidos


def pontos_coincidencia(d):
    """(kappa, N, 1-F da CZ) no primeiro N calculado em que as curvas CZ e chi = 0 do mesmo kappa coincidem
    a menos de TOL_COINC e continuam coincidindo ate o ultimo N."""
    out = []
    for kf in po.KAPS_FIXOS:
        j = int(np.argmin(abs(d['KAPS'] - kf)))
        cz = 1 - d['F_grade'][:, j]
        fora = np.where(abs(cz / d['inf_chi0'][:, j] - 1) > TOL_COINC)[0]
        i = fora[-1] + 1 if fora.size else 0
        if i == len(cz):
            print(f"kappa={d['KAPS'][j]:g}: as curvas nao coincidem a {100 * TOL_COINC:g}% ate N={d['NS'][-1]}")
            continue
        print(f"kappa={d['KAPS'][j]:g}: curvas coincidem a {100 * TOL_COINC:g}% a partir de N={d['NS'][i]} "
              f"(1-F={cz[i]:.2e})")
        out.append((d['KAPS'][j], d['NS'][i], cz[i]))
    return np.array(out).reshape(-1, 3)


def figura_cz(plt, d):
    fig = po.fig1(plt, d)
    if not MOSTRAR_LEGENDA:
        fig.axes[0].get_legend().remove()
    return fig


def figura_chi0(plt, d):
    from matplotlib.lines import Line2D
    NS, K = d['NS'], d['KAPS']
    fig, ax = plt.subplots(figsize=FIGSIZE)
    A, p = po.ajuste(NS, 1 - d['F0'], po.FAIXA_AJUSTE)
    po._plot(ax, NS, 1 - d['F0'], po.ESTILO_IDEAL, color=po.COR_IDEAL, label=r'$\kappa=0$')
    if po.MOSTRAR_AJUSTE:
        po._plot(ax, NS, A * NS ** -p, ESTILO_AJUSTE, color=po.COR_IDEAL, label=fr'${A:.3f}\,N^{{-{p:.2f}}}$')
    for cor, kf in zip(po.CORES, po.KAPS_FIXOS):
        j = int(np.argmin(abs(K - kf)))
        po._plot(ax, NS, 1 - d['F_grade'][:, j], ESTILO_CZ, color=cor, label=po._rot_k(K[j]))
        po._plot(ax, NS, d['inf_chi0'][:, j], ESTILO_CHI0, color=cor)
    coinc = np.empty((0, 3)) if TOL_COINC is None else pontos_coincidencia(d)
    if len(coinc):
        e = dict(ESTILO_COINC)
        linha, = ax.loglog(coinc[:, 1], coinc[:, 2], e.pop('fmt'), **e)
    ax.set_xlabel(po.XLABEL_N)
    ax.set_ylabel(r'Infidelidade ($1-\bar F$)')      # sem "max": em chi = 0 sigma nao e otimizado
    if MOSTRAR_LEGENDA:
        alcas, _ = ax.get_legend_handles_labels()
        alcas += [Line2D([], [], color='black', ls='-', lw=1, label=r'$\chi\to\infty$ (CZ)'),
                  Line2D([], [], color='black', ls='--', lw=1, label=r'$\chi=0$ (identidade)')]
        leg = ax.legend(handles=alcas, **LEGENDA)
        if len(coinc):                               # legenda propria, dentro do grafico
            ax.add_artist(leg)
            ax.legend([linha], [fr'CZ e $\chi=0$ coincidem ({100 * TOL_COINC:g}%)'], fontsize=8, loc='upper right')
    return fig


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(DADOS):
        sys.exit(f"{DADOS} nao existe: rode antes calcular_rapido_N50.py")
    d = dict(np.load(DADOS))
    plt = po._plt()
    po.NBAR = 0.0
    for nome, figura in (('rapido_N50', figura_cz), ('rapido_N50_chi0', figura_chi0)):
        po.REGIME = nome                             # nome do arquivo de saida
        fig = figura(plt, d)
        fig.tight_layout()
        po._salvar(fig, 1)
        plt.close(fig)


if __name__ == '__main__':
    main()
