"""Fig. I1 do regime intermediario com e sem nao linearidade, para cada kappa (mesma cor):
    linha cheia       chi -> inf, infidelidade em relacao a CZ          data/inf_N_intermediario_nbar0.npz
    linha tracejada   chi = 0, infidelidade em relacao a identidade     data/inf_N_intermediario_chi0_nbar0.npz
Em preto, a CZ sem oscilador (kappa = 0) e o ajuste A N^-p. Com chi = 0 e kappa = 0 a infidelidade
e zero e nao aparece no eixo log. O estilo geral vem de plotar_omegab.py.

Uso (a partir desta pasta, depois de calcular_intermediario_chi0.py):
    python plotar_intermediario_chi0.py
Saida: novo_figI1_inf_N_kappa_fixo_intermediario_chi0_nbar0.png
"""
import os
import sys
import numpy as np
import plotar_omegab as po

DADOS_CZ = os.path.join(po.PASTA_DADOS, 'inf_N_intermediario_nbar0.npz')
DADOS_CHI0 = os.path.join(po.PASTA_DADOS, 'inf_N_intermediario_chi0_nbar0.npz')

# =====================================================================
#  ESTILO (edite aqui)
# =====================================================================
MOSTRAR_LEGENDA = True
FIGSIZE = (5.4, 4.6)
ESTILO_CZ = dict(po.ESTILO_CURVA)                                  # chi -> inf
ESTILO_CHI0 = dict(po.ESTILO_CURVA, fmt='o--')                     # chi = 0
ESTILO_AJUSTE = dict(po.ESTILO_AJUSTE, fmt=':')                    # pontilhado: tracejado e chi = 0
LEGENDA = dict(fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4)   # acima do grafico


def carregar():
    for arq, script in ((DADOS_CZ, 'o calculo com chi -> inf'), (DADOS_CHI0, 'calcular_intermediario_chi0.py')):
        if not os.path.exists(arq):
            sys.exit(f"{arq} nao existe: rode antes {script}")
    cz, c0 = dict(np.load(DADOS_CZ)), dict(np.load(DADOS_CHI0))
    if not all(np.array_equal(cz[k], c0[k]) for k in ('NS', 'KAPS', 'sig_grade')):
        sys.exit("os dados de chi = 0 nao correspondem aos de chi -> inf: rode calcular_intermediario_chi0.py de novo")
    return cz, c0


def figura(plt, cz, c0):
    from matplotlib.lines import Line2D
    NS, K = cz['NS'], cz['KAPS']
    fig, ax = plt.subplots(figsize=FIGSIZE)
    A, p = po.ajuste(NS, 1 - cz['F0'], po.FAIXA_AJUSTE)
    po._plot(ax, NS, 1 - cz['F0'], po.ESTILO_IDEAL, color=po.COR_IDEAL, label=r'$\kappa=0$')
    if po.MOSTRAR_AJUSTE:
        po._plot(ax, NS, A * NS ** -p, ESTILO_AJUSTE, color=po.COR_IDEAL, label=fr'${A:.3f}\,N^{{-{p:.2f}}}$')
    for cor, kf in zip(po.CORES, po.KAPS_FIXOS):
        j = int(np.argmin(abs(K - kf)))
        po._plot(ax, NS, 1 - cz['F_grade'][:, j], ESTILO_CZ, color=cor, label=po._rot_k(K[j]))
        po._plot(ax, NS, c0['inf_grade'][:, j], ESTILO_CHI0, color=cor)
    ax.set_xlabel(po.XLABEL_N)
    ax.set_ylabel(r'Infidelidade ($1-\bar F$)')      # sem "max": em chi = 0 sigma nao e otimizado
    if MOSTRAR_LEGENDA:
        alcas, _ = ax.get_legend_handles_labels()
        alcas += [Line2D([], [], color='gray', ls='-', lw=1, label=r'$\chi\to\infty$ (CZ)'),
                  Line2D([], [], color='gray', ls='--', lw=1, label=r'$\chi=0$ (identidade)')]
        ax.legend(handles=alcas, **LEGENDA)
    return fig


def main():
    cz, c0 = carregar()
    plt = po._plt()
    po.REGIME, po.NBAR = 'intermediario_chi0', 0.0          # nome do arquivo de saida
    fig = figura(plt, cz, c0)
    fig.tight_layout()
    po._salvar(fig, 1)
    plt.close(fig)


if __name__ == '__main__':
    main()
