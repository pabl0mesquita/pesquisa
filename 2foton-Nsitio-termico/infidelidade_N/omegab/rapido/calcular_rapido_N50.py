"""Regime rapido (omega_b = 10 gamma) com N ate 50: infidelidade x N da CZ (chi -> inf) e da identidade (chi = 0).

Nao refaz N <= 30: le data/inf_N_rapido_nbar0.npz, calcula so os N de NS_NOVOS (mesmos kappa, mesma
otimizacao de sigma) e junta tudo em um arquivo novo. Os dados originais nao sao alterados.

So m = n nos N novos (inelastico=False): os 2N estados com um quantum trocado tem sobreposicao
desprezivel com o modo ideal (omega_b >> sigma) e sao quase todo o custo. A etapa [1] confere isso
contra todos os pontos salvos, que foram calculados com os termos m != n.

chi = 0: mesma formula de calcular_rapido_chi0.py (referencia t0^N xi, sigma otimo da CZ), para todos os N.

Etapas:
    [1] conferencia: recalcula F em pontos ja salvos, no sigma salvo, e compara
    [2] CZ nos N novos (a parte demorada; fica em data/parcial_grade_rapido_N50_nbar0.npz e e
        reaproveitada se o script for rodado de novo)
    [3] chi = 0 em todos os N

Uso:
    python calcular_rapido_N50.py --procs 8
Saida: data/inf_N_rapido_N50_nbar0.npz  ->  python plotar_rapido_N50.py
"""
import os
import sys
import argparse
import numpy as np
import nucleo_omegab as nucleo

NS_NOVOS = np.array([35, 40, 45, 50, 55, 60, 65, 70, 75,80,85,90,95,100, 110, 120, 130, 140,150,160,170,180,190,200,220,240,260,280,300,320,340,360,380,400,500,550,600,650,700,750,800,850,900,950,1000])        # N acrescentados aos ja calculados
ENTRADA = os.path.join(nucleo.PASTA, 'inf_N_rapido_nbar0.npz')
SAIDA = os.path.join(nucleo.PASTA, 'inf_N_rapido_N50_nbar0.npz')
TOL_CONF = 1e-8         # diferenca maxima aceita em F na conferencia com os dados salvos
TOL_INEL = 1e-12        # maximo aceito para a sobreposicao dos estados m != n com o modo ideal

OMEGA_B = 10.0          # omega_b / gamma deste regime
nucleo.configurar('rapido_N50', wb_nominal=OMEGA_B, wb_modelo=OMEGA_B, inelastico=False,
                  calibrar_polaron=False, delta=0.0, omega0=0.0)


# =====================================================================
#  chi = 0 (identidade)
# =====================================================================
def mu_um_foton(N, sig, kap):
    """mu = int dw xi^2(w) conj(t0(w))^N t_00(w)^N, osciladores no vacuo."""
    W, DM = nucleo.tabela_fc(kap)
    wc = nucleo.omega_c(kap)
    w, h = nucleo.grade(sig, N)
    w = w + wc                                                   # grade centrada no pacote
    ds = np.arange(-DM, DM + 1)
    Gam = nucleo.gam / 2 + 1j * (nucleo.delta0(kap) + ds[:, None] * nucleo.WB - w[None, :])
    t = 1 - nucleo.gam * np.sum(W[0][:, None] / Gam, axis=0)     # t_00 (N2)
    t0 = nucleo.f(w, nucleo.omega_id(kap))                       # atomo sem oscilador
    return np.sum(nucleo.xi(w - wc, sig) ** 2 * (np.conj(t0) * t) ** N) * h


def infidelidade_chi0(N, sig, kap):
    """1 - F em relacao a identidade, chi = 0."""
    if np.exp(-(nucleo.WB / sig) ** 2 / 4) > TOL_INEL:
        sys.exit(f"N={N}, sigma={sig:g}: termos m != n nao sao despreziveis (omega_b nao e >> sigma)")
    mu = mu_um_foton(N, sig, kap)
    mu11 = mu ** 2
    F = (1 + 2 * abs(mu) ** 2 + abs(mu11) ** 2 + abs(1 + 2 * mu + mu11) ** 2) / 20
    return 1 - F


def grade_chi0(NS, KAPS, sig):
    """1 - F com chi = 0 para todos os (N, kappa), no sigma otimo da CZ."""
    return np.array([[infidelidade_chi0(int(N), sig[i, j], float(k)) for j, k in enumerate(KAPS)]
                     for i, N in enumerate(NS)])


# =====================================================================
#  CZ (chi -> inf)
# =====================================================================
def conferir(d):
    """Recalcula F da CZ em pontos ja salvos, no sigma salvo, com a configuracao deste script."""
    pontos = [(i, j) for i in range(len(d['NS'])) for j in range(len(d['KAPS']))]      # todos (elastico: rapido)
    erro = max(abs(nucleo.F_media(int(d['NS'][i]), d['sig_grade'][i, j], float(d['KAPS'][j])) - d['F_grade'][i, j])
               for i, j in pontos)
    print(f"[1] conferencia com os dados salvos ({len(pontos)} ponto(s)): max |dF| = {erro:.1e}")
    if erro > TOL_CONF:
        sys.exit("conferencia falhou: este script nao reproduz os dados salvos, nao da para juntar os N novos")


def juntar(d, novo):
    """Dados salvos + N novos, em ordem de N."""
    NS = np.concatenate([d['NS'], novo['NS']])
    ordem = np.argsort(NS)
    out = dict(d)
    for c in ('NS', 'sig_grade', 'F_grade', 'sig0', 'F0'):
        out[c] = np.concatenate([d[c], novo[c]])[ordem]
    out['REGIME'] = nucleo.REGIME
    return out


def main():
    ap = argparse.ArgumentParser(description="Infidelidade x N ate N = 50, regime rapido (omega_b = 10 gamma).")
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(ENTRADA):
        sys.exit(f"{ENTRADA} nao existe nesta pasta")
    d = dict(np.load(ENTRADA))
    if float(d['NBAR']) != 0:
        sys.exit("so implementado para nbar = 0")
    if np.intersect1d(d['NS'], NS_NOVOS).size:
        sys.exit("NS_NOVOS repete valores de N ja calculados")
    if not np.array_equal(d['KAPS'], nucleo.KAPS):
        sys.exit("os kappa salvos diferem dos de nucleo_omegab.py")

    conferir(d)
    print(f"[2] CZ (chi -> inf), N novos = {NS_NOVOS.tolist()}")
    nucleo.NS = NS_NOVOS
    r = juntar(d, nucleo.calcular(a.procs))
    nucleo.NS = r['NS']
    nucleo.diagnostico(r['sig_grade'])

    print("[3] chi = 0 (identidade)")
    inf = grade_chi0(r['NS'], r['KAPS'], r['sig_grade'])
    erro0 = np.max(abs(inf[:, r['KAPS'] == 0]))
    print(f"    kappa = 0 -> max |1 - F| = {erro0:.1e} (esperado 0)")
    if erro0 > 1e-10:
        sys.exit("validacao falhou: com chi = 0 e kappa = 0 a operacao deveria ser a identidade")

    np.savez(SAIDA, **r, inf_chi0=inf)
    print(f"salvo: {os.path.abspath(SAIDA)}")


if __name__ == '__main__':
    main()
