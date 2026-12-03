"""Regime lento (omega_b << gamma, limite estatico) com N ate 50: infidelidade x N da CZ (chi -> inf) e da identidade (chi = 0).

Nao refaz N <= 30: le data/inf_N_lento_nbar0.npz, calcula so os N de NS_NOVOS (mesmos kappa, mesma
otimizacao de sigma) e junta tudo em um arquivo novo. Os dados originais nao sao alterados.

Limite estatico omega_b -> 0, media sobre M amostras de Sobol. O limite exige omega_b << sigma_otimo, e
sigma_otimo cai com N: a etapa [2] mostra omega_b/sigma_otimo para o omega_b nominal.

chi = 0: mesma formula de calcular_lento_chi0.py (referencia t0^N xi, sigma otimo da CZ), para todos os N.

Etapas:
    [1] conferencia: recalcula F em pontos ja salvos, no sigma salvo, e compara
    [2] CZ nos N novos (a parte demorada; fica em data/parcial_grade_lento_N50_nbar0.npz e e
        reaproveitada se o script for rodado de novo)
    [3] chi = 0 em todos os N

Uso:
    python calcular_lento_N50.py --procs 8
Saida: data/inf_N_lento_N50_nbar0.npz  ->  python plotar_lento_N50.py
"""
import os
import sys
import argparse
import numpy as np
import nucleo_omegab as nucleo

NS_NOVOS = np.array([35, 40, 45, 50, 55, 60, 65, 70, 75,80,85,90,95,100]) 
ENTRADA = os.path.join(nucleo.PASTA, 'inf_N_lento_nbar0.npz')
SAIDA = os.path.join(nucleo.PASTA, 'inf_N_lento_N50_nbar0.npz')
TOL_CONF = 1e-8         # diferenca maxima aceita em F na conferencia com os dados salvos

OMEGA_B = 0.01          # omega_b / gamma deste regime (so no diagnostico; o calculo usa omega_b -> 0)
nucleo.configurar('lento_N50', wb_nominal=OMEGA_B, wb_modelo=0.0)


# =====================================================================
#  chi = 0 (identidade)
# =====================================================================
def infidelidade_chi0(N, sig, kap, ua, ub):
    """1 - F em relacao a identidade, chi = 0, media sobre as amostras ua, ub (M, N)."""
    w, h = nucleo.grade(sig, N)
    peso = nucleo.xi(w, sig) ** 2 * np.conj(nucleo.f(w, 0.0)) ** N * h

    def amplitude(u):                                            # (M,)
        Delta = (nucleo.gam / 2) * np.sqrt(kap) * u
        return np.prod(nucleo.f(w[None, None, :], Delta[:, :, None]), axis=1) @ peso

    A, B = amplitude(ua), amplitude(ub)
    F = (1 + abs(A) ** 2 + abs(B) ** 2 + abs(A * B) ** 2 + abs((1 + A) * (1 + B)) ** 2) / 20
    return float(np.mean(1 - F))


def grade_chi0(NS, KAPS, sig):
    """1 - F com chi = 0 para todos os (N, kappa), no sigma otimo e nas amostras da CZ."""
    inf = np.empty((len(NS), len(KAPS)))
    for i, N in enumerate(NS):
        ua, ub = nucleo.amostras(int(N))
        for j, k in enumerate(KAPS):
            inf[i, j] = infidelidade_chi0(int(N), sig[i, j], float(k), ua, ub)
    return inf


# =====================================================================
#  CZ (chi -> inf)
# =====================================================================
def conferir(d):
    """Recalcula F da CZ em pontos ja salvos, no sigma salvo, com a configuracao deste script."""
    pontos = [(int(np.where(d['NS'] == 10)[0][0]), len(d['KAPS']) - 1)]      # N = 10, maior kappa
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
    ap = argparse.ArgumentParser(description="Infidelidade x N ate N = 50, regime lento (omega_b << gamma, limite estatico).")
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
