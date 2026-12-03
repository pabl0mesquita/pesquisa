"""Regime intermediario (omega_b = gamma) com N ate 50: infidelidade x N da CZ (chi -> inf) e da identidade (chi = 0).

Nao refaz N <= 30: le data/inf_N_intermediario_nbar0.npz, calcula so os N de NS_NOVOS (mesmos kappa, mesma
otimizacao de sigma) e junta tudo em um arquivo novo. Os dados originais nao sao alterados.

Mantem os estados com um quantum trocado (m != n), que contam para N pequeno; por isso o custo
cresce como N^2.

chi = 0: mesma formula de calcular_intermediario_chi0.py (referencia t0^N xi, sigma otimo da CZ), para todos os N.

Etapas:
    [1] conferencia: recalcula F em pontos ja salvos, no sigma salvo, e compara
    [2] CZ nos N novos (a parte demorada; fica em data/parcial_grade_intermediario_N50_nbar0.npz e e
        reaproveitada se o script for rodado de novo)
    [3] chi = 0 em todos os N

Uso:
    python calcular_intermediario_N50.py --procs 8
Saida: data/inf_N_intermediario_N50_nbar0.npz  ->  python plotar_intermediario_N50.py
"""
import os
import sys
import argparse
import numpy as np
import nucleo_omegab as nucleo

NS_NOVOS = np.array([35, 40, 45, 50])        # N acrescentados aos ja calculados
ENTRADA = os.path.join(nucleo.PASTA, 'inf_N_intermediario_nbar0.npz')
SAIDA = os.path.join(nucleo.PASTA, 'inf_N_intermediario_N50_nbar0.npz')
TOL_CONF = 1e-8         # diferenca maxima aceita em F na conferencia com os dados salvos

OMEGA_B = 1.0           # omega_b / gamma deste regime
nucleo.configurar('intermediario_N50', wb_nominal=OMEGA_B, wb_modelo=OMEGA_B)


# =====================================================================
#  chi = 0 (identidade)
# =====================================================================
def amplitudes_um_foton(N, sig, kap):
    """A_0 (elastica) e A_p, p = 0..N-1 (um quantum deixado no p-esimo atomo atravessado)."""
    wb, gam = nucleo.WB, nucleo.gam
    _, DM = nucleo.tabela_fc(kap, 1)
    Fs = nucleo.tabela_fc_sinal(kap, DM + 1)
    wc = nucleo.omega_c(kap)
    w, h = nucleo.grade(sig, N)
    w = w + wc                                                   # grade centrada no pacote
    ks = np.arange(len(Fs))[:, None]

    def t(m, x):                                                 # t_m0(x), Eq. N2
        Gam = gam / 2 + 1j * (nucleo.delta0(kap) + ks * wb - x[None, :])
        return (m == 0) - gam * np.sum((Fs[:, m] * Fs[:, 0])[:, None] / Gam, axis=0)

    def ideal(x):                                                # conj(t0^N(x)) xi(x)
        return np.conj(nucleo.f(x, nucleo.omega_id(kap))) ** N * nucleo.xi(x - wc, sig)

    x = nucleo.xi(w - wc, sig)
    t00, t00d, t10 = t(0, w), t(0, w - wb), t(1, w)
    A0 = np.sum(ideal(w) * t00 ** N * x) * h
    base = ideal(w - wb) * t10 * x
    Ap = np.array([np.sum(base * t00 ** p * t00d ** (N - 1 - p)) * h for p in range(N)])
    return A0, Ap


def infidelidade_chi0(N, sig, kap):
    """1 - F em relacao a identidade, chi = 0."""
    A0, Ap = amplitudes_um_foton(N, sig, kap)
    a2, s2 = abs(A0) ** 2, abs(1 + A0) ** 2
    elastico = 1 + 2 * a2 + a2 ** 2 + s2 ** 2
    inelastico = 2 * np.sum(abs(Ap) ** 2) * (1 + a2 + s2)
    return 1 - (elastico + inelastico) / 20


def validar_direto(kap=1e-2, tol=1e-6):
    """Compara com a soma literal em m (N17, N18, N23) de nucleo._amplitudes_direto com chi = 0."""
    for N, sig in [(1, 0.35), (2, 0.35), (3, 0.14)]:
        z = np.zeros(N, int)
        soma = 0.0
        for ma, mb in zip(*nucleo.estados_finais(z, z, sig)):
            A, B, m11 = nucleo._amplitudes_direto(z, z, ma, mb, sig, kap, chi=0.0, L=41)
            m00 = float(not ma.any() and not mb.any())
            m10, m01 = A * (not mb.any()), B * (not ma.any())
            soma += m00 + abs(m10) ** 2 + abs(m01) ** 2 + abs(m11) ** 2 + abs(m00 + m10 + m01 + m11) ** 2
        direto, fat = 1 - soma / 20, infidelidade_chi0(N, sig, kap)
        print(f"validacao: N={N}, sigma={sig:g}, kappa={kap:g}: 1-F = {fat:.6e} x direto {direto:.6e}")
        if abs(direto - fat) > tol:
            sys.exit("validacao falhou: formula fatorada difere da soma direta")


def grade_chi0(NS, KAPS, sig):
    """1 - F com chi = 0 para todos os (N, kappa), no sigma otimo da CZ."""
    return np.array([[infidelidade_chi0(int(N), sig[i, j], float(k)) for j, k in enumerate(KAPS)]
                     for i, N in enumerate(NS)])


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
    ap = argparse.ArgumentParser(description="Infidelidade x N ate N = 50, regime intermediario (omega_b = gamma).")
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
    validar_direto()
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
