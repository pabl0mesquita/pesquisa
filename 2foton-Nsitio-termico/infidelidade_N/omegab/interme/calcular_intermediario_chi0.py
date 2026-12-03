"""Regime intermediario (omega_b = gamma) SEM nao linearidade, chi = 0: infidelidade em relacao a IDENTIDADE.

Com chi = 0 nao ha porta: os fotons so atravessam a cadeia e toda a infidelidade vem do oscilador.
Serve de comparacao para a CZ (chi -> inf) de data/inf_N_intermediario_nbar0.npz.

Referencia: identidade logica com o mesmo pacote de saida ideal da CZ, t0^N(w) xi(w) (cadeia sem
oscilador, ressonancia omega_id). Logo kappa = 0 da infidelidade zero.

sigma: NAO e otimizado aqui (com chi = 0 o otimo seria sigma -> inf, onde o foton nao interage).
Usa o sigma otimo da CZ, sig_grade[N, kappa], lido do .npz de chi -> inf.

Com chi = 0 o termo conectado (N20) some e mu11 = A B. Osciladores no vacuo (nbar = 0) e a mesma
truncagem da CZ, no maximo 1 quantum trocado. Diferente do regime rapido, aqui omega_b nao e >> sigma
para N pequeno e os termos m != n entram:
    m = n:                A_0 = B_0 = <xi| t0^{*N} t_00^N |xi>
    1 quantum no atomo p: A_p = int dw xi(w-wb) t0*(w-wb)^N t_00(w)^p t_10(w) t_00(w-wb)^(N-1-p) xi(w),
                          p = 0..N-1 (N5, N17); no foton b sao os mesmos valores, em ordem inversa
    20 F = 1 + 2|A_0|^2 + |A_0|^4 + |1 + A_0|^4 + 2 sum_p |A_p|^2 (1 + |A_0|^2 + |1 + A_0|^2)

Uso (a partir desta pasta; precisa de data/inf_N_intermediario_nbar0.npz):
    python calcular_intermediario_chi0.py
Saida: data/inf_N_intermediario_chi0_nbar0.npz  ->  python plotar_intermediario_chi0.py
"""
import os
import sys
import numpy as np
import nucleo_omegab as nucleo

ENTRADA = os.path.join(nucleo.PASTA, 'inf_N_intermediario_nbar0.npz')        # chi -> inf (sigma otimo)
SAIDA = os.path.join(nucleo.PASTA, 'inf_N_intermediario_chi0_nbar0.npz')     # chi = 0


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


def main():
    if not os.path.exists(ENTRADA):
        sys.exit(f"{ENTRADA} nao existe: rode a partir da pasta interme/, com os dados de chi -> inf")
    d = dict(np.load(ENTRADA))
    if float(d['NBAR']) != 0:
        sys.exit("so implementado para nbar = 0")
    # mesmos parametros do calculo com chi -> inf
    nucleo.NBAR = 0.0
    nucleo.configurar('intermediario_chi0', wb_nominal=float(d['WB_NOMINAL']), wb_modelo=float(d['WB']),
                      calibrar_polaron=bool(d['CALIBRAR_POLARON']), delta=float(d['DELTA']),
                      omega0=float(d['OMEGA0']), fator_c=float(d['FATOR_C']))
    validar_direto()
    NS, KAPS, sig = d['NS'], d['KAPS'], d['sig_grade']

    inf = np.array([[infidelidade_chi0(int(N), sig[i, j], float(k)) for j, k in enumerate(KAPS)]
                    for i, N in enumerate(NS)])

    erro0 = np.max(abs(inf[:, KAPS == 0]))
    print(f"validacao: kappa = 0 -> max |1 - F| = {erro0:.1e} (esperado 0)")
    if erro0 > 1e-10:
        sys.exit("validacao falhou: com chi = 0 e kappa = 0 a operacao deveria ser a identidade")

    np.savez(SAIDA, NS=NS, KAPS=KAPS, sig_grade=sig, inf_grade=inf, F_grade=1 - inf, CHI=0.0,
             **{c: d[c] for c in ('WB_NOMINAL', 'WB', 'NBAR', 'CALIBRAR_POLARON', 'DELTA', 'OMEGA0',
                                  'FATOR_C', 'gam')})
    print(f"salvo: {SAIDA}")


if __name__ == '__main__':
    main()
