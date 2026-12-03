"""Regime rapido (omega_b = 10 gamma) SEM nao linearidade, chi = 0: infidelidade em relacao a IDENTIDADE.

Com chi = 0 nao ha porta: os fotons so atravessam a cadeia e toda a infidelidade vem do oscilador.
Serve de comparacao para a CZ (chi -> inf) de data/inf_N_rapido_nbar0.npz.

Referencia: identidade logica com o mesmo pacote de saida ideal da CZ, t0^N(w) xi(w) (cadeia sem
oscilador, ressonancia omega_id). Nao e o pacote de entrada xi: a fase e o atraso da cadeia nao
contam como erro. Logo kappa = 0 da infidelidade zero.

sigma: NAO e otimizado aqui (com chi = 0 o otimo seria sigma -> inf, onde o foton nao interage).
Usa o sigma otimo da CZ, sig_grade[N, kappa], lido do .npz de chi -> inf.

Com chi = 0 o termo conectado (N20) some e as amplitudes logicas fatoram:
    mu = <xi| t0^{*N} t_00^N |xi>  (igual para a e b, osciladores no vacuo),   mu11 = mu^2,
    F = [1 + 2|mu|^2 + |mu|^4 + |1 + 2 mu + mu^2|^2] / 20        (na CZ, lambda = -mu11 - conectado)
So nbar = 0 e so m = n. Com os osciladores no vacuo, m != n significa que ao menos um foton perdeu
energia >= omega_b; como |t_mn| <= 1, a probabilidade de ele cair no modo ideal e da ordem de
[int xi(w - omega_b) xi(w) dw]^2 = exp(-omega_b^2/(4 sigma^2)), desprezivel para omega_b >> sigma
(conferido contra TOL_INEL em cada ponto).

Uso (a partir desta pasta; precisa de data/inf_N_rapido_nbar0.npz):
    python calcular_rapido_chi0.py
Saida: data/inf_N_rapido_chi0_nbar0.npz  ->  python plotar_rapido_chi0.py
"""
import os
import sys
import numpy as np
import nucleo_omegab as nucleo

ENTRADA = os.path.join(nucleo.PASTA, 'inf_N_rapido_nbar0.npz')        # chi -> inf (sigma otimo)
SAIDA = os.path.join(nucleo.PASTA, 'inf_N_rapido_chi0_nbar0.npz')     # chi = 0
TOL_INEL = 1e-12        # maximo aceito para a sobreposicao dos estados m != n com o modo ideal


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


def main():
    if not os.path.exists(ENTRADA):
        sys.exit(f"{ENTRADA} nao existe: rode a partir da pasta rapido/, com os dados de chi -> inf")
    d = dict(np.load(ENTRADA))
    if float(d['NBAR']) != 0:
        sys.exit("so implementado para nbar = 0")
    # mesmos parametros do calculo com chi -> inf
    nucleo.NBAR = 0.0
    nucleo.configurar('rapido_chi0', wb_nominal=float(d['WB_NOMINAL']), wb_modelo=float(d['WB']),
                      calibrar_polaron=bool(d['CALIBRAR_POLARON']), delta=float(d['DELTA']),
                      omega0=float(d['OMEGA0']), fator_c=float(d['FATOR_C']))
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
