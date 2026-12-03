"""Regime lento (omega_b << gamma, limite estatico) SEM nao linearidade, chi = 0: infidelidade em relacao
a IDENTIDADE.

Com chi = 0 nao ha porta: os fotons so atravessam a cadeia e toda a infidelidade vem do oscilador.
Serve de comparacao para a CZ (chi -> inf) de data/inf_N_lento_nbar0.npz.

Referencia: identidade logica com o mesmo pacote de saida ideal da CZ, t0^N(w) xi(w) (cadeia sem
oscilador, ressonancia em 0). Logo kappa = 0 da infidelidade zero.

sigma: NAO e otimizado aqui (com chi = 0 o otimo seria sigma -> inf, onde o foton nao interage).
Usa o sigma otimo da CZ, sig_grade[N, kappa], lido do .npz de chi -> inf.

Osciladores congelados: cada atomo tem uma dessintonia estatica independente, Delta = (gamma/2) sqrt(kappa) u,
u ~ N(0, 1). Com chi = 0 o termo conectado some e, para cada amostra,
    A = <xi| t0^{*N} prod_j f(w, Delta_a^(j)) |xi>,   B idem com Delta_b,   mu11 = A B,
    F = [1 + |A|^2 + |B|^2 + |A B|^2 + |(1 + A)(1 + B)|^2] / 20.
A fidelidade e a media de F sobre as MESMAS M amostras de Sobol usadas na CZ (mesmos M e SEED).

Uso (a partir desta pasta; precisa de data/inf_N_lento_nbar0.npz):
    python calcular_lento_chi0.py
Saida: data/inf_N_lento_chi0_nbar0.npz  ->  python plotar_lento_chi0.py
"""
import os
import sys
import numpy as np
import nucleo_omegab as nucleo

ENTRADA = os.path.join(nucleo.PASTA, 'inf_N_lento_nbar0.npz')        # chi -> inf (sigma otimo)
SAIDA = os.path.join(nucleo.PASTA, 'inf_N_lento_chi0_nbar0.npz')     # chi = 0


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


def main():
    if not os.path.exists(ENTRADA):
        sys.exit(f"{ENTRADA} nao existe: rode a partir da pasta lento/, com os dados de chi -> inf")
    d = dict(np.load(ENTRADA))
    if float(d['WB']) != 0:
        sys.exit("esperava o limite estatico (WB = 0) no .npz do regime lento")
    # mesmos parametros e mesmas amostras do calculo com chi -> inf
    nucleo.NBAR = float(d['NBAR'])
    nucleo.M, nucleo.SEED = int(d['M']), int(d['SEED'])
    nucleo.configurar('lento_chi0', wb_nominal=float(d['WB_NOMINAL']), wb_modelo=0.0)
    NS, KAPS, sig = d['NS'], d['KAPS'], d['sig_grade']

    inf = np.empty((len(NS), len(KAPS)))
    for i, N in enumerate(NS):
        ua, ub = nucleo.amostras(int(N))
        for j, k in enumerate(KAPS):
            inf[i, j] = infidelidade_chi0(int(N), sig[i, j], float(k), ua, ub)

    erro0 = np.max(abs(inf[:, KAPS == 0]))
    print(f"validacao: kappa = 0 -> max |1 - F| = {erro0:.1e} (esperado 0)")
    if erro0 > 1e-10:
        sys.exit("validacao falhou: com chi = 0 e kappa = 0 a operacao deveria ser a identidade")
    # kappa pequeno e sigma << gamma: fases aleatorias 4 Delta/gamma por atomo -> 1 - F = (8/5) N kappa
    j = int(np.argmin(np.where(KAPS > 0, KAPS, np.inf)))
    print(f"conferencia: N={NS[-1]}, kappa={KAPS[j]:g}: (1-F)/(8 N kappa/5) = "
          f"{inf[-1, j] / (1.6 * NS[-1] * KAPS[j]):.3f} (esperado ~1)")

    np.savez(SAIDA, NS=NS, KAPS=KAPS, sig_grade=sig, inf_grade=inf, F_grade=1 - inf, CHI=0.0,
             **{c: d[c] for c in ('WB_NOMINAL', 'WB', 'NBAR', 'M', 'SEED', 'gam')})
    print(f"salvo: {SAIDA}")


if __name__ == '__main__':
    main()
