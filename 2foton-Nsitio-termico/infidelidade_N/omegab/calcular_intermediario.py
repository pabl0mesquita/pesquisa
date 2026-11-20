"""Regime intermediário: omega_b ~ gamma (omega_b = 1 gamma).
Infidelidade x N (fig. I1) com o modelo de matriz_S_N_sitios_osciladores.pdf (2N osciladores
identicos e independentes, atomos identicos, fidelidade de BC Eqs. N23-N25).
Soma em m da Eq. (N24) truncada em 1 quantum (e pares com sum D = 0 se n > 0).

Uso:
    python calcular_intermediario.py --procs 8
    python calcular_intermediario.py --nbar 1 --sem-validar
Saida: data/inf_N_intermediario_nbar{NBAR}.npz  ->  python plotar_intermediario.py
Parametros comuns (kappa, N, numericos): nucleo_omegab.py.
"""
import nucleo_omegab as nucleo

OMEGA_B = 1.0          # omega_b / gamma deste regime
nucleo.configurar('intermediario', wb_nominal=OMEGA_B, wb_modelo=OMEGA_B)

if __name__ == '__main__':
    nucleo.main("Infidelidade x N, regime intermediario (omega_b ~ gamma).")
