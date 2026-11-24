"""Regime intermediario (omega_b = 1 gamma) com o pacote de entrada dessintonizado da linha de fonon zero:
    Delta    = 4 g^2/omega_b                       (calibracao de calcular_intermediario.py)
    omega_c  = Delta + 0.1 x (-4 g^2/omega_b)       centro do pacote de entrada
    omega_id = Delta - 4 g^2/omega_b = 0           ideal inalterado (mesmo de calcular_intermediario.py)
Todo o resto igual a calcular_intermediario.py.

Uso:
    python calcular_intermediario_wc01.py --procs 8
Saida: data/inf_N_intermediario_wc01_nbar{NBAR}.npz  ->  python plotar_intermediario_wc01.py
"""
import nucleo_omegab as nucleo

OMEGA_B = 1.0           # omega_b / gamma deste regime
FATOR_C = 0.1           # omega_c = Delta - FATOR_C * 4 g^2/omega_b
nucleo.configurar('intermediario_wc01', wb_nominal=OMEGA_B, wb_modelo=OMEGA_B, fator_c=FATOR_C)

if __name__ == '__main__':
    nucleo.main("Infidelidade x N, regime intermediario, omega_c = Delta - 0.1 x 4g^2/omega_b.")
