"""Regime rapido (omega_b = 10 gamma) com o pacote de entrada dessintonizado da linha de fonon zero:
    omega_c  = Delta + 0.1 x (-4 g^2/omega_b)       centro do pacote de entrada
    omega_id = Delta - 4 g^2/omega_b               ideal inalterado (mesmo de calcular_rapido.py)
Todo o resto igual a calcular_rapido.py.

Uso:
    python calcular_rapido_wc01.py --procs 8
Saida: data/inf_N_rapido_wc01_nbar{NBAR}.npz  ->  python plotar_rapido_wc01.py
"""
import nucleo_omegab as nucleo

OMEGA_B = 10.0          # omega_b / gamma deste regime
DELTA = 0.0             # Delta: linha nua dos atomos
OMEGA0 = 0.0
FATOR_C = 0.1           # omega_c = Delta - FATOR_C * 4 g^2/omega_b + OMEGA0
nucleo.configurar('rapido_wc01', wb_nominal=OMEGA_B, wb_modelo=OMEGA_B,
                  calibrar_polaron=False, delta=DELTA, omega0=OMEGA0, fator_c=FATOR_C)

if __name__ == '__main__':
    nucleo.main("Infidelidade x N, regime rapido, omega_c = Delta - 0.1 x 4g^2/omega_b.")
