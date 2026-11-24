"""Regime lento: omega_b << gamma (omega_b = 0.01 gamma).
Infidelidade x N (fig. I1) com o modelo de matriz_S_N_sitios_osciladores.pdf (2N osciladores
identicos e independentes, atomos identicos, fidelidade de BC Eqs. N23-N25).
No regime lento o calculo usa o limite estatico omega_b -> 0 do mesmo modelo (2N osciladores
independentes congelados: Delta = 2 g x por atomo, x ~ N(0, 2 nbar + 1)); a soma em quanta
com omega_b = 0.01 gamma exigiria ~N kappa/(4 omega_b^2) ~ 10^3 quanta por foton. O valor
nominal so entra no diagnostico de validade (omega_b << sigma_otimo).

Uso:
    python calcular_lento.py --procs 8
    python calcular_lento.py --nbar 1 --sem-validar
Saida: data/inf_N_lento_nbar{NBAR}.npz  ->  python plotar_lento.py
Parametros comuns (kappa, N, numericos): nucleo_omegab.py.
"""
import nucleo_omegab as nucleo

OMEGA_B = 0.01          # omega_b / gamma deste regime
nucleo.configurar('lento', wb_nominal=OMEGA_B, wb_modelo=0.0)

if __name__ == '__main__':
    nucleo.main("Infidelidade x N, regime lento (omega_b << gamma).")
