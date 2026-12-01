"""Plota a fig. I1 do regime rapido com omega_c = Delta + 0.1 x (-4 g^2/omega_b): le
data/inf_N_rapido_wc01_nbar{NBAR}.npz (gerado por calcular_rapido_wc01.py).

Uso:
    python plotar_rapido_wc01.py
"""
import plotar_omegab

DELTA = 0.0
OMEGA0 = 0.0
FATOR_C = 0.1
FREQUENCIAS = (fr'$\Delta={DELTA:g}$, $\omega_c=\Delta-{FATOR_C:g}\times4g^2/\omega_b$, '
               r'$\Delta_{\rm ref}=\Delta-4g^2/\omega_b$')

if __name__ == '__main__':
    plotar_omegab.main('rapido_wc01', frequencias=FREQUENCIAS, delta=DELTA, omega0=OMEGA0, fator_c=FATOR_C)
