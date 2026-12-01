"""Plota a fig. I1 do regime rapido com omega_c = Delta + 2.0 x (-4 g^2/omega_b): le
data/inf_N_rapido_wc2_nbar{NBAR}.npz (gerado por calcular_rapido_wc2.py).

Uso:
    python plotar_rapido_wc2.py
"""
import plotar_omegab

DELTA = 0.0
OMEGA0 = 0.0
FATOR_C = 2.0
FREQUENCIAS = (fr'$\Delta={DELTA:g}$, $\omega_c=\Delta-{FATOR_C:g}\times4g^2/\omega_b$, '
               r'$\Delta_{\rm ref}=\Delta-4g^2/\omega_b$')

if __name__ == '__main__':
    plotar_omegab.main('rapido_wc2', frequencias=FREQUENCIAS, delta=DELTA, omega0=OMEGA0, fator_c=FATOR_C)
