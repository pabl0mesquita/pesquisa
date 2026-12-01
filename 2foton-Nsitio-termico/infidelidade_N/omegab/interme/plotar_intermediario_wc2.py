"""Plota a fig. I1 do regime intermediario com omega_c = Delta + 2.0 x (-4 g^2/omega_b): le
data/inf_N_intermediario_wc2_nbar{NBAR}.npz (gerado por calcular_intermediario_wc2.py).

Uso:
    python plotar_intermediario_wc2.py
"""
import plotar_omegab

FATOR_C = 2.0
FREQUENCIAS = (r'$\Delta=4g^2/\omega_b$, '
               fr'$\omega_c=\Delta-{FATOR_C:g}\times4g^2/\omega_b$, $\Delta_{{\rm ref}}=\Delta-4g^2/\omega_b=0$')

if __name__ == '__main__':
    plotar_omegab.main('intermediario_wc2', frequencias=FREQUENCIAS, fator_c=FATOR_C)
