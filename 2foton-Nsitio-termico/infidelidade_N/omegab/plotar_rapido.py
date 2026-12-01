"""Plota a fig. I1 (infidelidade x N) do regime rapido: le data/inf_N_rapido_nbar{NBAR}.npz
(gerado por calcular_rapido.py). Estilo: secao ESTILO de plotar_omegab.py.

Uso:
    python plotar_rapido.py
    python plotar_rapido.py --nbar 1 --show
"""
import plotar_omegab

# =====================================================================
#  Frequencias do calculo (iguais as de calcular_rapido.py) -- vao para o titulo
# =====================================================================
DELTA = 0.0      # Delta: linha nua dos atomos
OMEGA0 = 0.0     # dessintonia do pacote em relacao a Delta - 4 g^2/omega_b
#   omega_c  = Delta - 4 g^2/omega_b + OMEGA0   centro do pacote de entrada
#   omega_id = Delta - 4 g^2/omega_b            ressonancia de t0 no pacote ideal (r = t0^N)
w0 = '' if OMEGA0 == 0 else f'{OMEGA0:+g}'
FREQUENCIAS = (fr'$\Delta={DELTA:g}$, $\omega_c=\Delta-4g^2/\omega_b{w0}$, '
               r'$\Delta_{\rm ref}=\Delta-4g^2/\omega_b$')

if __name__ == '__main__':
    plotar_omegab.main('rapido', frequencias=FREQUENCIAS, delta=DELTA, omega0=OMEGA0)
