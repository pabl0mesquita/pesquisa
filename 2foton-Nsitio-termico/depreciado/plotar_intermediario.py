"""Plota a fig. I1 (infidelidade x N) do regime intermediario: le data/inf_N_intermediario_nbar{NBAR}.npz
(gerado por calcular_intermediario.py). Estilo: secao ESTILO de plotar_omegab.py.

Uso:
    python plotar_intermediario.py
    python plotar_intermediario.py --nbar 1 --show
"""
import plotar_omegab

if __name__ == '__main__':
    plotar_omegab.main('intermediario')
