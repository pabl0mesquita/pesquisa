"""Plota a fig. I1 (infidelidade x N) do regime lento: le data/inf_N_lento_nbar{NBAR}.npz
(gerado por calcular_lento.py). Estilo: secao ESTILO de plotar_omegab.py.

Uso:
    python plotar_lento.py
    python plotar_lento.py --nbar 1 --show
"""
import plotar_omegab

if __name__ == '__main__':
    plotar_omegab.main('lento')
