"""Calculo de F x sigma da porta CZ de Brod-Combes (contrapropagante, chi -> inf) com um oscilador
termico em cada atomo, acoplamento g (1 - A_z) b^dag b, REGIME RAPIDO. Salva
./data/F_sigma_rapido.npz (diretorio corrente) para plotar_rapido.py.
Expressoes em ../nucleo_bb.py e explicadas em ../expressoes_bb.ipynb.

Parametros: omega_b = 10 gamma, g = 0.03 gamma, k_B T = 20 hbar gamma (nbar = 1.54),
Delta = 0, Delta_ref = 0.084 gamma (calculado: Im tbar(Delta_ref) = 0), pacote centrado em Delta_ref.
Com b^dag b, omega_b so entra por nbar (PDF, Sec. 6): rapido e lento usam as mesmas formulas.

Calcula:
    F     F(sigma) termica para cada N (quase-Monte Carlo + variaveis de controle), com erro
    F_BC  F(sigma) sem oscilador (nbar = 0, Delta_ref = Delta): Brod-Combes, referencia

Uso:
    python calcular_rapido.py --procs 4
    python calcular_rapido.py --completar  # so os pontos que faltam (ou cuja grade L mudou)
    python calcular_rapido.py --forcar     # recalcula tudo
"""
import os
import sys
import time
import argparse
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from nucleo_bb import F_termica_qmc, F_fock, Delta_ref, nbar_de, gam  # noqa: E402

PASTA = 'data'                     # relativa ao diretorio corrente
ARQUIVO = 'F_sigma_rapido.npz'

# =====================================================================
#  Parametros
# =====================================================================
WB = 10.0                          # omega_b / gamma
G = 0.03                           # g / gamma
KT = 20.0                          # k_B T / (hbar gamma)
DELTA = 0.0                        # Delta / gamma
CHI = np.inf                       # Kerr (BC: chi -> inf)
NS = [1, 2, 5, 10]
SIGS = np.logspace(-2, 0, 31)      # sigma / gamma (eixo de BC Fig. 3a)
M = 512                            # amostras de Fock por ponto (quase-Monte Carlo)
R = 8                              # embaralhamentos independentes (barra de erro)
L_MIN = 48                         # pontos minimos da grade de frequencias
DX_N = 0.8                         # passo maximo da grade: dx = 12 sigma / L <= DX_N / N (a fase de t^N
                                   # varia N vezes mais rapido; com L fixo = 48, N = 10 falha em sigma > 0.4)


def L_de(N, s):
    """Pontos da grade para (N, sigma): converge a ~1e-5 (ver expressoes_bb.ipynb, verificacao d)."""
    return max(L_MIN, int(np.ceil(12 * s * N / DX_N)))

NBAR = nbar_de(WB, KT)
DREF = Delta_ref(DELTA, G, NBAR)


def _job(a):
    N, s, termico = a
    L = L_de(N, s)
    if termico:
        return F_termica_qmc(N, s, DELTA, G, NBAR, DREF, DREF, M=M, R=R, L=L, chi=CHI)
    return F_fock([0] * N, [0] * N, s, DELTA, G, DELTA, DELTA, L=L, chi=CHI), 0.0


# =====================================================================
#  Progresso
# =====================================================================
T_INICIO = time.time()


def _hms(t):
    t = int(round(t))
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def _custo(a):
    N, s, termico = a
    return (M if termico else 1) * (N + 2) * (L_de(N, s) / L_MIN) ** 3


def _barra(pool, fn, jobs, desc, larg=30):
    """Roda os jobs mostrando barra de progresso, tempo decorrido e restante (ponderado pelo custo)."""
    out = []; t0 = time.time()
    pesos = [_custo(j) for j in jobs]; total = sum(pesos); feito = 0
    for i, r in enumerate(pool.imap(fn, jobs, chunksize=1)):
        out.append(r)
        feito += pesos[i]; fr = feito / total
        el = time.time() - t0; rest = el * (1 - fr) / fr
        cheio = int(larg * fr)
        print(f"\r{desc} [{'#' * cheio}{'-' * (larg - cheio)}] {100 * fr:5.1f}%  {i + 1}/{len(jobs)}  "
              f"decorrido {_hms(el)}  faltam ~{_hms(rest)}", end='', flush=True)
    print(f"\n{desc}: concluido em {_hms(time.time() - t0)}")
    return out


# =====================================================================
#  Calculo
# =====================================================================
def _anteriores(caminho):
    """Pontos ja calculados com os mesmos parametros e a mesma grade L (para nao refazer)."""
    if caminho is None or not os.path.exists(caminho):
        return {}
    d = np.load(caminho)
    mesmos = (list(d['NS']) == NS and np.allclose(d['SIGS'], SIGS) and int(d['M']) == M
              and int(d['R']) == R and float(d['g']) == G and float(d['kT']) == KT and float(d['wb']) == WB)
    if not mesmos:
        return {}
    LS = d['LS'] if 'LS' in d else np.full((len(NS), len(SIGS)), int(d['L']))
    out = {}
    for i, N in enumerate(NS):
        for k, s in enumerate(SIGS):
            if LS[i, k] == L_de(N, s):
                out[(N, s, True)] = (d['F'][i, k], d['erro'][i, k])
                out[(N, s, False)] = (d['F_BC'][i, k], 0.0)
    return out


def calcular(procs, caminho):
    print(f"nbar = {NBAR:.4f}, Delta_ref = {DREF:.5f} gamma")
    out = _anteriores(caminho)
    # os jobs mais caros (N e L grandes) primeiro, para equilibrar os processos
    jobs = [(N, s, t) for t in (True, False) for N in NS for s in SIGS if (N, s, t) not in out]
    jobs.sort(key=_custo, reverse=True)
    print(f"{len(out)} pontos reaproveitados de {caminho}; {len(jobs)} a calcular")
    if jobs:
        with Pool(procs) as p:
            out.update(zip(jobs, _barra(p, _job, jobs, 'F(sigma)')))
    F = np.array([[out[(N, s, True)][0] for s in SIGS] for N in NS])
    E = np.array([[out[(N, s, True)][1] for s in SIGS] for N in NS])
    FBC = np.array([[out[(N, s, False)][0] for s in SIGS] for N in NS])
    LS = np.array([[L_de(N, s) for s in SIGS] for N in NS])
    return dict(F=F, erro=E, F_BC=FBC, NS=np.array(NS), SIGS=SIGS, wb=WB, g=G, kT=KT, nbar=NBAR,
                Delta=DELTA, Dref=DREF, chi=CHI, M=M, R=R, L=L_MIN, LS=LS, DX_N=DX_N, gam=gam)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Calculo: F x sigma, CZ com osciladores b^dag b, regime rapido.")
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--forcar', action='store_true', help="recalcula tudo, mesmo se o .npz ja existir")
    ap.add_argument('--completar', action='store_true',
                    help="calcula so os pontos que faltam ou cuja grade L mudou (reaproveita o .npz)")
    A = ap.parse_args()
    caminho = os.path.join(os.getcwd(), PASTA, ARQUIVO)
    if os.path.exists(caminho) and not (A.forcar or A.completar):
        print(f"{caminho} ja existe; use --completar (so o que falta) ou --forcar (tudo).")
        sys.exit(0)
    dados = calcular(A.procs, None if A.forcar else caminho)
    os.makedirs(PASTA, exist_ok=True)
    np.savez(caminho, **dados)
    for i, N in enumerate(NS):
        j = np.argmax(dados['F'][i])
        print(f"N={N:2d}: F_max = {dados['F'][i, j]:.4f} +- {dados['erro'][i, j]:.4f} em sigma = {SIGS[j]:.3f}"
              f"   (sem oscilador: {dados['F_BC'][i].max():.4f})")
    print(f"salvo: {caminho}")
    print(f"ok -- tempo total {_hms(time.time() - T_INICIO)}")
