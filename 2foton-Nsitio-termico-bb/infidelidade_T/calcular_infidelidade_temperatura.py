"""Infidelidade da CZ de Brod-Combes (fotons contrapropagantes, chi -> inf) em funcao da
TEMPERATURA (via nbar), para N = 1, 3, 5 sitios, comparando os dois modelos de banho com o MESMO g:

    'bb'   acoplamento de numero g (1 - A_z) b^dag b, um oscilador em cada atomo (2N osciladores):
           Delta_k^(c) = Delta + 2 g n_c^(k),  n_c^(k) ~ Bose-Einstein(nbar)  (independentes).
           b^dag b comuta com H: omega_b so entra por nbar, nao ha regimes (lento = rapido).
    'lin'  acoplamento linear, REGIME LENTO (../../2foton-Nsitio-termico/lento): um oscilador por
           sitio, que desloca igualmente os atomos a e b do sitio:
           Delta_k = Delta + 2 g x_k,  x_k ~ N(0, 2 nbar + 1),  kappa = (4 g/gamma)^2 (2 nbar + 1).

Previsoes: T -> 0  bb tende ao ideal (Fock 0, sem deslocamento), lin tem piso de ponto zero
                   (variancia (2g)^2 em vez de 0);
           T alto  variancia bb ~ (2g)^2 nbar^2 (geometrica, cauda longa), lin ~ (2g)^2 2 nbar.

Referencia (foton ideal de saida): cadeia sem oscilador na linha Delta_ref onde a amplitude media
de 1 foton tbar = <t> e real (fase pi), pacote centrado em Delta_ref.
    bb:  Delta_ref(g, nbar) > Delta (deslocamento medio 2 g nbar), achado numericamente;
    lin: Delta_ref = Delta (distribuicao simetrica: tbar(Delta) e real).

Numerica: F_lote de ../infidelidade_n/calcular_infidelidade_N.py (convolucoes por FFT, validado
contra a forca bruta de ../nucleo_bb.py; Da e Db gerais, entao serve aos dois modelos).
Media termica por quase-Monte Carlo (Sobol embaralhado, M configuracoes reaproveitadas entre os
sigma de um mesmo (modelo, N, g, nbar), R blocos para a barra de erro) com variaveis de controle
de media exata:
    bb:  funcoes de A e B independentes (nucleo_bb._controles), momentos por soma de Bose;
    lin: A = B; X = (Re A, Im A, |A|^2, Re A^2, Im A^2), momentos por Gauss-Hermite:
         <A> = int |xi|^2 r^* tbar^N,  <|A|^2> = (q a) K^N (q a)^*,  <A^2> = (q a) K2^N (q a),
         K(v,v') = <t(v) t^*(v')>,  K2(v,v') = <t(v) t(v')>.
sigma otimizado em cada ponto (grade log grossa + Brent em log10 sigma).

Etapas:
    [1/3] validacoes
    [2/3] grade (modelo, N, g, nbar) e ideal g = 0 por N
    [3/3] salva ./data/infidelidade_temperatura.npz (diretorio corrente)
          para plotar_infidelidade_temperatura_plotar.py

Uso:
    python calcular_infidelidade_temperatura.py --procs 8
    python calcular_infidelidade_temperatura.py --sem-validar
O progresso da etapa 2 e salvo em data/parcial_temperatura.npz a cada ponto; rodar de novo
reaproveita o que ja foi feito (desde que M, R e SEED sejam os mesmos).
"""
import os
import sys
import time
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import qmc, norm

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..'))
sys.path.insert(0, os.path.join(AQUI, '..', 'infidelidade_n'))
import nucleo_bb as nb                      # noqa: E402
import calcular_infidelidade_N as ci        # noqa: E402  (F_lote, grade, sigma_chute, otimizar ideal)

PASTA = 'data'                              # relativa ao diretorio corrente
ARQUIVO = 'infidelidade_temperatura.npz'
PARCIAL = 'parcial_temperatura.npz'
LINEAR_LENTO = os.path.join(AQUI, '..', '..', '2foton-Nsitio-termico', 'lento')
LINEAR_DADOS = os.path.join(AQUI, '..', '..', '2foton-Nsitio-termico', 'infidelidade_N', 'data',
                            'infidelidade_N.npz')

# =====================================================================
#  Parametros fisicos e das varreduras
# =====================================================================
gam = nb.gam
DELTA = 0.0
WB = 10.0                                   # omega_b / gamma: so converte nbar <-> k_B T (eixo superior)
NBARS = np.logspace(-2, 2, 17)              # ocupacao termica (k_B T / hbar omega_b ~ 0.22 ... 100.5)
NS = np.array([1, 3, 5])                    # numeros de sitios
GS = np.array([0.003, 0.03])                # g / gamma (mesmo g nos dois modelos)
MODELOS = ('bb', 'lin')
M = 256                                     # configuracoes por media (potencia de 2)
R = 8                                       # embaralhamentos independentes (barra de erro)
SEED = 7
CONTROLE = True                             # variaveis de controle

# =====================================================================
#  Parametros numericos
# =====================================================================
N_GROSSA = 17                               # pontos da grade grossa em sigma
SIG_FAIXA = (1 / 20, 4)                     # grade grossa: [s0/20, 4 s0], s0 = otimo ideal de BC
XATOL = 1e-4                                # tolerancia do refino em log10(sigma)
N_GH = 101                                  # nos de Gauss-Hermite (modelo lin)
CAUDA_BB = 40                               # soma de Bose ate n = CAUDA_BB (nbar + 1): cauda ~ e^-40
N_VARRE_REF = 801                           # pontos da varredura de Delta_ref (bb)


def kappa_lin(g, nbar):
    """kappa do modelo linear lento: (4 g / gamma)^2 (2 nbar + 1)."""
    return 16 * g ** 2 * (2 * nbar + 1) / gam ** 2


def kappa_ef_bb(g, nbar):
    """kappa efetivo do modelo b^dag b: mesma variancia da dessintonia, 16 g^2 nbar (nbar + 1)."""
    return 16 * g ** 2 * nbar * (nbar + 1) / gam ** 2


def kT_de_nbar(nbar, wb=WB):
    """k_B T / (hbar gamma) a partir de nbar = 1/(e^{hbar omega_b / k_B T} - 1)."""
    return wb / np.log1p(1 / np.asarray(nbar, float))


# =====================================================================
#  Distribuicao da dessintonia de UM atomo (para as medias exatas)
# =====================================================================
def distribuicao(modelo, g, nbar):
    """(D, p): valores da dessintonia de um atomo e seus pesos (soma 1)."""
    if modelo == 'bb':
        nmax = int(np.ceil(CAUDA_BB * (nbar + 1)))
        n = np.arange(nmax + 1)
        p = nb.p_bose(n, nbar)
        return DELTA + 2 * g * n, p / p.sum()
    x, w = np.polynomial.hermite_e.hermegauss(N_GH)       # peso e^{-x^2/2}
    return DELTA + 2 * g * np.sqrt(2 * nbar + 1) * x, w / w.sum()


def delta_ref(modelo, g, nbar):
    """Linha de referencia: Im tbar(Delta_ref) = 0 com Re tbar < 0 (fase pi).

    lin: Delta por simetria. bb: varre v, acha as trocas de sinal de Im tbar com Re tbar < 0,
    refina com Brent e fica com a de Re tbar mais negativo (fallback: minimo de Re tbar).
    Em nbar = 1.54, g = 0.03 coincide com nucleo_bb.Delta_ref (validacao)."""
    if modelo == 'lin' or g == 0 or nbar == 0:
        return DELTA
    D, p = distribuicao('bb', g, nbar)
    tbar = lambda v: np.sum(p * nb.t(v, D))
    hi = D[min(np.searchsorted(np.cumsum(p), 0.999), len(D) - 1)] + 0.5
    v = np.linspace(DELTA - 0.5, hi, N_VARRE_REF)
    tb = np.concatenate([nb.t(v[i:i + 100, None], D[None, :]) @ p for i in range(0, len(v), 100)])
    im, re = tb.imag, tb.real
    raizes = []
    for k in np.flatnonzero(np.sign(im[:-1]) * np.sign(im[1:]) < 0):
        if re[k] < 0 and re[k + 1] < 0:
            r = brentq(lambda y: tbar(y).imag, v[k], v[k + 1], xtol=1e-12)
            raizes.append((tbar(r).real, r))
    if raizes:
        return min(raizes)[1]
    return v[int(np.argmin(re))]


# =====================================================================
#  Amostras (quase-Monte Carlo)
# =====================================================================
def amostras(modelo, N, nbar):
    """(NA, NB, rep): variaveis padronizadas por atomo, (M, N) cada.
    bb: numeros de Fock n (2N osciladores independentes). lin: z ~ N(0,1), NB = NA (um oscilador
    por sitio)."""
    NA, NB, rep = [], [], []
    d = 2 * N if modelo == 'bb' else N
    for r in range(R):
        u = qmc.Sobol(d=d, scramble=True, seed=SEED + r).random(M // R)
        if modelo == 'bb':
            n = nb.n_de_u(u, nbar)
            NA.append(n[:, :N]); NB.append(n[:, N:])
        else:
            z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
            NA.append(z); NB.append(z)
        rep += [r] * (M // R)
    return np.vstack(NA), np.vstack(NB), np.array(rep)


def escala(modelo, g, nbar):
    """Dessintonia = Delta + escala * (variavel padronizada)."""
    return 2 * g if modelo == 'bb' else 2 * g * np.sqrt(2 * nbar + 1)


# =====================================================================
#  Medias exatas (variaveis de controle)
# =====================================================================
def momentos(N, sig, D, p, Dref):
    """<A>, <|A|^2>, <A^2> exatos na mesma grade de ci.F_lote (sitios independentes, mesma
    distribuicao (D, p) em todos os atomos)."""
    w, h = ci.grade(sig, N, Dref)
    q = nb.xi(w, Dref, sig) ** 2 * h
    a = np.conj(nb.t(w, Dref)) ** N                       # r^*
    qa = q * a
    T = nb.t(w[None, :], D[:, None])                      # (nD, n)
    Tp = T * p[:, None]
    tbar = p @ T
    K = Tp.T @ np.conj(T)                                 # <t(v) t^*(v')>
    K2 = Tp.T @ T                                         # <t(v) t(v')>
    mA = np.sum(qa * tbar ** N)
    mA2 = np.real(qa @ K ** N @ np.conj(qa))
    mAA = qa @ K2 ** N @ qa
    return mA, mA2, mAA


def _controles_lin(A):
    AA = A * A
    return np.stack([A.real, A.imag, abs(A) ** 2, AA.real, AA.imag], axis=-1)


# =====================================================================
#  F termica e otimizacao em sigma
# =====================================================================
def F_media(modelo, N, sig, g, nbar, Dref, Z, dist, erro=False):
    """F termica (QMC + variaveis de controle) para um sigma; Z = amostras(...), dist = distribuicao(...)."""
    NA, NB, rep = Z
    s = escala(modelo, g, nbar)
    F, A, B = ci.F_lote(DELTA + s * NA, DELTA + s * NB, sig, Dref)
    if CONTROLE:
        mA, mA2, mAA = momentos(N, sig, *dist, Dref)
        if modelo == 'bb':
            X, mX = nb._controles(A, B), nb._controles_exatos(mA, mA2)
        else:
            X = _controles_lin(A)
            mX = np.array([mA.real, mA.imag, mA2, mAA.real, mAA.imag])
        Xc = X - X.mean(axis=0)
        beta = np.linalg.lstsq(Xc, F - F.mean(), rcond=None)[0]
        F = F - (X - mX) @ beta
    if not erro:
        return float(F.mean())
    med = np.array([F[rep == r].mean() for r in range(R)])
    return float(med.mean()), float(med.std(ddof=1) / np.sqrt(R))


def otimizar(modelo, N, g, nbar):
    """(sigma_max, F_max, erro, borda, Delta_ref)."""
    Dref = delta_ref(modelo, g, nbar)
    Z = amostras(modelo, N, nbar)
    dist = distribuicao(modelo, g, nbar)
    f = lambda s, e=False: F_media(modelo, N, s, g, nbar, Dref, Z, dist, e)
    s0 = ci.sigma_chute(N)
    sig = np.logspace(np.log10(s0 * SIG_FAIXA[0]), np.log10(s0 * SIG_FAIXA[1]), N_GROSSA)
    F = np.array([f(s) for s in sig])
    k = int(np.argmax(F))
    borda = k in (0, len(sig) - 1)
    lo, hi = np.log10(sig[max(k - 1, 0)]), np.log10(sig[min(k + 1, len(sig) - 1)])
    r = minimize_scalar(lambda y: -f(10 ** y), bounds=(lo, hi), method='bounded',
                        options={'xatol': XATOL})
    Fm, e = f(10 ** r.x, True)
    return 10 ** r.x, Fm, e, float(borda), Dref


# =====================================================================
#  Progresso e tempo
# =====================================================================
T_INICIO = time.time()


def _hms(t_):
    t_ = int(round(max(t_, 0)))
    return f"{t_ // 3600:d}:{t_ % 3600 // 60:02d}:{t_ % 60:02d}"


def _custo(job):
    modelo, N = job[0], job[1]
    return N * np.log(N + 1) * (1 if modelo == 'ideal' else M)


def _rodar(job):
    modelo, N, g, nbar = job
    if modelo == 'ideal':
        s, F, e, b = ci.otimizar(N, 0.0)
        return job, (s, F, e, float(b), DELTA)
    return job, otimizar(modelo, N, g, nbar)


# =====================================================================
#  Validacoes
# =====================================================================
def validar():
    print("[1/3] validacoes")
    t0 = time.time(); ok = True
    rng = np.random.default_rng(3)

    # (a) Delta_ref nova x nucleo_bb.Delta_ref
    nbar0 = nb.nbar_de(10.0, 20.0)
    a, b = delta_ref('bb', 0.03, nbar0), nb.Delta_ref(DELTA, 0.03, nbar0)
    bom = abs(a - b) < 1e-8; ok &= bom
    print(f"  [{'OK ' if bom else 'FALHOU'}] Delta_ref bb (g=0.03, nbar={nbar0:.2f}): {a:.8f} x {b:.8f}")

    # (b) F_lote com Da = Db x forca bruta do modelo linear (../../2foton-Nsitio-termico/lento)
    sys.path.insert(0, LINEAR_LENTO)
    import dois_fotons as df
    for N, sig in [(1, 0.3), (3, 0.15), (5, 0.1)]:
        D = DELTA + 0.1 * rng.normal(size=N)
        Fb = df.F_de_mus(df.mus(list(D), list(D), sig, Dref=DELTA, wc=DELTA,
                                L=max(64, int(np.ceil(12 * sig * N / 0.4)))))
        Fr = ci.F_lote(D[None], D[None], sig, DELTA)[0][0]
        bom = abs(Fb - Fr) < 1e-4; ok &= bom
        print(f"  [{'OK ' if bom else 'FALHOU'}] lin: FFT x forca bruta (N={N}, sigma={sig}): "
              f"{Fr:.6f} x {Fb:.6f}  (|dF|={abs(Fb - Fr):.1e})")

    # (c) bb, N = 1: QMC + controle x soma exata
    g = 0.03
    for nbar in (0.1, nbar0):
        Dref = delta_ref('bb', g, nbar)
        for sig in (0.1, 0.3):
            ex = nb.F_termica_exata(1, sig, DELTA, g, nbar, Dref, Dref, nmax=40, L=64)[0]
            q, e = F_media('bb', 1, sig, g, nbar, Dref, amostras('bb', 1, nbar),
                           distribuicao('bb', g, nbar), erro=True)
            bom = abs(ex - q) < 2e-4; ok &= bom
            print(f"  [{'OK ' if bom else 'FALHOU'}] bb QMC x soma exata (N=1, nbar={nbar:.2f}, sigma={sig}): "
                  f"{q:.6f} +- {e:.1e} x {ex:.6f}  (|dF|={abs(ex - q):.1e})")

    # (d) lin, N = 1: QMC + controle x Gauss-Hermite (media 1D exata)
    for nbar in (0.1, 10.0):
        D, p = distribuicao('lin', g, nbar)
        for sig in (0.1, 0.3):
            ex = float(np.sum(p * ci.F_lote(D[:, None], D[:, None], sig, DELTA)[0]))
            q, e = F_media('lin', 1, sig, g, nbar, DELTA, amostras('lin', 1, nbar), (D, p), erro=True)
            bom = abs(ex - q) < 2e-4; ok &= bom
            print(f"  [{'OK ' if bom else 'FALHOU'}] lin QMC x Gauss-Hermite (N=1, nbar={nbar:g}, sigma={sig}): "
                  f"{q:.6f} +- {e:.1e} x {ex:.6f}  (|dF|={abs(ex - q):.1e})")

    # (e) info: lin x dados salvos de ../../2foton-Nsitio-termico/infidelidade_N (kappa = 1e-2, N = 5)
    if os.path.exists(LINEAR_DADOS):
        d = np.load(LINEAR_DADOS)
        k = np.flatnonzero(np.isclose(d['KAPS'], 1e-2)); i = np.flatnonzero(d['NS'] == 5)
        if len(k) and len(i):
            nbar = 1.0; gk = np.sqrt(1e-2 / (16 * (2 * nbar + 1)))
            _, F, e, _, _ = otimizar('lin', 5, gk, nbar)
            print(f"  [info] lin N=5, kappa=1e-2: F_max = {F:.5f} +- {e:.1e}  "
                  f"(salvo em 2foton-Nsitio-termico: {float(d['F_grade'][i[0], k[0]]):.5f})")
    print(f"  {'todas as validacoes passaram' if ok else 'HA VALIDACOES FALHANDO'} ({_hms(time.time() - t0)})")
    return ok


# =====================================================================
#  Calculo
# =====================================================================
def calcular(procs):
    jobs_todos = [('ideal', int(N), 0.0, 0.0) for N in NS]
    jobs_todos += [(m, int(N), float(g), float(n)) for m in MODELOS for N in NS for g in GS for n in NBARS]
    caminho = os.path.join(PASTA, PARCIAL)
    feito = {}
    if os.path.exists(caminho):
        r = np.load(caminho, allow_pickle=False)
        if int(r['M']) == M and int(r['R']) == R and int(r['SEED']) == SEED:
            nomes = list(r['nomes'])
            feito = {(nomes[int(l[0])], int(l[1]), float(l[2]), float(l[3])): tuple(l[4:])
                     for l in r['linhas']}
            print(f"[2/3] {len(feito)} pontos reaproveitados de {caminho}")
    nomes = ['ideal'] + list(MODELOS)
    jobs = [j for j in jobs_todos if j not in feito]
    jobs.sort(key=_custo, reverse=True)
    pesos = [_custo(j) for j in jobs]; total = float(sum(pesos)) or 1.0; fz = 0.0
    os.makedirs(PASTA, exist_ok=True)
    t0 = time.time()
    with Pool(procs) as p:
        for c, (job, res) in enumerate(p.imap_unordered(_rodar, jobs, chunksize=1), 1):
            feito[job] = res
            np.savez(caminho, M=M, R=R, SEED=SEED, nomes=np.array(nomes),
                     linhas=np.array([[nomes.index(j[0]), *j[1:], *v] for j, v in feito.items()], float))
            fz += _custo(job); fr = fz / total; el = time.time() - t0
            print(f"\r[2/3] grade [{'#' * int(30 * fr)}{'-' * (30 - int(30 * fr))}] {100 * fr:5.1f}%  "
                  f"{c}/{len(jobs)}  decorrido {_hms(el)}  faltam ~{_hms(el * (1 - fr) / fr)}  "
                  f"(total {_hms(time.time() - T_INICIO)})", end='', flush=True)
    if jobs:
        print(f"\n[2/3] grade: concluida em {_hms(time.time() - t0)}")

    forma = (len(MODELOS), len(NS), len(GS), len(NBARS))
    res = np.array([feito[(m, int(N), float(g), float(n))] for m in MODELOS for N in NS
                    for g in GS for n in NBARS], float).reshape(*forma, 5)
    ideal = np.array([feito[('ideal', int(N), 0.0, 0.0)] for N in NS], float)
    nbd = int(res[..., 3].sum() + ideal[:, 3].sum())
    if nbd:
        print(f"  AVISO: {nbd} otimizacoes terminaram na borda da grade em sigma")
    G, NB_ = np.meshgrid(GS, NBARS, indexing='ij')
    return dict(MODELOS=np.array(MODELOS), NS=NS, GS=GS, NBARS=NBARS, KT=kT_de_nbar(NBARS), WB=WB,
                sig=res[..., 0], F=res[..., 1], erro=res[..., 2], borda=res[..., 3], DREF=res[..., 4],
                sig0=ideal[:, 0], F0=ideal[:, 1], erro0=ideal[:, 2],
                KAPPA_LIN=kappa_lin(G, NB_), KAPPA_EF_BB=kappa_ef_bb(G, NB_),
                DELTA=DELTA, M=M, R=R, SEED=SEED, gam=gam)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Infidelidade x temperatura: b^dag b x linear lento.")
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--sem-validar', action='store_true', help="pula as validacoes")
    A = ap.parse_args()
    print(f"modelos = {MODELOS}; N = {NS.tolist()}; g = {GS.tolist()}\n"
          f"nbar = {np.round(NBARS, 4).tolist()}\n"
          f"(k_BT/hbar gamma com omega_b = {WB:g} gamma: {np.round(kT_de_nbar(NBARS), 3).tolist()}); M = {M}")
    if not A.sem_validar:
        validar()
    else:
        print("[1/3] validacoes: puladas")
    dados = calcular(A.procs)
    caminho = os.path.join(os.getcwd(), PASTA, ARQUIVO)
    np.savez(caminho, **dados)
    print(f"[3/3] salvo: {caminho}")
    print(f"ok -- tempo total {_hms(time.time() - T_INICIO)}")
