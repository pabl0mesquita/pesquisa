"""Infidelidade da CZ de Brod-Combes (fotons contrapropagantes, chi -> inf) em funcao do numero
de sitios N, com um oscilador termico em cada atomo e acoplamento de NUMERO g (1 - A_z) b^dag b
(PDF ../matriz_S_N_sitios_acoplamento_numero.pdf; expressoes em ../nucleo_bb.py e
../expressoes_bb.ipynb). Analogo de 2foton-Nsitio-termico/infidelidade_N (acoplamento linear,
regime lento). Salva ./data/infidelidade_N.npz (diretorio corrente) para plotar_infidelidade_N.py.

Modelo: com os osciladores no estado de Fock n, cada atomo c = a, b do sitio k tem a dessintonia
    Delta_k^(c) = Delta + 2 g n_c^(k),   n_c^(k) ~ Bose-Einstein(nbar), 2N osciladores independentes,
e F = sum_n p(n) F_n (N25'), F_n de (N23'). Referencia: cadeia sem oscilador na linha
Delta_ref (Im tbar = 0), pacote centrado em Delta_ref.

Comparacao com o caso linear lento (kappa = (4g/gamma)^2 (2 nbar + 1), Delta_j gaussiano):
a variancia da dessintonia aqui e (2g)^2 nbar (nbar + 1) = (gamma/2)^2 kappa_ef, isto e,
    kappa_ef = 16 g^2 nbar (nbar + 1) / gamma^2.
As curvas usam nbar = 1.54 (omega_b = 10 gamma, k_B T = 20 hbar gamma) e g escolhido para
kappa_ef = 1e-5, ..., 1e-2 (os kappa da fig. I1 original), mais g = 0.03 gamma.

Calculo rapido do termo conectado (fatoracao em convolucoes, como no original, agora com
dessintonias diferentes nos atomos a e b de cada sitio):
    K_j(E) = (gamma^2/2) (gamma + i(D_j^a + D_j^b - E))                 (chi -> inf)
    o1 = xi r^* prod_{k>j} t^(ka) / Gamma^(ja),   o2 = xi r^* prod_{k<j} t^(kb) / Gamma^(jb)   (saidas)
    i1 = xi prod_{k<j} t^(ka) / Gamma^(ja),       i2 = xi prod_{k>j} t^(kb) / Gamma^(jb)       (entradas)
    sum_j I_j = -(1/pi) sum_j int dE K_j(E) (o1 * o2)(E) (i1 * i2)(E)
Custo O(N n log n) por configuracao, em vez de O(N L^3).

Media termica: quase-Monte Carlo (Sobol embaralhado, M configuracoes de Fock, as mesmas para todo
sigma de um dado N, de modo que F(sigma) e suave e pode ser otimizada) com variaveis de controle:
funcoes de A e B com media exata (N27')-(N28') (ver ../nucleo_bb.py, F_termica_qmc).

Etapas:
    [1/3] validacoes (forca bruta de ../nucleo_bb.py, soma exata em N = 1, ideal de BC)
    [2/3] grade (N, g): sigma_max e F_max                    -> plot I1
    [3/3] salva

Uso:
    python calcular_infidelidade_N.py --procs 8
    python calcular_infidelidade_N.py --sem-validar
A etapa 2 e salva em data/parcial_grade.npz por (N, g) concluido; se o calculo for
interrompido, rodar de novo reaproveita o que ja foi feito.
"""
import os
import sys
import time
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.fft import fft, ifft, next_fast_len
from scipy.optimize import minimize_scalar
from scipy.stats import qmc

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, '..'))
import nucleo_bb as nb  # noqa: E402

PASTA = 'data'                       # relativa ao diretorio corrente
ARQUIVO = 'infidelidade_N.npz'

# =====================================================================
#  Parametros fisicos e das varreduras
# =====================================================================
gam = nb.gam
DELTA = 0.0
WB, KT = 10.0, 20.0                                   # regime rapido: nbar = 1.54
NBAR = nb.nbar_de(WB, KT)
NS = np.array(list(range(1, 21)) + [25, 30])          # numeros de sitios
KAPS_EF = np.array([1e-5, 1e-4, 1e-3, 1e-2])          # kappa_ef das curvas (como na fig. I1 original)
G_EXTRA = [0.03]                                      # g extras (gamma)
GS = np.concatenate([[0.0], np.sqrt(KAPS_EF / (16 * NBAR * (NBAR + 1))), G_EXTRA])   # g = 0: ideal
M = 256                                               # configuracoes de Fock por media (potencia de 2)
R = 8                                                 # embaralhamentos independentes (barra de erro)
SEED = 7

# =====================================================================
#  Parametros numericos
# =====================================================================
K_SIG = 9.0          # meia-janela de frequencias em unidades de sigma
PTS = 12             # pontos por menor escala, min(sigma, gamma/(2N))
N_MIN = 401          # minimo de pontos na grade 1D
N_MAX = 20001        # teto
N_GROSSA = 13        # pontos da grade grossa em sigma antes do refino (Brent)
XATOL = 1e-4         # tolerancia do refino em log10(sigma)
LOTE = 16            # configuracoes por vez em F_lote (memoria)


def kappa_ef(g, nbar=NBAR):
    return 16 * g ** 2 * nbar * (nbar + 1) / gam ** 2


# =====================================================================
#  Fisica
# =====================================================================
Gam, t = nb.Gam, nb.t


def grade(sig, N, wc):
    half = K_SIG * sig
    esc = min(sig, gam / (2 * N))
    n = int(2 * half / (esc / PTS)) + 1
    n = min(max(n, N_MIN), N_MAX) | 1
    x = np.linspace(-half, half, n)
    return wc + x, x[1] - x[0]


def F_lote(Da, Db, sig, Dref):
    """(F_n, A_n, B_n) para cada configuracao. Da, Db: (C, N) dessintonias dos atomos a e b."""
    Da = np.atleast_2d(np.asarray(Da, float)); Db = np.atleast_2d(np.asarray(Db, float))
    out = [_F_lote(Da[i:i + LOTE], Db[i:i + LOTE], sig, Dref) for i in range(0, len(Da), LOTE)]
    return tuple(np.concatenate([o[k] for o in out]) for k in range(3))


def _F_lote(Da, Db, sig, Dref):
    C, N = Da.shape
    w, h = grade(sig, N, Dref)                          # pacote centrado na referencia
    n = len(w)
    Nf = next_fast_len(2 * n - 1)
    x = nb.xi(w, Dref, sig)
    rc = np.conj(t(w, Dref)) ** N                       # r^*: cadeia sem oscilador na referencia
    um = np.ones((C, 1, n), complex)

    def produtos(D):
        tl = t(w[None, None, :], D[:, :, None])         # (C, N, n)
        cum = np.cumprod(tl, axis=1)
        pre = np.concatenate([um, cum[:, :-1]], axis=1)                                     # prod_{k<j}
        suf = np.concatenate([np.cumprod(tl[:, ::-1], axis=1)[:, ::-1][:, 1:], um], axis=1)  # prod_{k>j}
        return cum[:, -1], pre, suf, Gam(w[None, None, :], D[:, :, None])

    ta, pre_a, suf_a, Ga = produtos(Da)
    tb, pre_b, suf_b, Gb = produtos(Db)
    A = np.sum(x ** 2 * rc * ta, axis=1) * h            # (N17')
    B = np.sum(x ** 2 * rc * tb, axis=1) * h            # (N18')
    o1 = x * rc * suf_a / Ga; o2 = x * rc * pre_b / Gb
    i1 = x * pre_a / Ga;      i2 = x * suf_b / Gb
    Co = ifft(fft(o1, Nf, axis=2) * fft(o2, Nf, axis=2), axis=2)[:, :, :2 * n - 1] * h
    Ci = ifft(fft(i1, Nf, axis=2) * fft(i2, Nf, axis=2), axis=2)[:, :, :2 * n - 1] * h
    E = 2 * w[0] + h * np.arange(2 * n - 1)
    K = gam ** 2 / 2 * (gam + 1j * ((Da + Db)[:, :, None] - E[None, None, :]))
    con = -(1 / np.pi) * np.sum(K * Co * Ci, axis=(1, 2)) * h     # sum_j I_j  (N20')
    lam = -(A * B + con)                                           # (N19'), (N21')
    F = (1 + abs(A) ** 2 + abs(B) ** 2 + abs(lam) ** 2 + abs(1 + A + B + lam) ** 2) / 20   # (N23')
    return F, A, B


def momentos_A(N, sig, g, Dref):
    """<A> e <|A|^2> exatos (N27')-(N28') na mesma grade de F_lote."""
    w, h = grade(sig, N, Dref)
    p = nb.xi(w, Dref, sig) ** 2 * h
    a = np.conj(t(w, Dref)) ** N
    nmax = int(np.ceil(NBAR * 40 + 40))
    ns = np.arange(nmax + 1); pn = nb.p_bose(ns, NBAR)
    T = t(w[None, :], DELTA + 2 * g * ns[:, None])
    tbar = pn @ T
    K = (T * pn[:, None]).T @ np.conj(T)
    return np.sum(p * a * tbar ** N), np.real((p * a) @ K ** N @ (p * np.conj(a)))


def amostras(N):
    """R blocos de M/R configuracoes de Fock (n_a, n_b) dos 2N osciladores (Sobol embaralhado)."""
    NA, NB, rep = [], [], []
    for r in range(R):
        u = qmc.Sobol(d=2 * N, scramble=True, seed=SEED + r).random(M // R)
        n = nb.n_de_u(u, NBAR)
        NA.append(n[:, :N]); NB.append(n[:, N:]); rep += [r] * (M // R)
    return np.vstack(NA), np.vstack(NB), np.array(rep)


def F_media(N, sig, g, Dref, Z=None, erro=False):
    """F termica (QMC + variaveis de controle); Z = amostras(N) (reaproveitadas entre sigmas)."""
    if g == 0:
        F = float(F_lote(np.full((1, N), DELTA), np.full((1, N), DELTA), sig, DELTA)[0][0])
        return (F, 0.0) if erro else F
    NA, NB, rep = amostras(N) if Z is None else Z
    F, A, B = F_lote(DELTA + 2 * g * NA, DELTA + 2 * g * NB, sig, Dref)
    X = nb._controles(A, B)
    mX = nb._controles_exatos(*momentos_A(N, sig, g, Dref))
    Xc = X - X.mean(axis=0)
    beta = np.linalg.lstsq(Xc, F - F.mean(), rcond=None)[0]
    Fc = F - (X - mX) @ beta
    if not erro:
        return float(Fc.mean())
    med = np.array([Fc[rep == r].mean() for r in range(R)])
    return float(med.mean()), float(med.std(ddof=1) / np.sqrt(R))


def sigma_chute(N):
    """Otimo ideal de Brod-Combes, sigma_max ~ 0.35 N^-0.81."""
    return 0.35 * N ** -0.81


def otimizar(N, g):
    """(sigma_max, F_max, erro, borda): grade log grossa + refino de Brent em log10(sigma)."""
    Dref = nb.Delta_ref(DELTA, g, NBAR) if g > 0 else DELTA
    Z = None if g == 0 else amostras(N)
    s0 = sigma_chute(N)
    sig = np.logspace(np.log10(s0 / 5), np.log10(s0 * 4), N_GROSSA)
    F = np.array([F_media(N, s, g, Dref, Z) for s in sig])
    k = int(np.argmax(F))
    borda = k in (0, len(sig) - 1)
    lo, hi = np.log10(sig[max(k - 1, 0)]), np.log10(sig[min(k + 1, len(sig) - 1)])
    r = minimize_scalar(lambda y: -F_media(N, 10 ** y, g, Dref, Z), bounds=(lo, hi),
                        method='bounded', options={'xatol': XATOL})
    Fm, e = F_media(N, 10 ** r.x, g, Dref, Z, erro=True)
    return 10 ** r.x, Fm, e, borda


# =====================================================================
#  Progresso e tempo
# =====================================================================
T_INICIO = time.time()


def _hms(t_):
    t_ = int(round(max(t_, 0)))
    return f"{t_ // 3600:d}:{t_ % 3600 // 60:02d}:{t_ % 60:02d}"


def _custo(job):
    N, g = job[1], job[2]
    return N * np.log(N + 1) * (1 if g == 0 else M)


def _rodar(job):
    i, N, g = job
    return i, otimizar(N, g)


# =====================================================================
#  Validacoes
# =====================================================================
def validar():
    print("[1/3] validacoes")
    t0 = time.time(); ok = True
    rng = np.random.default_rng(3)
    g = 0.03; Dref = nb.Delta_ref(DELTA, g, NBAR)
    for N, sig in [(1, 0.3), (2, 0.2), (3, 0.15), (5, 0.1)]:
        na, nbb = rng.integers(0, 5, N), rng.integers(0, 5, N)
        Fb = nb.F_fock(na, nbb, sig, DELTA, g, Dref, Dref, L=max(64, int(np.ceil(12 * sig * N / 0.4))))
        Fr = F_lote(DELTA + 2 * g * na[None], DELTA + 2 * g * nbb[None], sig, Dref)[0][0]
        bom = abs(Fb - Fr) < 1e-4; ok &= bom
        print(f"  [{'OK ' if bom else 'FALHOU'}] FFT x forca bruta (N={N}, sigma={sig}, n_a={na.tolist()}, "
              f"n_b={nbb.tolist()}): {Fr:.6f} x {Fb:.6f}  (|dF|={abs(Fb - Fr):.1e})")
    for sig in (0.1, 0.3):
        ex = nb.F_termica_exata(1, sig, DELTA, g, NBAR, Dref, Dref, nmax=40, L=64)[0]
        q, e = F_media(1, sig, g, Dref, erro=True)
        bom = abs(ex - q) < 2e-4; ok &= bom
        print(f"  [{'OK ' if bom else 'FALHOU'}] media termica QMC x soma exata (N=1, g={g}, sigma={sig}): "
              f"{q:.6f} +- {e:.1e} x {ex:.6f}  (|dF|={abs(ex - q):.1e})")
    for N in (5, 20):
        s, F, _, _ = otimizar(N, 0.0)
        print(f"  [info] ideal N={N}: F_max={F:.5f}, sigma_max={s:.4f}  "
              f"(BC: 1-F ~ 0.537 N^-1.61 = {0.537 * N ** -1.61:.4f}, obtido {1 - F:.4f})")
    print(f"  {'todas as validacoes passaram' if ok else 'HA VALIDACOES FALHANDO'} ({_hms(time.time() - t0)})")
    return ok


# =====================================================================
#  Calculo
# =====================================================================
def calcular(procs):
    pares = [(int(N), float(g)) for N in NS for g in GS]
    caminho = os.path.join(PASTA, 'parcial_grade.npz')
    feito = {}
    if os.path.exists(caminho):
        r = np.load(caminho)
        if int(r['M']) == M and float(r['NBAR']) == NBAR:
            feito = {(int(N), float(g)): tuple(v) for N, g, *v in r['linhas']}
            print(f"[2/3] {len(feito)} otimizacoes reaproveitadas de {caminho}")
    jobs = [(i, N, g) for i, (N, g) in enumerate(pares) if (N, g) not in feito]
    jobs.sort(key=_custo, reverse=True)
    pesos = {j[0]: _custo(j) for j in jobs}; total = float(sum(pesos.values())) or 1.0; fz = 0.0
    t0 = time.time()
    os.makedirs(PASTA, exist_ok=True)
    with Pool(procs) as p:
        for c, (i, res) in enumerate(p.imap_unordered(_rodar, jobs, chunksize=1), 1):
            feito[pares[i]] = res
            np.savez(caminho, M=M, NBAR=NBAR,
                     linhas=np.array([[N, g, *v] for (N, g), v in feito.items()], float))
            fz += pesos[i]; fr = fz / total; el = time.time() - t0
            print(f"\r[2/3] grade (N, g) [{'#' * int(30 * fr)}{'-' * (30 - int(30 * fr))}] {100 * fr:5.1f}%  "
                  f"{c}/{len(jobs)}  decorrido {_hms(el)}  faltam ~{_hms(el * (1 - fr) / fr)}  "
                  f"(total {_hms(time.time() - T_INICIO)})", end='', flush=True)
    if jobs:
        print(f"\n[2/3] grade (N, g): concluido em {_hms(time.time() - t0)}")
    res = np.array([feito[pr] for pr in pares], float).reshape(len(NS), len(GS), 4)
    nbd = int(res[..., 3].sum())
    if nbd:
        print(f"  AVISO: {nbd} otimizacoes terminaram na borda da grade em sigma")
    i0 = 0                                              # g = 0 (ideal)
    return dict(NS=NS, GS=GS, KAPS_EF=kappa_ef(GS), sig_grade=res[..., 0], F_grade=res[..., 1],
                erro_grade=res[..., 2], sig0=res[:, i0, 0], F0=res[:, i0, 1],
                NBAR=NBAR, WB=WB, KT=KT, DELTA=DELTA,
                DREF=np.array([nb.Delta_ref(DELTA, g, NBAR) if g > 0 else DELTA for g in GS]),
                M=M, R=R, SEED=SEED, gam=gam, K_SIG=K_SIG, PTS=PTS, N_MIN=N_MIN)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Infidelidade x N com osciladores b^dag b termicos.")
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--sem-validar', action='store_true', help="pula as validacoes")
    A = ap.parse_args()
    print(f"N = {NS.tolist()}\nnbar = {NBAR:.4f}; g = {np.round(GS, 5).tolist()}  "
          f"(kappa_ef = {[f'{k:.1e}' for k in kappa_ef(GS)]}); M = {M}")
    if not A.sem_validar:
        validar()
    else:
        print("[1/3] validacoes: puladas")
    dados = calcular(A.procs)
    caminho = os.path.join(os.getcwd(), PASTA, ARQUIVO)
    np.savez(caminho, **dados)
    print(f"[3/3] salvo: {caminho}")
    print(f"ok -- tempo total {_hms(time.time() - T_INICIO)}")
