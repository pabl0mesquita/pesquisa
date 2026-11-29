"""Porta CZ de Brod-Combes com N sitios contrapropagantes e um oscilador em cada atomo,
acoplamento de numero g (1 - A_z) b^dag b  (PDF matriz_S_N_sitios_acoplamento_numero.pdf).

Expressoes usadas (numeracao do PDF):
    Gamma_n(nu) = gamma/2 + i (Delta + 2 g n - nu)                          (N0')
    t_n(nu)     = 1 - gamma/Gamma_n(nu) = -Gamma_n^*(nu)/Gamma_n(nu)          (N2')
    t_0(nu)     = -Gamma_0^*/Gamma_0 com Delta_ref no lugar de Delta + 2 g n  (N13')
    r(w)        = prod_k t_0(w)            (modo ideal de saida, cadeia sem oscilador)
    A_n = int |xi|^2 r^* prod_k t_{n_a^(k)}                                   (N17')
    B_n = int |xi|^2 r^* prod_k t_{n_b^(k)}                                   (N18')
    mu11 = A_n B_n + sum_j I_{j,n},   lambda_n = -mu11                        (N19'), (N21')
    I_{j,n}: (N20'), nucleo de Kerr C_j (N4'), limite chi -> inf como em BC
    F_n = [1 + |A|^2 + |B|^2 + |lambda|^2 + |1 + A + B + lambda|^2] / 20     (N23')
    F   = sum_n p(n) F_n,  p = prod Bose-Einstein                             (N25')

A media termica tem (n_max+1)^(2N) termos: aqui e feita por quase-Monte Carlo (Sobol) sobre
os 2N numeros de Fock (F_termica_qmc) ou, para N pequeno, por soma exata (F_termica_exata).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import qmc

gam = 1.0


# ---------------------------------------------------------------------
#  Um foton, um atomo
# ---------------------------------------------------------------------
def Gam(w, D):
    """Gamma(w) = gamma/2 + i(D - w); D e a dessintonia efetiva Delta + 2 g n."""
    return gam / 2 + 1j * (D - w)


def t(w, D):
    """Coeficiente de transmissao de 1 foton: t = -Gamma^*/Gamma (|t| = 1)."""
    G = Gam(w, D)
    return -np.conj(G) / G


def xi(w, wc, sig):
    """Pacote gaussiano normalizado: |xi|^2 tem desvio padrao sigma."""
    return (2 * np.pi * sig ** 2) ** -0.25 * np.exp(-(w - wc) ** 2 / (4 * sig ** 2))


# ---------------------------------------------------------------------
#  Oscilador termico
# ---------------------------------------------------------------------
def nbar_de(wb, kT):
    """Ocupacao de Bose-Einstein n = 1/(e^{hbar w_b / k_B T} - 1)."""
    return 1 / np.expm1(wb / kT)


def p_bose(n, nbar):
    """p(n) = nbar^n / (nbar+1)^(n+1)."""
    return nbar ** n / (nbar + 1) ** (n + 1)


def n_de_u(u, nbar):
    """Inversa da distribuicao acumulada de Bose-Einstein: u em (0,1) -> n inteiro."""
    if nbar == 0:
        return np.zeros_like(u, dtype=int)
    q = nbar / (nbar + 1)
    return np.floor(np.log1p(-u) / np.log(q)).astype(int)


def Delta_ref(Delta, g, nbar, nmax=200):
    """Linha de referencia: onde o atomo real (media termica) da fase pi, Im tbar = 0 (N13')."""
    if nbar == 0:
        return Delta
    n = np.arange(nmax)
    p = p_bose(n, nbar)
    tbar = lambda v: np.sum(p * t(v, Delta + 2 * g * n)).imag
    return brentq(tbar, Delta - 0.05, Delta + 2 * g * nbar + 0.3)


# ---------------------------------------------------------------------
#  Amplitudes logicas para um estado de Fock n dos 2N osciladores
# ---------------------------------------------------------------------
def amplitudes(Da, Db, sig, Dref, wc, L=48, chi=np.inf):
    """(mu00, A_n, B_n, lambda_n) para dessintonias por sitio Da[k] = Delta + 2 g n_a^(k), Db idem.

    Grade uniforme w = wc + x, x em [-6 sigma, 6 sigma] com L pontos; no termo conectado usa
    (nu_a, nu_b, w_a) na grade e w_b = nu_a + nu_b - w_a, que cai numa grade estendida de 3L-2
    pontos com o mesmo passo: os produtos de t de cada sitio sao funcoes 1D tabeladas.
    """
    Da, Db = np.asarray(Da, float), np.asarray(Db, float)
    N = len(Da)
    x = np.linspace(-6 * sig, 6 * sig, L); dx = x[1] - x[0]
    w = wc + x
    p = xi(w, wc, sig) ** 2 * dx                         # |xi|^2 dnu
    rN = t(w, Dref) ** N                                 # modo ideal r(w)
    ta = t(w[None, :], Da[:, None])                      # (N, L)
    tb = t(w[None, :], Db[:, None])
    A = np.sum(p * np.conj(rN) * np.prod(ta, axis=0))    # (N17')
    B = np.sum(p * np.conj(rN) * np.prod(tb, axis=0))    # (N18')

    # grade estendida para w_b = nu_a + nu_b - w_a: indice i + j - k + (L-1)
    we = wc + dx * (np.arange(3 * L - 2) - (L - 1)) + x[0]
    tbe = t(we[None, :], Db[:, None])                    # (N, 3L-2)
    i, j, k = np.ix_(np.arange(L), np.arange(L), np.arange(L))
    ib = i + j - k + (L - 1)                             # indice de w_b na grade estendida
    na, nb, wa = w[i], w[j], w[k]
    wb = we[ib]
    amp = xi(na, wc, sig) * xi(nb, wc, sig) * xi(wa, wc, sig) * xi(wb, wc, sig)
    ref = np.conj(rN[k] * t(we, Dref)[ib] ** N)          # r^*(w_a) r^*(w_b)

    # produtos parciais de t ao longo da cadeia (cumulativos)
    one = np.ones((1, L)); onee = np.ones((1, 3 * L - 2))
    a_antes = np.cumprod(np.vstack([one, ta[:-1]]), axis=0)          # prod_{k<j} t^(ka)(nu_a)
    a_depois = np.cumprod(np.vstack([one, ta[:0:-1]]), axis=0)[::-1]  # prod_{k>j} t^(ka)(w_a)
    b_antes = np.cumprod(np.vstack([one, tb[:0:-1]]), axis=0)[::-1]   # prod_{k>j} t^(kb)(nu_b)
    b_depois = np.cumprod(np.vstack([onee, tbe[:-1]]), axis=0)        # prod_{k<j} t^(kb)(w_b)

    soma = 0.0
    for s in range(N):
        Ga_na, Ga_wa = Gam(na, Da[s]), Gam(wa, Da[s])
        Gb_nb, Gb_wb = Gam(nb, Db[s]), Gam(wb, Db[s])
        S = Ga_wa + Gb_wb                                # = Gamma_a(nu_a)+Gamma_b(nu_b) na camada
        if np.isinf(chi):                                # -i chi gamma^2 C/pi -> -(gamma^2 S/2)/(pi prod Gamma)
            K = gam ** 2 * S / 2 / (Ga_na * Gb_nb * Ga_wa * Gb_wb)
        else:
            K = 1j * chi * gam ** 2 / (1 + 2j * chi / S) / (Ga_na * Gb_nb * Ga_wa * Gb_wb)
        P = a_antes[s][i] * a_depois[s][k] * b_antes[s][j] * b_depois[s][ib]
        soma = soma + P * K
    conectado = -(1 / np.pi) * np.sum(amp * ref * soma) * dx ** 3    # sum_j I_{j,n}  (N20')
    lam = -(A * B + conectado)                                       # (N19'), (N21')
    return np.array([1.0 + 0j, A, B, lam])


def F_de_mus(mu):
    """F_n = [sum |mu_q|^2 + |sum mu_q|^2] / 20, mu = (1, A, B, lambda)   (N23')."""
    return (np.sum(abs(mu) ** 2) + abs(np.sum(mu)) ** 2) / 20


def F_fock(na, nb, sig, Delta, g, Dref, wc, L=48, chi=np.inf):
    """F_n para numeros de Fock na[k], nb[k] dos osciladores (ka), (kb)."""
    Da = Delta + 2 * g * np.asarray(na); Db = Delta + 2 * g * np.asarray(nb)
    return F_de_mus(amplitudes(Da, Db, sig, Dref, wc, L=L, chi=chi))


# ---------------------------------------------------------------------
#  Media termica (N25')
# ---------------------------------------------------------------------
def amostras_fock(N, nbar, M=256, seed=7):
    """M configuracoes (n_a, n_b) dos 2N osciladores, quase-Monte Carlo (Sobol embaralhado)."""
    u = qmc.Sobol(d=2 * N, scramble=True, seed=seed).random(M)
    n = n_de_u(u, nbar)
    return n[:, :N], n[:, N:]


def momentos_A(N, sig, Delta, g, nbar, Dref, wc, L=48, nmax=None):
    """Medias termicas exatas de uma amplitude de foton unico (iguais para A e B):
        <A>     = int |xi|^2 r^* tbar^N                               (N27')
        <|A|^2> = int int |xi|^2 |xi'|^2 r^*(nu) r(nu') K(nu,nu')^N    (N28')
    tbar = sum_n p_n t_n,  K(nu,nu') = sum_n p_n t_n(nu) t_n^*(nu')."""
    if nmax is None:
        nmax = int(np.ceil(nbar * 40 + 40))
    x = np.linspace(-6 * sig, 6 * sig, L); dx = x[1] - x[0]
    w = wc + x
    p = xi(w, wc, sig) ** 2 * dx
    a = np.conj(t(w, Dref) ** N)                         # r^*
    n = np.arange(nmax + 1); pn = p_bose(n, nbar)
    T = t(w[None, :], Delta + 2 * g * n[:, None])        # (nmax+1, L)
    tbar = pn @ T
    K = (T * pn[:, None]).T @ np.conj(T)                 # K(nu, nu')
    mA = np.sum(p * a * tbar ** N)
    mA2 = np.real((p * a) @ K ** N @ (p * np.conj(a)))
    return mA, mA2


def _controles(A, B):
    """Funcoes de (A, B) cujas medias termicas sao exatas (A e B independentes)."""
    AB = A * B; cAB = np.conj(A) * B
    return np.stack([A.real, A.imag, B.real, B.imag, abs(A) ** 2, abs(B) ** 2,
                     AB.real, AB.imag, abs(AB) ** 2, cAB.real, cAB.imag], axis=-1)


def _controles_exatos(mA, mA2):
    mB, mB2 = mA, mA2
    AB = mA * mB; cAB = np.conj(mA) * mB
    return np.array([mA.real, mA.imag, mB.real, mB.imag, mA2, mB2,
                     AB.real, AB.imag, mA2 * mB2, cAB.real, cAB.imag])


def F_termica_qmc(N, sig, Delta, g, nbar, Dref, wc, M=512, R=8, seed=7, L=48, chi=np.inf,
                  controle=True):
    """F = E_n[F_n] por quase-Monte Carlo randomizado: R embaralhamentos independentes de Sobol
    com M/R pontos cada. Com controle=True usa variaveis de controle (funcoes de A e B com media
    exata, momentos_A): F_n - beta.(X_n - <X>), beta por minimos quadrados com todas as amostras.
    Devolve (media, erro padrao = desvio das R medias / sqrt(R))."""
    if nbar == 0:
        return F_fock([0] * N, [0] * N, sig, Delta, g, Dref, wc, L, chi), 0.0
    F, X, rep = [], [], []
    for r in range(R):
        NA, NB = amostras_fock(N, nbar, M // R, seed + r)
        for a, b in zip(NA, NB):
            mu = amplitudes(Delta + 2 * g * a, Delta + 2 * g * b, sig, Dref, wc, L=L, chi=chi)
            F.append(F_de_mus(mu)); X.append(_controles(mu[1], mu[2])); rep.append(r)
    F, X, rep = np.array(F), np.array(X), np.array(rep)
    if controle:
        mX = _controles_exatos(*momentos_A(N, sig, Delta, g, nbar, Dref, wc, L=L))
        Xc = X - X.mean(axis=0)
        beta = np.linalg.lstsq(Xc, F - F.mean(), rcond=None)[0]
        F = F - (X - mX) @ beta
    medias = np.array([F[rep == r].mean() for r in range(R)])
    return medias.mean(), medias.std(ddof=1) / np.sqrt(R)


def F_termica_exata(N, sig, Delta, g, nbar, Dref, wc, nmax=30, L=48, chi=np.inf):
    """Soma exata sobre n (so para N pequeno: (nmax+1)^(2N) termos)."""
    import itertools
    ns = np.arange(nmax + 1); pn = p_bose(ns, nbar)
    tot = 0.0; peso = 0.0
    for conf in itertools.product(range(nmax + 1), repeat=2 * N):
        pc = np.prod(pn[list(conf)])
        if pc < 1e-12:
            continue
        tot += pc * F_fock(conf[:N], conf[N:], sig, Delta, g, Dref, wc, L, chi)
        peso += pc
    return tot / peso, 1 - peso
