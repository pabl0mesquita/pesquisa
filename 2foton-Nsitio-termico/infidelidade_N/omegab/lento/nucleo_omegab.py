"""NUCLEO comum dos calculos por regime (nao e rodado diretamente):
    calcular_rapido.py          omega_b = 10 gamma   (omega_b >> gamma)
    calcular_intermediario.py   omega_b = gamma      (omega_b ~ gamma)
    calcular_lento.py           omega_b = 0.01 gamma (omega_b << gamma; limite estatico)
Cada um chama configurar(...) e main(). Salva ./data/inf_N_{regime}_nbar{NBAR}.npz para
plotar_{regime}.py.

Infidelidade da CZ de Brod-Combes (fotons contrapropagantes, chi -> inf, L = 0) em funcao
do numero de sitios N, com osciladores de frequencia omega_b (banho termico).

Validade por regime (lambda_q = N kappa gamma^2/(4 omega_b^2) ~ quanta trocados por foton):
    rapido, intermediario: soma em m truncada em 1 quantum (Eq. N24) -- exata em S se
        omega_b >> sigma; caso contrario, erro O(lambda_q^2). main() avisa se lambda_q > 0.1.
    lento: limite estatico omega_b -> 0 do mesmo modelo, valido para omega_b << sigma_otimo
        (o oscilador nao se move durante o pacote, de duracao ~1/sigma). main() mostra
        omega_b/sigma_otimo(N) para o omega_b nominal.

Contraparte de ../calcular_infidelidade_N.py (regime lento, omega_b -> 0), agora com a matriz-S
exata de ../../matriz_S_N_sitios_osciladores.pdf (Eqs. N1-N11):
    <wa wb; m|S^(N)|na nb; n> = F^(N) + sum_j X_j^(N)
com um oscilador INDEPENDENTE em cada atomo: (ja) desloca o atomo A^(j) (foton a) e (jb) o
atomo B^(j) (foton b) -- 2N osciladores, todos com frequencia omega_b e acoplamento g:
    H_int = g (1 - A_z)(b + b^dag) = 2 g |e><e| x,   deslocamento beta = 2g/omega_b,
    S = beta^2 (Huang-Rhys),   polaron 4 g^2/omega_b.

Equivalencia com o regime lento: os mesmos kappa = (4g/gamma)^2 (2 nbar + 1), isto e,
    g = (gamma/4) sqrt(kappa / (2 nbar + 1)),
mesma grade de N, mesma otimizacao de sigma, mesma fidelidade (BC Eq. 2, d = 4) e o mesmo
tipo de foton ideal (cadeia SEM oscilador, t0^N, com a linha na linha de fonon zero).

Frequencias (ver delta_atomo, delta0, omega_c, omega_id):
    Delta_atomo               linha nua do atomo
    Delta_0 = Delta_atomo - 4 g^2/omega_b   linha de fonon zero (ZPL), deslocada pelo polaron
    omega_c = Delta_0 + OMEGA0                centro do pacote de entrada xi (e do ideal r xi, pois |r| = 1)
    omega_id = Delta_0                        ressonancia de t0 no pacote ideal r(w) xi(w), r = t0^N:
                                              t0 = -Gamma0*/Gamma0, Gamma0(w) = gamma/2 + i(omega_id - w)
CALIBRAR_POLARON = True: Delta_atomo = 4 g^2/omega_b (atomos calibrados na linha vestida), logo
    Delta_0 = 0 e, com OMEGA0 = 0, omega_c = omega_id = 0 (intermediario).
CALIBRAR_POLARON = False: Delta_atomo = DELTA (padrao 0), logo omega_c = Delta - 4 g^2/omega_b + OMEGA0
    e omega_id = Delta - 4 g^2/omega_b (rapido). Com OMEGA0 = 0 as duas opcoes diferem so por uma
    translacao de todas as frequencias e dao o MESMO F; OMEGA0 != 0 dessintoniza o pacote da ZPL
    (omega_id continua na ZPL).

Banho termico: o estado inicial e diagonal em Fock, entao a fidelidade e a media sobre os
2N numeros de ocupacao iniciais n = {n_a^(j), n_b^(j)} (pesos de Bose-Einstein), calculando
F para cada conjunto n (e NAO a media das amplitudes). Para NBAR = 0 ha um unico conjunto
(todos no vacuo) e o calculo e deterministico; para NBAR > 0 usa-se quase Monte Carlo
(Sobol embaralhado, M conjuntos, os mesmos para todo sigma e kappa de um N).

Fidelidade (PDF, Secao 7, Eqs. N16-N25): para cada estado inicial n,
    20 F_n = sum_m [ |mu00|^2 + |mu10|^2 + |mu01|^2 + |lambda|^2 + |mu00 + mu10 + mu01 + lambda|^2 ],
    mu00 = delta_mn,  mu10 = delta_{mb nb} A^(ma na),  mu01 = delta_{ma na} B^(mb nb),
    lambda = -(A B + sum_j I_j^(m,n))                                           (N17-N21, N23)
A soma em m e truncada (INELASTICO = True, ver _F_config):
    - m = n (elastico);
    - m = n +- 1 quantum em UM dos 2N osciladores (peso ~S por oscilador);
    - se algum n > 0: pares (+1 num oscilador, -1 noutro) com sum D = 0 (PDF, Sec. 7.4),
      que nao sao suprimidos pelo pacote mesmo com omega_b >> sigma.
Termos com 2 ou mais quanta trocados (fora os pares acima) sao O(S^2) e ficam de fora.
Estados m cujos deslocamentos de cor (delta_a, delta_b e sum D) passam todos de Z_CORTE sigma
tem sobreposicao desprezivel com o modo ideal e sao pulados (para omega_b = 10 gamma, todos).
Com m != n as cores dos fotons mudam ao longo da cadeia (N5-N8), mas cada fator continua sendo
funcao de uma unica frequencia deslocada por uma constante; por isso o termo I_j ainda fatora
em duas convolucoes (entrada em E_in = na + nb, saida em E_in - sum D, avaliada numa grade
deslocada de -sum D/2 em cada foton).

INELASTICO = False (so m = n): a perda para as bandas laterais aparece so em |t_nn| < 1.
Com m = n todos os deslocamentos de cor sao nulos e:
    t_nn(x) = 1 - gamma sum_k F_kn^2 / Gamma_kn(x),
    Gamma_kn(x) = gamma/2 + i(Delta_atomo - 4g^2/omega_b + (k - n) omega_b - x)       (N2)
e, no limite chi -> inf, o nucleo de Kerr (N4) da
    -i chi gamma^2/pi C_j -> -(gamma^2/2pi) sum_{ka,kb} Fa^2 Fb^2 [Gamma_a(na)+Gamma_b(nb)]
                                  / [Gamma_a(na) Gamma_b(nb) Gamma_a(wa) Gamma_b(wb)],
com Gamma_a(na) + Gamma_b(nb) = gamma + i(2 Delta_0 + (da + db) omega_b - E), da = ka - n_a,
que so depende de E = wa + wb. Assim o termo conectado fatora em convolucoes, como no
regime lento, agora com uma soma dupla em (da, db):
    conectado = -(1/pi) sum_j sum_{da,db} Wa_j(da) Wb_j(db)
                int dE K_{da+db}(E) (oa_j/Gam_da * ob_j/Gam_db)(E) (ia_j/Gam_da * ib_j/Gam_db)(E)
    oa_j = xi conj(t0^N) prod_{l>j} ta_l,   ob_j = xi conj(t0^N) prod_{l<j} tb_l,
    ia_j = xi prod_{l<j} ta_l,              ib_j = xi prod_{l>j} tb_l,
    K_d(E) = (gamma^2/2) (gamma + i(2 Delta_0 + d omega_b - E)),  W(d) = F_{n+d,n}^2.
Amplitudes logicas: mu_a = <xi|t0^{*N} prod ta|xi>, mu_b idem, lambda = -(mu_a mu_b + conectado),
    F = [1 + |mu_a|^2 + |mu_b|^2 + |lambda|^2 + |1 + mu_a + mu_b + lambda|^2] / 20.

Limite lento (WB = 0): com omega_b -> 0 o oscilador fica congelado durante a passagem dos
fotons e o mesmo modelo (2N osciladores INDEPENDENTES) vira dessintonia estatica por atomo,
    Delta_a^(j) = (gamma/2) u_a^(j),  Delta_b^(j) = (gamma/2) u_b^(j),  u ~ N(0, kappa) independentes,
com t_nn -> f(w, Delta) e Gamma_a(na) + Gamma_b(nb) -> gamma + i(Delta_a + Delta_b - E). E o regime
lento de ../calcular_infidelidade_N.py, mas com A e B descorrelacionados (la Delta_a = Delta_b).
So kappa importa (NBAR e CALIBRAR_POLARON nao entram); a linha fica na media, Delta = 0.

Etapas (so os dados da figura I1):
    [1/2] validacoes (kappa = 0 x BC/regime lento; formula fatorada x N9-N11 direto com chi finito,
          inclusive m != n via N17-N23; convergencia da grade)
    [2/2] grade (N, kappa): sigma_max e F_max                 -> plot I1
    (comentadas) familia kappa0 N^-alpha (I2) e c(N) (pontilhados): ver ../calcular_infidelidade_N.py

Uso (rode uma vez para cada omega_b; edite WB e NBAR abaixo ou passe na linha de comando):
    python calcular_inf_N_omegab.py --procs 8
    python calcular_inf_N_omegab.py --wb 10 --nbar 0 --sem-validar
A etapa 2 e salva em data/parcial_grade_wb{WB}_nbar{NBAR}.npz ao terminar; se o calculo for
interrompido, rodar de novo reaproveita a etapa ja concluida.
"""
import os
import sys
import time
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.fft import fft, ifft, next_fast_len
from scipy.optimize import minimize_scalar
from scipy.special import eval_genlaguerre, gammaln
from scipy.stats import qmc, norm

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = 'data'                       # relativa ao diretorio corrente


def _acima(*partes):
    """Primeiro diretorio acima de AQUI que contem os/partes (independe da profundidade da copia)."""
    d = AQUI
    while True:
        if os.path.exists(os.path.join(d, *partes)):
            return d
        pai = os.path.dirname(d)
        if pai == d:
            raise FileNotFoundError(os.path.join(*partes) + ' nao encontrado acima de ' + AQUI)
        d = pai
REGIME = None                        # 'rapido', 'intermediario' ou 'lento' (definido por configurar)
WB_NOMINAL = None                    # omega_b do regime (no lento, o calculo usa o limite WB = 0)

# =====================================================================
#  Parametros do banho (escolha um caso por execucao)
# =====================================================================
WB = 1.0                 # omega_b / gamma:  0 (limite lento), 1.0 (omega_b ~ gamma) ou 10.0 (omega_b >> gamma)
NBAR = 0.0               # ocupacao termica media de cada oscilador
CALIBRAR_POLARON = True  # True: Delta_atomo = 4 g^2/omega_b (ZPL em 0). False: Delta_atomo = DELTA
DELTA = 0.0              # Delta_atomo (linha nua) quando CALIBRAR_POLARON = False
OMEGA0 = 0.0             # dessintonia do pacote em relacao a ZPL: omega_c = Delta_atomo - 4g^2/omega_b + OMEGA0
FATOR_C = 1.0            # omega_c = Delta_atomo - FATOR_C * 4g^2/omega_b + OMEGA0 (1: pacote na ZPL; omega_id nao muda)
INELASTICO = True        # True: Eq. (N24) com os termos m != n (um quantum trocado; pares com
                         #       sum D = 0 se algum n > 0). False: so m = n (oscilador rapido)

# =====================================================================
#  Parametros fisicos e das varreduras (iguais aos do regime lento)
# =====================================================================
gam = 1.0
NS = np.array(list(range(1, 21)) + [25, 30])          # numeros de sitios
KAPS = np.array([0.0, 1e-5, 1e-4, 1e-3, 1e-2])        # kappa = (4g/gamma)^2 (2 nbar + 1)
# KAPPA0 = 1e-2                                       # familia kappa = KAPPA0 * N^-alpha (fig. I2)
# ALPHAS = np.array([0.0, 1.0, 1.5, 2.0, 2.6, 3.0])
M = 256                  # amostras de Sobol por media (Fock se NBAR > 0; gaussianas se WB = 0)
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
LOTE = 16            # conjuntos de Fock por vez em F_lote (memoria)
TOL_FC = 1e-12       # peso de Franck-Condon desprezado por oscilador (corte em k - n)
TOL_POP = 1e-12      # cauda termica desprezada (corte em n)
D_TETO = 40          # teto de |k - n|
Z_CORTE = 15.0       # estado final m desprezado se todos os deslocamentos (delta_a, delta_b, sum D)
                     # passam de Z_CORTE sigma: sobreposicao com o modo ideal < exp(-Z^2/16) ~ 1e-6


def _nome(base):
    if REGIME is not None:
        return f'{base}_{REGIME}_nbar{NBAR:g}.npz'
    return f'{base}_wb{WB:g}_nbar{NBAR:g}.npz'


def configurar(regime, wb_nominal, wb_modelo, inelastico=True, calibrar_polaron=True, delta=0.0, omega0=0.0,
               fator_c=1.0):
    """Define o regime. wb_modelo = 0 usa o limite estatico (lento).
    calibrar_polaron=True: Delta_atomo = 4g^2/omega_b; False: Delta_atomo = delta.
    omega0: dessintonia do pacote em relacao a linha de fonon zero.
    fator_c: omega_c = Delta_atomo - fator_c * 4g^2/omega_b + omega0 (omega_id fica na ZPL)."""
    global REGIME, WB_NOMINAL, WB, INELASTICO, CALIBRAR_POLARON, DELTA, OMEGA0, FATOR_C
    REGIME, WB_NOMINAL, WB, INELASTICO = regime, float(wb_nominal), float(wb_modelo), inelastico
    CALIBRAR_POLARON, DELTA, OMEGA0 = bool(calibrar_polaron), float(delta), float(omega0)
    FATOR_C = float(fator_c)


# =====================================================================
#  Oscilador: acoplamento, Franck-Condon e populacoes
# =====================================================================
def g_de_kappa(kap):
    return (gam / 4) * np.sqrt(kap / (2 * NBAR + 1))


def polaron(kap):
    """Deslocamento polaronico 4 g^2/omega_b (zero no limite estatico WB = 0)."""
    return 0.0 if WB == 0 else 4 * g_de_kappa(kap) ** 2 / WB


def delta_atomo(kap):
    """Linha nua do atomo, Delta_atomo."""
    return polaron(kap) if CALIBRAR_POLARON else DELTA


def delta0(kap):
    """Posicao da linha de fonon zero: Delta_0 = Delta_atomo - 4 g^2/omega_b."""
    return delta_atomo(kap) - polaron(kap)


def omega_c(kap):
    """Centro do pacote de entrada: omega_c = Delta_atomo - FATOR_C * 4g^2/omega_b + OMEGA0
    (= Delta_0 + OMEGA0 para FATOR_C = 1)."""
    return delta_atomo(kap) - FATOR_C * polaron(kap) + OMEGA0


def omega_id(kap):
    """Ressonancia de t0 = -Gamma0*/Gamma0 no pacote ideal r(w) xi(w), r = t0^N (cadeia sem
    oscilador): Gamma0(w) = gamma/2 + i(omega_id - w), com omega_id na linha de fonon zero."""
    return delta0(kap)


def n_teto():
    """Maior n termico considerado: sum_{n > n_teto} p_n < TOL_POP."""
    if NBAR == 0:
        return 0
    q = NBAR / (1 + NBAR)
    return int(np.ceil(np.log(TOL_POP) / np.log(q)))


def fc2(k, n, beta):
    """|<k|D(beta)|n>|^2 (Franck-Condon ao quadrado)."""
    if k < n:
        k, n = n, k
    S = beta ** 2
    if S == 0:
        return 1.0 if k == n else 0.0
    ln = gammaln(n + 1) - gammaln(k + 1) + (k - n) * np.log(S) - S
    return np.exp(ln) * eval_genlaguerre(n, k - n, S) ** 2


def tabela_fc(kap, nt=None):
    """W[n, d + DM] = F_{n+d,n}^2 para n = 0..nt (padrao n_teto()), d = -DM..DM (zero se n + d < 0).
    DM e o menor corte com peso desprezado < TOL_FC para todo n."""
    nt = n_teto() if nt is None else nt
    beta = 2 * g_de_kappa(kap) / WB
    for DM in range(0, D_TETO + 1):
        W = np.zeros((nt + 1, 2 * DM + 1))
        for n in range(nt + 1):
            for d in range(-min(DM, n), DM + 1):
                W[n, d + DM] = fc2(n + d, n, beta)
        if np.all(1 - W.sum(1) < TOL_FC):
            return W, DM
    print(f"  AVISO: corte de Franck-Condon atingiu D_TETO={D_TETO} (falta {np.max(1 - W.sum(1)):.1e})")
    return W, D_TETO


# =====================================================================
#  Fisica
# =====================================================================
def f(w, D):
    G = gam / 2 + 1j * (D - w)
    return -np.conj(G) / G


def xi(w, sig):
    return (2 * np.pi * sig ** 2) ** -0.25 * np.exp(-w ** 2 / (4 * sig ** 2))


def grade(sig, N):
    half = K_SIG * sig
    esc = min(sig, gam / (2 * N))
    n = int(2 * half / (esc / PTS)) + 1
    n = min(max(n, N_MIN), N_MAX) | 1
    w = np.linspace(-half, half, n)
    return w, w[1] - w[0]


def F_lote(na, nb, sig, kap):
    """F para cada conjunto de Fock. na, nb: (R, N) inteiros (ocupacoes dos osciladores dos
    atomos A e B de cada sitio). Processa LOTE conjuntos por vez.
    Limite lento (WB = 0): na, nb sao (R, N) gaussianas padrao u, Delta = (gamma/2) sqrt(kappa) u."""
    if WB == 0:
        Da = (gam / 2) * np.sqrt(kap) * np.atleast_2d(np.asarray(na, float))
        Db = (gam / 2) * np.sqrt(kap) * np.atleast_2d(np.asarray(nb, float))
        return np.concatenate([_F_lote_estatico(Da[i:i + LOTE], Db[i:i + LOTE], sig)
                               for i in range(0, len(Da), LOTE)])
    na = np.atleast_2d(np.asarray(na, int)); nb = np.atleast_2d(np.asarray(nb, int))
    W, DM = tabela_fc(kap, max(n_teto(), na.max(), nb.max()))
    if INELASTICO and kap > 0:
        KMAX = int(max(na.max(), nb.max())) + 1 + DM
        Fs = tabela_fc_sinal(kap, KMAX + 1)
        return np.array([_F_config(na[i], nb[i], sig, kap, Fs, KMAX, W, DM) for i in range(len(na))])
    return np.concatenate([_F_lote(na[i:i + LOTE], nb[i:i + LOTE], sig, kap, W, DM)
                           for i in range(0, len(na), LOTE)])


def _F_lote(na, nb, sig, kap, W, DM):
    R, N = na.shape
    wc = omega_c(kap)
    w, h = grade(sig, N)
    w = w + wc                                                       # grade centrada no pacote
    n = len(w)
    Nf = next_fast_len(2 * n - 1)
    D0 = delta0(kap)
    ds = np.arange(-DM, DM + 1)
    IG = 1 / (gam / 2 + 1j * (D0 + ds[:, None] * WB - w[None, :]))   # 1/Gamma_d(w), (nd, n)
    Wa, Wb = W[na], W[nb]                                            # (R, N, nd)
    ta = 1 - gam * np.einsum('rjd,dw->rjw', Wa, IG)                  # t_nn de cada atomo
    tb = 1 - gam * np.einsum('rjd,dw->rjw', Wb, IG)
    x = xi(w - wc, sig)                                              # pacote centrado em omega_c
    f0c = np.conj(f(w, omega_id(kap))) ** N                          # referencia t0^N, ressonancia omega_id
    um = np.ones((R, 1, n), complex)

    def pre_suf(t):
        cum = np.cumprod(t, axis=1)
        pre = np.concatenate([um, cum[:, :-1]], axis=1)                              # prod_{l<j}
        suf = np.concatenate([np.cumprod(t[:, ::-1], axis=1)[:, ::-1][:, 1:], um], axis=1)  # l>j
        return cum[:, -1], pre, suf

    tot_a, pre_a, suf_a = pre_suf(ta)
    tot_b, pre_b, suf_b = pre_suf(tb)
    mu_a = np.sum(x ** 2 * f0c * tot_a, axis=1) * h
    mu_b = np.sum(x ** 2 * f0c * tot_b, axis=1) * h
    oa, ob = x * f0c * suf_a, x * f0c * pre_b
    ia, ib = x * pre_a, x * suf_b
    E = 2 * w[0] + h * np.arange(2 * n - 1)
    ativos_a = [k for k in range(len(ds)) if Wa[..., k].any()]
    ativos_b = [k for k in range(len(ds)) if Wb[..., k].any()]
    FOa = {k: fft(oa * IG[k], Nf, axis=2) for k in ativos_a}
    FIa = {k: fft(ia * IG[k], Nf, axis=2) for k in ativos_a}
    FOb = {k: fft(ob * IG[k], Nf, axis=2) for k in ativos_b}
    FIb = {k: fft(ib * IG[k], Nf, axis=2) for k in ativos_b}
    con = np.zeros(R, complex)
    for ka in ativos_a:
        for kb in ativos_b:
            peso = Wa[..., ka] * Wb[..., kb]                         # (R, N)
            if not peso.any():
                continue
            Co = ifft(FOa[ka] * FOb[kb], axis=2)[:, :, :2 * n - 1] * h
            Ci = ifft(FIa[ka] * FIb[kb], axis=2)[:, :, :2 * n - 1] * h
            K = gam ** 2 / 2 * (gam + 1j * (2 * D0 + (ds[ka] + ds[kb]) * WB - E))
            con += np.sum(peso * np.sum(K * Co * Ci, axis=2), axis=1) * h
    con *= -1 / np.pi
    lam = -(mu_a * mu_b + con)                                       # e^{-i pi} S11
    soma2 = 1 + abs(mu_a) ** 2 + abs(mu_b) ** 2 + abs(lam) ** 2
    return (soma2 + abs(1 + mu_a + mu_b + lam) ** 2) / 20


def _F_lote_estatico(Da, Db, sig):
    """Limite lento: dessintonias estaticas independentes Da (atomos A) e Db (atomos B), (R, N)."""
    R, N = Da.shape
    w, h = grade(sig, N)
    n = len(w)
    Nf = next_fast_len(2 * n - 1)
    x = xi(w, sig)
    f0c = np.conj(f(w, 0.0)) ** N
    um = np.ones((R, 1, n), complex)

    def lado(D):
        Dw = D[:, :, None]
        t = f(w[None, None, :], Dw)
        IG = 1 / (gam / 2 + 1j * (Dw - w[None, None, :]))
        cum = np.cumprod(t, axis=1)
        pre = np.concatenate([um, cum[:, :-1]], axis=1)
        suf = np.concatenate([np.cumprod(t[:, ::-1], axis=1)[:, ::-1][:, 1:], um], axis=1)
        return cum[:, -1], pre, suf, IG

    tot_a, pre_a, suf_a, IGa = lado(Da)
    tot_b, pre_b, suf_b, IGb = lado(Db)
    mu_a = np.sum(x ** 2 * f0c * tot_a, axis=1) * h
    mu_b = np.sum(x ** 2 * f0c * tot_b, axis=1) * h
    Co = ifft(fft(x * f0c * suf_a * IGa, Nf, axis=2) * fft(x * f0c * pre_b * IGb, Nf, axis=2),
              axis=2)[:, :, :2 * n - 1] * h
    Ci = ifft(fft(x * pre_a * IGa, Nf, axis=2) * fft(x * suf_b * IGb, Nf, axis=2),
              axis=2)[:, :, :2 * n - 1] * h
    E = 2 * w[0] + h * np.arange(2 * n - 1)
    K = gam ** 2 / 2 * (gam + 1j * ((Da + Db)[:, :, None] - E[None, None, :]))
    con = -(1 / np.pi) * np.sum(K * Co * Ci, axis=(1, 2)) * h
    lam = -(mu_a * mu_b + con)
    soma2 = 1 + abs(mu_a) ** 2 + abs(mu_b) ** 2 + abs(lam) ** 2
    return (soma2 + abs(1 + mu_a + mu_b + lam) ** 2) / 20


def tabela_fc_sinal(kap, kmax):
    """Fs[k, n] = <k|D(beta)|n> (com sinal), k, n = 0..kmax (formula do apendice do PDF)."""
    beta = 2 * g_de_kappa(kap) / WB
    Fs = np.zeros((kmax + 1, kmax + 1))
    for k in range(kmax + 1):
        for n in range(kmax + 1):
            a, b = max(k, n), min(k, n)
            if beta == 0:
                v = 1.0 if k == n else 0.0
            else:
                v = np.sqrt(np.exp(gammaln(b + 1) - gammaln(a + 1))) * beta ** (a - b) \
                    * np.exp(-beta ** 2 / 2) * eval_genlaguerre(b, a - b, beta ** 2)
            Fs[k, n] = v if k >= n else (-1) ** (n - k) * v
    return Fs


def estados_finais(na, nb, sig):
    """Lista de estados finais (ma, mb) da soma em m de N24 para o estado inicial (na, nb)."""
    N = len(na)
    n0 = np.concatenate([na, nb])
    lista = [n0.copy()]
    if INELASTICO:
        for p in range(2 * N):
            for sgn in (+1, -1):
                if n0[p] + sgn >= 0:
                    m = n0.copy(); m[p] += sgn; lista.append(m)
        for p in range(2 * N):                     # pares com sum D = 0 (so se ha quanta para ceder)
            for q in range(2 * N):
                if p != q and n0[q] > 0:
                    m = n0.copy(); m[p] += 1; m[q] -= 1; lista.append(m)
    ok = []
    for m in lista:
        e = (m - n0) * WB
        da, db = e[:N].sum(), e[N:].sum()
        if (m == n0).all() or min(abs(da), abs(db), abs(da + db)) <= Z_CORTE * sig:
            ok.append(m)
    M_ = np.array(ok)
    return M_[:, :N], M_[:, N:]


def _F_config(na, nb, sig, kap, Fs, KMAX, W, DM):
    """F_n (Eq. N23) para UM estado inicial de Fock (na, nb), somando sobre estados_finais.
    Se so m = n sobrevive ao corte Z_CORTE, usa o caminho elastico rapido (mesmo resultado)."""
    MA, MB = estados_finais(na, nb, sig)
    if len(MA) == 1:
        return float(_F_lote(np.asarray(na)[None], np.asarray(nb)[None], sig, kap, W, DM)[0])
    soma = 0.0
    for i in range(0, len(MA), LOTE):
        soma += _termos_m(np.asarray(na), np.asarray(nb), MA[i:i + LOTE], MB[i:i + LOTE], sig, kap, Fs, KMAX)
    return soma / 20


def _termos_m(na, nb, ma, mb, sig, kap, Fs, KMAX):
    """sum_m [|mu00|^2 + |mu10|^2 + |mu01|^2 + |lambda|^2 + |mu00+mu10+mu01+lambda|^2] para as
    linhas m = (ma, mb) (R, N), com as cores deslocadas das Eqs. N5-N8."""
    R, N = ma.shape
    wc = omega_c(kap)
    w, h = grade(sig, N)
    w = w + wc                                                    # grade centrada no pacote
    nw = len(w)
    Nf = next_fast_len(2 * nw - 1)
    D0 = delta0(kap)
    NA = np.broadcast_to(na, (R, N)); NB = np.broadcast_to(nb, (R, N))
    ea, eb = ma - NA, mb - NB
    dla, dlb = ea * WB, eb * WB                                   # delta_a^(k), delta_b^(k)
    sa_lt = np.cumsum(dla, axis=1) - dla                          # sum_{l<k} delta_a
    sa_ge = np.cumsum(dla[:, ::-1], axis=1)[:, ::-1]              # sum_{l>=k} delta_a
    sa_gt = sa_ge - dla
    sb_le = np.cumsum(dlb, axis=1)                                # sum_{l<=k} delta_b
    sb_lt = sb_le - dlb
    sb_gt = sb_le[:, -1:] - sb_le                                 # sum_{l>k} delta_b
    da_tot, db_tot = dla.sum(1), dlb.sum(1)
    SD = da_tot + db_tot
    wl = w[None, :] - SD[:, None] / 2                             # grade de saida (R, nw)
    ks = range(KMAX + 1)

    def Gam(k, n, x):          # Gamma_kn(x), k inteiro, n (R, N), x (R, N, nw)
        return gam / 2 + 1j * (D0 + (k - n)[..., None] * WB - x)

    def t(m, n, x):            # t_mn(x), Eq. N2
        out = (m == n)[..., None].astype(complex) * np.ones(x.shape)
        for k in ks:
            c = Fs[k, m] * Fs[k, n]
            if np.any(c != 0):
                out = out - gam * c[..., None] / Gam(k, n, x)
        return out

    rc = lambda x: np.conj(f(x, omega_id(kap))) ** N              # modo ideal r^*(x), ressonancia omega_id
    xc = lambda v: xi(v - wc, sig)                                # pacote centrado em omega_c
    um = np.ones((R, 1, nw), complex)
    pre = lambda T: np.concatenate([um, np.cumprod(T, axis=1)[:, :-1]], axis=1)            # prod_{k<j}
    suf = lambda T: np.concatenate([np.cumprod(T[:, ::-1], axis=1)[:, ::-1][:, 1:], um], axis=1)  # k>j

    xa = w[None, None, :] - sa_lt[..., None]                      # x_a^(k)
    xb = w[None, None, :] - sb_gt[..., None]                      # x_b^(k)
    Ta_in, Tb_in = t(ma, NA, xa), t(mb, NB, xb)
    Ta_out = t(ma, NA, wl[:, None, :] + sa_ge[..., None])         # t(y_a^(k-1))
    Tb_out = t(mb, NB, wl[:, None, :] + sb_le[..., None])         # t(y_b^(k+1))
    x = xc(w)
    # amplitudes de um foton (N17, N18)
    A = np.sum(xc(w - da_tot[:, None]) * rc(w - da_tot[:, None]) * np.prod(Ta_in, axis=1) * x, 1) * h
    B = np.sum(xc(w - db_tot[:, None]) * rc(w - db_tot[:, None]) * np.prod(Tb_in, axis=1) * x, 1) * h
    # termo de interacao (N20), chi -> inf
    xo = (xc(wl) * rc(wl))[:, None, :]
    in_a, in_b = x * pre(Ta_in), x * suf(Tb_in)
    out_a, out_b = xo * suf(Ta_out), xo * pre(Tb_out)
    ya = wl[:, None, :] + sa_gt[..., None]                        # y_a^(j)
    yb = wl[:, None, :] + sb_lt[..., None]                        # y_b^(j)
    wa_k = {k: Fs[k, ma] * Fs[k, NA] for k in ks}
    wb_k = {k: Fs[k, mb] * Fs[k, NB] for k in ks}
    ka_on = [k for k in ks if np.max(abs(wa_k[k])) > TOL_FC]
    kb_on = [k for k in ks if np.max(abs(wb_k[k])) > TOL_FC]
    FIa = {k: fft(in_a / Gam(k, NA, xa), Nf, axis=2) for k in ka_on}
    FOa = {k: fft(out_a / Gam(k, ma, ya), Nf, axis=2) for k in ka_on}
    FIb = {k: fft(in_b / Gam(k, NB, xb), Nf, axis=2) for k in kb_on}
    FOb = {k: fft(out_b / Gam(k, mb, yb), Nf, axis=2) for k in kb_on}
    E = 2 * w[0] + h * np.arange(2 * nw - 1)
    cj = (sa_lt + sb_gt)[..., None]                               # x_a^(j) + x_b^(j) = E - cj
    con = np.zeros(R, complex)
    for ka in ka_on:
        for kb in kb_on:
            peso = wa_k[ka] * wb_k[kb]
            if np.max(abs(peso)) < TOL_FC:
                continue
            Ci = ifft(FIa[ka] * FIb[kb], axis=2)[:, :, :2 * nw - 1] * h
            Co = ifft(FOa[ka] * FOb[kb], axis=2)[:, :, :2 * nw - 1] * h
            K = gam ** 2 / 2 * (gam + 1j * (2 * D0 + ((ka - NA) + (kb - NB))[..., None] * WB + cj - E))
            con += np.sum(peso * np.sum(K * Co * Ci, axis=2), axis=1) * h
    con *= -1 / np.pi
    lam = -(A * B + con)
    mu00 = np.all((ea == 0) & (eb == 0), axis=1).astype(float)
    mu10 = A * np.all(eb == 0, axis=1)
    mu01 = B * np.all(ea == 0, axis=1)
    return float(np.sum(mu00 ** 2 + abs(mu10) ** 2 + abs(mu01) ** 2 + abs(lam) ** 2
                        + abs(mu00 + mu10 + mu01 + lam) ** 2))


def amostras(N):
    """Conjuntos de Fock iniciais (na, nb), cada um (R, N). NBAR = 0: um so conjunto (vacuo).
    NBAR > 0: M conjuntos de Sobol embaralhado com a CDF inversa de Bose-Einstein.
    WB = 0 (limite lento): M conjuntos de 2N gaussianas padrao (Sobol embaralhado)."""
    if WB == 0:
        u = norm.ppf(qmc.Sobol(d=2 * N, scramble=True, seed=SEED).random(M))
        return u[:, :N], u[:, N:]
    if NBAR == 0:
        z = np.zeros((1, N), int)
        return z, z
    u = qmc.Sobol(d=2 * N, scramble=True, seed=SEED).random(M)
    q = NBAR / (1 + NBAR)
    nn = np.minimum(np.floor(np.log1p(-u) / np.log(q)).astype(int), n_teto())
    return nn[:, :N], nn[:, N:]


def F_media(N, sig, kap, Z=None):
    if kap == 0:
        z = np.zeros((1, N), int)
        return float(F_lote(z, z, sig, 0.0)[0])
    na, nb = amostras(N) if Z is None else Z
    return float(np.mean(F_lote(na, nb, sig, kap)))


def sigma_chute(N):
    """Otimo ideal de Brod-Combes, sigma_max ~ 0.35 N^-0.81."""
    return 0.35 * N ** -0.81


def otimizar(N, kap):
    """(sigma_max, F_max, borda): grade log grossa + refino de Brent em log10(sigma)."""
    Z = None if kap == 0 else amostras(N)
    s0 = sigma_chute(N)
    sig = np.logspace(np.log10(s0 / 5), np.log10(s0 * 4), N_GROSSA)
    F = np.array([F_media(N, s, kap, Z) for s in sig])
    k = int(np.argmax(F))
    borda = k in (0, len(sig) - 1)
    lo, hi = np.log10(sig[max(k - 1, 0)]), np.log10(sig[min(k + 1, len(sig) - 1)])
    r = minimize_scalar(lambda y: -F_media(N, 10 ** y, kap, Z), bounds=(lo, hi),
                        method='bounded', options={'xatol': XATOL})
    return 10 ** r.x, -r.fun, borda


# =====================================================================
#  Progresso e tempo
# =====================================================================
T_INICIO = time.time()


def _hms(t):
    t = int(round(max(t, 0)))
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def _custo(job):
    N, kap = job[1], job[2]
    return N * (1 if (kap == 0 or (NBAR == 0 and WB > 0)) else M)


def _rodar(job):
    i, N, kap = job
    return i, otimizar(N, kap)


def _barra(pool, fn, jobs, pesos, desc, larg=30):
    """Roda os jobs (fora de ordem) com barra de progresso ponderada pelo custo,
    tempo decorrido, restante estimado e tempo total desde o inicio."""
    out = [None] * len(jobs); t0 = time.time()
    total = float(sum(pesos)); feito = 0.0
    for c, (i, r) in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
        out[i] = r
        feito += pesos[i]; fr = feito / total
        el = time.time() - t0; rest = el * (1 - fr) / fr
        cheio = int(larg * fr)
        print(f"\r{desc} [{'#' * cheio}{'-' * (larg - cheio)}] {100 * fr:5.1f}%  {c}/{len(jobs)}  "
              f"decorrido {_hms(el)}  faltam ~{_hms(rest)}  (total {_hms(time.time() - T_INICIO)})",
              end='', flush=True)
    print(f"\n{desc}: concluido em {_hms(time.time() - t0)}")
    return out


def _otimizar_lista(pool, pares, desc):
    jobs = [(i, int(N), float(k)) for i, (N, k) in enumerate(pares)]
    res = _barra(pool, _rodar, jobs, [_custo(j) for j in jobs], desc)
    s = np.array([r[0] for r in res]); F = np.array([r[1] for r in res])
    nb = sum(r[2] for r in res)
    if nb:
        print(f"  AVISO: {nb} otimizacoes terminaram na borda da grade em sigma")
    return s, F


# =====================================================================
#  Validacoes
# =====================================================================
def _lambda_direto(na, nb, sig, kap, chi=1e6, L=101):
    """mu_a, mu_b e lambda pelas Eqs. N9-N11 do PDF, sem fatoracao: chi finito (grande), Franck-
    Condon pela formula de Laguerre do apendice, soma explicita em (ka, kb) e integral tripla em
    (nu_a, nu_b, w_a) numa grade, com w_b = nu_a + nu_b - w_a (delta de energia) analitico."""
    N = len(na)
    beta = 2 * g_de_kappa(kap) / WB
    Dat = delta_atomo(kap)                    # linha nua do atomo
    pol = 4 * g_de_kappa(kap) ** 2 / WB
    wc, dr = omega_c(kap), omega_id(kap)     # centro do pacote e linha da referencia

    def Fkn(k, n):     # <k|D(beta)|n> (com sinal), Laguerre
        if k >= n:
            return np.sqrt(np.exp(gammaln(n + 1) - gammaln(k + 1))) * beta ** (k - n) \
                * np.exp(-beta ** 2 / 2) * eval_genlaguerre(n, k - n, beta ** 2)
        return (-1) ** (n - k) * Fkn(n, k)

    KC = 8
    def G(k, n, x):
        return gam / 2 + 1j * (Dat - pol + (k - n) * WB - x)

    def t(n, x):
        return 1 - gam * sum(Fkn(k, n) ** 2 / G(k, n, x) for k in range(KC))

    def C(ma, nA, mb, nB, xa, xb, ya, yb):
        s = 0
        for ka in range(KC):
            Fa = Fkn(ka, ma) * Fkn(ka, nA)
            for kb in range(KC):
                Fb = Fkn(kb, mb) * Fkn(kb, nB)
                Sg = G(ka, nA, xa) + G(kb, nB, xb)
                s = s + Fa * Fb / ((1 + 2j * chi / Sg) * G(ka, nA, xa) * G(kb, nB, xb)
                                   * G(ka, ma, ya) * G(kb, mb, yb))
        return s

    u = wc + np.linspace(-6 * sig, 6 * sig, L); du = u[1] - u[0]
    ref = lambda x: np.conj(f(x, dr)) ** N
    xi_ = lambda x: xi(x - wc, sig)
    pa = lambda x: np.prod([t(na[k], x) for k in range(N)], axis=0)
    pb = lambda x: np.prod([t(nb[k], x) for k in range(N)], axis=0)
    mu_a = np.sum(xi_(u) ** 2 * ref(u) * pa(u)) * du
    mu_b = np.sum(xi_(u) ** 2 * ref(u) * pb(u)) * du
    NA, NB, WA = np.meshgrid(u, u, u, indexing='ij')
    WBf = NA + NB - WA
    amp = xi_(NA) * xi_(NB) * xi_(WA) * xi_(WBf) * ref(WA) * ref(WBf)
    X = 0
    for j in range(N):
        fat = np.ones_like(NA, complex)
        for k in range(N):
            if k < j:
                fat = fat * t(na[k], NA) * t(nb[k], WBf)      # a antes, b depois
            elif k > j:
                fat = fat * t(na[k], WA) * t(nb[k], NB)       # a depois, b antes
        X = X + fat * C(na[j], na[j], nb[j], nb[j], NA, NB, WA, WBf)
    con = np.sum(amp * (-1j * chi * gam ** 2 / np.pi) * X) * du ** 3
    return mu_a, mu_b, -(mu_a * mu_b + con)


def _amplitudes_direto(na, nb, ma, mb, sig, kap, chi=1e6, L=81):
    """A^(ma na), B^(mb nb) e mu11^(m,n) LITERALMENTE pelas Eqs. N5-N8, N17, N18 e N20 (chi finito,
    soma explicita em (ka, kb), integral tripla em (nu_a, nu_b, w_a) numa grade, com
    w_b = nu_a + nu_b - w_a - sum D analitico). Independente da fatoracao em convolucoes."""
    N = len(na)
    beta = 2 * g_de_kappa(kap) / WB
    pol = 4 * g_de_kappa(kap) ** 2 / WB
    Dat = delta_atomo(kap)                    # linha nua do atomo
    wc, dr = omega_c(kap), omega_id(kap)     # centro do pacote e linha da referencia
    KC = int(max(max(na), max(nb), max(ma), max(mb))) + 8

    def Fkn(k, n):
        if k >= n:
            return np.sqrt(np.exp(gammaln(n + 1) - gammaln(k + 1))) * beta ** (k - n) \
                * np.exp(-beta ** 2 / 2) * eval_genlaguerre(n, k - n, beta ** 2)
        return (-1) ** (n - k) * Fkn(n, k)

    G = lambda k, n, x: gam / 2 + 1j * (Dat - pol + (k - n) * WB - x)
    t = lambda m, n, x: (1.0 if m == n else 0.0) - gam * sum(Fkn(k, m) * Fkn(k, n) / G(k, n, x)
                                                             for k in range(KC))

    def C(ma_, na_, mb_, nb_, xa, xb, ya, yb):
        s_ = 0
        for ka in range(KC):
            Fa = Fkn(ka, ma_) * Fkn(ka, na_)
            for kb in range(KC):
                Fb = Fkn(kb, mb_) * Fkn(kb, nb_)
                if Fa * Fb == 0:
                    continue
                Sg = G(ka, na_, xa) + G(kb, nb_, xb)
                s_ = s_ + Fa * Fb / ((1 + 2j * chi / Sg) * G(ka, na_, xa) * G(kb, nb_, xb)
                                     * G(ka, ma_, ya) * G(kb, mb_, yb))
        return s_

    da = [(ma[k] - na[k]) * WB for k in range(N)]
    db = [(mb[k] - nb[k]) * WB for k in range(N)]
    SD = sum(da) + sum(db)
    ref = lambda x: np.conj(f(x, dr)) ** N
    xi_ = lambda x: xi(x - wc, sig)
    xa_ = lambda nu, k: nu - sum(da[:k])                 # N5
    ya_ = lambda w_, k: w_ + sum(da[k + 1:])             # N6
    xb_ = lambda nu, k: nu - sum(db[k + 1:])             # N7
    yb_ = lambda w_, k: w_ + sum(db[:k])                 # N8
    u = wc + np.linspace(-7 * sig, 7 * sig, 8 * L + 1); du = u[1] - u[0]
    dta, dtb = sum(da), sum(db)
    A = np.sum(xi_(u - dta) * ref(u - dta) * np.prod([t(ma[k], na[k], xa_(u, k)) for k in range(N)], 0)
               * xi_(u)) * du
    B = np.sum(xi_(u - dtb) * ref(u - dtb) * np.prod([t(mb[k], nb[k], xb_(u, k)) for k in range(N)], 0)
               * xi_(u)) * du
    v = wc + np.linspace(-6 * sig, 6 * sig, L); dv = v[1] - v[0]
    NUA, NUB, WA = np.meshgrid(v, v, v + SD / 2, indexing='ij')
    WBf = NUA + NUB - WA - SD
    amp = xi_(WA) * ref(WA) * xi_(WBf) * ref(WBf) * xi_(NUA) * xi_(NUB)
    X = 0
    for j in range(N):
        fat = np.ones_like(NUA, complex)
        for k in range(N):
            if k < j:
                fat = fat * t(ma[k], na[k], xa_(NUA, k)) * t(mb[k], nb[k], yb_(WBf, k + 1))
            elif k > j:
                fat = fat * t(ma[k], na[k], ya_(WA, k - 1)) * t(mb[k], nb[k], xb_(NUB, k))
        X = X + fat * C(ma[j], na[j], mb[j], nb[j], xa_(NUA, j), xb_(NUB, j), ya_(WA, j), yb_(WBf, j))
    I = np.sum(amp * (-1j * chi * gam ** 2 / np.pi) * X) * dv ** 3
    return A, B, A * B + I


def validar():
    print("[1/2] validacoes")
    t0 = time.time()
    ok = True
    # (a) kappa = 0: o mesmo que o codigo do regime lento (Brod-Combes ideal)
    sys.path.insert(0, _acima('calcular_infidelidade_N.py'))       # infidelidade_N/
    import calcular_infidelidade_N as lento
    for N, sig in [(1, 0.3), (5, 0.1), (20, 0.03)]:
        z = np.zeros((1, N), int)
        Fn, Fl = F_lote(z, z, sig, 0.0)[0], lento.F_lote(np.zeros((1, N)), np.zeros((1, N)), sig)[0]
        bom = abs(Fn - Fl) < 1e-10
        ok &= bom
        print(f"  [{'OK ' if bom else 'FALHOU'}] kappa=0 x regime lento (N={N}): {Fn:.10f} x {Fl:.10f}")
    if WB == 0:
        # (b') limite lento: forca bruta de ../../lento/dois_fotons.py com Delta_a != Delta_b
        sys.path.insert(0, os.path.join(_acima('lento', 'dois_fotons.py'), 'lento'))   # 2foton-Nsitio-termico/lento
        from dois_fotons import mus, F_de_mus
        rng = np.random.default_rng(3)
        for N, sig in [(1, 0.3), (2, 0.2), (3, 0.15)]:
            Da, Db = (gam / 2) * rng.normal(0, 0.3, (2, N))
            Fb = F_de_mus(mus(list(Da), list(Db), sig, L=90))
            Fr = _F_lote_estatico(Da[None], Db[None], sig)[0]
            bom = abs(Fb - Fr) < 2e-3
            ok &= bom
            print(f"  [{'OK ' if bom else 'FALHOU'}] estatico FFT x forca bruta, Delta_a != Delta_b "
                  f"(N={N}, sigma={sig}): {Fr:.6f} x {Fb:.6f}  (|dF|={abs(Fb - Fr):.1e}, L=90)")
        D = (gam / 2) * rng.normal(0, 0.3, (4, 6))
        dF = np.max(abs(_F_lote_estatico(D, D, 0.1) - lento.F_lote(D, D, 0.1)))
        bom = dF < 1e-10
        ok &= bom
        print(f"  [{'OK ' if bom else 'FALHOU'}] Delta_a = Delta_b reproduz o regime lento correlacionado: "
              f"|dF|={dF:.1e}")
    kap_t = 0.3          # acoplamento forte so para o teste ficar sensivel aos osciladores
    # (b) formula fatorada (FFT, chi -> inf) x Eqs. N9-N11 diretas (chi = 1e6)
    for na, nb, sig in ([] if WB == 0 else [([0], [1], 0.4), ([1, 0], [0, 2], 0.3)]):
        N = len(na)
        ma, mb, lam = _lambda_direto(na, nb, sig, kap_t)
        sd = (1 + abs(ma) ** 2 + abs(mb) ** 2 + abs(lam) ** 2 + abs(1 + ma + mb + lam) ** 2) / 20
        inel0 = globals()['INELASTICO']; globals()['INELASTICO'] = False   # o direto e so m = n
        Fn = F_lote(np.array([na]), np.array([nb]), sig, kap_t)[0]
        globals()['INELASTICO'] = inel0
        bom = abs(Fn - sd) < 2e-3
        ok &= bom
        print(f"  [{'OK ' if bom else 'FALHOU'}] fatorada x N9-N11 direto (N={N}, n_a={na}, n_b={nb}, "
              f"kappa={kap_t}): {Fn:.6f} x {sd:.6f}  (|dF|={abs(Fn - sd):.1e}, direto com L=101)")
    # (b2) soma em m (N23) com termos m != n: fatorada x N17-N20 literal, com omega_b = gamma e
    #      sigma grande para que os fotons deslocados ainda se sobreponham ao modo ideal
    if WB > 0 and INELASTICO:
        wb0 = WB; globals()['WB'] = 1.0
        for na, nb, sig in [([0], [0], 0.4), ([0, 0], [0, 0], 0.35), ([1, 0], [0, 1], 0.35)]:
            na, nb = np.array(na), np.array(nb)
            MA, MB = estados_finais(na, nb, sig)
            soma = 0.0
            for ma, mb in zip(MA, MB):
                A_, B_, m11 = _amplitudes_direto(na, nb, ma, mb, sig, kap_t)
                lam = -m11
                m00 = float((ma == na).all() and (mb == nb).all())
                m10 = A_ * (mb == nb).all(); m01 = B_ * (ma == na).all()
                soma += m00 + abs(m10) ** 2 + abs(m01) ** 2 + abs(lam) ** 2 + abs(m00 + m10 + m01 + lam) ** 2
            Fd = soma / 20
            Fn = F_lote(na[None], nb[None], sig, kap_t)[0]
            globals()['INELASTICO'] = False
            Fe = F_lote(na[None], nb[None], sig, kap_t)[0]
            globals()['INELASTICO'] = True
            bom = abs(Fn - Fd) < 2e-3
            ok &= bom
            print(f"  [{'OK ' if bom else 'FALHOU'}] N24 com m != n, fatorada x N17-N20 literal (omega_b=1, "
                  f"n_a={na.tolist()}, n_b={nb.tolist()}, {len(MA)} estados m): {Fn:.6f} x {Fd:.6f}  "
                  f"(|dF|={abs(Fn - Fd):.1e}; so m = n: {Fe:.6f})")
        globals()['WB'] = wb0
    # (c) convergencia da grade
    N, s = 5, sigma_chute(5)
    F1 = F_media(N, s, 1e-2)
    pts0, nmin0 = globals()['PTS'], globals()['N_MIN']
    globals()['PTS'], globals()['N_MIN'] = 2 * pts0, 2 * nmin0 + 1
    F2 = F_media(N, s, 1e-2)
    globals()['PTS'], globals()['N_MIN'] = pts0, nmin0
    bom = abs(F1 - F2) < 1e-6
    ok &= bom
    print(f"  [{'OK ' if bom else 'FALHOU'}] convergencia da grade (N=5, kappa=1e-2, resolucao x2): "
          f"|dF|={abs(F1 - F2):.1e}")
    if WB > 0:
        W, DM = tabela_fc(max(KAPS))
        print(f"  [info] kappa={max(KAPS):g}: g={g_de_kappa(max(KAPS)):.4f}, S=(2g/omega_b)^2="
              f"{(2 * g_de_kappa(max(KAPS)) / WB) ** 2:.2e}, corte |k-n|<={DM}, n<={n_teto()}")
    print(f"  {'todas as validacoes passaram' if ok else 'HA VALIDACOES FALHANDO'} "
          f"({_hms(time.time() - t0)})")
    return ok


# =====================================================================
#  Calculo
# =====================================================================
def _etapa(pool, nome, pares, desc):
    """Otimiza a lista de (N, kappa), salvando em data/ ao terminar. Se ja houver um arquivo
    da etapa com os mesmos (N, kappa), M, omega_b e nbar, reaproveita (retomada)."""
    caminho = os.path.join(PASTA, _nome(f'parcial_{nome}'))
    chave = np.array(pares, float)
    if os.path.exists(caminho):
        r = np.load(caminho)
        if (r['pares'].shape == chave.shape and np.allclose(r['pares'], chave) and int(r['M']) == M
                and float(r['WB']) == WB and float(r['NBAR']) == NBAR
                and bool(r['CALIBRAR_POLARON']) == CALIBRAR_POLARON
                and (float(r['DELTA']) if 'DELTA' in r.files else 0.0) == DELTA      # arquivos antigos: 0
                and (float(r['OMEGA0']) if 'OMEGA0' in r.files else 0.0) == OMEGA0
                and (float(r['FATOR_C']) if 'FATOR_C' in r.files else 1.0) == FATOR_C
                and ('INELASTICO' in r.files and bool(r['INELASTICO'])) == INELASTICO):
            print(f"{desc}: reaproveitado de {caminho}")
            return r['s'], r['F']
    s, F = _otimizar_lista(pool, pares, desc)
    os.makedirs(PASTA, exist_ok=True)
    np.savez(caminho, pares=chave, M=M, WB=WB, NBAR=NBAR, CALIBRAR_POLARON=CALIBRAR_POLARON,
             DELTA=DELTA, OMEGA0=OMEGA0, FATOR_C=FATOR_C, INELASTICO=INELASTICO, s=s, F=F)
    return s, F


def calcular(procs):
    with Pool(procs) as p:
        pares = [(N, k) for N in NS for k in KAPS]
        s, F = _etapa(p, 'grade', pares, '[2/2] grade (N, kappa)')
        sig_grade = s.reshape(len(NS), len(KAPS)); F_grade = F.reshape(len(NS), len(KAPS))

        # --- figura I2 (familia kappa0 N^-alpha): desativada ---
        # pares = [(N, KAPPA0 * N ** -a) for a in ALPHAS for N in NS]
        # s, F = _etapa(p, 'alpha', pares, '[3/4] familia kappa0 N^-alpha')
        # sig_alpha = s.reshape(len(ALPHAS), len(NS)); F_alpha = F.reshape(len(ALPHAS), len(NS))

    # --- aproximacao linear c(N) kappa (pontilhados): desativada ---

    i0 = int(np.where(KAPS == 0)[0][0])
    return dict(NS=NS, KAPS=KAPS, sig_grade=sig_grade, F_grade=F_grade,
                sig0=sig_grade[:, i0], F0=F_grade[:, i0],
                REGIME=str(REGIME), WB_NOMINAL=WB_NOMINAL if WB_NOMINAL is not None else WB,
                WB=WB, NBAR=NBAR, CALIBRAR_POLARON=CALIBRAR_POLARON, INELASTICO=INELASTICO, G=g_de_kappa(KAPS),
                DELTA=DELTA, OMEGA0=OMEGA0, FATOR_C=FATOR_C,
                DELTA_ATOMO=np.array([delta_atomo(k) for k in KAPS]),       # por kappa
                OMEGA_C=np.array([omega_c(k) for k in KAPS]),
                OMEGA_ID=np.array([omega_id(k) for k in KAPS]),
                M=M if (NBAR > 0 or WB == 0) else 1, SEED=SEED, gam=gam, K_SIG=K_SIG, PTS=PTS, N_MIN=N_MIN)


def diagnostico(sig_grade):
    """Validade do regime: lambda_q (rapido/intermediario) ou omega_b/sigma_otimo (lento)."""
    kmax = float(max(KAPS))
    if WB > 0:
        lq = NS * kmax * gam ** 2 / (4 * WB ** 2)
        print(f"  validade: quanta trocados por foton lambda_q = N kappa/(4 omega_b^2) <= {lq.max():.2e} "
              f"(kappa={kmax:g}, N={NS.max()}); termos desprezados ~ lambda_q^2 = {lq.max() ** 2:.1e}")
        if lq.max() > 0.1:
            print("  AVISO: lambda_q > 0.1 -- a truncagem em 1 quantum pode nao valer onde omega_b ~ sigma")
    else:
        razao = WB_NOMINAL / sig_grade[:, -1]
        print(f"  validade do limite estatico: omega_b/sigma_otimo = {razao.min():.2f} (N={NS[0]}) "
              f"... {razao.max():.2f} (N={NS[-1]})  (precisa ser << 1)")
        if razao.max() > 0.3:
            print("  AVISO: omega_b/sigma_otimo > 0.3 para os maiores N -- o oscilador se move durante o pacote")


def main(descricao=""):
    global NBAR
    ap = argparse.ArgumentParser(description=descricao or "Infidelidade x N com osciladores de frequencia omega_b.")
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--nbar', type=float, default=None, help=f"ocupacao termica (padrao: NBAR = {NBAR:g})")
    ap.add_argument('--sem-validar', action='store_true', help="pula as validacoes")
    A = ap.parse_args()
    if A.nbar is not None:
        NBAR = A.nbar
    modelo = "limite estatico (omega_b -> 0)" if WB == 0 else f"omega_b = {WB:g} gamma"
    print(f"regime {REGIME}: omega_b = {WB_NOMINAL:g} gamma, calculo: {modelo}, nbar = {NBAR:g}"
          + ("" if WB == 0 else f", polaron calibrado = {CALIBRAR_POLARON}, termos m != n = {INELASTICO}"))
    if WB > 0:
        print(("Delta_atomo = 4 g^2/omega_b" if CALIBRAR_POLARON else f"Delta_atomo = Delta = {DELTA:g}")
              + f", omega_c = Delta - {FATOR_C:g} x 4 g^2/omega_b + omega0 (omega0 = {OMEGA0:g}), "
              f"omega_id (ressonancia de t0) = Delta - 4 g^2/omega_b")
    print(f"N = {NS.tolist()}\n{len(KAPS)} valores de kappa"
          + (f", M = {M} amostras" if (NBAR > 0 or WB == 0) else ", banho no vacuo (sem Monte Carlo)"))
    if not A.sem_validar:
        validar()
    else:
        print("[1/2] validacoes: puladas")
    dados = calcular(A.procs)
    diagnostico(dados['sig_grade'])
    os.makedirs(PASTA, exist_ok=True)
    caminho = os.path.join(os.getcwd(), PASTA, _nome('inf_N'))
    np.savez(caminho, **dados)
    print(f"salvo: {caminho}")
    print(f"ok -- tempo total {_hms(time.time() - T_INICIO)}")
