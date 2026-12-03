"""Regime rápido: omega_b >> gamma (omega_b = 10 gamma).
Infidelidade x N (fig. I1) com o modelo de matriz_S_N_sitios_osciladores.pdf (2N osciladores
identicos e independentes, atomos identicos, fidelidade de BC Eqs. N23-N25).
Soma em m da Eq. (N24) truncada em 1 quantum (e pares com sum D = 0 se n > 0).

Parametrizacao das frequencias (atomo na linha nua, pacote na ressonancia vestida):
    Delta    = DELTA = 0                               linha nua de cada atomo
    omega_c  = Delta - 4 g^2/omega_b + OMEGA0          centro do pacote de entrada
    omega_id = Delta - 4 g^2/omega_b                   ressonancia de t0 no pacote ideal r(w) xi(w),
                                                       r = t0^N, t0 = -Gamma0*/Gamma0,
                                                       Gamma0(w) = gamma/2 + i(omega_id - w)
com g = (gamma/4) sqrt(kappa/(2 nbar + 1)), entao omega_c depende de kappa. OMEGA0 = 0 poe o pacote
na linha de fonon zero; e equivalente (por translacao de todas as frequencias) a calibracao antiga
Delta = 4 g^2/omega_b, omega_c = 0, e da o mesmo F. Para OMEGA0 != 0 o pacote fica dessintonizado
da linha de fonon zero, e omega_id continua nela.

Uso:
    python calcular_rapido.py --procs 8
    python calcular_rapido.py --nbar 1 --sem-validar
Saida: data/inf_N_rapido_nbar{NBAR}.npz  ->  python plotar_rapido.py
Parametros comuns (kappa, N, numericos): nucleo_omegab.py.
"""
import nucleo_omegab as nucleo

OMEGA_B = 10.0          # omega_b / gamma deste regime
DELTA = 0.0             # Delta: linha nua dos atomos
OMEGA0 = 0.0            # omega_c - (Delta - 4 g^2/omega_b): dessintonia do pacote em relacao a linha de fonon zero
nucleo.configurar('rapido', wb_nominal=OMEGA_B, wb_modelo=OMEGA_B,
                  calibrar_polaron=False, delta=DELTA, omega0=OMEGA0)

if __name__ == '__main__':
    nucleo.main("Infidelidade x N, regime rapido (omega_b >> gamma).")
