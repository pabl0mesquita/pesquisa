# Figura 1: regime lento, acoplamento b^dag b, N sitios, banho termico (formato da Figura L1)
import numpy as np
from scipy.optimize import brentq
import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ----- ESTILO (igual ao de 1foton-nsitio-termico/{rapido,lento}/plotar*.py) -----
FORMATOS = ['png']
DPI = 300
RC = {
    'font.size': 10,
    'font.family': 'serif',
    'font.serif': ['Latin Modern Roman', 'CMU Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'axes.linewidth': 1.0,
    'axes.unicode_minus': False,
    'axes.formatter.use_mathtext': True,
    'svg.fonttype': 'path',
    'lines.linewidth': 1.2,
}
FONTES_EXTRA = '/usr/share/texmf/fonts/opentype/public/lm/lmroman10-*.otf'
for _f in glob.glob(FONTES_EXTRA):      # Latin Modern do TeX nao esta no caminho do matplotlib
    font_manager.fontManager.addfont(_f)
plt.rcParams.update(RC)
CN = {1: 'k', 2: 'b', 5: 'r', 10: 'g', 20: 'm'}   # cor por numero de sitios N
LEGENDA_FS = 7
TITULO_FS = 10
MS = 2.5
FIGSIZE = (10, 7.2)

gam=1.0; Delta=0.0; wb=0.01; kT=0.02; g=0.03; sig=0.1; Ns=[1,2,5,10]
nbar=1/np.expm1(wb/kT); nmax=80; n=np.arange(nmax); p=nbar**n/(nbar+1)**(n+1)
def tn(nu):  # (nmax, len(nu))
    nu=np.atleast_1d(nu); return 1-gam/(gam/2+1j*(Delta+2*g*n[:,None]-nu[None,:]))
def tbar(nu): return p@tn(nu)
# referencia: frequencia em que o atomo real da fase pi (Im tbar=0, Re<0)
nus=brentq(lambda v: tbar(v)[0].imag, Delta-0.05, Delta+2*g*nbar+0.3)
Dref=nus   # referencia: ponto em que o atomo real (media termica) da fase pi
def t0(nu): return 1-gam/(gam/2+1j*(Dref-nu))
u=4*g/gam
print(f"nbar={nbar:.3f} sum p={p.sum():.15f} Dref={Dref:.5f} (Delta+2g nbar={Delta+2*g*nbar:.5f}) tbar(Dref)={tbar(Dref)[0]:.5f}")

def eta_C(wc,N,M=161):
    w=np.linspace(wc-6*sig,wc+6*sig,M); dw=w[1]-w[0]
    xi2=np.exp(-(w-wc)**2/(2*sig**2)); xi2/=xi2.sum()
    T=tn(w); a=np.conj(t0(w))
    C=np.sum(xi2*(a*(p@T))**N)
    K=(T*p[:,None]).T@np.conj(T)          # K(w,w') = sum_n p_n t_n(w) t_n*(w')
    Mx=(a[:,None]*np.conj(a)[None,:]*K)**N
    eta=np.real(xi2@Mx@xi2)
    return eta,C

# checagem: N=2, soma explicita sobre configuracoes (n1,n2) vs fatorizacao
wc=0.05; w=np.linspace(wc-6*sig,wc+6*sig,161); xi2=np.exp(-(w-wc)**2/(2*sig**2)); xi2/=xi2.sum()
T=tn(w); a=np.conj(t0(w)); eta_ex=0; C_ex=0
for i in range(40):
    for j in range(40):
        Cn=np.sum(xi2*a**2*T[i]*T[j]); eta_ex+=p[i]*p[j]*abs(Cn)**2; C_ex+=p[i]*p[j]*Cn
e2,c2=eta_C(wc,2); print(f"check N=2: eta {eta_ex:.10f} vs {e2:.10f}; C {C_ex:.8f} vs {c2:.8f}")

wcs=np.linspace(-3,3,301)
res={N:np.array([eta_C(w_,N) for w_ in wcs]) for N in Ns}
# formula fechada de pacote estreito na linha
C1=np.sum(p*np.conj(t0(Dref))*tn(Dref)[:,0])
print("C1 =",C1, " |C1|=",abs(C1), " aproximacao 1-2u^2 nbar(nbar+1)=",1-2*u**2*nbar*(nbar+1))
for N in Ns:
    eta,C=eta_C(Dref,N); F=(1+eta.real+C.real)/3
    print(f"N={N}: eta={eta.real:.4f} |C|={abs(C):.4f} argC/pi={np.angle(C)/np.pi:+.4f} F={F:.4f}  fechada (2+Re C1^N)/3={(2+(C1**N).real)/3:.4f}  Fcorr={(1+eta.real+abs(C))/3:.4f} (2+|C1|^N)/3={(2+abs(C1)**N)/3:.4f}")
    print(f"     min eta={res[N][:,0].real.min():.4f}  min|C|={abs(res[N][:,1]).min():.4f} max|argC|/pi={np.abs(np.angle(res[N][:,1])).max()/np.pi:.3f}")

cols=CN
fig,ax=plt.subplots(2,2,figsize=FIGSIZE)
for N in Ns:
    e=res[N][:,0].real; C=res[N][:,1]
    ax[0,0].plot(wcs,e,cols[N],label=f'$N={N}$')
    ax[0,1].plot(wcs,abs(C),cols[N],label=f'$N={N}$')
    ax[1,0].plot(wcs,(1+e+C.real)/3,cols[N],label=f'$N={N}$')
    ax[1,0].plot(wcs,(1+e+abs(C))/3,cols[N]+'--',lw=1)
    ax[1,1].plot(wcs,np.unwrap(np.angle(C))/np.pi,cols[N],label=fr'$\arg C$, $N={N}$')
ax2=ax[1,1].twinx(); ax2.plot(wcs,np.unwrap(np.angle(t0(wcs)))/np.pi % 2,color='gray',lw=2.5,alpha=0.35)
ax2.set_ylabel(r'fase ideal de 1 sítio $\arg t_0/\pi$ (cinza)',color='gray')
ax2.tick_params(axis='y',colors='gray'); ax2.set_ylim(-0.05,2.05)
ax[1,0].axhline(2/3,color='gray',ls=':',lw=0.6); ax[1,1].set_ylim(-1.05,1.05)
ax[0,0].set_ylabel(r'$\eta$ (população no modo ideal)'); ax[0,1].set_ylabel(r'$|C|$ (coerência)')
ax[1,0].set_ylabel(r'$\bar F$ (cheia) e com correção de fase (tracejada)'); ax[1,1].set_ylabel(r'erro de fase $\arg C/\pi$')
for a_ in ax.flat:
    a_.set_xlabel(r'$\omega_c/\gamma$'); a_.axvline(Dref,color='gray',lw=0.5,ls=':'); a_.legend(fontsize=LEGENDA_FS)
fig.suptitle(fr'Acoplamento $g(1-A_z)\,b^\dagger b$: $\omega_b={wb}\gamma$, $g={g}\gamma$, $k_BT={kT}\hbar\gamma$ ($\bar n={nbar:.2f}$), $\sigma={sig}\gamma$, $\Delta_{{\rm ref}}={Dref:.3f}\gamma$',fontsize=TITULO_FS)
plt.tight_layout()
for ext in FORMATOS:
    plt.savefig(f'fig_N1.{ext}',dpi=DPI,bbox_inches='tight')