# Figura 2: regime rapido (omega_b = 10 gamma), mesmo nbar, com o regime lento sobreposto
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
gam,Delta,g,sig=1.0,0.0,0.03,0.1; Ns=[1,2,5,10]
nmax=80; n=np.arange(nmax)
def setup(wb,kT):
    nbar=1/np.expm1(wb/kT); p=nbar**n/(nbar+1)**(n+1)
    tn=lambda nu: 1-gam/(gam/2+1j*(Delta+2*g*n[:,None]-np.atleast_1d(nu)[None,:]))
    tbar=lambda nu:p@tn(nu)
    Dref=brentq(lambda v: tbar(v)[0].imag, Delta-0.05, Delta+2*g*nbar+0.3)
    t0=lambda nu: 1-gam/(gam/2+1j*(Dref-nu))
    def eta_C(wc,N,M=161):
        w=np.linspace(wc-6*sig,wc+6*sig,M); xi2=np.exp(-(w-wc)**2/(2*sig**2)); xi2/=xi2.sum()
        T=tn(w); a=np.conj(t0(w)); C=np.sum(xi2*(a*(p@T))**N)
        K=(T*p[:,None]).T@np.conj(T); eta=np.real(xi2@((a[:,None]*np.conj(a)[None,:]*K)**N)@xi2)
        return eta,C
    return nbar,p,Dref,t0,eta_C
wcs=np.linspace(-3,3,301)
# lento (referencia anterior) e rapido com o mesmo nbar
nbS,_,DS,_,ecS=setup(0.01,0.02)
wbF=10.0; kTF=wbF/np.log(1+1/nbS)
nbF,pF,DF,t0F,ecF=setup(wbF,kTF)
print(f"rapido: wb={wbF} kT={kTF:.3f} nbar={nbF:.4f} Dref={DF:.5f}; lento nbar={nbS:.4f} Dref={DS:.5f}")
print("mesma T do lento (kT=0.02): nbar =",1/np.expm1(wbF/0.02))
resF={N:np.array([ecF(w,N) for w in wcs]) for N in Ns}
resS={N:np.array([ecS(w,N) for w in wcs]) for N in Ns}
for N in Ns:
    d=np.max(abs(resF[N]-resS[N])); e,C=ecF(DF,N)
    print(f"N={N}: max|rapido-lento|={d:.1e}  na linha: eta={e:.4f} |C|={abs(C):.4f} F={(1+e+C.real)/3:.4f}")
cols=CN
fig,ax=plt.subplots(2,2,figsize=FIGSIZE)
for N in Ns:
    e=resF[N][:,0].real; C=resF[N][:,1]; eS=resS[N][:,0].real; CS=resS[N][:,1]; c=cols[N]; s=slice(None,None,12)
    ax[0,0].plot(wcs,e,c,label=f'$N={N}$'); ax[0,0].plot(wcs[s],eS[s],c+'o',ms=MS,mfc='none',mew=0.6)
    ax[0,1].plot(wcs,abs(C),c,label=f'$N={N}$'); ax[0,1].plot(wcs[s],abs(CS)[s],c+'o',ms=MS,mfc='none',mew=0.6)
    ax[1,0].plot(wcs,(1+e+C.real)/3,c,label=f'$N={N}$'); ax[1,0].plot(wcs,(1+e+abs(C))/3,c+'--',lw=1)
    ax[1,0].plot(wcs[s],((1+eS+CS.real)/3)[s],c+'o',ms=MS,mfc='none',mew=0.6)
    ax[1,1].plot(wcs,np.angle(C)/np.pi,c,label=fr'$\arg C$, $N={N}$'); ax[1,1].plot(wcs[s],(np.angle(CS)/np.pi)[s],c+'o',ms=MS,mfc='none',mew=0.6)
ax2=ax[1,1].twinx(); ax2.plot(wcs,np.unwrap(np.angle(t0F(wcs)))/np.pi % 2,color='gray',lw=2.5,alpha=0.35)
ax2.set_ylabel(r'fase ideal de 1 sítio $\arg t_0/\pi$ (cinza)',color='gray')
ax2.tick_params(axis='y',colors='gray'); ax2.set_ylim(-0.05,2.05)
ax[1,0].axhline(2/3,color='gray',ls=':',lw=0.6); ax[1,1].set_ylim(-1.05,1.05)
ax[0,0].set_ylabel(r'$\eta$ (população no modo ideal)'); ax[0,1].set_ylabel(r'$|C|$ (coerência)')
ax[1,0].set_ylabel(r'$\bar F$ (cheia) e com correção de fase (tracejada)'); ax[1,1].set_ylabel(r'erro de fase $\arg C/\pi$')
for a_ in ax.flat:
    a_.set_xlabel(r'$\omega_c/\gamma$'); a_.axvline(DF,color='gray',lw=0.5,ls=':'); a_.legend(fontsize=LEGENDA_FS)
fig.suptitle(fr'Regime rápido, $g(1-A_z)\,b^\dagger b$: $\omega_b={wbF:g}\gamma$, $g={g}\gamma$, $k_BT={kTF:.1f}\hbar\gamma$ ($\bar n={nbF:.2f}$), $\sigma={sig}\gamma$, $\Delta_{{\rm ref}}={DF:.3f}\gamma$'
             '\n(círculos: regime lento, $\\omega_b=0{,}01\\gamma$, mesmo $\\bar n$)',fontsize=TITULO_FS)
plt.tight_layout()
for ext in FORMATOS:
    plt.savefig(f'fig_rapido.{ext}',dpi=DPI,bbox_inches='tight')