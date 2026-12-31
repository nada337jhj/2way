"""키트 네트워크에 부품을 더했을 때의 예상 특성.

키트 회로는 뜯어 보지 않았다. CA의 세 값은 포칼 시트의 임피던스 곡선에 맞춘 추정(A, B)과 흔한 12 dB/oct 값(C)이다.
세 추정과 유닛의 불확실한 값을 모두 바꿔 보며, 어느 경우에도 고르게 나오는 부품을 고른다.
실행: python3 kit_mod.py
"""
import numpy as np, itertools
import amp as am, network as n
sel=slice(18,140,2); full=n.f; f=full[sel]; s=2j*np.pi*f; db=n.db; par=n.par
S=n.smooth[sel]
CA=dict(A=(.42,9.97,.11,4.37,1.64,.65,3.79,2.29),B=(.45,16.85,.18,4.01,.40,.78,3.83,4.08),C=(.39,9.7,.12,4.7,.40,.6,3.7,1.5))
def zw(le):
    o=n.s; n.s=s
    try: return n.z_woofer(le*1e-3)
    finally: n.s=o
def tz(re,fst): x=1j*(f/(fst*1e3)-(fst*1e3)/f); return re+3/(1+1.6*x)+s*2e-5
def tw(fst): x=s/(2*np.pi*fst*1e3); return x*x/(x*x+x/.8+1)
def filt(q,Lx=0,zob=None,Rx=0,Cx=None):
    L1,C1,Lw,C,L,Rs,re,fst=q; w=zw(Lw); wl=par(w,zob[0]+1/(s*zob[1]*1e-6)) if zob else w
    br=wl+s*Lx*1e-3+(.25 if Lx else 0); lo=par(br,1/(s*C1*1e-6)); zl=lo+s*L1*1e-3+.2; HL=lo/zl*wl/br
    t=tz(re,fst); tb=t+Rs+Rx+(1/(s*Cx*1e-6) if Cx else 0); b=par(s*L*1e-3+.25,tb); zh=1/(s*C*1e-6)+b
    return HL,b/zh*t/tb,par(zl,zh)
base={}
for c,q in CA.items():
    HL,HH,_=filt(q); raw=S-db(HL); i=np.argmin(abs(f-1900)); raw=np.where(f>1900,raw[i],raw)
    m=(f>7000)&(f<15000); lev=np.mean(S[m]-db(HH*tw(q[7]))[m]); base[c]=(raw,lev)
# 앰프: 주파수별 개방 이득과 출력 임피던스로 빠르게
E=am.amp(f,np.full(len(f),1e5+0j)); K=am.amp(f,np.full(len(f),4+0j)); Zo=4*(E/K-1)
def tot(c,pol,d=.02,bump=0,le=1,**kw):
    q=list(CA[c]); q[2]*=le; raw,lev=base[c]; HL,HH,Z=filt(q,**kw); x=s/(2*np.pi*7000); b=s/(2*np.pi*775)
    W=10**((raw+bump*np.exp(-(np.log2(f/4300)/.35)**2))/20)/(1+1.2*x+x*x)*(.6+b)/(1+b)*np.exp(-s*d/343)*HL
    T=pol*10**(lev/20)*tw(q[7])*HH; a=E*Z/(Z+Zo); return db((W+T)*a),np.abs(Z).min()
bd=(f>250)&(f<12000); ref=(f>300)&(f<3000); lf=np.gradient(np.log(f))
def score(y): y=y-y[ref].mean(); return np.sqrt(np.average(y[bd]**2,weights=lf[bd])),np.ptp(y[bd]),y
UN=[(.012,0,1),(.02,0,1),(.02,3,1),(.028,0,1),(.02,0,1.8)]
def robust(pol,**kw):
    o=[];z=9
    for c in CA:
        for d,bu,le in UN:
            y,zm=tot(c,pol,d,bu,le,**kw); r=score(y); o.append(r[0]); z=min(z,zm)
    return np.mean(o)+.5*np.max(o),np.mean(o),np.max(o),z
R=[]
for Lx,zob,Rx,Cx,pol in itertools.product((0,.22,.33,.39,.47,.56),(None,(3.3,10),(3.3,15),(4.7,15)),(0,1,1.5,2.2,3.3,4.7),(None,10,22),(1,-1)):
    R.append((robust(pol,Lx=Lx,zob=zob,Rx=Rx,Cx=Cx),dict(Lx=Lx,zob=zob,Rx=Rx,Cx=Cx),pol))
R.sort(key=lambda r:r[0][0]); print('--- 전체 상위'); [print('%.2f 평균%.2f 최악%.2f Z%.2f'%r[0],r[1],r[2]) for r in R[:8]]
def nparts(k): return (k['Lx']>0)+(2 if k['zob'] else 0)+(k['Rx']>0)+(k['Cx'] is not None)
for m in range(0,4): r=next(r for r in R if nparts(r[1])==m); print('부품',m,'%.2f 평균%.2f 최악%.2f Z%.2f'%r[0],r[1],r[2])
pts=(100,200,300,500,1000,1500,2000,3000,4000,5000,7000,10000,15000)
def show(l,pol,**kw):
    for c in CA:
        y,zm=tot(c,pol,**kw);sc,pp,y=score(y);print(f'{l} {c}',' '.join(f'{x}:{np.interp(x,f,y):+.1f}' for x in pts),'폭 %.1f Z %.1f'%(pp,zm))
show('그대로, 트위터 정방향',1);show('그대로, 트위터 역방향',-1)
for m in(1,2,3): r=next(r for r in R if nparts(r[1])==m); show(f'부품{m}',r[2],**r[1])
