"""6V6 푸시풀 파워앰프(소리전자 '잊어야한다면')의 소신호 계산: 출력 저항, 주파수 특성, 스피커와 합친 결과.

회로도의 값: 첫 단 47k와 100pF, 캐소드 1k, 귀환 100k와 200pF(16옴 탭), LTP 56k, 6V6 5극관 접속, 8k PP.
관의 gm, rp와 출력 트랜스의 누설, 권선 저항은 회로도에 없어 가정한 값이다.
실행: python3 amp.py
"""
import numpy as np, network as n
def par(*a): return 1/sum(1/x for x in a)
def amp(f,Zspk,gm=3.8e-3,rp=55e3,mu=100,ra=62e3,Cf=200e-12,Rf=100e3,Cc=100e-12,Lleak=20e-3,Lp=60,rprim=300,rsec=.15,Cg=50e-12):
    s=2j*np.pi*f; Rk=1e3
    # 첫 단: 판 부하 47k || 100pF || 다음 단 입력
    Z1=par(47e3+0*s,1/(s*(Cc+15e-12)),1e6+0*s)
    # LTP 차동
    Z2=par(56e3+0*s,150e3+0*s,1/(s*Cg)); A2=mu*Z2/(Z2+ra)
    N4=np.sqrt(8000/4)   # 판-판 : 4옴 탭
    # 출력단: 차동 그리드전압 vg -> 전류 gm*vg/2, 내부저항 2rp, Lp 병렬, 누설 직렬
    # 미지수: v1(첫단 판전압), vk(캐소드), E(4옴 탭 유도전압), Is
    out=[]
    for i,w in enumerate(s):
        a=np.zeros((4,4),complex); b=np.zeros(4,complex)
        Zf=1/(1/Rf+w*Cf); Zs=Zspk[i]
        # 삼극관: i1=(mu*(vin-vk)+(vp-vk))/ra, vp=-i1*Z1   -> i1*(ra+Z1)=mu*vin-(mu+1)*vk
        a[0]=[ra+Z1[i],mu+1,0,0]; b[0]=mu
        # 캐소드 노드: i1 = vk/Rk + (vk-v16)/Zf ; v16=2E-Is*rsec
        a[1]=[1,-(1/Rk+1/Zf),2/Zf,-rsec/Zf]
        # 출력단: Ip=gm/2*vg - Vp/(2rp||Lp) ; Vp=E*N4+Ip2*(rprim+s Lleak), Ip2=Is/N4 ; vg=A2*v1 (부호는 부귀환이 되게)
        Y=1/(2*rp)+1/(w*Lp)
        # Is/N4 = -gm/2*A2*(-i1*Z1)*(-1)... 위상은 v16이 vin과 같은 부호
        a[2]=[-gm/2*A2[i]*Z1[i],0,Y*N4,1/N4+Y*(rprim+w*Lleak)/N4]
        # 부하
        a[3]=[0,0,1,-(rsec+Zs)]
        x=np.linalg.solve(a,b); out.append(x[3]*Zs)
    return np.array(out)
f=n.f; db=n.db
def zo(f0,**k):
    f1=np.array([f0]); a=amp(f1,np.array([4.+0j]),**k)[0]; b=amp(f1,np.array([1e5+0j]),**k)[0]; return 4*(b/a-1)
if __name__=='__main__':
    q=np.array([30,100,1000,5000,8000,10000,15000,20000.]); R=np.full(len(q),4.+0j)
    A=amp(q,R); O=amp(q,R,Rf=1e12,Cf=0)
    print('이득(4옴) %.1f, 무귀환 %.0f, 귀환량 %.1f dB'%(abs(A[2]),abs(O[2]),db(O[2]/A[2])))
    print('저항부하 응답',' '.join(f'{int(a)}:{b:+.1f}' for a,b in zip(q,db(A/A[2]))))
    print('출력저항',' '.join(f'{int(x)}Hz {zo(x).real:.2f}{zo(x).imag:+.2f}j' for x in(50,100,1000,5000,10000)))
    rng=np.random.default_rng(1); Z=[];G=[];H=[]
    for _ in range(400):
        k=dict(gm=rng.uniform(2.8,4.6)*1e-3,rp=rng.uniform(40,80)*1e3,mu=rng.uniform(90,105),ra=rng.uniform(55,85)*1e3,Lleak=rng.uniform(5,40)*1e-3,rprim=rng.uniform(150,450),rsec=rng.uniform(.08,.3),Lp=rng.uniform(30,120),Cg=rng.uniform(30,90)*1e-12)
        Z.append([abs(zo(x,**k)) for x in(70,1000)]); A=amp(q,R,**k); G.append(db(A/A[2])); H.append(db(amp(q[2:3],R[:1],Rf=1e12,Cf=0,**k)[0]/A[2]))
    print('출력저항 범위(10~90%%) 70Hz %.2f~%.2f, 1kHz %.2f~%.2f'%(*np.quantile(np.array(Z)[:,0],[.1,.9]),*np.quantile(np.array(Z)[:,1],[.1,.9])),'귀환 %.0f~%.0f dB'%tuple(np.quantile(H,[.1,.9])))
    for j,x in enumerate(q): print(int(x),'%.1f ~ %.1f'%tuple(np.quantile(np.array(G)[:,j],[.1,.9])),end=' | ')
    print()
    for name,(r2,r3) in n.SWITCH.items():
        w,t,z,_=n.run({**n.P,'R2':r2,'R3':r3}); a=amp(f,z); a=a/abs(np.interp(1000,f,abs(a)))
        y=db((w+t)*a); y0=db((w+t)*n.amp(z)); band=(f>250)&(f<10000); m=y[(f>300)&(f<3000)].mean(); m0=y0[(f>300)&(f<3000)].mean()
        g=lambda lo,hi,v,mm:v[(f>=lo)&(f<hi)].mean()-mm
        print(name,'|',' '.join(f'{l}-{h}: {g(l,h,y,m):+.1f}({g(l,h,y0,m0):+.1f})' for l,h in((250,700),(700,1500),(1500,3000),(3000,6000),(6000,10000),(10000,15000),(15000,20001))),'폭 %.1f'%(np.ptp(y[band])))
