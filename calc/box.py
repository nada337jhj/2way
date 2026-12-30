import numpy as np
fs,qes,qms,vas,re,sd,xmax,bl,mms=56,0.61,7.0,12.0,3.3,127e-4,4.0,5.4,15.2e-3
rs=0.3 # crossover coil + cable
rho,c=1.2,343
f=np.geomspace(15,400,3000);w=2*np.pi*f;s=1j*w
cms=1/((2*np.pi*fs)**2*mms);rms=2*np.pi*fs*mms/qms
def sim(vb,fb,ql=10,vin=2.83):
    cab=vb*1e-3/(rho*c*c);
    if fb:
        wb=2*np.pi*fb;map_=1/(wb*wb*cab);ral=ql/(wb*cab);
        yb=s*cab+1/ral+1/(s*map_)
    else: yb=s*cab+1/(1e9)
    zb=1/yb
    zm=s*mms+rms+1/(s*cms)+bl**2/(re+rs)+sd**2*zb
    v=vin*bl/(re+rs)/zm
    ud=sd*v
    p=ud*zb
    uo=s*cab*p if True else ud  # net output = -(flow into compliance)
    pr=rho*w*np.abs(uo)/(2*np.pi)
    spl=20*np.log10(pr/2e-5)
    up=np.abs(p/(s*map_)) if fb else 0*f
    return spl,np.abs(v/w)*1000*np.sqrt(2),up
def rep(vb,fb):
    spl,x,up=sim(vb,fb);ref=np.interp(300,f,spl)
    i=np.argmax(spl>ref-3);j=np.argmax(spl>ref-10)
    # max power for xmax above fb*0.85
    m=f>(fb*0.9 if fb else 20);px=(xmax/ x[m].max())**2*2.83**2/4
    # port velocity at 30W in 68mm id
    v30=up*np.sqrt(30*4)/2.83*np.sqrt(2)
    return f"vb {vb} fb {fb}: ref {ref:.1f} F3 {f[i]:.0f} F10 {f[j]:.0f} peak {spl.max()-ref:+.1f} at {f[spl.argmax()]:.0f}; Pxmax {px:.0f}W; port 68mm v@30W {v30.max()/(np.pi*.034**2):.0f} m/s"
print(rep(20,0));print(rep(40,0))
for vb in(22,26,30,34,38):
    for fb in(38,41,44,48): print(rep(vb,fb))
for d,L in((68,0),(68,80),(68,100),(68,120),(75,120),(75,150)):
    a=np.pi*(d/2000)**2;Le=L/1000+0.018*(L==0)+0.85*d/2000+0.61*d/2000
    print(d,L,{vb:round(c/2/np.pi*np.sqrt(a/(vb*1e-3*Le)),1) for vb in(26,28,30,34)})
