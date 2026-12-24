import sys,os,subprocess,numpy as np,cv2
cv2.setNumThreads(1)
DIR=os.path.dirname(os.path.abspath(__file__))+'/'; ld=lambda n:np.asarray(np.load(DIR+n+'.npy',mmap_mode='r'))
K,FPS=int(os.environ.get('K','2')),int(os.environ.get('FPS','60')); W,H=1080*K,1920*K; S=1194/1080; OY=254; CW,CH=1194,2123
bg,star,santa,m1,m2,bgm,text,fgs=[ld(n) for n in('bg2','star','santa2','masks','masks2','bgm','text2','fg_snow')]
star=star.copy(); star[OY+520:]=0; fgs=fgs.astype('f4')
GOLD=np.array([88,178,255],'f4'); WARM=np.array([150,214,255],'f4')  # BGR
fl_=lambda v:float(v) if np.ndim(v)==0 else v
ss=lambda a,b,x:fl_((lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1)))
def ez(a,b,x): u=np.clip((x-a)/(b-a),0,1); return fl_(u*u*u*(u*(6*u-15)+10))
bump=lambda t,c,l,r:float(np.exp(-((t-c)/(l if t<c else r))**2))
gb=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
# full/low-res grids in canvas space
X,Y=np.meshgrid(((np.arange(W,dtype='f4')+.5)/K-.5)*S,((np.arange(H,dtype='f4')+.5)/K-.5)*S)
Q=4; lx,ly=np.meshgrid((np.arange(1080//Q,dtype='f4')*Q+1.5)*S,(np.arange(1920//Q,dtype='f4')*Q+1.5)*S)
up=lambda a:cv2.resize(np.float32(a),(W,H),interpolation=cv2.INTER_CUBIC)
lin=lambda im,x,y,b=cv2.BORDER_REPLICATE:cv2.remap(im,np.float32(x),np.float32(y),cv2.INTER_LINEAR,borderMode=b)
cub=lambda im,x,y,b=cv2.BORDER_REPLICATE:cv2.remap(im,np.float32(x),np.float32(y),cv2.INTER_CUBIC,borderMode=b)
R=np.random.default_rng(11)
def tile(n,cells,seed):   # tileable smooth noise 0..1
    r=np.random.default_rng(seed); o=np.zeros((n,n),'f4'); a=1;tot=0
    for c in cells:
        g=r.random((c,c)).astype('f4'); g=np.pad(g,2,mode='wrap'); k=n//c
        z=cv2.resize(g,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)[2*k:2*k+n,2*k:2*k+n]; o+=a*z; tot+=a; a*=.55
    o/=tot; return np.clip((o-o.min())/(o.max()-o.min()),0,1)
N1=tile(512,(4,8,16,32,64),1); N2=tile(512,(8,16,32),2)
fogp=np.dstack([N1,N2])
nz=lambda k,x,y:cv2.remap(fogp[...,k],(x%512).astype('f4'),(y%512).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
cell=np.random.default_rng(3).random((90,54)).astype('f4'); starph=cv2.resize(cell,(CW,CH),interpolation=cv2.INTER_NEAREST)
C=(700.,1100.)            # camera target: the gift sack
def cam(t): return 1+.062*ez(.2,6.7,t)-.040*ez(7.3,9.6,t)+.008*ss(9.4,12,t)
def swx(t): return float(5*np.sin(2*np.pi*t/12))
def proj(x,y,t,d):  # canvas point -> output pixel at depth d
    z=1+(cam(t)-1)*d; return (C[0]+(x-C[0])*z+swx(t)*d)/S,(C[1]+(y-C[1])*z)/S
def inv(gx,gy,t,d):
    z=1+(cam(t)-1)*d; return C[0]+(gx-swx(t)*d-C[0])/z,C[1]+(gy-C[1])/z
def glow(t):
    return -.42*(1-ss(.25,1.7,t))+.10*np.sin(2*np.pi*t/2.3)+.42*bump(t,3.5,.45,.8)+.6*bump(t,5.0,.5,.8)+.86*bump(t,7.0,.55,1.1)+.18*ss(7.5,9.5,t)
breath=lambda t:float(.5-.5*np.cos(2*np.pi*(t-.2)/3.7))
def splat(x,y,a,sig,scale=1):
    w,h=W//scale,H//scale; q0=K/scale; x=(x+.5)*q0-.5; y=(y+.5)*q0-.5; b=np.zeros((h+2,w+2),'f4'); s=0
    k=(x>=0)&(y>=0)&(x<w-1)&(y<h-1); x,y,a=x[k],y[k],a[k]; i,j=x.astype(int),y.astype(int); fx,fy=x-i,y-j
    for dx,dy,q in((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),(0,1,(1-fx)*fy),(1,1,fx*fy)): np.add.at(b,(j+dy,i+dx),(q*a).astype('f4'))
    s=sig*q0; b=gb(b[:h,:w],s)*(2*np.pi*s*s+.6); return b if scale==1 else cv2.resize(b,(W,H),interpolation=cv2.INTER_LINEAR)
# ---- snowfall: five depths (count, sigma, fall px/s, sway, opacity, parallax, res)
SN=[(650,.8,70,8,.6,.4,1),(330,1.2,115,14,.8,.8,1),(150,1.9,185,22,.8,1.2,1),(40,3.6,285,34,.5,1.7,2),(9,13,430,50,.13,2.4,4)]
SP=[(R.random((n,5))) for n,*_ in SN]
def snow(t,k):
    n,sg,v,sw,op,d,sc=SN[k]; r=SP[k]; o=0; subs=3 if k in(2,3,4) else 1
    for q in range(subs):
        tt=t+(q/subs)*(.5/60); sp=v*(.75+.5*r[:,2])
        x=(r[:,0]*(1080+160)+tt*(v*.16)+sw*np.sin(tt*(.6+.7*r[:,3])+r[:,4]*6.28))%(1080+160)-80
        y=(r[:,1]*(1920+160)+tt*sp)%(1920+160)-80
        z=1+(cam(t)-1)*d; x=(x-633)*z+633; y=(y-995)*z+995
        o=o+splat(x,y,op*(.55+.45*r[:,3])/subs,sg,sc)
    return o
# ---- golden dust leaving the sack
ND=520; dr=R.random((ND,8)); life=2.2+2.6*dr[:,0]
def sched(u):   # birth-time distribution: gentle start, peak with the reveal, fading at the end
    tt=np.linspace(-3,10.6,800); w=.55+.5*np.exp(-((tt-3.5)/.8)**2)+.7*np.exp(-((tt-5)/.8)**2)+2.6*np.exp(-((tt-7)/.7)**2); w*=1-.75*ss(8.6,10.4,tt)
    c=np.cumsum(w); return np.interp(u,c/c[-1],tt)
born=sched(dr[:,1]); ang=dr[:,2]*6.283; rad=np.sqrt(.35+.65*dr[:,3]); dx0=405+rad*245*np.cos(ang); dy0=OY+800+rad*300*np.sin(ang)
def dust(t):
    a=t-born; k=(a>0)&(a<life); a=a[k]; r=dr[k]; u=a/life[k]; ph=r[:,4]*6.28; burst=np.exp(-((born[k]-7)/.7)**2)
    vx=np.cos(ang[k])*(26+60*burst); vy=np.sin(ang[k])*16-34-46*r[:,5]-50*burst
    e=(1-np.exp(-a*.9))/.9
    x=dx0[k]+vx*e+16*np.sin(a*1.3+ph)+7*np.sin(a*3.1+ph*2); y=dy0[k]+vy*a*.8+11*np.cos(a*1.1+ph)
    al=np.minimum(a/.35,1)*(1-u)**1.2*(.6+.4*np.sin(a*(5+6*r[:,6])+ph*3)); x,y=proj(x,y,t,1.05+.25*0); s=r[:,7]
    o=0
    for lo,hi,sg,g,sc in((0,.6,.95,.95,1),(.6,.92,1.7,.95,1),(.92,1.01,4.2,.55,2)):
        q=(s>=lo)&(s<hi); o=o+splat(x[q],y[q],al[q]*g,sg,sc)
    return o
# embers that hang around the sack in the poster, now drifting
ae=R.random((120,7)); aa=np.pi*(.62+.95*ae[:,0]); ar=1+.42*ae[:,1]**1.6
def halo(t):
    L_=3.2+3*ae[:,2]; a=(t+ae[:,3]*20)%L_; u=a/L_; p=ae[:,4]*6.28
    x=400+345*ar*np.cos(aa)-9*a+13*np.sin(a*1.1+p); y=OY+770+400*ar*np.sin(aa)*1.0-17*a+9*np.cos(a*1.4+p); x,y=proj(x,y,t,.95)
    al=np.sin(np.pi*u)**.8*(.62+.38*np.sin(a*(4+5*ae[:,5])+p*3)); q=ae[:,6]; o=0
    for lo,hi,sg,g,sc in((0,.55,1.0,.8,1),(.55,.9,1.9,.9,1),(.9,1.01,3.4,.8,1)):
        k=(q>=lo)&(q<hi); o=o+splat(x[k],y[k],al[k]*g,sg,sc)
    k=q>.86; return o+.30*splat(x[k],y[k],al[k],10,4)
# chimney embers (they are in the poster, frozen; here they rise)
ce=R.random((46,5))
def embers(t):
    L_=1.8+1.4*ce[:,0]; a=(t+ce[:,1]*9)%L_; u=a/L_; x=1100+ce[:,2]*85+14*np.sin(a*2.4+ce[:,3]*6.28)-10*a; y=OY+1035-a*(75+60*ce[:,4])
    x,y=proj(x,y,t,.6); return splat(x,y,np.minimum(a/.2,1)*(1-u)*(.6+.4*np.sin(a*9+ce[:,3]*9))*.85,1.0)
# ---- the golden ribbon: sack -> headline -> behind Santa -> MERRY CHRISTMAS -> Foram logo
KP=np.array([(7.00,520,800),(7.18,540,640),(7.36,560,470),(7.55,640,418),(7.80,840,436),(8.05,1045,428),(8.22,1135,520),(8.38,1120,760),(8.52,960,1010),(8.68,620,1250),(8.84,200,1390),(8.98,30,1500),(9.10,25,1610),(9.22,110,1648),(9.45,330,1650),(9.68,560,1642),(9.86,740,1610),(10.04,900,1560),(10.22,1040,1535)])
from numpy import interp
def path(tt):
    tt=np.asarray(tt,float); n=len(KP); T=KP[:,0]; i=np.clip(np.searchsorted(T,tt)-1,0,n-2); h=T[i+1]-T[i]; u=(tt-T[i])/h; o=[]
    for c in(1,2):
        P=KP[:,c]; m=np.gradient(P,T); o.append((2*u**3-3*u**2+1)*P[i]+(u**3-2*u**2+u)*h*m[i]+(-2*u**3+3*u**2)*P[i+1]+(u**3-u**2)*h*m[i+1])
    return o
T0,T1=KP[0,0],KP[-1,0]; NR=1500; rr=R.random((NR,7)); rb=T0+(T1-T0)*np.sort(rr[:,0]); rx,ry=path(rb); rn=R.normal(size=(NR,4)); rl=.45+1.3*rr[:,1]**2
behind=lambda tb:(tb>8.24)&(tb<8.93)
def ribbon(t,back):
    if t<T0 or t>T1+1.9: return None
    a=t-rb; k=(a>0)&(a<rl)&(behind(rb)==back); a,r,n=a[k],rr[k],rn[k]; u=a/rl[k]
    x=rx[k]+n[:,0]*4+n[:,2]*30*a+9*np.sin(a*4+r[:,2]*6.28)*a; y=ry[k]+n[:,1]*4+n[:,3]*24*a+38*a*a
    al=(1-u)**1.6*(.55+.45*np.sin(a*(9+9*r[:,3])+r[:,4]*6.28)); al=al*ss(T0,T0+.25,rb[k]); o=0
    for lo,hi,sg,g,sc in((0,.72,.9,.9,1),(.72,.96,1.7,.95,1),(.96,1.01,3.6,.6,2)):
        q=(r[:,5]>=lo)&(r[:,5]<hi); o=o+splat(x[q],y[q],al[q]*g,sg,sc)
    tt=np.linspace(max(T0,t-.34),min(t,T1),700)
    if t<T1+.34 and len(tt):
        k=behind(tt)==back; f=np.clip(1-(t-tt)/.34,0,1)**1.8; px,py=path(tt); fade=1-ss(T1-.1,T1+.25,t)
        L=np.hypot(np.gradient(px),np.gradient(py)); w=f*np.minimum(L/2.2,3)*.42*fade*ss(T0,T0+.25,tt)
        o=o+splat(px[k],py[k],w[k],1.5)+.22*splat(px[k],py[k],w[k],9,4)
        if (t<T1) and behind(np.array(t))==back:
            hx,hy=path([t]); o=o+splat(hx,hy,np.array([1.0])*ss(T0,T0+.3,t),4.5)+.35*splat(hx,hy,np.array([1.])*ss(T0,T0+.3,t),26,4)
    return o
# ---- cold breath
br=R.random((4,16,6))
def breathfog(t):
    o=np.zeros((1920//Q,1080//Q),'f4')
    for i,t0 in enumerate((2.2,5.9,9.6)):
        for r in br[i]:
            a=t-t0-r[0]*.75
            if 0<a<2.1:
                u=a/2.1; e=1-np.exp(-a*1.6); x,y=proj(1030+70*e+r[1]*26*e,OY+578-6*e-16*a+(r[2]-.5)*36*e,t,1); s=(9+42*u)*(.7+.6*r[3])
                g=np.exp(-(((lx/S-x)/s)**2+((ly/S-y)/(s*.72))**2)/2); o+=g*np.minimum(a/.2,1)*(1-u)**1.7*.075
    return up(o)*(.45+1.1*nz(0,X*.9-60*t,Y*.9+20*t))
TA=text[...,3]/255; pl=lambda a:np.stack(cv2.split(a)); TP=pl(np.ascontiguousarray(text[...,:3])); TA=np.ascontiguousarray(TA); del text; GOLD=GOLD.reshape(3,1,1); WARM=WARM.reshape(3,1,1)
Tb=[gb(TA,3*K),cv2.resize(gb(cv2.resize(TA,(1080//2,1920//2),interpolation=cv2.INTER_AREA),7),(W,H))]; txr=(slice(200,360),slice(640,1080)); 
th=np.arctan2; ga,gr=None,None
DT=[]
def frame(i):
    t=i/FPS; g=float(glow(t)); b=breath(t); on=ss(0,1.2,t)
    # --- sky, village, roof
    gx,gy=inv(lx,ly,t,.28); skw=lin(bgm[...,1],gx,gy); dp=lin(bgm[...,2],gx,gy); z2=(cam(t)-1)
    gx=gx-(gx-C[0])*z2*.35*dp; gy=gy-(gy-C[1])*z2*.35*dp
    sx,sy=up(gx),up(gy)
    cx=gx-skw*(13*(t/12)-6+7*(nz(1,gx*.5+t*5,gy*.5)-.5)); cy=gy-skw*(6*(nz(1,gx*.5+200,gy*.5+t*4)-.5))
    F=pl(cub(bg,up(cx)*2+.5,up(cy)*2+.5))
    drift=up((nz(0,gx*.35-t*9,gy*.55)-.5)*skw*ss(0,350,gy)); F=F*(1+.20*drift[None])
    st=pl(lin(star,sx,sy)); ph=lin(starph,sx,sy); tw=.72+.42*np.sin(t*(1.2+2.6*ph)+ph*40); F+=st*tw[None]
    bl=lin(bgm[...,0],sx,sy); fl=(.80+.14*np.sin(t*2.1+sx*.05)+.10*np.sin(t*5.3+sy*.043+sx*.02))
    lit=ss(.15,1.5,t+.0*1); F=F*(1+bl*(fl*lit-.55)*.9)[None]+(bl*np.maximum(fl*lit-.2,0)*34)[None]*GOLD/255
    # one shooting star, early and quiet
    if 1.5<t<2.35:
        u=(t-1.5)/.6; q=np.linspace(max(0,u-.32),min(u,1),240); fd=np.clip((2.35-t)/.3,0,1)*min(1,(t-1.5)/.1)
        F+=(splat(395+250*q,235+92*q,np.linspace(0,1,240)**2*.13*fd,.9))[None]*np.array([255,240,225],'f4').reshape(3,1,1)
    # volumetric rays from the sack, seen on the night air
    ox,oy=proj(400,OY+810,t,1); vx,vy=lx/S-ox,ly/S-oy; r_=np.hypot(vx,vy); an=np.arctan2(vy,vx)
    ray=nz(1,an*92+t*3,np.full_like(an,40+t*7))*nz(1,an*163-t*4,np.full_like(an,300-t*5)); G0=max(g+.42,0)
    vol=up((ray*1.9*np.exp(-r_/300)*.55+np.exp(-(r_/330)**2)*.22)*G0); F+=(vol*112)[None]*GOLD/255*(1-F/330)
    # air: drifting mist low over the village
    mist=up(nz(0,lx*.42-t*11,ly*.9+t*2)*np.exp(-((ly-OY-1020)/210)**2)); F+= (mist*24)[None]*np.array([1,.80,.62],'f4').reshape(3,1,1)
    F+=(np.clip(snow(t,0)+snow(t,1),0,1)*215)[None]*np.array([1,.96,.92],'f4').reshape(3,1,1)
    F+=(embers(t)*255)[None]*np.array([.30,.62,1],'f4').reshape(3,1,1)
    rb_=ribbon(t,True)
    if rb_ is not None: F+=(rb_*235)[None]*GOLD/255+(np.clip(rb_-.55,0,2)*200)[None]
    # --- Santa: rigid sack swing, breathing, shoulder, head, wind in fur, velvet ripple
    gx,gy=inv(lx,ly,t,1.); M=lin(m1,gx,gy); N=lin(m2,gx,gy); vel,fur=M[...,2],M[...,3]; sk,hd=N[...,2],N[...,3]
    th_=np.deg2rad(.62*np.sin(2*np.pi*(t-.3)/4.6)+.20*np.sin(2*np.pi*t/2.1+1))*on; px,py=gx-965,gy-(OY+690)
    dx=sk*(-th_*py); dy=sk*(th_*px+2.2*(b-.5))
    e=np.exp(-(((gx-850)/230)**2+((gy-OY-900)/270)**2))*(1-sk); dx+=e*(gx-850)*.016*(b-.5)*on; dy+=e*((gy-OY-960)*.013*(b-.5)-2.0*(b-.5))*on
    sh=np.exp(-(((gx-880)/210)**2+((gy-OY-690)/150)**2))*(1-sk)*(1-hd); dy-=sh*4.2*(b-.5)*on; dx+=sh*1.6*np.sin(2*np.pi*t/4.6)*on
    hr=np.deg2rad(.95*np.sin(2*np.pi*(t+.5)/6.1)+.30*np.sin(2*np.pi*t/2.9))*on; hx,hy=gx-1000,gy-(OY+690)
    dx+=hd*(1-sk*.7)*(-hr*hy+1.6*np.sin(2*np.pi*t/6.1)*on); dy+=hd*(1-sk*.7)*(hr*hx-2.4*(b-.5)*on)
    wv=nz(1,gx*1.1-t*75,gy*1.1+t*20); wv2=nz(1,gx*1.3+90-t*60,gy*1.3+t*34)
    dx+=fur*(wv-.5)*5.2*on; dy+=fur*(wv2-.5)*3.0*on
    rp=.021*(gx*.8-gy*.55)+3.2*nz(0,gx*.35,gy*.35)-t*2.5; dx+=vel*2.4*np.sin(rp)*on; dy+=vel*2.0*np.cos(rp*.9)*on
    ux,uy=up(gx-dx),up(gy-dy); A=pl(cub(santa,ux*2+.5,uy*2+.5)); a=np.clip(A[3:]/255,0,1); s=A[:3]
    M=lin(m1,ux,uy); N=lin(m2,ux,uy); net,prod,vel,_=cv2.split(M); thr,spk,_,_=cv2.split(N)
    sheen=up(np.sin(rp-.8)); s=s*(1+vel*(.085*sheen*on+.10*max(g,-.3)))[None]
    inner=net*(1-.72*prod); nb=up(nz(1,gx*.9+t*34,gy*.9-t*22)); 
    s=s*(1+g*(.30*inner+.10*prod))[None]
    s+=(inner*(max(g,0)*30)*(.5+nb))[None]*GOLD/255*a
    s+=(thr*np.clip(nb*2.3-.75,0,1.4)*(.45+.6*max(g+.2,0))*95)[None]*WARM/255
    s+=(spk*(np.sin(t*4.2+up(nz(1,gx*3,gy*3))*42)*.6+.25)*120)[None]*GOLD/255
    # warm spill on the coat and arm next to the sack
    dsp=up(np.exp(-(((gx-655)/115)**2+((gy-OY-820)/260)**2))); s=s*(1+dsp*max(g,0)*.22)[None]**np.array([.35,.8,1.25],'f4').reshape(3,1,1)
    # light sweep across the packaging: multiplies the real pixels, so print stays exactly as made
    if 6.0<t<7.9:
        c=-140+ (ez(6.05,7.75,t))*900; ax=(ux-200)+.42*(uy-OY-820); bnd=np.exp(-((ax-c)/46)**2)+.35*np.exp(-((ax-c+95)/24)**2)
        s=s*(1+bnd*(prod*.62+inner*.35))[None]+(bnd*(prod*20+inner*26))[None]*WARM/255*a
    F=F*(1-a)+s; DT.append((F.dtype,s.dtype,vol.dtype,mist.dtype))
    # --- glow bloom in front, dust, near snow
    fr=np.exp(-(r_/270)**2)*.20*max(g,0); F+=(up(fr)*70)[None]*GOLD/255*(1-F/300)*(1-.6*prod[None])
    d=dust(t)+halo(t)*(.35+.65*on)*(1-.35*ss(10,12,t)); F+=(d*250)[None]*GOLD/255+(np.clip(d-.6,0,1.5)*190)[None]; dg=cv2.resize(gb(cv2.resize(d,(270,480),interpolation=cv2.INTER_AREA),3.2),(W,H)); F+=(dg*150)[None]*GOLD/255
    bf=np.clip(breathfog(t),0,.4)[None]; F=F*(1-bf)+np.array([238,226,214],'f4').reshape(3,1,1)*bf
    n=np.clip(snow(t,2),0,1)[None]; F=F*(1-.85*n)+245*.85*n
    # --- snow ledge that finishes the 9:16 frame
    gx,gy=inv(X,Y,t,1.3); L=pl(lin(fgs,gx+103,gy)); la=L[3:]/255; F=F*(1-la)+L[:3]*(1+.10*max(g,0))
    low=up(nz(0,lx*.5+t*16,ly*1.1)*np.exp(-((ly-OY-1640)/95)**2)); F+=(low*15)[None]*np.array([1,.82,.68],'f4').reshape(3,1,1)
    n=np.clip(snow(t,3)+snow(t,4),0,1)[None]; F=F*(1-n)+240*n
    F*=.70+.30*ss(0,1.1,t)
    k=F>205; F[k]=205+50*(1-np.exp(-(F[k]-205)/50))
    # --- type: original pixels, only lit
    tp=TP; add=np.zeros((H,W),'f4')
    def gleam(c,w,rows,k):
        m=np.zeros((H,W),'f4'); r0=rows[0]; y0,y1=rows[0]*K,rows[1]*K; m[y0:y1]=np.exp(-((X[y0:y1]/S+.35*(Y[y0:y1]/S-r0)-c)/w)**2)*k; return m
    lt=np.zeros((H,W),'f4'); ho=np.zeros((H,W),'f4')
    if 7.4<t<9.0: lt+=gleam(fl_(np.interp(t,[7.45,8.15],[600,1140])),58,(230,420),.9*(1-ss(8.1,8.5,t)))
    hl=bump(t,8.0,.35,1.1)*.5+.16*ss(7.8,8.6,t); ho[300*K:420*K,735*K:]+=hl; 
    if 9.05<t<10.4: lt+=gleam(fl_(np.interp(t,[9.1,9.72],[20,610])),62,(1530,1680),1.0)
    fr_=np.clip((float(np.interp(t,[9.1,9.72],[-60,640]))-X/S)/90,0,1); mc=float(.95*bump(t,9.75,.45,.8)+.34*ss(9.4,10.1,t)+.05*np.sin(t*2.6)*ss(10,10.6,t)); ho[1530*K:1680*K,:600*K]+=(fr_*mc)[1530*K:1680*K,:600*K]
    if 9.9<t<11.4: lt+=gleam(fl_(np.interp(t,[9.95,10.75],[770,1110])),44,(1500,1660),.7)
    if 10.7<t<11.9: lt+=gleam(fl_(np.interp(t,[10.8,11.6],[10,340])),40,(270,390),.45)
    ho=gb(cv2.resize(ho,(135,240),interpolation=cv2.INTER_AREA),5); ho=cv2.resize(ho,(W,H))
    F+=((Tb[1]*.75+Tb[0]*.25)*ho*210*(1-TA))[None]*np.array([.36,.62,1],'f4').reshape(3,1,1)
    tp=tp*(.86+.14*ss(0,1.0,t))
    F=F*(1-TA[None])+tp+(TA*lt*120)[None]*np.array([.62,.86,1],'f4').reshape(3,1,1)+(Tb[0]*lt*46*(1-TA))[None]*GOLD/255
    rf=ribbon(t,False)
    if rf is not None: k=1-.72*TA; F+=(rf*240*k)[None]*GOLD/255+(np.clip(rf-.5,0,2)*210*k)[None]
    # soft shoulder + fine grain (kills banding in the sky)
    F+=np.random.default_rng(i).standard_normal((1,H,W),dtype='f4')*1.1
    return cv2.merge([np.ascontiguousarray(c) for c in np.clip(F+.5,0,255).astype('u1')])
if __name__=='__main__':
    if sys.argv[1]=='still':
        for v in sys.argv[2:]: cv2.imwrite(DIR+f'st_{float(v):05.2f}.png',frame(round(float(v)*FPS)))
    else:
        a,b,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','6','-preset','ultrafast','-pix_fmt','yuv444p','-threads','1',out],stdin=subprocess.PIPE)
        for i in range(a,b): p.stdin.write(frame(i).tobytes())
        p.stdin.close(); p.wait()
