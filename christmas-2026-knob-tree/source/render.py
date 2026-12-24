import cv2,numpy as np,sys,math
cv2.setNumThreads(1)
FPS=60; DUR=10.; N=600; VW,VH=1080,1920; k0=1080/1260
L=lambda n:np.load(f'L_{n}.npy')
PLATE,SH,SHP,CC,REM,STAR,LOGO,TEXT=[L(n) for n in('plate','sh','shp','c','rem','star','logo','text')]
SPR=np.load('spr.npy');META=np.load('meta.npy');ROW=np.load('row.npy'); Z=2*k0
SPR[...,:3]*=1; NK=22
G=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
cl=lambda x,a=0.,b=1.:min(max(x,a),b)
ss=lambda x:(lambda u:u*u*(3-2*u))(cl(x)); out=lambda x,p=3:1-(1-cl(x))**p
def ssa(x): x=np.clip(x,0,1); return x*x*(3-2*x)
SH2,SW2=SPR.shape[1:3]; Yg,Xg=np.mgrid[:SH2,:SW2].astype('f4')
# knob anatomy in sprite px (crop 6x -> sprite): axis x=462/6, top disc centre y=227/6 ...
f=Z/6*.985; AX=461*f; DY=228*f; DRX=247*f; DRY=131*f; BR=283*f
r_disc=np.hypot((Xg-AX)/DRX,(Yg-DY)/DRY); DISC=ssa((1.0-r_disc)/.05); RIM=np.exp(-((r_disc-1.03)/.035)**2)
ANG=np.arctan2((Yg-DY)/DRY,(Xg-AX)/DRX)
nx=np.clip((Xg-AX)/BR,-.995,.995); curve=(1-np.sqrt(1-nx**2))
yt=DY+118*f-curve*150*f; yb=618*f-curve*128*f
BAND=ssa((Yg-yt)/5)*ssa((yb-Yg)/5)*(np.abs(nx)<.985)*ssa((r_disc-1.12)/.06)
SP=[];DT=[];LOW=[]
for s in SPR:
    c=s[...,:3]; lo=G(c,5.5); LOW.append(lo); DT.append(c-lo)
TH=np.arcsin(nx)
def knob(i,light,sweep,spin,flash):
    """light: 0 dim..1 poster exact; sweep: position of a travelling highlight in sprite units; spin: radians left to turn"""
    c=SPR[i][...,:3]; a=SPR[i][...,3:]
    if abs(spin)>1e-3:
        th=TH+spin; lim=1.25; per=4*lim; q=np.mod(th+lim,per); q=np.where(q>2*lim,per-q,q)-lim   # mirrored tiling, exact at rest
        mx=(AX+np.sin(q)*BR).astype('f4'); my=Yg+((1-np.sqrt(1-nx**2))-(1-np.cos(q))).astype('f4')*140*f
        d=cv2.remap(DT[i],mx,my.astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        c=c*(1-BAND[...,None])+(LOW[i]+d)*BAND[...,None]
    g=np.full((SH2,SW2),.60+.40*light,'f4')
    lobe=np.abs(np.cos(ANG-(.35+spin*.5)))**10
    g*=1-(1-light)*.20*DISC*(1-lobe)
    if flash>.002: g=g+flash*(1.0*RIM+.32*DISC*lobe+.42*np.exp(-((nx+.35)/.22)**2)*(1-DISC))
    o=c*g[...,None]
    if sweep is not None and -1.6<sweep<1.6:
        u=(Xg-AX)/BR*.8-(Yg-DY)/(BR*2.2)+.35
        w=np.exp(-((u-sweep)/.34)**2); wt=np.abs(np.cos(ANG-(.2+sweep*1.5)))**14
        amp=w*(1-DISC)
        o=o+(DT[i]*1.15*amp[...,None]+o*.42*amp[...,None])*np.array([.93,.98,1.])
        o=o*(1-.17*(DISC*math.exp(-(sweep/.9)**2))[...,None])+ (255*.24*DISC*wt*math.exp(-(sweep/.7)**2))[...,None]*np.array([.9,.96,1.])
    return np.dstack([o*a,a*255]).astype('f4')
# --- timing (120 bpm grid, sixteenth = .125 s) ---
LAND=np.zeros(NK); order=[]
starts={6:2.5,5:3.375,4:4.125,3:4.75,2:5.25,1:5.75}
for r,t0 in starts.items():
    ids=[i for i in range(NK) if ROW[i]==r]; ids=ids if r%2==0 else ids[::-1]
    for j,i in enumerate(ids): LAND[i]=t0+j*.125; order.append(i)
TRUNK=21; LAND[TRUNK]=1.75
FL=np.where(ROW==1,.95,.72)
def pose(i,t):
    u=(t-(LAND[i]-FL[i]))/FL[i]
    if u<=0: return None
    if u>=1: return 0.,0.,0.,1.
    # glide down, hover a hair above the floor while turning, then press home
    glide=(1-cl(u/.84))**2.6; seat=1-cl((u-.90)/.10)**2
    H=(300 if ROW[i]==1 else 235)
    h=H*glide+8*seat; side=(CC[i,0]-623.5)*.20*glide; spin=2.6*(1-ss(u/.93))**1.0
    return h,side,spin,ss(u/.30)
def splat(im,x,y,s,col):
    r=int(s*4)+2; x0,y0=int(x)-r,int(y)-r
    if x0<0 or y0<0 or x0+2*r>=im.shape[1] or y0+2*r>=im.shape[0]: return
    yy,xx=np.mgrid[y0:y0+2*r,x0:x0+2*r]; d2=(xx-x)**2+(yy-y)**2
    im[y0:y0+2*r,x0:x0+2*r]+=(np.exp(-d2/(2*s*s)))[...,None]*col
WARM=np.array([176,226,255],'f4')
def path(p):
    # star -> trunk, swinging wider as it falls: the outline of the tree to come
    y=320+(1158-320)*p; A=(20+300*p**1.05)*(1-ss((p-.80)/.20)); return 623.5+A*math.sin(p*math.pi*5.0),y
RNG=np.random.RandomState(5); PT=[(RNG.uniform(6.0,8.4),RNG.uniform(-430,430),RNG.uniform(620,1330),RNG.uniform(24,52),RNG.uniform(.8,1.7),RNG.uniform(0,6.28),RNG.uniform(1.6,2.8)) for _ in range(34)]
def comp(im,l,M,add=False,gain=1.):
    """draw a layer (poster-unit affine M: layer px -> frame px) with 2x area sampling, only where it lands"""
    h,w=l.shape[:2]; c=M@np.array([[0,w,0,w],[0,0,h,h],[1,1,1,1.]]); x0,y0=np.floor(c.min(1)).astype(int)-1; x1,y1=np.ceil(c.max(1)).astype(int)+1
    X0,Y0,X1,Y1=max(x0,0),max(y0,0),min(x1,VW),min(y1,VH)
    if X1<=X0 or Y1<=Y0: return
    A=M.copy(); A[:,2]-=[X0,Y0]; A=A*2; A[:,2]+=.5*(A[:,0]+A[:,1])-.5
    p=cv2.warpAffine(l,A,((X1-X0)*2,(Y1-Y0)*2),flags=cv2.INTER_CUBIC); p=cv2.resize(p,(X1-X0,Y1-Y0),interpolation=cv2.INTER_AREA)
    R=im[Y0:Y1,X0:X1]
    if add: R+=np.maximum(p,0)*gain
    else: al=np.clip(p[...,3:]/255,0,1); R*=1-al; R+=np.maximum(p[...,:3],0)*gain
TW=np.mgrid[:TEXT.shape[0],:TEXT.shape[1]].astype('f4')
def frame(n):
    t=n/FPS; zoom=1.0+.045*(1-(1-t/DUR)**1.7); s=k0*zoom; OX=540-630*s; OY=240+800*k0-800*s-6*(zoom-1)/.045
    V=lambda ox,oy,z=1.:np.array([[s*z,0,OX+s*ox],[0,s*z,OY+s*oy]])
    # floor in light, then shadows (built at half res - they are soft)
    hs=np.zeros((960,630,3),'f4')
    prog=ss((t-2.3)/3.5); 
    hs[80:880]=cv2.resize(REM,(630,800),interpolation=cv2.INTER_AREA)*prog
    ps=[pose(i,t) for i in range(NK)]
    for i,p in enumerate(ps):
        if p is None: continue
        h,side,spin,al=p
        if i==TRUNK: al=ss((t-1.36)/.45); h=0.
        q=math.exp(-h/70.); sc=.5*(1+.55*(1-q)); x0,y0=SHP[i]; cx,cy=x0+150+side+h*.10,y0+150+h*.12
        M=np.array([[sc,0,cx*.5-150*sc],[0,sc,(cy+160)*.5-150*sc]]); sx=max(int(cx*.5-150*sc)-2,0);sy=max(int((cy+160)*.5-150*sc)-2,0);w=int(300*sc)+5
        M[:,2]-=[sx,sy]; ex=min(sx+w,630);ey=min(sy+w,960)
        src=SH[i] if h<1 else G(SH[i],1+h/16.)
        hs[sy:ey,sx:ex]+=cv2.warpAffine(src,M,(ex-sx,ey-sy),flags=cv2.INTER_LINEAR)*(al*(.30+.70*q))
    im=cv2.warpAffine(PLATE,V(0,-280),(VW,VH),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    im*=cv2.warpAffine(np.exp(hs),V(0,-160,2.),(VW,VH),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(1,1,1))
    # exposure: evening studio opens up as the tree completes
    ex=.80+.20*ss((t-.2)/5.6); yy=np.linspace(0,1,VH)[:,None]; xx=np.linspace(0,1,VW)[None]
    pool=np.exp(-(((xx-.5)/.42)**2+((yy-(.27+.40*ss((t-.4)/1.3)))/.30)**2)); im*=(ex+(1-ex)*.75*pool)[...,None].astype('f4')
    glow=np.zeros((480,270,3),'f4'); F=lambda x,y:((OX+s*x)/4,(OY+s*y)/4)
    comp(im,LOGO,V(375,60),gain=.93+.07*ss(t/1.2))
    # landing ripples on the floor: one thin ellipse per knob
    for i in range(NK):
        d=t-LAND[i]
        if 0<=d<.55 and i!=TRUNK:
            e=out(d/.55,3); X,Y=OX+s*CC[i,0],OY+s*(CC[i,1]-8); R0=(34+62*e)*s; r=int(R0*1.2)+8; x0,y0=int(X)-r,int(Y)-r
            a,b=np.mgrid[y0:y0+2*r,x0:x0+2*r]; q=np.hypot((b-X)/R0,(a-Y)/(R0*.46)); v=np.exp(-((q-1)*R0/2.6)**2)*(1-d/.55)**2*(26 if ROW[i]>1 else 44)
            x1=max(-x0,0);xe=2*r-max(x0+2*r-VW,0); im[y0:y0+2*r,x0+x1:x0+xe]+=v[:,x1:xe,None]*WARM/255
    # knobs, back to front
    sw=(t-6.0)/1.55
    for i in range(NK):
        if ps[i] is None and i!=TRUNK: continue
        ox,oy,ks=META[i]; d=t-LAND[i]; fl=(math.exp(-d/.16)*ss(d/.03) if d>=0 else 0)*(.62 if ROW[i]>1 else .9)
        x01=((CC[i,0]-230)/790*.45+(1290-CC[i,1])/900*.55); swp=(sw*1.75-.35-x01)*3.4 if 5.9<t<8 else None
        lit=.35+.65*max(ss((sw*1.75-.35-x01)*2.2+.5) if t>5.9 else 0,0); lit=max(lit,.35+.25*(d>0)*ss(d/.3) )
        if i==TRUNK:
            if t<1.36: continue
            K=knob(i,lit,None if swp is None else swp,0,.9*math.exp(-((t-1.75)/.20)**2)); w=(t-1.36)/.62
            e=ssa((w*1.35*SH2-Yg)/46); K*=e[...,None]; line=np.exp(-((w*1.35*SH2-Yg-24)/13)**2)*SPR[i][...,3]*(1-ss((w-.8)/.2))
            K[...,:3]+=line[...,None]*np.array([150,195,225]); comp(im,K,V(ox,oy,1/Z)); continue
        h,side,spin,al=ps[i]; K=knob(i,lit,swp,spin,fl)
        if d>=0: comp(im,K,V(ox,oy,1/Z)); continue
        # 180-degree shutter
        acc=None; q=[pose(i,t+(j-1.5)/4*.5/FPS) or ps[i] for j in range(4)]
        cs=[]
        for h,side,_,al in q:
            z=1+h/235*.30; ax,ay=77,146; cs.append((ox+side+ax*(1-z),oy-h+ay*(1-z),z,al))
        X0=int(OX+s*min(c[0] for c in cs))-4;Y0=int(OY+s*min(c[1] for c in cs))-4; bw,bh=int(154*1.35*s)+14,int(164*1.35*s)+34
        for a,b,z,al in cs:
            M=V(a,b,z/Z); M[:,2]-=[X0,Y0]; M=M*2; M[:,2]+=.5*M[0,0]-.5
            p=cv2.warpAffine(K,M,(bw*2,bh*2),flags=cv2.INTER_CUBIC); acc=p*al if acc is None else acc+p*al
        acc=cv2.resize(acc/4,(bw,bh),interpolation=cv2.INTER_AREA); 
        if q[0][0]>60: acc=G(acc,(q[0][0]-60)/110.)
        XA,YA,XE,YE=max(X0,0),max(Y0,0),min(X0+bw,VW),min(Y0+bh,VH); acc=np.maximum(acc[YA-Y0:YE-Y0,XA-X0:XE-X0],0)
        R=im[YA:YE,XA:XE]; R*=1-np.clip(acc[...,3:]/255,0,1); R+=acc[...,:3]
    # star
    st=.42+.10*math.sin(t*2.2)*(t<5.7)+.30*math.exp(-((t-.42)/.22)**2)
    st+=(1-st)*ss((t-5.75)/.25)+.75*math.exp(-((t-5.95)/.22)**2)*(t>5.4)+.28*ss((t-7.0)/.5)*(1-ss((t-7.8)/1.2))+.14*math.exp(-((t-9.35)/.30)**2)
    comp(im,STAR,V(513,210),True,st); gx,gy=F(623.5,320); splat(glow,gx,gy,15,WARM*.075*st); splat(glow,gx,gy,34,WARM*.035*st)
    # light trail
    if .38<t<2.0:
        head=ss((t-.38)/1.10)**.92; bir=ss(head/.10); 
        for j in range(110):
            p=head-j*.0032*(1.1-.55*abs(head-.5)*2)
            if p<=0: break
            x,y=path(p); f0=bir*(1-j/110.)**2.2*(1-ss((t-1.42)/.35)); X,Y=OX+s*x,OY+s*y
            splat(im,X,Y,1.1+1.5*(1-j/110.),WARM*.55*f0); 
            if j%4==0: splat(glow,X/4,Y/4,3.4,WARM*.10*f0)
        x,y=path(head); f0=bir*(1-ss((t-1.38)/.25)); splat(im,OX+s*x,OY+s*y,3.0,WARM*1.3*f0); splat(glow,(OX+s*x)/4,(OY+s*y)/4,8,WARM*.30*f0)
    # restrained warm motes rising round the tree
    for a,x,y,v,z,ph,life in PT:
        q=(t-a)/life
        if 0<q<1: X=623+x*(.45+.55*(y-300)/1000)+9*math.sin(ph+t*1.3); splat(im,OX+s*X,OY+s*(y-v*(t-a)*1.6),z,WARM*(.62*math.sin(math.pi*q)*(.75+.25*math.sin(ph*3+t*5))))
    # Merry Christmas: rises through a soft edge, a light follows the pen
    if t>7.75:
        yy,xx=TW; w=(t-7.8)/1.05; lead=np.clip(w*1.55-xx/385*.75,0,1); e=1-(1-lead)**3
        dy=(1-e)*34; l=cv2.remap(TEXT,xx,(yy-dy).astype('f4'),cv2.INTER_CUBIC)*ssa(lead*1.7)[...,None]
        g=np.exp(-((xx/385+(yy/135-.5)*-.12-((t-8.75)/.75*1.4-.2))/.075)**2); l[...,:3]+=np.minimum(l[...,3:]-l[...,:3],1e9).clip(0)*(.85*g)[...,None]
        comp(im,l.astype('f4'),V(440,1395)); m=math.exp(-((t-9.1)/.4)**2); gx,gy=F(440+385*cl((t-8.75)/.75*1.4-.2),1462); splat(glow,gx,gy,20,WARM*.07*m)
    im+=cv2.resize(cv2.GaussianBlur(glow,(0,0),1),(VW,VH),interpolation=cv2.INTER_CUBIC)
    r=np.random.RandomState(n); g=r.randint(0,256,(VH,VW),dtype=np.uint8).astype('f4')/255+r.randint(0,256,(VH,VW),dtype=np.uint8).astype('f4')/255-1
    x=im+g[...,None]*1.25; hi=x>244; x=np.where(hi,244+11*(1-np.exp(-(x-244)/11)),x)
    return (x+.5).clip(0,255).astype('u1')
if __name__=='__main__':
    import time
    from multiprocessing import get_context
    T=[float(v) for v in sys.argv[1:]]; a=time.time()
    with get_context('fork').Pool(4) as p: r=p.map(frame,[min(int(round(v*60)),599) for v in T])
    print(time.time()-a); 
    for v,i in zip(T,r): cv2.imwrite(f'f{v}.png',i)
    n=(len(r)+1)//2; q=[cv2.resize(i,(360,640),interpolation=cv2.INTER_AREA) for i in r]; q+=[q[-1]*0]*(2*n-len(q)); cv2.imwrite('st.jpg',np.vstack([np.hstack(q[:n]),np.hstack(q[n:])]))
