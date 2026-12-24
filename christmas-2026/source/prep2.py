import cv2,numpy as np
rng=np.random.default_rng(7)
OY,W,H=254,1194,2123
P=cv2.imread('notext.png').astype('f4'); A=cv2.imread('mask_birefnet.png',0).astype('f4')/255
A=np.clip((A-.04)/.92,0,1)
G=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
ell=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
# --- background plate: fill behind Santa
hole=cv2.dilate((A>.02).astype('u1'),ell(17)); w=1-hole.astype('f4'); f=P*w[...,None]
fill=P.copy(); done=w.copy()
for sg in (4,8,16,32,64,128,256):
    n=G(f,sg); d=G(w,sg); k=(done<.5)&(d>.1); fill[k]=(n/np.maximum(d,1e-5)[...,None])[k]; done[k]=1
hb=G(hole.astype('f4'),3)[...,None]*hole[...,None]; bg=np.where(hole[...,None]>0,G(fill,6)*hb+fill*(1-hb),P)
# --- stars & sparks out of the sky
yy,xx=np.mgrid[:1600,:W].astype('f4')
lum=bg.max(2); th=cv2.morphologyEx(lum,cv2.MORPH_TOPHAT,ell(23))
warm=bg[...,2]-bg[...,0]; warmhat=cv2.morphologyEx(np.clip(warm+60,0,255),cv2.MORPH_TOPHAT,ell(45))
sky=(yy<880)&~((xx>1030)&(yy>1010))
sm=((th>16)&sky&(yy<800))|((warmhat>26)&(((yy<1000)&(xx<700))|((yy<1030)&(xx>1050))))
sm=cv2.dilate(sm.astype('u1'),ell(9))*(hole==0).astype('u1')
clean=cv2.inpaint(bg.clip(0,255).astype('u1'),sm,5,cv2.INPAINT_TELEA).astype('f4')
s1=G(sm.astype('f4'),1.5)[...,None]; clean=bg*(1-s1)+clean*s1
star=np.clip(bg-clean,0,255); star[(star[...,2]-star[...,0])>12]=0; star[yy>800]=0
def ext(img,mode=cv2.BORDER_REFLECT_101): return cv2.copyMakeBorder(img,OY,H-1600-OY,0,0,mode)
bgx=ext(clean)
# top extension: reflected sky melting into the poster's own top tone
top=G(clean[:40],20).mean(0,keepdims=True); top=cv2.GaussianBlur(top,(0,0),60)
k=np.clip((OY-np.arange(H))/OY,0,1)[:,None,None]**.6
bgx=bgx*(1-k)+top*(1-.25*k)*k
stx=cv2.copyMakeBorder(star,OY,H-1600-OY,0,0,cv2.BORDER_CONSTANT)
for _ in range(70):   # matching stars in the added sky
    x,y,a,s=rng.uniform(4,W-4),rng.uniform(4,OY-2),rng.uniform(60,230),rng.uniform(.6,1.25)
    X,Y=int(x),int(y); g=np.mgrid[-4:5,-4:5]; b=a*np.exp(-((g[0]+Y-y)**2+(g[1]+X-x)**2)/(2*s*s))
    y0,x0=max(Y-4,0),max(X-4,0); t=stx[y0:Y+5,x0:X+5]; t+=b[y0-Y+4:y0-Y+4+t.shape[0],x0-X+4:x0-X+4+t.shape[1],None]*np.array([1,.97,.93],'f4')
# --- Santa (bottom extended a little behind the snow ledge)
fgx=ext(P,cv2.BORDER_REPLICATE); ax=ext(A,cv2.BORDER_REPLICATE); ax[:OY]=0
Y,X=np.mgrid[:H,:W].astype('f4'); PY=Y-OY
def poly(pts,blur):
    m=np.zeros((H,W),'u1'); cv2.fillPoly(m,[np.array([(x,y+OY) for x,y in pts],'i4')],255); return G(m.astype('f4')/255,blur)
net=poly([(330,505),(420,465),(560,448),(700,470),(790,545),(735,585),(690,640),(655,720),(640,850),(628,960),(590,1070),(520,1115),(420,1122),(300,1080),(215,1015),(158,900),(170,770),(220,640)],10)
prod=poly([(316,572),(372,573),(470,612),(492,543),(668,590),(650,690),(638,850),(605,985),(560,1092),(380,1035),(206,930),(212,800),(240,690),(275,680)],4)
sack=poly([(60,900),(110,700),(260,480),(480,362),(660,375),(800,470),(960,630),(1010,700),(900,690),(780,600),(700,625),(652,720),(640,880),(612,1010),(560,1130),(490,1195),(300,1165),(160,1060)],26)
head=poly([(800,320),(1150,320),(1150,560),(1100,660),(1040,715),(980,650),(930,600),(860,520),(800,500)],30)
lumx=fgx.mean(2); sat=fgx.max(2)-fgx.min(2)
fur=((lumx>70)&(sat<48)).astype('f4')*ax*(1-net)
face=poly([(955,470),(1085,470),(1090,560),(1050,575),(960,560)],14); glove=poly([(910,690),(960,635),(1090,740),(1090,840),(1000,800)],14)
fur=np.clip(G(fur,7)*(1-face)*(1-glove)*(1-sack),0,1)
velvet=np.clip(sack*(1-poly([(330,505),(420,465),(560,448),(700,470),(790,545),(640,850),(590,1070),(520,1115),(420,1122),(300,1080),(215,1015),(158,900),(170,770),(220,640)],22)*1.05),0,1)*ax
thr=np.clip(cv2.morphologyEx(lumx,cv2.MORPH_TOPHAT,ell(13)),0,90)/90*net*(1-prod*.85)
wx=fgx[...,2]-fgx[...,0]; spark=np.clip(cv2.morphologyEx(np.clip(wx-40,0,255),cv2.MORPH_TOPHAT,ell(19))-28,0,120)/120*sack*(1-prod)*ax
# --- bulbs and windows
b=np.clip(bgx[...,2]*.6+bgx[...,1]*.4-bgx[...,0]*.75-38,0,120)/120*((PY>900)&(X<560)); bulb=np.clip(G(b.astype('f4'),1.2)+.8*G(b.astype('f4'),12),0,1)
skyw=np.clip((930-PY)/160,0,1); depth=np.clip((PY-820)/500,0,1)
# --- snow ledge, ridge gently levelled so it sits just under the type
s=cv2.imread('snow.png',-1).astype('f4'); s=cv2.resize(s,(1500,750),interpolation=cv2.INTER_AREA)
r=np.argmax(s[...,3]>128,0).astype('f4'); r=cv2.GaussianBlur(r[None],(0,0),20)[0]
fgH=H+120; L=np.zeros((fgH,1400,4),'f4'); 
x=np.arange(1400)+50; dev=(r[x]-r.mean()); tgt=1590+OY+dev*.42
mx=np.repeat(x[None].astype('f4'),fgH,0); my=np.arange(fgH,dtype='f4')[:,None]-tgt[None]+r[x][None]
L=cv2.remap(s,mx,my.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
ridge=tgt; dy=np.arange(fgH)[:,None]-ridge[None]
la=np.clip(L[...,3]/255,0,1)*(dy>-60); shade=np.clip(.60-.0016*np.clip(dy,0,400),.1,1)
Lc=L[...,:3]*shade[...,None]
la=G(la.astype('f4'),1.6); Lc=G(Lc.astype('f4'),1.0)
np.save('fg_snow.npy',np.dstack([Lc*la[...,None],la*255]).clip(0,255).astype('u1'))
np.save('bg.npy',bgx.clip(0,255).astype('f4')); np.save('star.npy',stx.clip(0,255).astype('f4'))
np.save('santa.npy',np.dstack([fgx*ax[...,None],ax*255]).astype('f4'))
np.save('masks.npy',np.dstack([net,prod,velvet,fur]).astype('f4')); np.save('masks2.npy',np.dstack([thr,spark,sack,head]).astype('f4'))
np.save('bgm.npy',np.dstack([bulb,skyw,depth]).astype('f4'))
t=np.load('text.npz'); T=np.dstack([t['pm'],t['a'][...,None]*255]); T=cv2.copyMakeBorder(T,OY,H-1600-OY,0,0,cv2.BORDER_CONSTANT)
np.save('text.npy',cv2.resize(T,(1080,1920),interpolation=cv2.INTER_AREA).astype('f4'))
sm=lambda i:cv2.resize(i.clip(0,255).astype('u1'),(400,711))
v=lambda m:cv2.cvtColor(sm(m*255),cv2.COLOR_GRAY2BGR)
cv2.imwrite('c6.jpg',np.vstack([np.hstack([sm(bgx),sm(stx*2),sm(bgx*(1-ax[...,None])+fgx*ax[...,None])]),np.hstack([v(net*.5+prod*.5),v(velvet),v(fur)]),np.hstack([v(np.clip(thr+spark,0,1)),v(bulb),v(sack*.6+head*.4)])]))
