import cv2,numpy as np
P=cv2.imread('poster.png').astype('f4'); H,W=1600,1260; k=1080/W; OY=240
G=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
g3=cv2.resize(cv2.cvtColor(P.astype('u1'),cv2.COLOR_BGR2GRAY),None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC).astype('f4')
T=g3[1150*3:1290*3,572*3:676*3]
pos=[(574,379),(506,506),(641,507),(439,634),(573,634),(708,634),(371,762),(506,762),(641,762),(775,762),(302,890),(437,890),(573,891),(708,890),(843,890),(231,1019),(368,1019),(505,1019),(641,1019),(777,1019),(915,1019),(572,1150)]
row=[1,2,2,3,3,3,4,4,4,4,5,5,5,5,5,6,6,6,6,6,6,7]
KN=[]
for x,y in pos:
    b=(-1,)
    a=g3[(y-4)*3:(y+146)*3,(x-4)*3:(x+110)*3]
    for s in np.arange(.965,1.006,.005):
        t=cv2.resize(T,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); q=cv2.matchTemplate(a,t,cv2.TM_CCOEFF_NORMED);_,v,_,(u,w)=cv2.minMaxLoc(q)
        if v>b[0]: b=(v,s,x-4+u/3,y-4+w/3)
    KN.append(b)
KN=np.array(KN); print(KN.round(3)[:,:4].tolist())
A6=cv2.imread('mask_k22.png',0).astype('f4')/255; A6=np.clip((G(A6,2)-.12)/.8,0,1)
CW,CH=154,164; Z=2*k; SW,SH=264,282
SPR=[];full=np.zeros((H,W),'f4'); meta=[]
for (v,s,x,y) in KN:
    # sprite origin in poster px (template crop origin is (-25,-12) from the knob box)
    ox,oy=x-25*s,y-12*s
    M=np.array([[Z,0,-ox*Z],[0,Z,-oy*Z]]); im=cv2.warpAffine(P,M,(SW,SH),flags=cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
    f=s*Z/6; al=cv2.warpAffine(cv2.GaussianBlur(A6,(0,0),1.2),np.array([[f,0,0],[0,f,0.]]),(SW,SH),flags=cv2.INTER_AREA)
    SPR.append(np.dstack([im,al])); meta.append((ox,oy,s))
    F=cv2.warpAffine(A6,np.array([[s/6,0,ox],[0,s/6,oy]]),(W,H),flags=cv2.INTER_AREA); full=np.maximum(full,F)
np.save('spr.npy',np.array(SPR,'f4')); np.save('meta.npy',np.array(meta)); np.save('row.npy',np.array(row))
# text/logo/star boxes
box=np.zeros((H,W),'u1'); box[70:205,385:875]=1; box[1395:1530,440:825]=1
yy,xx=np.mgrid[:H,:W].astype('f4'); sd=np.hypot(xx-623.5,yy-320); star=sd<95
obj=(cv2.dilate((full>.02).astype('u1'),cv2.getStructuringElement(2,(9,9)))>0)
# clean red set: low-order surface fitted on shadow-free floor
tree=(xx>150)&(xx<1100)&(yy>360)&(yy<1390); ok=~(obj|star|(box>0)|tree)
u,v=xx/630-1,yy/800-1; terms=[(i,j) for i in range(7) for j in range(7-i)]
B=lambda m:np.stack([u[m]**i*v[m]**j for i,j in terms],1)
sm=G(P,3); inner=(tree&~obj); L=sm.sum(2)
# keep the brighter floor pixels between knobs so the pool of light survives without the shadows
loc=cv2.dilate(np.where(inner,L,0).astype('f4'),np.ones((61,61))); lit=inner&(L>loc*.93)&((yy>560)|(np.abs(xx-623)>90)); idx=np.zeros((H,W),bool); idx[::4,::4]=1
m=idx&(ok|lit); plate=np.zeros_like(P); al=np.ones((H,W),bool); BA=B(al); Bm=B(m)
for c in range(3): plate[...,c]=(BA@np.linalg.lstsq(Bm,sm[...,c][m],rcond=None)[0]).reshape(H,W)
plate=plate.clip(0,255)
def fill(im,hole,ss=(3,6,12,24,48)):
    w=1-hole.astype('f4'); f=im*w[...,None]; o=im.copy(); d=w.copy()
    for s in ss:
        n=G(f,s);q=G(w,s);kk=(d<.5)&(q>.06);o[kk]=(n/np.maximum(q,1e-5)[...,None])[kk];d[kk]=1
    return o
bgf=fill(P,obj|star|(box>0)); bgf=np.where((star|(box>0))[...,None],plate,bgf)
Sh=G(bgf,2.0)/np.maximum(plate,4); e=np.clip(np.minimum.reduce([xx,W-xx])/60,0,1); 
near=np.clip(G(((xx>190)&(xx<1060)&(yy>390)&(yy<1385)).astype('f4'),28),0,1)[...,None]; Sh=1+(Sh-1)*near
def ext(a,bv):
    a=cv2.resize(a,(1080,1371),interpolation=cv2.INTER_AREA); return cv2.copyMakeBorder(a,OY,1920-1371-OY,0,0,bv)
pl=ext(plate,cv2.BORDER_REPLICATE); Y=np.arange(1920)[:,None,None]
fall=1-.34*np.clip((OY-Y)/OY,0,1)**1.3-.42*np.clip((Y-OY-1371)/(1920-1371-OY),0,1)**1.2
pl=(G(pl,14)*fall).astype('f4'); np.save('plate.npy',pl); np.save('shadow.npy',ext(Sh.astype('f4'),cv2.BORDER_REPLICATE))
st=(P-G(bgf,3))*np.clip((92-sd)/40,0,1)[...,None]*(1-full[...,None]); np.save('star.npy',ext(st.clip(0,255).astype('f4'),cv2.BORDER_CONSTANT))
def layer(x0,y0,x1,y1,thr):
    r=P[y0:y1,x0:x1]; b0=fill(r,cv2.dilate((np.abs(r-cv2.medianBlur(r.astype('u1'),81)).max(2)>22).astype('u1'),np.ones((9,9)))>0,(4,8,16,32,64)); b0=G(b0,5)
    d=np.abs(r-b0).max(2); lm=G(cv2.dilate(d,np.ones((5,5))),1); a=np.clip((d-thr)/np.maximum(lm*.92-thr,18),0,1); 
    a[cv2.dilate((d>thr*2.2).astype('u1'),np.ones((3,3)))==0]=0
    col=b0+(r-b0)/np.maximum(a,.35)[...,None]; o=np.zeros((H,W,4),'f4'); o[y0:y1,x0:x1]=np.dstack([col.clip(0,255)*a[...,None],a*255]); return ext(o,cv2.BORDER_CONSTANT)
np.save('logo.npy',layer(385,70,875,205,9)); np.save('text.npy',layer(440,1395,825,1530,9))
ref=ext(P,cv2.BORDER_REPLICATE); np.save('ref.npy',ref)
tx=np.load('text.npy');lg=np.load('logo.npy'); q=lambda l:l[...,:3]+pl*(1-l[...,3:]/255)
s=lambda i:cv2.resize(i.clip(0,255).astype('u1'),(480,853))
cv2.imwrite('p1.jpg',np.hstack([s(pl),s(pl*np.load('shadow.npy')),s(q(lg)+q(tx)-pl+np.load('star.npy')),s(ref)]))
