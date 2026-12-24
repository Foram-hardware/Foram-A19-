import cv2,numpy as np
I=cv2.imread('src.png').astype('f4')
H,W=I.shape[:2]
boxes=[(38,58,318,130),(726,56,1160,194),(44,1462,628,1556),(884,1416,1164,1550)]
g=cv2.cvtColor(I.astype('u1'),cv2.COLOR_BGR2GRAY).astype('f4')
M=np.zeros((H,W),'u1')
for k,(x0,y0,x1,y1) in enumerate(boxes):
    r=I[y0:y1,x0:x1]; med=cv2.medianBlur(r.astype('u1'),61).astype('f4') if k<2 else None
    mx=r.max(2)
    if k<2: m=mx>med.max(2)+38
    elif k==2: m=(r[...,2]>150)&((r[...,2]-r[...,0])>-5)|(mx>225)
    else: m=(r.min(2)>112)&(np.abs(r[...,0]-r[...,2])<26)|((r[...,2]>95)&(r[...,1]<60)&(np.indices(r.shape[:2])[0]<60)&(np.abs(np.indices(r.shape[:2])[1]-73)<16))
    M[y0:y1,x0:x1]=m*255
# lower logo is the same artwork as the upper one: align and share its mask
tp=I[58:130,38:318].min(2); reg=I[1410:1500,870:1175].min(2)
res=cv2.matchTemplate(reg.astype('f4'),tp.astype('f4'),cv2.TM_CCOEFF_NORMED); _,sc,_,(mx_,my_)=cv2.minMaxLoc(res); print('logo match',sc,mx_,my_)
LX,LY=870+mx_,1410+my_
M[1410:1489]=np.where((np.arange(W)>880)[None],0,M[1410:1489])
lm=M[58:130,38:318].copy(); n_,lb,st_,_=cv2.connectedComponentsWithStats(lm)
for q in range(1,n_):
    if st_[q,4]<9 or (st_[q,4]<34 and st_[q,1]+st_[q,3]<46 and not st_[q,0]>255): lm[lb==q]=0
M[LY:LY+72,LX:LX+280]=np.maximum(M[LY:LY+72,LX:LX+280],lm)
cv2.imwrite('tm.png',M)
D=cv2.dilate(M,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
yy=np.arange(H)
el=np.interp(yy,[1380,1442,1474,1586,1600],[578,570,566,556,555]); er=np.interp(yy,[1385,1422,1485,1535,1597],[1025,1033,1054,1061,1060])
X=np.arange(W)[None]; leg=(X>el[:,None])&(X<er[:,None])&(yy[:,None]>1380)
u=I.astype('u1'); y0=1380
top=cv2.inpaint(u[:240],D[:240],7,cv2.INPAINT_TELEA)
def side(reg):
    # fill from one region only: hide the other side with the mask, shrink away from the border
    m=((D[y0:]>0)|~reg[y0:]).astype('u1')
    f=u[y0:].astype('f4')*(1-m)[...,None]; w=(1-m).astype('f4'); out=u[y0:].astype('f4').copy(); done=w.copy()
    for sg in (3,6,12,25,50):
        n=cv2.GaussianBlur(f,(0,0),sg); d=cv2.GaussianBlur(w,(0,0),sg)
        k=(done<.5)&(d>.12); out[k]=(n/np.maximum(d,1e-4)[...,None])[k]; done[k]=1
    return out
a_,b_=side(leg),side(~leg)
lw=cv2.GaussianBlur(leg[y0:].astype('f4'),(0,0),.9)[...,None]
bot=a_*lw+b_*(1-lw)
P=I.copy(); P[:240]=top; P[y0:]=bot
# calm the filled strokes
Pb=cv2.GaussianBlur(P,(0,0),3); w=cv2.GaussianBlur(D.astype('f4')/255,(0,0),1.2)[...,None]
P=P*(1-w)+Pb*w
Dm=cv2.dilate(D,np.ones((5,5),'u1'))>0
P[~Dm]=I[~Dm]
d=np.abs(I-P).max(2)*(D>0)
loc=cv2.dilate(d,np.ones((7,7),'u1')); a=np.clip(d/np.maximum(loc,40),0,1)
a=np.clip((a-.1)/.75,0,1)*(D>0)
pm=I-P*(1-a[...,None]); pm[D==0]=0
ra,rp=a[58:130,38:318].copy(),pm[58:130,38:318].copy(); lm2=lm.copy(); n_,lb,st_,_=cv2.connectedComponentsWithStats(lm2,connectivity=8)
for q in range(1,n_):
    X0,Y0,w_,h_,A_=st_[q]; print(X0,Y0,w_,h_,A_,end=' | ')
    if max(w_,h_)<8 and X0<250: lm2[lb==q]=0
kk=cv2.dilate(lm2,cv2.getStructuringElement(cv2.MORPH_CROSS,(5,5)))>0; ra[~kk]=0; rp[~kk]=0
h=min(72,1489-LY); a[LY:LY+h,LX:LX+280]=ra[:h]; pm[LY:LY+h,LX:LX+280]=rp[:h]
np.savez('text.npz',a=a.astype('f4'),pm=pm.astype('f4'))
cv2.imwrite('notext.png',P.clip(0,255).astype('u1'))
