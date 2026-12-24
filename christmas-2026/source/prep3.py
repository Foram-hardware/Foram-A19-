import cv2,numpy as np
OY,W,H=254,1194,2123
P=cv2.imread('notext.png').astype('f4'); up=lambda a:cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_LANCZOS4)
G=lambda x,s:cv2.GaussianBlur(x,(0,0),s)
L=up(P); L=L+.45*(L-G(L,1.6))                       # classical enlargement: no invented detail
sr=np.load('sr2.npy'); sr=sr+G(up(P)-sr,6)           # lock colour/tone of the detail pass to the poster
m1=np.load('masks.npy')[OY:OY+1600]; pr=np.maximum(m1[...,0],m1[...,1])
def poly(pts,b):
    m=np.zeros((1600,W),'u1'); cv2.fillPoly(m,[np.array(pts,'i4')],255); return G(m.astype('f4')/255,b)
face=poly([(925,440),(1100,440),(1105,560),(1080,625),(1000,625),(940,560)],9)
pr=np.clip(np.maximum(cv2.dilate(pr,np.ones((9,9),'u1')),face),0,1); pr2=up(pr).clip(0,1)[...,None]
P2=L*pr2+(1-pr2)*(.8*sr+.2*L)
A=np.load('santa.npy')[...,3]/255; a2=up(A).clip(0,1); a2=np.clip((a2-.5)*1.35+.5,0,1)
ext=lambda i:cv2.copyMakeBorder(i,2*OY,2*(H-1600-OY),0,0,cv2.BORDER_REPLICATE)
np.save('santa2.npy',np.dstack([ext(P2).clip(0,255)*a2[...,None],a2*255]).astype('f4'))
bg=np.load('bg.npy'); k=np.ones((1600,W),'f4'); k[:830]=0; k[:1045,1020:]=0; k*=1-cv2.dilate((A[OY:OY+1600]>.02).astype('f4'),np.ones((25,25))); k=up(G(k,5)).clip(0,1)[...,None]
det=(P2-up(P))*k; det=cv2.copyMakeBorder(det,2*OY,2*(H-1600-OY),0,0,cv2.BORDER_REFLECT_101)
np.save('bg2.npy',(up(bg)+det).clip(0,255).astype('f4'))
t=np.load('text.npz'); T=np.dstack([t['pm'],t['a'][...,None]*255]); T=cv2.copyMakeBorder(T,OY,H-1600-OY,0,0,cv2.BORDER_CONSTANT)
T=cv2.resize(T,(2160,3840),interpolation=cv2.INTER_LANCZOS4); T=T+.3*(T-G(T,1.5)); T=T.clip(-255,255); T[...,3]=T[...,3].clip(0,255)
np.save('text2.npy',T.astype('f4'))
c=lambda i:np.hstack([i[int(y):int(y)+620,int(x):int(x)+640] for x,y in((1800,860),(1300,1500),(420,1080))])
cv2.imwrite('z1.jpg',np.vstack([c(up(P)),c(P2)]).clip(0,255).astype('u1'))
