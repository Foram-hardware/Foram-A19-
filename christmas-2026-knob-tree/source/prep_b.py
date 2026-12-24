exec(open('prep.py').read().split("def ext(")[0])
ssm=lambda x:np.clip(x,0,1)
# floor: real pixels outside the tree, a slightly deeper crimson pool inside it
tm=np.clip(G(((xx>120)&(xx<1130)&(yy>330)&(yy<1450)).astype("f4"),65),0,1)[...,None]
tex=np.where((star|(box>0))[...,None],plate,bgf)
PL=G(tex,16)*(1-tm)+G(plate,10)*np.array([.86,.86,.93])*tm
near=np.clip(G(((xx>110)&(xx<1140)&(yy>330)&(yy<1385)).astype('f4'),30),0,1)[...,None]
SHD=np.clip(1+(G(bgf,1.6)/np.maximum(PL,4)-1)*near,.05,1.6).astype('f4')
top,bot=280,280; W2=W; Y=np.arange(H+560)[:,None,None]
pe=cv2.copyMakeBorder(PL.astype('f4'),top,bot,0,0,cv2.BORDER_REPLICATE)
fall=1-.26*np.clip((top-Y)/top,0,1)**1.3-.30*np.clip((Y-top-H)/bot,0,1)**1.2
b=np.dstack([cv2.GaussianBlur(pe,(0,0),40)]); e=np.clip(np.maximum(top-Y,Y-top-H)/60+.5,0,1); pe=(pe*(1-e)+b*e)*fall
np.save('L_plate.npy',pe.astype('f4'))
# split the shadow field between knobs (weights sum to one, so all settled == poster)
cx=KN[:,2]+52; cy=KN[:,3]+138
D=np.stack([np.exp(-(((xx-a)/42)**2+((yy-c)/38)**2)/2) for a,c in zip(cx,cy)])+1e-6; Wt=D/D.sum(0)
R=150; S=[]
lg=np.log(SHD)
for i,(a,c) in enumerate(zip(cx,cy)):
    x0,y0=int(a)-R,int(c)-R; w=cv2.copyMakeBorder((lg*Wt[i][...,None]),R,R,R,R,cv2.BORDER_CONSTANT)[y0+R:y0+3*R,x0+R:x0+3*R]
    v=np.clip((R-np.hypot(*(np.mgrid[:2*R,:2*R]-R)))/50,0,1)[...,None]; S.append((w*v,x0,y0))
np.save('L_sh.npy',np.array([s[0] for s in S],'f4')); np.save('L_shp.npy',np.array([s[1:] for s in S])); np.save('L_c.npy',np.stack([cx,cy],1))
rec=np.zeros((H,W,3),'f4')
for w,x0,y0 in S: rec[y0:y0+2*R,x0:x0+2*R]+=w[:min(2*R,H-y0)]
rem=(lg-rec); np.save('L_rem.npy',rem.astype('f4')); print('shadow left over',np.abs(rem).max(),np.abs(rem).mean())
f2=np.clip((82-sd)/34,0,1)[...,None]*np.clip((378-yy)/6,0,1)[...,None]
np.save('L_star.npy',((P-G(tex,3))*f2).clip(0,255)[210:430,513:733].astype('f4'))
# logo keeps its original pixels; only its ground is matched to the clean floor
m=G(cv2.dilate((np.abs(P-G(tex,3)).max(2)>14).astype('f4')*(box*(yy<300)),np.ones((7,7))),1.6)[...,None]
hm=cv2.dilate((np.abs(P-G(P*0+plate,3)).max(2)>9999).astype('u1'),np.ones((3,3)));L0=P[40:235,355:905];md=cv2.medianBlur(L0.astype('u1'),61).astype('f4');hh=cv2.dilate((np.abs(L0-G(md,6)).max(2)>16).astype('u1'),np.ones((7,7)))>0;gb=G(fill(L0,hh),6);dl=L0-gb;m=ssm(G(cv2.dilate((np.abs(dl).max(2)>13).astype('f4'),np.ones((5,5))),1.1))[...,None];pp=PL[40:235,355:905];np.save('L_logo.npy',np.dstack([(pp+dl)*m,m*255])[20:175,20:530].astype('f4'))
r=P[1395:1530,440:825]; b0=PL[1395:1530,440:825]*0+G(np.where((cv2.dilate((np.abs(P-G(tex,3)).max(2)>9).astype('u1'),np.ones((7,7)))[1395:1530,440:825]>0)[...,None],G(tex,3)[1395:1530,440:825],r),4)
d=(r-b0)[...,1]; pk=cv2.dilate(cv2.GaussianBlur(d,(0,0),1),np.ones((7,7))); pk=cv2.GaussianBlur(pk,(0,0),2); a=np.clip((d-4)/np.maximum(pk*.8-4,14),0,1); a[cv2.dilate((d>16).astype('u1'),np.ones((3,3)))==0]=0
col=(b0+(r-b0)/np.maximum(a,.4)[...,None]).clip(0,255); np.save('L_text.npy',np.dstack([col*a[...,None],a*255]).astype('f4'))
q=lambda l,b:l[...,:3]+b*(1-l[...,3:]/255); g=np.full((1,1,3),60.)
cv2.imwrite('p2.jpg',np.vstack([cv2.resize(x.clip(0,255).astype('u1'),(1020,310 if i<2 else 358),interpolation=cv2.INTER_CUBIC) for i,x in enumerate([q(np.load('L_logo.npy'),PL[60:215,375:885]),P[60:215,375:885],q(np.load('L_text.npy'),PL[1395:1530,440:825]),r])]))
cv2.imwrite('p3.jpg',np.hstack([cv2.resize(x.clip(0,255).astype('u1'),(630,1080 if x.shape[0]>1700 else 800)) if 0 else cv2.resize(x.clip(0,255).astype('u1'),(630,800)) for x in(pe,PL*SHD,PL*np.exp(rec),P)]))
