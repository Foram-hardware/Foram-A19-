import numpy as np,subprocess,scipy.signal as sg,sys
sys.argv=['x']; import render as R
SR=48000; N=10*SR; rng=np.random.RandomState(3)
def load(f): 
    x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,'f4').copy(); return x/np.abs(x).max()
dry=np.zeros((N+4*SR,2)); wet=dry.copy()
def put(x,t,g,pan=0.,rv=.25):
    i=int(t*SR); l=np.array([np.cos((pan+1)*np.pi/4),np.sin((pan+1)*np.pi/4)])*1.414*g; y=x[:,None]*l; dry[i:i+len(x)]+=y; wet[i:i+len(x)]+=y*rv
hz=lambda m:440*2**((m-69)/12)
def bell(m,d=3.,b=1.):
    t=np.arange(int(d*SR))/SR; f=hz(m); y=0
    for r,a,q in((.5,.18,1.0),(1,1,1),(1.0015,.5,1.1),(2.0,.45*b,1.7),(2.76,.22*b,2.6),(4.07,.12*b,4),(5.43,.07*b,6)): 
        if f*r<16000: y=y+a*np.sin(2*np.pi*f*r*t)*np.exp(-t*q*2.6/d*1.6)
    return y*np.minimum(t/.003,1)*np.minimum((d-t)/.1,1)
def ping(m):
    t=np.arange(int(.9*SR))/SR; f=hz(m); return sum(a*np.sin(2*np.pi*f*r*t)*np.exp(-t*q) for r,a,q in((1,1,9),(2.76,.35,18),(5.4,.12,36)))*np.minimum(t/.0008,1)
ck=load('click.mp3'); on=np.argmax(np.abs(ck)>.25); pk=max(on-int(.004*SR),0); ck=ck[pk:pk+int(.28*SR)]; ck*=np.minimum(np.arange(len(ck))/80,1)*np.exp(-np.arange(len(ck))/SR*9)
sos=sg.butter(2,[500,9000],'band',fs=SR,output='sos'); ck=sg.sosfilt(sos,ck); ck/=np.abs(ck).max()
tn=load('turn.mp3'); tn=sg.sosfilt(sg.butter(2,[700,8000],'band',fs=SR,output='sos'),tn); tn/=np.sqrt((tn**2).mean())*6
# opening bell + falling light
put(bell(86,3.2,.8),.36,.16,0,.6); put(bell(74,3.6,.6),.36,.12,0,.6)
for j,m in enumerate([98,93,90,86,81,78]): put(bell(m,1.2,.4),.55+j*.17,.028,[-.5,.5][j%2],.9)
# a rising D-major line, one step per landing
row={6:[62,66,69,74,69,66],5:[64,69,71,76,71],4:[66,69,74,78],3:[69,74,78],2:[74,78],1:[86]}
cnt={}
put(ck,1.75,.30,0,.3); put(ping(50+12),1.75,.10,0,.5)
for n,i in enumerate(R.order):
    r=int(R.ROW[i]); j=cnt.get(r,0); cnt[r]=j+1; t=R.LAND[i]; pan=(R.CC[i,0]-623)/390*.55; a=(.27 if j==0 else .20)*(1+.05*rng.randn())
    k=2**(rng.uniform(-.06,.06)+(6-r)*.03); c=np.interp(np.arange(0,len(ck)-1,k),np.arange(len(ck)),ck); put(c,t,a*(1.35 if r==1 else 1),pan,.28)
    put(ping(row[r][j]+12),t,.060 if r>1 else .09,pan,.6)
    s=int(rng.uniform(0,1.2)*SR); L=int((R.FL[i]-.08)*SR); w=tn[s:s+L]*np.sin(np.pi*np.linspace(0,1,L))**1.5; put(w,t-R.FL[i],.030,pan,.3)
put(bell(86,3.5,.7),5.75,.13,0,.7); put(bell(74,3.5,.7),5.75,.10,0,.7)
# shimmer following the light sweep
t=np.arange(int(1.9*SR))/SR; e=np.sin(np.pi*np.clip(t/1.9,0,1))**2; nz=rng.randn(len(t)); sh=sg.sosfilt(sg.butter(2,[5500,13000],'band',fs=SR,output='sos'),nz)*e
put(sh,6.0,.018,-.2,.8)
for j in range(16): put(bell([86,90,93,98,102,105][(j*5)%6],.9,.3),6.1+j*.095,.013*np.sin(np.pi*(j+1)/17)**.5,-.6+1.2*j/15,1.)
# warm bed and resolution: Bm9 > G > A > D
def pad(ms,t0,d,g):
    t=np.arange(int(d*SR))/SR; e=np.clip(t/.9,0,1)**1.5*np.clip((d-t)/1.1,0,1)**1.3
    for k,m in enumerate(ms):
        y=sum(np.sin(2*np.pi*hz(m)*(1+c)*t+p)+.22*np.sin(4*np.pi*hz(m)*(1+c)*t) for c,p in((-.0012,0),(.0013,2),(0,4)))*e; put(y,t0,g/len(ms),(-.5+k/(len(ms)-1)) if len(ms)>1 else 0,.5)
pad([38,50,57,62,66],0,3.4,.075); pad([47,54,59,62,69],2.4,2.6,.085); pad([43,50,59,62,67],4.0,2.7,.095); pad([45,52,57,61,64],5.8,2.6,.085); pad([38,50,57,62,66,69],7.5,2.49,.13)
for j,(m,tt) in enumerate([(78,7.9),(81,8.15),(86,8.4),(90,8.65),(74,9.0),(81,9.0),(86,9.0)]): put(bell(m,2.6,.6),tt,.060 if j<4 else .075,(-.3+.12*j),.7)
# hall
tt=np.arange(int(2.4*SR))/SR; ir=np.stack([sg.sosfilt(sg.butter(1,[250,6500],'band',fs=SR,output='sos'),rng.randn(len(tt)))*np.exp(-tt*2.9)*np.clip(tt/.012,0,1) for _ in range(2)],1); ir/=np.sqrt((ir**2).sum(0))
rv=np.stack([sg.fftconvolve(wet[:,c],ir[:,c])[:len(dry)] for c in range(2)],1); x=(dry+rv*.55)[:N]; x*=np.clip((10-np.arange(N)/SR)/.45,0,1)[:,None]**1.2
x/=np.abs(x).max()*1.12; x.astype('f4').tofile('mix.f32')
