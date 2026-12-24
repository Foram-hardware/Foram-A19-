import numpy as np,subprocess
import sys;GAIN=f'volume={sys.argv[1]}dB,alimiter=limit=0.80:attack=4:release=120:level=false';SR=48000;N=SR*12
def L(f,sr=SR): 
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','2','-ar',str(sr),'-f','f32le','-'],capture_output=True).stdout,'f4').reshape(-1,2).astype('f8')
mix=np.zeros((N,2)); t=np.arange(N)/SR
def add(x,at,g=1):
    i=int(at*SR); x=x[:max(0,N-i)]; mix[i:i+len(x)]+=x*g
mu=L('music.mp3'); tm=np.arange(len(mu))/SR+.2
mu*=np.interp(tm,[0,.6,2.6,4.2,12],[1.9,1.9,1.55,1.1,1])[:,None]; add(mu,.2,1)
w=L('wind.mp3')[:N]; w/=np.sqrt((w**2).mean()); w*=np.interp(np.arange(len(w))/SR,[0,.8,3,11,12],[0,1,.6,.6,0])[:,None]; add(w,0,.011)
c=L('cloth.mp3'); c/=np.abs(c).max(); add(c,2.9,.055); add(c[::1],5.3,.04)
rng=np.random.default_rng(4); f0=lambda m:440*2**((m-69)/12)
def bell(m,d,pan,a,tub=False):
    n=int(d*4*SR); x=np.arange(n)/SR; f=f0(m); P=[(1,1,1),(2.0,.55,.7),(3.0,.3,.45),(4.2,.18,.3),(5.4,.1,.2)] if tub else [(1,1,1),(2.76,.35,.45),(5.4,.16,.22)]
    y=sum(q*np.sin(2*np.pi*f*r*x+i)*np.exp(-x/(d*e)) for i,(r,q,e) in enumerate(P)); y*=np.minimum(x/.002,1)*a
    th=(pan+1)*np.pi/4; return np.stack([y*np.cos(th),y*np.sin(th)],1)
sc=[86,88,90,93,95,98,100,102,105]
for c0,n in((3.3,9),(4.85,12)):       # glow pulses inside the sack (screen left)
    for k in range(n): add(bell(rng.choice(sc),.25+.3*rng.random(),-.35+.3*rng.random(),.010+.008*rng.random()),c0+.055*k+.05*rng.random())
for k in range(64):                   # the golden ribbon, panned with its path
    tt=7.0+3.2*(k/64)**.95; pan=np.interp(tt,[7,7.5,8.2,8.7,9.1,9.7,10.2],[-.1,.2,.8,.1,-.8,0,.7]); g=np.interp(tt,[7,7.6,8.3,8.8,9.2,10.2],[.6,1,.7,.35,1,.5])
    pool=[91,95,98,100,103,107] if tt>8.9 else sc
    add(bell(rng.choice(pool),.18+.3*rng.random(),pan,.016*g*(.5+rng.random())),tt+.03*rng.random())
for m,p,a in((67,-.2,.05),(74,.15,.04),(79,0,.035)): add(bell(m,1.3,p,a,True),9.15)
add(bell(98,.9,.6,.022),10.2); add(bell(103,.9,.7,.016),10.32)
# airy whoosh under the ribbon
nn=rng.normal(size=(N,2)); F=np.fft.rfft(nn,axis=0); fr=np.fft.rfftfreq(N,1/SR); F*=(np.exp(-((np.log2(np.maximum(fr,1)/2600))/.9)**2))[:,None]; ai=np.fft.irfft(F,N,axis=0); ai/=ai.std()
env=np.exp(-((t-7.15)/.35)**2)+.45*np.exp(-((t-8.2)/.3)**2)+.8*np.exp(-((t-9.3)/.4)**2); mix+=ai*(env*.010)[:,None]
# small hall
ir=rng.normal(size=(int(2.2*SR),2))*np.exp(-np.arange(int(2.2*SR))/SR/.5)[:,None]; ir/=np.sqrt((ir**2).sum(0)); n=N+len(ir)
wet=np.fft.irfft(np.fft.rfft(mix,n,axis=0)*np.fft.rfft(ir,n,axis=0),n,axis=0)[:N]; mix=mix+.13*wet
mix*=np.interp(t,[0,.05,11.35,12],[0,1,1,0])[:,None]; mix/=np.abs(mix).max()*1.1
subprocess.run(['ffmpeg','-y','-v','error','-f','f64le','-ar',str(SR),'-ac','2','-i','-','-af',GAIN,'-ar','48000','mix.wav'],input=mix.tobytes())
