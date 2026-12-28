import numpy as np, wave
SR=48000;D=52;N=SR*D;t=np.arange(N)/SR;L=np.zeros(N);R=np.zeros(N);rg=np.random.default_rng(3)
def add(sig,at,g=1,pan=0):
    i=int(at*SR);n=min(len(sig),N-i)
    if n>0: L[i:i+n]+=sig[:n]*g*np.cos((pan+1)*np.pi/4);R[i:i+n]+=sig[:n]*g*np.sin((pan+1)*np.pi/4)
def lp(x,fc):
    X=np.fft.rfft(x);f=np.fft.rfftfreq(len(x),1/SR);return np.fft.irfft(X/(1+(f/fc)**4),len(x))
hz=lambda m:440*2**((m-69)/12)
def pad(notes,dur,fc=1100):
    x=np.arange(int(dur*SR))/SR;s=[np.zeros(len(x)),np.zeros(len(x))]
    for m in notes:
        for c in (0,1):
            for det in (-.09,.07): 
                p=rg.uniform(0,6.28);f=hz(m+det*(1 if c else -1))
                for h in range(1,9): s[c]+=np.sin(2*np.pi*f*h*x+p*h)/h**1.4
    e=np.clip(x/1.1,0,1)*np.clip((dur-x)/1.3,0,1);return [lp(q,fc)*e/len(notes) for q in s]
ch=[(0,6.4,[38,50,57,62,65],900),(5.4,6.8,[34,46,58,62,65],1000),(11.2,4.6,[41,53,56,60,65],800),(15.1,5.6,[43,50,58,62,67],1300),(19.8,5.8,[38,50,57,65,69],1500),(24.9,6.3,[41,53,57,60,69],1700),(30.4,5.8,[34,46,53,62,65],1300),(35.4,5.8,[36,48,55,64,67],1500),(40.4,5.2,[43,50,58,62,67],1500),(44.7,4.2,[36,48,55,64,72],1900),(48,4,[38,50,57,62,66],1700)]
for a,d,n,fc in ch:
    l,r=pad(n,d,fc);i=int(a*SR);m=min(len(l),N-i);L[i:i+m]+=.16*l[:m];R[i:i+m]+=.16*r[:m]
def pluck(m,d=.9):
    x=np.arange(int(d*SR))/SR;f=hz(m);return (np.sin(2*np.pi*f*x+1.6*np.exp(-x*9)*np.sin(2*np.pi*2*f*x))*np.exp(-x*5.5))*np.clip(x/.004,0,1)
def boom():
    x=np.arange(int(1.8*SR))/SR;return np.sin(2*np.pi*(44*x+9*(1-np.exp(-x*16))))*np.exp(-x*2.6)*np.clip(x/.004,0,1)
def riser(d):
    x=np.arange(int(d*SR))/SR;n=rg.standard_normal(len(x));a=lp(n,900);b=lp(n,5200)-lp(n,1500);u=x/d;return (a*(1-u)+b*u)*u**2.4
arp={0:[62,65,69,74],5.4:[58,62,65,70],11.2:[56,60,65,68],15.1:[55,62,67,70],19.8:[57,62,65,69,74,77],24.9:[57,60,65,69,72,77],30.4:[58,62,65,70],35.4:[60,64,67,72,76],40.4:[58,62,67,70,74],44.7:[60,64,67,72,76],48:[62,66,69,74]}
ks=sorted(arp);st=.26;x=.6;i=0
while x<50:
    k=max(q for q in ks if q<=x);ns=arp[k];fast=19.8<=x<30 or 40.6<=x<47.6
    s=pluck(ns[(i*3)%len(ns)]+(12 if i%4==3 else 0))
    for e,(dl,g) in enumerate([(0,1),(.39,.42),(.78,.2),(1.17,.09)]): add(s,x+dl,(.085 if fast else .055)*g,.6*np.sin(i*1.7+e*2))
    x+=st if fast else 2*st;i+=1
for a,g in [(0,.5),(5.4,.42),(11.2,.4),(12.15,.5),(15.75,.55),(19.8,.55),(30.4,.5),(32.3,.4),(35.4,.42),(40.4,.5),(44.7,.55),(48,.6)]: add(boom(),a,g)
for a,d,g in [(4.0,1.4,.12),(14.1,1.5,.14),(18.4,1.4,.13),(28.8,1.6,.14),(39.0,1.4,.12),(43.2,1.5,.14),(46.6,1.4,.12)]:
    q=riser(d);add(q/np.abs(q).max(),a,g,-.2)
for a,m in [(.5,81),(15.2,76),(15.8,81),(31.7,74),(32.3,81),(36.7,70),(37.05,74),(37.4,77),(37.75,82)]+[(41.6+1.2*k,74+2*k) for k in range(3)]+[(46.0+.1*k,72+[0,2,4,7,9,12,14,16][k]) for k in range(8)]: add(pluck(m,1.6),a,.13);add(pluck(m,1.6),a+.3,.05,.6)
# four-on-floor soft pulse in flight
for x in np.concatenate([np.arange(20.3,30,.52),np.arange(40.8,47.6,.52)]): 
    y=np.arange(int(.3*SR))/SR;add(np.sin(2*np.pi*(48*y+4*(1-np.exp(-y*40))))*np.exp(-y*12),x,.3)
# reverb
ir=rg.standard_normal((2,int(2.2*SR)))*np.exp(-np.arange(int(2.2*SR))/SR*2.6)
def rev(x,h):
    n=len(x)+len(h);w=np.fft.irfft(np.fft.rfft(x,n)*np.fft.rfft(lp(h,3800),n),n)[:len(x)];return x+.22*w/np.sqrt((h**2).sum())
L,R=rev(L,ir[0]),rev(R,ir[1]);f=np.clip(t/.05,0,1)*np.clip((D-t)/1.6,0,1);o=np.tanh(np.stack([L,R],1)*1.25*f[:,None]);o*=.82/np.abs(o).max()
w=wave.open('audio.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((o*32767).astype('<i2').tobytes());w.close();print('ok',np.sqrt((o**2).mean()))
