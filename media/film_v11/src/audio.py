import numpy as np, wave
SR=48000;D=54;N=SR*D;t=np.arange(N)/SR;L=np.zeros(N);R=np.zeros(N);rg=np.random.default_rng(3)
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
ch=[(0,6.6,[38,45,53,57,62],700),(5.4,7,[34,46,53,58,62],900),(11.2,6.6,[41,53,57,60,65],1200),(16.8,5.4,[43,50,58,62,67],800),(21.1,6,[38,50,57,65,69],1500),(26.1,5.6,[34,46,58,62,65],1500),(30.6,5.4,[41,53,57,60,69],1700),(35,4.9,[36,48,55,64,67],1600),(38.8,6.4,[43,50,58,62,70],1500),(44.4,6,[34,46,53,62,65],1700),(49.4,4.6,[38,50,57,62,66],1700)]
for a,d,n,fc in ch:
    l,r=pad(n,d,fc);i=int(a*SR);m=min(len(l),N-i);L[i:i+m]+=.16*l[:m];R[i:i+m]+=.16*r[:m]
def pluck(m,d=.9):
    x=np.arange(int(d*SR))/SR;f=hz(m);return (np.sin(2*np.pi*f*x+1.6*np.exp(-x*9)*np.sin(2*np.pi*2*f*x))*np.exp(-x*5.5))*np.clip(x/.004,0,1)
def boom():
    x=np.arange(int(1.8*SR))/SR;return np.sin(2*np.pi*(44*x+9*(1-np.exp(-x*16))))*np.exp(-x*2.6)*np.clip(x/.004,0,1)
def riser(d):
    x=np.arange(int(d*SR))/SR;n=rg.standard_normal(len(x));a=lp(n,900);b=lp(n,5200)-lp(n,1500);u=x/d;return (a*(1-u)+b*u)*u**2.4
arp={11.2:[57,60,65,69],16.8:[58,62,67,70],21.1:[57,62,65,69,74],26.1:[58,62,65,70,74],30.6:[57,60,65,69,72],35:[60,64,67,72,76],38.8:[58,62,67,70],44.4:[58,62,65,70,74,77],49.4:[62,66,69,74]}
ks=sorted(arp);st=.26;x=11.6;i=0
while x<52.4:
    k=max(q for q in ks if q<=x);ns=arp[k];fast=26.1<=x<38.2 or 44.4<=x<49
    s=pluck(ns[(i*3)%len(ns)]+(12 if i%4==3 else 0))
    for e,(dl,g) in enumerate([(0,1),(.39,.42),(.78,.2),(1.17,.09)]): add(s,x+dl,(.085 if fast else .05)*g,.6*np.sin(i*1.7+e*2))
    x+=st if fast else 2*st;i+=1
for a,g in [(0,.5),(2.6,.6),(5.4,.4),(11.2,.5),(16.8,.45),(18.1,.6),(21.3,.5),(26.1,.55),(38.8,.5),(44.4,.55),(49.4,.6)]: add(boom(),a,g)
for a,d,g in [(4.1,1.3,.09),(9.9,1.3,.1),(20.0,1.4,.13),(24.6,1.5,.13),(37.4,1.4,.12),(43.0,1.4,.12),(48.0,1.4,.12)]:
    q=riser(d);add(q/np.abs(q).max(),a,g,-.2)
# power going down: a hum that sinks as the windows go dark
x=np.arange(int(2.6*SR))/SR;u=np.clip((x-1.3)/1.2,0,1);f=100*(1-.75*u**1.5);p=2*np.pi*np.cumsum(f)/SR
add((np.sin(p)+.5*np.sin(2*p)+.3*np.sin(3*p))*np.clip(x/.1,0,1)*(1-u)**.7,0,.14)
# sensor pings, one note per ray, three bars, the end
for a in (6.0,8.0,10.0): add(pluck(81,1.6),a,.12);add(pluck(81,1.6),a+.3,.05,.6)
for k in range(14): add(pluck(62+[0,3,7,10,12,15,19][k%7]+12*(k//7),1.4),21.5+.16*k,.09,.7*np.sin(k))
for k in range(3): add(pluck([70,74,77][k],1.6),40.1+.55*k,.15)
for k in range(8): add(pluck(72+[0,2,6,7,9,12,14,18][k],1.6),50.2+.1*k,.1)
for x in np.arange(26.6,38.2,.52).tolist()+np.arange(44.7,49,.52).tolist():
    y=np.arange(int(.3*SR))/SR;add(np.sin(2*np.pi*(48*y+4*(1-np.exp(-y*40))))*np.exp(-y*12),x,.3)
# rain
g=np.interp(t,[0,.5,11,17,26,38,39,44,49,50,54],[.3,1,1,.8,.6,.35,0,0,0,.7,.7])
for c,q in ((0,L),(1,R)):
    n=rg.standard_normal(N);n=lp(n,7000)-lp(n,900);q+=.13*g*n/np.abs(n).std()*.35
# reverb
ir=rg.standard_normal((2,int(2.2*SR)))*np.exp(-np.arange(int(2.2*SR))/SR*2.6)
def rev(x,h):
    n=len(x)+len(h);w=np.fft.irfft(np.fft.rfft(x,n)*np.fft.rfft(lp(h,3800),n),n)[:len(x)];return x+.22*w/np.sqrt((h**2).sum())
L,R=rev(L,ir[0]),rev(R,ir[1]);f=np.clip(t/.05,0,1)*np.clip((D-t)/1.6,0,1);o=np.tanh(np.stack([L,R],1)*1.25*f[:,None]);o*=.82/np.abs(o).max()
w=wave.open('audio.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(SR);w.writeframes((o*32767).astype('<i2').tobytes());w.close();print('ok',np.sqrt((o**2).mean()))
