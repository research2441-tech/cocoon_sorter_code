import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, cv2
from scipy.ndimage import map_coordinates, gaussian_filter1d
from sim import *; from measure import *; from run_main import singulation_fault
plt.rcParams.update({'font.family':'Liberation Serif','font.size':7,'mathtext.fontset':'stix','axes.linewidth':0.5})
BLUE='#257de0'; ORG='#f47230'; AQ='#00b894'
def edges(dimg,mask):
    cx,cy,phi,Lp,Wp=orientation(mask); ax=np.array([np.cos(phi),np.sin(phi)]); nm=np.array([-ax[1],ax[0]])
    R=0.5*Wp+14; rr=np.arange(-R,R+1e-6,0.25); P=[]
    for s in np.arange(-0.8*0.5*Lp,0.8*0.5*Lp,3.0):
        px=cx+s*ax[0]+rr*nm[0]; py=cy+s*ax[1]+rr*nm[1]
        prof=map_coordinates(dimg,[py,px],order=1); mp=map_coordinates(mask.astype(np.float32),[py,px],order=1)
        ins=np.nonzero(mp>0.5)[0]
        if len(ins)==0: continue
        g=gaussian_filter1d(prof,3.0,order=1); i0,i1=ins[0],ins[-1]
        ia=max(i0-24,1)+int(np.argmax(g[max(i0-24,1):i0+24])); ib=max(i1-24,1)+int(np.argmin(g[max(i1-24,1):i1+24]))
        P.append((px[ia],py[ia])); P.append((px[ib],py[ib]))
    return np.array(P),(cx,cy,phi,Lp)
rng=np.random.default_rng(11)
cfg=SETTINGS['A']; pool,illum=belt_pool(rng,cfg); bg=render_background(cfg,pool,illum,rng)
while True:
    c=sample_cocoon(rng,cfg)
    if c['waist']>0.1 and not c['touch'] and not c['stained'] and c['e']<0.94: break
fr=[render_frame(c,t,cfg,pool,illum,rng) for t in range(5)]
fig=plt.figure(figsize=(3.45,1.42),dpi=600)
a1=fig.add_axes([0.0,0.02,0.30,0.92]); a2=fig.add_axes([0.40,0.20,0.32,0.72]); a3=fig.add_axes([0.73,0.02,0.27,0.92])
m,d=bg_mask(fr[2],bg); P,(cx,cy,phi,Lp)=edges(d,m)
a1.imshow(fr[2],cmap='gray',vmin=0,vmax=255); a1.plot(P[:,0],P[:,1],'.',ms=1.2,color=ORG,mec='none')
a1.plot([cx-0.5*Lp*np.cos(phi),cx+0.5*Lp*np.cos(phi)],[cy-0.5*Lp*np.sin(phi),cy+0.5*Lp*np.sin(phi)],color=BLUE,lw=0.6,ls='--')
a1.set_axis_off(); a1.set_title('(a) sub-pixel edges',fontsize=7,pad=2)
est=[]
for t,f in enumerate(fr):
    m,d=bg_mask(f,bg); s,w,_=subpixel_width_profile(d,m); est.append(frame_estimate(f,bg,c['blur']))
    a2.plot(s*KAPPA,w*KAPPA,lw=0.6,color=plt.cm.Blues(0.35+0.13*t))
db,sb=fuse([e[0] for e in est],[e[1] for e in est])
a2.axhline(c['D'],color='#191919',lw=0.6,ls=':'); a2.text(-11,c['D']+0.25,'caliper $D$',fontsize=6)
for t,(dt,st) in enumerate(est): a2.plot(8.5+0.35*t,dt,'o',ms=2,color=plt.cm.Blues(0.35+0.13*t),mec='none')
a2.errorbar(11.0,db,yerr=1.645*sb,fmt='s',ms=2.5,color=ORG,lw=0.7,capsize=1.5)
a2.set_xlabel('station along long axis (mm)',fontsize=6,labelpad=1); a2.set_ylabel('width (mm)',fontsize=6,labelpad=1)
a2.tick_params(labelsize=5.5,length=2,pad=1); a2.set_ylim(c['D']-4.5,c['D']+1.8); a2.set_xlim(-13,12.5)
for sp in ['top','right']: a2.spines[sp].set_visible(False)
a2.set_title('(b) profiles over 5 roll states',fontsize=7,pad=2)
while True:
    c2=sample_cocoon(rng,cfg); c2['touch']=True
    f2=render_frame(c2,2,cfg,pool,illum,rng); m2,_=bg_mask(f2,bg)
    if singulation_fault(m2): break
vis=cv2.cvtColor(f2,cv2.COLOR_GRAY2RGB).astype(float)/255; ov=vis.copy(); ov[m2.astype(bool)]=[0.96,0.45,0.19]
a3.imshow(0.55*vis+0.45*ov); a3.set_axis_off(); a3.set_title('(c) singulation fault',fontsize=7,pad=2)
plt.savefig('figs/fig2.png',dpi=600,bbox_inches='tight',pad_inches=0.01)
print(c['D'],db,sb,est)
