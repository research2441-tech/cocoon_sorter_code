import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Ellipse
plt.rcParams.update({'font.family':'Liberation Serif','font.size':7,'mathtext.fontset':'stix'})
fig,ax=plt.subplots(figsize=(7.16,2.35),dpi=600); ax.set_xlim(0,100); ax.set_ylim(0,36); ax.axis('off')
BLUE='#257de0'; ORG='#f47230'; AQ='#00b894'; GR='#666666'
def box(x,y,w,h,title,lines,col):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.25,rounding_size=1.2',fc='white',ec=col,lw=1.0))
    ax.add_patch(FancyBboxPatch((x,y+h-3.3),w,3.3,boxstyle='round,pad=0.25,rounding_size=1.2',fc=col,ec=col,lw=1.0))
    ax.text(x+w/2,y+h-1.65,title,ha='center',va='center',color='white',fontsize=7,fontweight='bold')
    for i,l in enumerate(lines):
        ax.text(x+w/2,y+h-5.6-2.75*i,l,ha='center',va='center',fontsize=6.3,color='#191919')
def arr(x0,y0,x1,y1,col='#191919',ls='-'):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=7,lw=0.9,color=col,ls=ls))
# --- conveyor sketch (left)
ax.add_patch(Rectangle((1,13),19,2.2,fc='#cfcfcf',ec='#191919',lw=0.6))
for xx in range(2,21,3): ax.add_patch(Circle((xx,14.1),0.9,fc='white',ec='#191919',lw=0.5))
for xx,a in [(4.5,20),(11,-15),(17.5,5)]:
    ax.add_patch(Ellipse((xx,17.4),4.6,2.8,angle=a,fc='#f5f1e6',ec='#191919',lw=0.6))
ax.add_patch(Rectangle((9.2,27),3.6,2.6,fc='#191919')); ax.add_patch(Rectangle((10.3,25.9),1.4,1.2,fc='#191919'))
ax.plot([11,6],[25.9,19.5],color=GR,lw=0.5,ls='--'); ax.plot([11,16],[25.9,19.5],color=GR,lw=0.5,ls='--')
ax.text(11,31.4,'Global-shutter camera\n5 frames, 33 ms apart',ha='center',fontsize=6.3)
ax.text(11,10.9,'Roller conveyor turns each\ncocoon about its long axis',ha='center',va='top',fontsize=6.3)
ax.annotate('',xy=(20.5,12),xytext=(1,12),arrowprops=dict(arrowstyle='-|>',lw=0.6,color=GR))
ax.text(11,5.0,'belt speed $v$, exposure $\\tau_e$',ha='center',fontsize=6.3,color=GR)
# --- stage boxes
box(23,18,17,15,'A. Segmentation',['empty-belt median model','background difference','hysteresis + floss opening','singulation check'],BLUE)
box(43,18,17,15,'B. Edge profiling',['principal long axis','normals at 1-px stations','gradient-peak sub-pixel','edges, width profile'],BLUE)
box(63,18,16,15,'C. Frame estimate',['upper-quantile width $d_t$','uncertainty $\\sigma_t$ from','profile spread + blur','projection'],BLUE)
box(82,18,17,15,'D. Evidence fusion',['inverse-variance','mean $\\bar{d}$ over frames','between-frame term','in $\\bar{\\sigma}$'],AQ)
box(63,1,36,13,'E. Risk-aware grade decision',['conformal scale $\\gamma$ from calibration split','grade posteriors $P_g$ from Gaussian interval mass','Chow rule: grade if $\\max_g P_g \\geq 1-c_r/c_e$, else recirculate'],ORG)
box(23,1,36,13,'F. Actuation',['air-jet ejectors for grades G1-G4 at known','belt offsets; deferred or unsingulated cocoons','return via recirculation lane for a second pass'],GR)
arr(20.8,24,23,24); arr(40.4,25.5,43,25.5); arr(60.4,25.5,63,25.5); arr(79.4,25.5,82,25.5)
arr(90.5,17.6,90.5,14.5); arr(62.6,7.5,59.4,7.5)
ax.plot([22.6,0.4,0.4],[2.2,2.2,11.0],color=ORG,lw=0.8,ls='--')
arr(0.4,10.0,0.9,12.2,col=ORG)
ax.text(11.5,2.8,'recirculation lane',fontsize=6,color=ORG,ha='center')
ax.plot([31.5,31.5,71],[17.6,16.1,16.1],color=GR,lw=0.7,ls=':')
arr(71,16.1,71,14.5,col=GR)
ax.text(51,16.5,'singulation fault $\\rightarrow$ forced deferral',fontsize=6,color=GR,ha='center')
plt.savefig('figs/fig1.png',dpi=600,bbox_inches='tight',pad_inches=0.02)
