"""Fig. 2: the camera layouts in black and white, drawn from the geometry of Section 3.B / Table 2.
View: from upstream, i.e. as an approaching driver sees the site (+x to the right). Needs numpy + matplotlib."""
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parents[1] / "figures"
plt.rcParams.update({"font.family":["Liberation Sans","DejaVu Sans"],"font.size":8,"hatch.linewidth":0.5,"pdf.fonttype":42})
EYE=np.array([0,19.,50.]); AT=np.array([0,0.,13.])
f=AT-EYE; f/=np.linalg.norm(f); r=np.cross(f,[0,1,0]); r/=np.linalg.norm(r); u=np.cross(r,f)
def P(x,y,z):
    d=np.array([x,y,z],float)-EYE; return np.array([d@r,d@u])/(d@f)
def line(ax,pts,**k):
    q=np.array([P(*p) for p in pts]); ax.plot(q[:,0],q[:,1],solid_capstyle="round",**k)
def poly(ax,pts,**k): ax.add_patch(plt.Polygon([P(*p) for p in pts],**k))
W,H,XP=5.25,6.0,6.25          # half carriageway, camera height, pole offset (m)
def camera(ax,x):
    q=P(x,H,0); ax.plot(*q,marker="s",ms=5.5,color="k",zorder=9); ax.plot(*q,marker="o",ms=2,color="w",zorder=10)
def zone(ax,x0,x1,z0,z1,label):
    poly(ax,[(x0,0,z0),(x1,0,z0),(x1,0,z1),(x0,0,z1)],fc="0.80",ec="k",lw=0.9,hatch="////",zorder=2)
def sight(ax,x,x0,x1,z1):
    for a in (x0,x1): line(ax,[(x,H,0),(a,0,z1)],color="k",lw=0.8,ls=(0,(4,2.5)),zorder=6)
def base(ax,title):
    poly(ax,[(-W,0,-14),(W,0,-14),(W,0,32),(-W,0,32)],fc="0.95",ec="none",zorder=1)
    for x in (-W,W): line(ax,[(x,0,-14),(x,0,32)],color="k",lw=1.6,zorder=3)
    for x in (-1.75,1.75):
        for z in np.arange(-14,32,4): line(ax,[(x,0,z),(x,0,z+2)],color="0.35",lw=1.1,zorder=3)
    for i,x in enumerate((-3.5,0,3.5),1):
        ax.text(*P(x,0,29.6),str(i),ha="center",va="center",fontsize=8.5,fontweight="bold",zorder=8)
    ax.text(*P(-W-.6,0,29.6),"lane",ha="right",va="center",fontsize=8)
    ax.annotate("",xy=P(8.0,0,20),xytext=P(8.0,0,30),arrowprops=dict(arrowstyle="-|>",color="k",lw=1.3))
    ax.text(*P(8.5,0,25.5),"travel",ha="left",va="center",fontsize=8)
    ax.set_title(title,fontsize=9,fontweight="bold",pad=2)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(P(-11.5,0,30)[0],P(11.8,0,30)[0]); ax.set_ylim(P(0,0,32)[1]-.005,P(0,7.6,0)[1])
def pole(ax,x): line(ax,[(x,0,0),(x,H,0)],color="k",lw=2.0,zorder=5)
def zl(ax,z,txt): ax.text(*P(-W-1.1,0,z),txt,ha="right",va="center",fontsize=7.5)
fig,axs=plt.subplots(2,2,figsize=(5.2,3.75)); a,b,c,d=axs.flat
base(a,"(a) Gantry, three cameras"); pole(a,-XP); pole(a,XP); line(a,[(-XP,H,0),(XP,H,0)],color="k",lw=2.0,zorder=5)
for x in (-3.5,0,3.5):
    zone(a,x-1.75,x+1.75,8,12,""); camera(a,x); sight(a,x,x-1.75,x+1.75,12)
zl(a,10,"zone\n8–12 m")
base(b,"(b) Right-side pole"); pole(b,XP); camera(b,XP); zone(b,-W,W,16.5,24.5,""); sight(b,XP,-W,W,24.5)
base(c,"(c) Left-side pole"); pole(c,-XP); camera(c,-XP); zone(c,-W,W,16.5,24.5,""); sight(c,-XP,-W,W,24.5)
base(d,"(d) Two roadside poles")
zone(d,-W,W,16.5,24.5,"")
for x in (-XP,XP): pole(d,x); camera(d,x); sight(d,x,-W,W,24.5)
for ax in (b,c,d): zl(ax,20.5,"zone\n16.5–\n24.5 m")
fig.subplots_adjust(0.01,0.01,0.99,0.95,0.04,0.1)
fig.savefig(OUT / "fig2_layouts_bw.png",dpi=600,facecolor="w"); fig.savefig(OUT / "fig2_layouts_bw.pdf")
