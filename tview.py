from fit import *
import roll
from pixels import base,Image,ImageDraw
from src.geometry import world
D=Path('reports/demo40')
a=np.load(D/'demo.npz')
A=np.stack([a['cnn16'+str(j)] for j in range(20)])
seeds=pools['expanded'][:20]
def netload(label='cnn16'):
 ck=load(Path('runs/H-R_D1_42_'+label+'/checkpoints/ema40.pt'));m=Policy(ck['config']).eval();m.load_state_dict(ck['model'])
 return m,ck['stats']
def hide(o,size=128):
 x,y=o[:2].astype(float);im=base(size).copy()
 ImageDraw.Draw(im).ellipse((x-15,y-15,x+15,y+15),fill='RoyalBlue')
 return np.asarray(im.resize((size,size),Image.Resampling.BILINEAR))
def moved(o,dx):
 z=o.copy();z[2]+=dx;return render(z)
if __name__=='__main__':
 import sys
 m,stats=netload();mode=sys.argv[1];i=iter(np.tile(np.where(A[:,0,2]<256,128,-128),300))
 if mode=='hide':roll.render=hide
 if mode=='move':roll.render=lambda o,size:moved(o,next(i))
 rows,tr=run(m,stats,seeds,keep=True)
 np.save(D/(mode+'.npy'),tr);savecsv(D/(mode+'.csv'),rows);print(mode,summary(rows))
