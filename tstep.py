from tview import *
@torch.inference_mode()
def test():
 n=len(A);m,s=netload();om,osd,am,sd=params(s,'cpu')
 h=m.reset(n);rows=[];g=torch.tensor(np.stack([noise(k,0) for k in seeds],1))
 for j in range(300):
  r=A[:,j,:5];q=features(r);vel=(r[:,:2]-A[:,max(j-1,0),:2])*10
  prop=scaleprop(torch.tensor(np.c_[r[:,:2],vel,np.full(n,j>0)],dtype=torch.float))
  prev=(torch.tensor(A[:,j-1,5:7] if j else r[:,:2],dtype=torch.float)-am)/sd
  rgb=np.stack([render(o) for o in q]);k=1
  if j%5==0:
   k=5;dx=np.where(q[:,2]<256,128,-128);u=r.copy();u[:,2]+=dx;d=geometry(u)
   valid=(d['block_wall_gap']>=0)&(~d['inside'])&(d['contact_distance'].min(1)>0)
   rgb=np.concatenate([rgb,rgb,np.stack([hide(o) for o in q]),np.stack([moved(o,x) for o,x in zip(q,dx)]),rgb])
   prop=prop.repeat(k,1);prop[-n:,0]+=.25
  z=m.obs((torch.tensor(rgb),prop))
  ht,l,e,y=decide(m,h.repeat(k,1,1),z,prev.repeat(k,1),torch.full((k*n,),j),g[j].repeat(k,1))
  h=ht[:n]
  if k==1:continue
  act=(am+sd*y).clamp(0,512).view(k,n,2).numpy();e=e.view(k,n).numpy();p=l.softmax(-1).view(k,n,-1).numpy()
  for b,name in enumerate(['orig','sham','hide','move','proprio']):
   if b==0:continue
   for i in range(n):
    diff=act[b,i]-act[0,i]
    rows.append(dict(scene=seeds[i],step=j,mode=name,valid=int(valid[i]),dx=dx[i],delta=np.linalg.norm(diff),along=diff[0]*np.sign(dx[i]),edge_change=int(e[b,i]!=e[0,i]),tv=np.abs(p[b,i]-p[0,i]).sum()/2,base_step=np.linalg.norm(act[0,i]-(prev[i]*sd+am).numpy()),x=act[0,i,0],y=act[0,i,1],newx=act[b,i,0],newy=act[b,i,1],ref_error=np.linalg.norm(act[0,i]-A[i,j,5:7])))
 savecsv(D/'step.csv',rows)
test()
