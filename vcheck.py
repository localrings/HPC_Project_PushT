from fit import *
from pixels import render
dev=sys.argv[1]
for o in ['O1','R1','R2','H1','H2']:
 c=config('H-R',obs=o)
 ds,m,opt=setup(c,dev)
 b=block(ds,[(ds.ids[0][0],8),(ds.ids[0][1],8)])
 b={k:v[:,:8] for k,v in b.items()}
 if o!='O1':
  i=b['index'][0,0];assert np.array_equal(render(np.load(c['data'])['observation'][i]),ds.rgb[i])
 encode(m,ds,b);assert b['z'].shape==(2,8,c['tokens']+1,256)
 prev=b['prev'].clone()
 h,z,l,pc=unroll(m,b,m.reset(2),torch.full((2,),-1,device=dev))
 loss,v=objective(m,b,z,l);loss.backward()
 assert torch.equal(b['prev'],prev) and m.c['arch']=='H'
 g=next((m.obs.proj if o=='O1' else m.obs.cnn).parameters()).grad.norm().item()
 assert 0<g<1e8
 opt.step();rows,tr=run(m,ds.stats,[200008],limit=3)
 print(o,dev,g,float(loss.detach()),tr[0,1,5:7],flush=True)
 del m,opt,ds,b,h,z,l,loss
Path('tests/vision5_'+dev+'.ok').touch()
