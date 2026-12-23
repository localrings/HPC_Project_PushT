"""Privileged shooting MPC with elite resampling for PushT."""
import math, time, argparse, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from shapely.geometry import Point
from pymunk._chipmunk import lib as cp
from env import PushTEnv, pymunk_to_shapely

def center(p):
    x,y,a=p
    return np.array([x-45*math.sin(a),y+45*math.cos(a)])

GOAL=center((256,256,math.pi/4))
def error(p):
    return math.hypot(*(center(p)-GOAL),110*math.sin((p[2]-math.pi/4)/2))

def smooth_path(start, points, speed):
    """Ease into and out of each segment, round corners with a binomial filter."""
    x,y=start
    raw=[(x,y)]*3
    for i,(u,v) in enumerate(points):
        dx,dy=u-x,v-y
        length=math.hypot(dx,dy)
        if length<0.01: continue
        rate=speed if i==2 else 17.5
        count=max(2,math.ceil(length/rate))
        for j in range(1,count+1):
            t=j/count
            f=t + .36*t*(1-t)*(2*t-1)
            raw.append((x+dx*f,y+dy*f))
        x,y=u,v
    raw.extend([(x,y)]*2)
    return [((a[0]+4*b[0]+6*c[0]+4*d[0]+e[0])/16,
             (a[1]+4*b[1]+6*c[1]+4*d[1]+e[1])/16)
            for a,b,c,d,e in zip(raw,raw[1:],raw[2:],raw[3:],raw[4:])]

from src.geometry import V
# Each edge runs from V[i] to V[i+1]. Positive local normal points into the T.
edges=[]
for v,w in zip(V,np.roll(V,-1,axis=0)):
    length=math.hypot(*(w-v))
    tx,ty=(w-v)/length
    edges.append(tuple(map(float,(*v,tx,ty,length))))

class Expert:
    def __init__(self,seed):
        self.rng=np.random.default_rng(seed)
        self.sim=PushTEnv()
        self.sim.seed(0)
        self.sim.reset()
        self.sim.collision_handeler.post_solve=lambda *args:None

    def plan(self,e):
        rng=self.rng
        obs=e._get_obs()
        start=obs[:2]
        c=center(obs[2:])
        err=error(obs[2:])
        s,a,b=self.sim.space._space,self.sim.agent._body,self.sim.block._body
        pos=tuple(e.block.position)
        ang=e.block.angle
        vel=tuple(e.agent.velocity)
        bv=tuple(e.block.velocity)
        av=e.block.angular_velocity
        speed=3.1+5.4*min(1,err/65)
        gx,gy=map(float,GOAL)
        def predict(actions,edge):
            x0,y0,tx,ty,L=edges[edge]
            streak=longest=hits=wrong=0
            # Clear the prior trial's contact bias before restoring the snapshot.
            cp.cpBodySetPosition(a,(-500.,-500.))
            cp.cpBodySetPosition(b,(256.,256.))
            cp.cpSpaceStep(s,.01)
            cp.cpBodySetAngle(b,ang)
            cp.cpBodySetPosition(b,pos)
            cp.cpBodySetVelocity(b,bv)
            cp.cpBodySetAngularVelocity(b,av)
            cp.cpBodySetPosition(a,tuple(start))
            cp.cpBodySetVelocity(a,vel)
            best=err
            regression=bending=0.
            lastx,lasty=start
            vx,vy=vel[0]*.1,vel[1]*.1
            for idx,(x,y) in enumerate(actions):
                dx,dy=x-lastx,y-lasty
                bending+=math.hypot(dx-vx,dy-vy)
                lastx,lasty,vx,vy=x,y,dx,dy
                for _ in range(10):
                    p=cp.cpBodyGetPosition(a)
                    v=cp.cpBodyGetVelocity(a)
                    cp.cpBodySetVelocity(a,(.8*v.x+x-p.x,.8*v.y+y-p.y))
                    cp.cpSpaceStep(s,.01)
                # Fast contact proxy for scoring only. Final labels use Clean V1.
                if abs(cp.cpBodyGetAngularVelocity(b))>1e-4 or cp.cpBodyGetVelocity(b).x**2+cp.cpBodyGetVelocity(b).y**2>.01:
                    q=cp.cpBodyWorldToLocal(b,cp.cpBodyGetPosition(a))
                    u,v=q.x-x0,q.y-y0
                    along=u*tx+v*ty
                    gap=u*ty-v*tx
                    if 2.5<along<L-2.5 and 13.9<gap<15.3:
                        streak+=1
                        longest=max(longest,streak)
                        hits+=int(idx>=len(actions)//2)
                    else:
                        streak=0
                        wrong+=int(idx>=3)
                else:
                    streak=0
                if idx%3==2 or idx==len(actions)-1:
                    p=cp.cpBodyGetPosition(b)
                    theta=cp.cpBodyGetAngle(b)
                    dist=math.hypot(p.x-45*math.sin(theta)-gx,
                                    p.y+45*math.cos(theta)-gy,
                                    110*math.sin((theta-math.pi/4)/2))
                    best=min(best,dist)
                    regression=max(regression,dist-best)
            penalty=min(1,err/28)*(2.6*max(0,4-longest)+min(28,wrong*2.7))+min(10,err*.85)*(hits==0)
            return dist + .45*regression + min(.027,err*.0005)*bending + penalty

        # Parameters: intended edge, arclength, normal travel, tangent slope,
        # approach clearance and arc offset. Refine the continuous fields only.
        co,si=math.cos(ang),math.sin(ang)
        turn=math.atan2(start[1]-c[1],start[0]-c[0])
        def candidate(z):
            edge=int(z[0])
            x,y,tx,ty,L=edges[edge]
            pad0=19 if edge in (3,6) else 5
            pad1=19 if edge in (2,5) else 5
            along=min(L-pad1,max(pad0,z[1]))
            stroke=min(160,max(1,z[2]))
            slope=min(.68,max(-.68,z[3]))
            clearance=min(50,max(3,z[4]))
            lx,ly=x+tx*along,y+ty*along
            px,py=pos[0]+co*lx-si*ly,pos[1]+si*lx+co*ly
            ux,uy=tx*co-ty*si,tx*si+ty*co
            dx,dy=-uy+slope*ux,ux+slope*uy
            # Target the pusher center one radius outside the surface.
            ax,ay=px+uy*15,py-ux*15
            approach=(ax-clearance*dx,ay-clearance*dy)
            end=(ax+stroke*dx,ay+stroke*dy)
            phi=math.atan2(approach[1]-c[1],approach[0]-c[0])
            diff=(phi-turn+math.pi)%(2*math.pi)-math.pi
            mid=turn+.5*diff+z[5]
            via=approach if abs(diff)<1.15 or z[6]<0 else (c[0]+118*math.cos(mid),c[1]+118*math.sin(mid))
            points=[(float(min(502,max(10,i))),float(min(502,max(10,j)))) for i,j in (via,approach,end)]
            act=smooth_path(start,points,speed)
            # Decelerate toward the terminal target as the PD-controlled agent catches up.
            for factor in (.45,.66,1.):
                x1,y1=act[-1]
                act.append((x1+factor*(points[-1][0]-x1),y1+factor*(points[-1][1]-y1)))
            length=math.hypot(dx,dy)
            intent=(edge+1,(lx,ly),(px,py),(dx/length,dy/length),stroke*length)
            loss=predict(act,edge)+min(.28,err*.003)*len(act)
            return loss,[edge,along,stroke,slope,clearance,z[5],z[6]],act,intent
        n=112
        samples=rng.random((n,7))
        samples[:,0]=np.arange(n)%8
        samples[:,1]*=np.tile([120,30,45,90,30,90,45,30],n//8)
        samples[:,2]=3+samples[:,2]*min(138,err*1.25+10)
        samples[:,3]=(samples[:,3]-.5)*.85
        samples[:,4]=4+samples[:,4]*17
        samples[:,5]=(samples[:,5]-.5)*.5
        samples[:,6]-=.35
        pool=[]
        for scale in (1,.4,.13,0):
            pool.extend(candidate(z) for z in samples.tolist())
            pool.sort(key=lambda item:item[0])
            if not scale:break
            samples=np.array([x[1] for x in pool[:7]]*5,dtype=float)
            samples+=rng.normal(size=samples.shape)*[0,10,19,.16,5,.23,.14]*scale
        return pool[0][2:]

def run(seed,legacy=False,trial=0):
    t=time.monotonic()
    e=PushTEnv(legacy=legacy)
    e.seed(seed)
    obs=e.reset()
    if pymunk_to_shapely(e.block,e.block.shapes).distance(Point(*obs[:2])) < 15:
        return seed,None,None,0
    expert=Expert(seed+trial*1000000)
    goal=pymunk_to_shapely(e._get_goal_pose_body(e.goal_pose),e.block.shapes)
    def coverage():
        return goal.intersection(pymunk_to_shapely(e.block,e.block.shapes)).area/goal.area
    rows=[];plan_id=0;reset_contacts=e._get_info()['n_contacts']
    init=coverage()
    done=False
    while len(rows)<300 and not done:
        peak=rows[-1][4] if rows else init
        actions,intent=expert.plan(e)
        plan_id+=1
        for j,action in enumerate(actions):
            new,r,done,info=e.step(np.array(action))
            rows.append((obs,action,new,r,coverage(),info['n_contacts'],done,plan_id,j,*intent))
            obs=new
            if done or len(rows)>=300: break
            # Interrupt a deteriorating contact, but allow necessary rotation.
            if j>=4 and len(rows)<150 and info['n_contacts'] and peak-rows[-1][4]>.20 and peak>.45:
                break
            peak=max(peak,rows[-1][4])
    data=dict(zip(['state','action','next_state','reward','coverage','contacts','done','plan_id','plan_step','planned_edge','planned_local_point','planned_contact_point','planned_push_direction','planned_push_distance'],map(np.asarray,zip(*rows))))
    data['reset_contacts']=reset_contacts
    return seed,init,data,time.monotonic()-t

def solve(job):
    seed,legacy=job
    attempts=[]
    for trial in range(6):
        seed,initial,data,secs=run(seed,legacy,trial)
        if data is None: raise ValueError(seed)
        attempts.append([seed,trial,initial,data['coverage'][-1],len(data['state']),int(data['done'][-1]),round(secs,3)])
        if data['done'][-1]: break
    return attempts,data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--out',default='dataset')
    p.add_argument('--seeds',default='seeds.txt')
    p.add_argument('--legacy',action='store_true')
    args=p.parse_args()
    seeds=np.loadtxt(args.seeds,dtype=int,ndmin=1).tolist()
    assert len(set(seeds))==len(seeds)
    root=Path(args.out)
    root.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as ex, (root/'attempts.csv').open('w') as log:
        w=csv.writer(log)
        w.writerow(['seed','trial','initial','final','steps','success','seconds'])
        for i,(attempts,data) in enumerate(ex.map(solve,[(s,args.legacy) for s in seeds])):
            w.writerows(attempts)
            log.flush()
            seed,trial,initial,final,n,ok,secs=attempts[-1]
            np.savez_compressed(root/f'{seed}.npz',seed=seed,initial_coverage=initial,**data)
            if i%25==0 or trial or i+1==len(seeds):
                print(i+1,seed,trial,ok,round(time.monotonic()-start,1),flush=True)
