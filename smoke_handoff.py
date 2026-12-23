"""Run from the project root, without starting training or modifying the experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verify_data():
    for name,n in [('D1',186843),('D2-N',316054),('D2-PR',337035)]:
        f=Path('data',name+'.npz')
        assert digest(f)==json.loads(f.with_suffix('.json').read_text())['sha']
        with np.load(f,allow_pickle=False) as z:
            assert len(z['action'])==n
            assert np.array_equal(z['joint_loss_mask'],z['edge_loss_mask'] & z['delta_loss_mask'])
            assert np.all(z['edge_class'][~z['edge_loss_mask']]==-100)
            assert np.array_equal(z['episode_ends'][:-1],np.flatnonzero(z['timestep']==0)[1:])
            print(name,n,len(z['episode_ends']))
    assert digest('seeds/frozen.json')==Path('tests/freeze.ok').read_text().strip()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-only',action='store_true')
    parser.add_argument('--checkpoint',nargs='+',default=['runs/I-MR2_D1_42/best_joint.pt','runs/H-R_D1_42_R2/checkpoints/ema20.pt'])
    a=parser.parse_args()
    verify_data()
    if not a.data_only:
        from fit import load,Policy,run
        for path in a.checkpoint:
            ck=load(Path(path))
            net=Policy(ck['config']).eval()
            net.load_state_dict(ck['model'],strict=True)
            rows,tr=run(net,ck['stats'],[200008],limit=8)
            assert np.isfinite(tr).all()
            print(path,ck['epoch'],ck['tag'],rows[0]['steps'],'OK')
