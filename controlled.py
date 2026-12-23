from pathlib import Path
import subprocess,signal,os,sys,json
g,pid,mode=sys.argv[1:];pid=int(pid)
d=Path('/proc',str(pid))
def ids():return set(map(int,subprocess.check_output(['nvidia-smi','-i',g,'--query-compute-apps=pid','--format=csv,noheader'],text=True).split()))
assert (d/'cwd').resolve()==Path.cwd() and b'fit.py' in (d/'cmdline').read_bytes().split(bytes([0])) and ids()=={pid}
assert not Path('tests/bench_'+mode+'.json').exists()
try:
 os.kill(pid,signal.SIGSTOP)
 subprocess.run([sys.executable,'-u','bench6.py',mode],env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True,timeout=480)
finally:
 os.kill(pid,signal.SIGCONT)
 print('resumed',pid)
