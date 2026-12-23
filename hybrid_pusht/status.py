"""Non-invasive queue monitoring. No model inputs are taken from test scenarios."""
import json,time,os,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from .visual import curves

def jsonlines(path):
    rows=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:break
    return rows

def build():
    lines=['# PushT V3 · 开发集进度','',datetime.now(timezone.utc).isoformat(),'',
        '| GPU | 组 | 完成轮次 | 最近训练帧/s | 验证误差 px | 边准确率 | 最近开发轮次 | 成功数/30 | 平均最高奖励 | 最佳奖励轮次 |',
        '|---|---|---|---|---|---|---|---|---|---|']
    details=[]
    for gpu,k in [(6,'stream_feedback'),(7,'hybrid_stream'),(6,'delta_phase'),(7,'hybrid_marginal')]:
        out=Path('runs')/k/'42'
        train,val,dev=[jsonlines(out/x) for x in ('train.jsonl','validation.jsonl','dev.jsonl')]
        if not train or not val:
            lines.append(f'|{gpu}|{k}|等待首轮|—|—|—|—|—|—|—|')
            continue
        z=val[-1]['groups']['all']
        row=[gpu,k,train[-1]['epoch'],round(train[-1]['fps']),round(z['px'],3),round(z['acc'],4)]
        if dev:
            d=dev[-1]
            row.extend([d['epoch'],round(d['success']*30),round(d['max_reward'],4),max(dev,key=lambda r:r['max_reward'])['epoch']])
            if k.startswith('hybrid'):
                details.append(f"{k} 联合有效子集预测误差 {z['pred_joint']:.3f} px，真实边条件误差 {z['oracle']:.3f} px，差值 {z['gap']:.3f} px。")
            for f in sorted((out/'traces').glob(f"{d['epoch']:03}_*.npz")):
                with np.load(f) as trace:
                    dx=np.linalg.norm(np.diff(trace['action'],axis=0),axis=1)
                    if len(dx)>5:details.append(f"{k} {f.stem} 首五步平均增量 {dx[:5].mean():.2f} px，末五步 {dx[-5:].mean():.2f} px，低于 0.5 px 的步占 {np.mean(dx<.5):.1%}。")
        else:row.extend(['—']*4)
        if len(train)>1:curves(out)
        lines.append('|'+'|'.join(map(str,row))+'|')
    for gpu in [6,7]:
        p=Path(f'runs/queue{gpu}.pid')
        if p.exists():
            running=Path('/proc',p.read_text().strip()).exists()
            details.append(f"GPU {gpu} 队列{'运行中' if running else '已退出，请查看末行'} · "+p.with_suffix('.log').read_text().splitlines()[-1])
    lines+=['','只汇总已写入的记录。开发集每十轮评测一次，按平均最高奖励选优。','']+['- '+s for s in details]
    temp=Path('runs/status.tmp')
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace('runs/status.md')
if __name__=='__main__':
    while True:
        build()
        if '--watch' not in sys.argv or not any(Path('/proc',p.read_text().strip()).exists() for p in Path('runs').glob('queue*.pid')):break
        time.sleep(60)
