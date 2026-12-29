"""Plot the five arms and a separate pool-level appendix."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

root = Path('runs/decoding_ablation')
names = ['Sampling','Argmax','Trajectory Shuffle','Uniform','Average']
ink = '#122E46'
gray = '#52697C'
colors = ['#117975','#B85A24','#6554A4']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#B3C4CE',
    'xtick.color':gray,'ytick.color':ink,'pdf.fonttype':42})


def read(name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for ext in ('png','pdf'):
        fig.savefig(root/(name+'.'+ext), dpi=210, facecolor='white')
    plt.close(fig)


summary, seeds, reps = map(read, ('summary','summary_by_seed','pool_reps'))
fig = plt.figure(figsize=(13.6,7.7))
ax = fig.add_axes([.212,.19,.483,.57])
fig.text(.047,.902,'HSP contact decoding on PushT',fontsize=24,weight='bold')
fig.text(.048,.842,'D1  /  State6     •     200 confirmation scenes     •     3 training seeds     •     Peak coverage > 95%',fontsize=13,color=gray)
ax.set(xlim=(0,100),ylim=(-.5,len(names)-.5),xticks=range(0,101,20))
ax.xaxis.set_major_formatter(PercentFormatter(100))
ax.set_yticks(range(len(names)),names[::-1],fontsize=14,weight='bold')
ax.tick_params(axis='y',length=0,pad=16)
ax.tick_params(axis='x',length=0,pad=10,labelsize=12)
ax.grid(axis='x',color='#D7E1E8',lw=.85)
ax.set_axisbelow(True)
for x, label in [(.812,'Mean ± SD'),(.938,'Δ vs. Sampling')]:
    fig.text(x,.763,label,ha='center',fontsize=12,color=gray,weight='bold')
for i,row in enumerate(summary):
    y=len(names)-1-i
    fy=.19+.57*(y+.5)/len(names)
    m=100*float(row['success'])
    sd=100*float(row['success_sd'])
    d=float(row['delta_pp'])
    ax.hlines(y,0,100,color='#DFE7EB',lw=1)
    ax.hlines(y,0,m,color='#98AEBD',lw=3)
    group=[r for r in seeds if r['mode']==row['mode']]
    for j,r in enumerate(group):
        ax.scatter(100*float(r['success']),y+(.26,.13,-.15)[j],s=57,color=colors[j],marker='os^'[j],
                   clip_on=False,zorder=4,edgecolors='white',linewidth=.6)
    ax.scatter(m,y,s=84,color=ink,marker='D',zorder=3,clip_on=False)
    fig.text(.812,fy,f'{m:.2f} ± {sd:.2f}%',fontsize=13.5,ha='center',va='center',weight='bold')
    fig.text(.938,fy,f'{d:+.2f} pp'.replace('-','−') if i else 'Reference',fontsize=13,ha='center',va='center',color=gray)
fig.text(.047,.058,'Task success rate',weight='bold',fontsize=13)
handles=[Line2D([],[],marker=m,color=c,ls='',markersize=8,label=l) for m,c,l in
         zip('os^D',colors+[ink],['Seed 42','Seed 43','Seed 44','Mean'])]
fig.legend(handles=handles,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.46,.028),fontsize=11,handletextpad=.3)
fig.text(.958,.058,'8 draws  ·  Argmax & Average ×1',ha='right',color=gray,fontsize=11)
save(fig,'success')

fig,axes=plt.subplots(1,3,figsize=(12,4.3))
fig.subplots_adjust(left=.07,right=.98,top=.74,bottom=.21,wspace=.3)
fig.text(.04,.895,'Whole-pool success across repeated draws',fontsize=19,weight='bold')
fig.text(.04,.816,'Each point is one 200-scene pool. Vertical scales differ by method.',color=gray,fontsize=11)
for i,ax in zip((0,2,3),axes):
    ax.set_title(names[i],fontsize=13,weight='bold',color=ink)
    for j in range(3):
        g=[r for r in reps if r['mode']==summary[i]['mode'] and int(r['seed'])==42+j]
        ax.scatter([int(r['rep'])+.17*(j-1) for r in g],[100*float(r['success']) for r in g],
                   color=colors[j],marker='os^'[j],s=34,zorder=4)
    ax.set_xticks(range(8))
    ax.grid(axis='y',color='#DFE7EB')
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    ax.tick_params(length=0,pad=6)
    ax.margins(y=.16)
fig.legend(handles=handles[:3],loc='lower center',ncol=3,frameon=False)
fig.text(.06,.04,'Rep 0–7',fontsize=11)
save(fig,'pool_reps')
