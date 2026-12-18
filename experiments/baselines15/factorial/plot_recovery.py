"""Figure 4. Export matched counts and the actual anchor kernel, then render."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[4] / 'paper'
MODELS = {'leaf':'LEAF','cb':'CBraMod','reve':'REVE-base'}
NAMES = ['Uniform mean','Semantic regression','GAST-Mean']
COLORS = ['#909eaf','#3f64b3','#006852']
INK = '#152b40'
GRID = '#d4dee4'
OUT = PAPER/'figures/results'
DATA = PAPER/'data'


def measurements():
    import torch
    from run import p, anchors
    ctx = p.contexts(p.TASKS, 'cpu')
    def group(tasks):
        return torch.cat([anchors(ctx[d]) for d in tasks]), [(d,c) for d in tasks for c in p.LABELS[d]]
    source, columns = group(p.SOURCE)
    arrivals, rows = group(p.EXPERT)
    kernel = (arrivals @ source.T).numpy()
    with (DATA/'fig4-anchor-similarity.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['arrival','arrival_class','source','source_class','cosine'])
        for i,j in np.ndindex(kernel.shape):
            w.writerow([*rows[i],*columns[j],kernel[i,j]])
    codes = ['000','100','111']
    raw = {}
    for r in csv.DictReader((DATA/'factorial-tasks.csv').open()):
        if r['view']=='native':
            for s in range(3):
                raw[r['backbone'], r['dataset'], s, r['cell'][-3:]] = float(r[f'seed{s}'])
    bits = (np.arange(32)[:,None] >> np.arange(5)) % 2
    paired = np.zeros((3,5,3,3))
    scores = np.zeros((3,5,3,5))
    with (DATA/'fig4-expert-recovery.csv').open('w', newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['backbone','arrival','seed','cell','trials','source_wrong_expert_right',
                    'also_correct','recovered_pct','source_bacc','expert_bacc','merged_bacc'])
        for b, track in enumerate(MODELS):
            r = json.loads((HERE/f'results/recovery/{track}.json').read_text())
            assert r['bits'] == ['source','expert',*codes]
            assert r['script'] == p.sha(HERE/'paired_recovery.py')
            assert r['factorial'] == p.sha(HERE/f'results/{track}/manifest.json')
            for i,d in enumerate(p.EXPERT):
                for s,counts in enumerate(r['data'][d]):
                    cm = np.asarray(counts)
                    rates = (cm @ bits / cm.sum(1,keepdims=True)).mean(0)*100
                    scores[b,i,s] = rates
                    matched = cm.sum(0) * ((bits[:,0]==0) & (bits[:,1]==1))
                    n = matched.sum()
                    assert n > 0
                    for j,code in enumerate(codes):
                        assert abs(raw[track,d,s,code]-rates[j+2]) < 1e-5
                        right = matched @ bits[:,j+2]
                        paired[b,i,s,j] = right/n*100
                        w.writerow([track,d,s,code,cm.sum(),n,right,right/n*100,*rates[:2],rates[j+2]])
    means = scores.mean((1,2))
    gap = 100*(means[:,2:] - means[:,:1])/(means[:,1:2]-means[:,:1])
    print('paired',paired.mean((1,2)), 'gap closed',gap)
    print('semantic > mean', (paired.mean(2)[:,:,1]>paired.mean(2)[:,:,0]).sum())
    return kernel, rows, columns, paired.mean(2), gap


def heatmap(fig, kernel, rows, columns):
    ax = fig.add_axes([.13,.228,.335,.626])
    cmap = LinearSegmentedColormap.from_list('anchors',['#8f3115','#ea8b41','#fffdfa','#51aaa0','#00514f'])
    im = ax.imshow(kernel, cmap=cmap, vmin=-.9, vmax=.9, aspect='auto')
    ax.set_xticks(range(17), [c for d,c in columns], rotation=55, ha='right',rotation_mode='anchor')
    ax.set_yticks(range(14), [c for d,c in rows])
    ax.tick_params(labelsize=8.1,pad=2.3)
    for n in np.arange(.5,16,1):
        ax.axvline(n,color='white',lw=.45)
    for n in np.arange(.5,13,1):
        ax.axhline(n,color='white',lw=.45)
    for n in [1.5,3.5,7.5,12.5]:
        ax.axvline(n,color='#8596a3',lw=.65)
    for n in [3.5,6.5,9.5,11.5]:
        ax.axhline(n,color='#8596a3',lw=.65)
    for i,j in np.ndindex(kernel.shape):
        if abs(kernel[i,j]) >= .7:
            ax.text(j,i,f'{kernel[i,j]:.2f}'[1:],color='white',ha='center',va='center',
                    fontsize=6.5,weight='bold')
    for start,end,label in [(0,2,'BMI'),(2,4,'Cho'),(4,8,'SEED-IV'),(8,13,'SEED-V'),(13,17,'SSVEP')]:
        ax.text((start+end)/2-.5,-.78,label,ha='center',va='bottom',fontsize=7.5,weight='bold')
    for start,end,label in [(0,4,'IV-2a'),(4,7,'Upper limb'),(7,10,'SEED-III'),(10,12,'WL'),(12,14,'ADHD')]:
        ax.text(-6.02,(start+end)/2-.5,label,rotation=90,ha='center',va='center',weight='bold',fontsize=8)
    cb = fig.colorbar(im, cax=fig.add_axes([.14,.082,.31,.027]),orientation='horizontal',
                      ticks=[-.9,-.45,0,.45,.9])
    cb.ax.tick_params(labelsize=7.8,pad=1.5)
    cb.outline.set_visible(False)
    fig.text(.012,.094,'Cosine',fontsize=8.4,va='center',weight='bold')


def render(kernel, rows, columns, paired, gap):
    mpl.rcParams.update({'font.family':'Lato','font.size':8,'text.color':INK,'axes.labelcolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'xtick.major.size':0,'ytick.major.size':0,
                         'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.bottom':False,
                         'axes.spines.left':False,'axes.spines.right':False,'axes.spines.top':False})
    fig = plt.figure(figsize=(8.6,4.04))
    fig.text(.012,.944,'(a)  Source–arrival class similarity',weight='bold',fontsize=10.7)
    heatmap(fig,kernel,rows,columns)
    fig.text(.508,.944,'(b)  Expert corrections retained (%)',weight='bold',fontsize=10.7)
    fig.text(.508,.414,'(c)  Source–expert BAcc gap closed (%)',weight='bold',fontsize=10.7)
    fig.add_artist(Line2D([.485,.485],[.05,.97],lw=.65,color=GRID,transform=fig.transFigure))
    labels = ['IV-2a','Upper limb','SEED-III','Workload','ADHD']
    marks = ['s','^','o']
    handles = [Line2D([],[],marker=mk,color=c,linestyle='',ms=6.1,label=l) for l,c,mk in zip(NAMES,COLORS,marks)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.75,.925),
               ncol=3,frameon=False,fontsize=8.7,handletextpad=.25,columnspacing=1.35,borderaxespad=0)
    for j,model in enumerate(MODELS.values()):
        left = .592 + .136*j
        ax = fig.add_axes([left,.53,.117,.26])
        ax.set_title(model,fontsize=9.1,weight='bold',pad=3)
        ax.set(xlim=(-4,104),ylim=(4.5,-.5))
        ax.set_yticks(range(5),labels if j==0 else [])
        ax.set_xticks([0,50,100])
        ax.tick_params(axis='x',labelsize=7.8,pad=1.6)
        ax.tick_params(axis='y',labelsize=8.5,pad=4)
        ax.grid(axis='x',color=GRID,lw=.55)
        ax.set_axisbelow(True)
        for i,line in enumerate(paired[j]):
            ax.plot([min(line),max(line)],[i,i],lw=1.15,color='#b7c3ce',zorder=2)
            for k,x in enumerate(line):
                y = i + [0, -.175, .175][k]
                ax.plot([x, x], [i, y], color='#b7c3ce', lw=1.1, zorder=2)
                ax.plot(x, y, marker=marks[k], color=COLORS[k], ms=5.5,
                        mec='white', mew=.45, zorder=3+k)
        bot = fig.add_axes([left-.013,.12,.14,.25])
        bot.set(xlim=(-.48,2.48),ylim=(0,100))
        bot.set_yticks([0,50,100], ['0','50','100'] if j==0 else [])
        bot.set_xticks([])
        bot.grid(axis='y',lw=.55,color=GRID)
        bot.set_axisbelow(True)
        bot.bar(range(3),gap[j],width=.72,color=COLORS)
        for i,v in enumerate(gap[j]):
            bot.text(i,v+2,f'{v:.1f}',ha='center',va='bottom',fontsize=8.7,weight='bold')
        bot.set_xlabel(model,labelpad=4,fontsize=9.1,weight='bold')
    for ext in ['pdf','png','svg']:
        fig.savefig(OUT/f'fig4-expert-recovery.{ext}',dpi=400)
    plt.close(fig)


if __name__=='__main__':
    render(*measurements())
