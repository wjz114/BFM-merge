"""Mean distance from each language-conditioned response to its specialist target."""
import csv
from collections import defaultdict

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from plot_maps import OUT, PAPER, TRACKS, plt, save

# Native label order follows configs/tasks.yaml. Angles only separate class labels.
TASKS = {
    'MI_BCIC_IV2a': ('BCIC IV-2a', ['Left','Right','Foot','Tongue'], [180,0,90,-90], 3),
    'MI_BCIC_Upperlimb': ('Upper limb', ['Cylin','Sphe','Lumbrical'], [210,90,330], 1),
    'EMO_SEED_3_seg4': ('SEED-III', ['Negative','Neutral','Positive'], [210,90,330], 5),
    'Workload': ('Workload', ['Resting','Workload'], [180,0], 1),
    'ADHD_AliMotie': ('ADHD', ['Healthy','ADHD'], [180,0], 1),
}
DISPLAY = {'Cylin':'Cylindrical', 'Sphe':'Spherical'}
COLORS = ['#5a708d','#008377','#d97209']


def measure():
    with (OUT/'language.csv').open() as f:
        raw = list(csv.DictReader(f))
    with (PAPER/'data/semantic-alignment.csv').open() as f:
        published = list(csv.DictReader(f))
    words = {(r['dataset'], int(r['prompt_id'])): r['instruction'] for r in raw}
    cells = defaultdict(dict)
    for r in raw:
        i, m = int(r['prompt_id']), r['method']
        if i and m in ('011','111'):
            key = (r['dataset'],r['label'],r['track'],int(r['seed']),i)
            assert m not in cells[key]
            cells[key][m] = float(r['relative_error'])
    names = {name:track for track,name in TRACKS.items()}
    for r in published:
        d, i, m = r['dataset'], int(r['prompt_id']), r['method']
        if i and m in ('011','111'):
            values = [cells[d,k,names[r['backbone']],int(r['seed']),i][m] for k in TASKS[d][1]]
            np.testing.assert_allclose(np.mean(values), float(r['mean_relative_response_error']))
    summary = {}
    with (PAPER/'data/semantic-class-errors.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['dataset','class','alternate_instructions','paired_responses',
                         'without_semantic_fit','gast_mean','pairs_with_lower_error'])
        for d,(_,labels,_,_) in TASKS.items():
            prompts = sorted(i for task,i in words if task==d and i)
            for k in labels:
                z = np.array([[cells[d,k,t,s,i][m] for m in ('011','111')]
                              for i in prompts for t in TRACKS for s in range(3)])
                assert np.isfinite(z).all()
                summary[d,k] = z.mean(0)
                writer.writerow([d,k,len(prompts),len(z),*summary[d,k],sum(z[:,1]<z[:,0])])
    assert len(summary)==14 and len(cells)==864
    return words, summary


def spoke(ax, origin, angle, label, errors, above):
    # All spokes have length one. The remaining distance to the star equals
    # the full-dimensional relative error. No clipping or projection.
    a = np.deg2rad(angle)
    direction = np.array([np.cos(a),np.sin(a)])
    target = origin + direction
    start, end = target - np.outer(errors, direction)
    np.testing.assert_allclose(np.linalg.norm([target-start,target-end],axis=1),errors)
    ax.plot(*np.stack([origin,target]).T,color='#aec1d1',lw=1.1,ls=(0,(3,2)),zorder=0)
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',shrinkA=2.5,shrinkB=4.5,
                                 mutation_scale=9,color='#43ac9f',lw=1.85,zorder=1))
    for pos, color, size in zip([start,end],COLORS,[40,46]):
        ax.scatter(*pos,s=size,c=color,edgecolors='white',linewidths=.75,zorder=3)
    ax.scatter(*target,marker='*',s=107,color=COLORS[2],edgecolors='white',lw=.55,zorder=4)
    ax.text(.93*target[0],target[1]+(.227 if above else -.235),DISPLAY.get(label,label),
            ha='center',va='center',fontsize=11.35,weight='medium')


def figure(words, data):
    fig, axes = plt.subplots(1,4,figsize=(12,4.6))
    fig.subplots_adjust(left=.004,right=.996,top=.869,bottom=.054,wspace=0)
    for ax in axes:
        ax.set(aspect='equal',xlim=(-1.51,1.51),ylim=(-1.58,2.035))
        ax.set_axis_off()
    for j,(d,(title,labels,angles,example)) in enumerate(TASKS.items()):
        ax = axes[min(3,j)]
        cy = [-.08,-.31,-.31,.777,-1.093][j]
        top = [1.856,1.856,1.856,1.856,.068][j]
        ax.text(0,top,title,weight='bold',fontsize=14,ha='center',va='center')
        ax.text(0,top-.27,'“'+words[d,example]+'”',ha='center',va='center',
                fontsize=10.2 if j!=3 else 9.7,style='italic',color='#425d74')
        if j in (1,2,3):
            ax.plot([-1.51,-1.51],[-1.41,1.93],color='#d4dfe8',lw=.8,clip_on=False)
        if j==4:
            ax.plot([-1.28,1.28],[.42,.42],color='#d4dfe8',lw=.8)
        for k,(word,angle) in enumerate(zip(labels,angles,strict=True)):
            above = angle==90 or j>2 or (j==0 and k<2)
            spoke(ax,np.array([0.,cy]),angle,word,data[d,word],above)
    handles = [Line2D([],[],marker=mk,ms=ms,color=c,ls='',label=l)
               for mk,ms,c,l in [('o',7,COLORS[0],'Without semantic fit'),
                                 ('o',7.3,COLORS[1],'GAST-Mean'),
                                 ('*',12,COLORS[2],'Specialist target (zero error)')]]
    fig.legend(handles=handles,frameon=False,loc='upper center',ncol=3,
               fontsize=12,handletextpad=.2,columnspacing=2.5)
    fig.add_artist(Line2D([.02,.98],[.879,.879],color='#cbd6e1',lw=.85))
    fig.text(.5,.035,'Closer to the star means a smaller response error. The center marks the original source model.',
             ha='center',va='center',fontsize=11,color='#425d74')
    return fig


if __name__=='__main__':
    save(figure(*measure()),'semantic-class-errors')
