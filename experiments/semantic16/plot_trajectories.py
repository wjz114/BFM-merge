"""Draw the language merger's fixed main-order final trajectories."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data import HERE, SOURCE, OOD


def plot():
    directory = HERE/'results'
    with (directory/'final_stages.csv').open() as f:
        rows = {(int(r['stage']),int(r['seed']),r['dataset']):r for r in csv.DictReader(f)
                if r['order']=='main' and r['method']=='language'}
    fig,axes = plt.subplots(2,2,figsize=(12.3,7.8),layout='constrained')
    colors = ['#127d79','#9c4c25','#474698','#9c7020','#327ab8']
    series = [
        ('Five source tasks','BAcc (%)',[(d,n,'bacc') for d,n in zip(SOURCE,['OpenBMI MI','Cho2017','SEED-4','SEED-5','OpenBMI SSVEP'])]),
        ('Four unseen motor-imagery datasets','BAcc (%)',[(d,d.removeprefix('MI_'),'bacc') for d in OOD]),
        ('IV2a foot transfer','Recall or BAcc (%)',[('MI_BCIC_IV2a','Foot recall','foot'),('MI_BCIC_IV2a','Four-class BAcc','bacc')]),
        ('Valence and negative-class discrimination','BAcc (%)',[(d,'SEED-'+d.split('_')[2]+' '+s,k) for d in SOURCE[2:4] for s,k in [('valence','coarse'),('within negative','negative')]])]
    import json
    for ax,(title,unit,items) in zip(axes.flat,series):
        for color,(d,label,k) in zip(colors,items):
            def get(i,s):
                r=rows[(i,s,d)]
                return (json.loads(r['recall'])[2] if k=='foot' else float(r[k]))*100
            data=np.array([[get(i,s) for s in range(3)] for i in range(8)])
            ax.plot(data.mean(1),label=label,marker='o',ms=3,color=color)
            ax.fill_between(range(8),data.min(1),data.max(1),color=color,alpha=.09,linewidth=0)
        ax.set_title(title,loc='left',fontsize=13)
        ax.set_ylabel(unit)
        ax.grid(axis='y',alpha=.21)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xticks(range(8),['Source','HG','IV2a','Grasp','SEED-3','Load','Speech','ADHD'],rotation=27)
        ax.legend(fontsize=8,loc='best',ncol=2,framealpha=.85)
    fig.suptitle('Final held-out trajectories after each expert arrival',fontsize=17)
    fig.savefig(directory/'final_trajectories.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    plot()
