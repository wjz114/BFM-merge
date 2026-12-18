"""Plot the prespecified trajectories from the completed aggregate, without inference."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

directory=Path(__file__).resolve().parent
data=json.loads((directory/'final_summary.json').read_text())['backbones']
styles=[
    ('gast_mean','GAST · LoRA-Mean','#003f5c','-','o'),
    ('gast_tsv','GAST · LoRA-TSV','#8c4180',':','s'),
    ('no_transport','GAST w/o Transport','#468b89','-.',None),
    ('naive','Naive Semantic KRR','#986700','--',None),
    ('oracle','Oracle Patch','#c24d38','-','^'),
    ('joint10','Joint 10-task','#555555','--',None)]
fig,axes=plt.subplots(1,2,figsize=(9.5,4.1),sharey=True)
for ax,(track,table) in zip(axes,data.items()):
    for key,label,color,linestyle,marker in styles:
        curve=table[key]['curve']
        y=np.array([p['ten']['mean']*100 for p in curve])
        ax.plot(range(6),y,color=color,ls=linestyle,marker=marker,label=label,lw=1.65,ms=3.5)
        if key=='gast_mean':
            sd=np.array([p['ten']['sd']*100 for p in curve])
            ax.fill_between(range(6),y-sd,y+sd,color=color,alpha=.12,linewidth=0)
    ax.set(title={'leaf':'LEAF','cb':'CBraMod'}[track],xlabel='Number of arrived experts',xticks=range(6))
    ax.grid(axis='y',alpha=.22)
    ax.spines[['right','top']].set_visible(False)
axes[0].set_ylabel('10-task macro balanced accuracy (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.16,1,1))
fig.savefig(directory/'incremental_curves.svg',bbox_inches='tight')
svg=directory/'incremental_curves.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
