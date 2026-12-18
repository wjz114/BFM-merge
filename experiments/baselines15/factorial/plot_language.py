"""Text-conditioned head responses in the plane defined by three specialist targets."""
import csv
import numpy as np
from matplotlib.lines import Line2D
from plot_maps import OUT, PAPER, TRACKS, INK, plt, mpl, save

TASKS = {
    'MI_BCIC_Upperlimb': ('Upper limb', ['Cylindrical', 'Spherical', 'Lumbrical']),
    'EMO_SEED_3_seg4': ('SEED-III', ['Negative', 'Neutral', 'Positive']),
}
METHODS = ['011', '111', 'target']
HUES = ['#3462ba', '#ba4d27', '#008872']


def project(d):
    runs, refs = [], []
    for t in TRACKS:
        for seed in range(3):
            with np.load(OUT/f'{t}_{seed}_language.npz') as bank:
                y = bank[d+'_0_target']
                # Set one similarity transform per run from the canonical targets alone.
                origin = y.mean(0)
                scale = np.sqrt(np.sum((y-origin)**2)/3)
                x = y[2]-y[0]
                x /= np.linalg.norm(x)
                v = y[1]-origin
                v -= (x@v)*x
                v /= np.linalg.norm(v)
                basis = np.stack([x,v], axis=1)
                np.testing.assert_allclose(basis.T@basis, np.eye(2), atol=1e-8)
                np.testing.assert_allclose((y-origin)@basis@basis.T, y-origin, atol=1e-8)
                refs.append((y-origin)@basis/scale)
                runs.append([[(bank[f'{d}_{i}_{m}']-origin)@basis/scale
                              for i in range(1,10)] for m in METHODS])
    return np.stack(refs), np.asarray(runs).transpose(1,0,2,3,4).reshape(3,-1,3,2)


def triangle(ax, vertices, color, dashed=False):
    x, y = vertices[[0,1,2,0]].T
    if not dashed:
        ax.fill(x,y,facecolor=color,alpha=.09,edgecolor='none',zorder=1)
    ax.plot(x,y,color=color,linewidth=1.15,ls=(0,(3.5,2.6)) if dashed else '-',
            zorder=2,solid_joinstyle='round')


def figure():
    fig, axes = plt.subplots(2,3,figsize=(10.15,6.67))
    fig.subplots_adjust(left=.014,right=.986,top=.842,bottom=.077,wspace=.05,hspace=.23)
    with (OUT/'language.csv').open() as f:
        wording = {(r['dataset'],int(r['prompt_id'])): r['instruction'] for r in csv.DictReader(f)}
    for i, (task, (name, labels)) in enumerate(TASKS.items()):
        refs, z = project(task)
        stars = refs.mean(0)
        level = axes[i,0].get_position().y1+.037
        fig.text(.026,level,name,fontsize=12.4,weight='bold',va='center')
        fig.text(.173,level,'“'+wording[task,0]+'”',fontsize=11,va='center',color='#486071')
        fig.text(.50,level,'→',fontsize=17,va='center',ha='center',color='#71899a')
        fig.text(.541,level,'“'+wording[task,5]+'”',fontsize=11,va='center',style='italic')
        for j, ax in enumerate(axes[i]):
            ax.set(aspect='equal', xlim=(-1.52,1.52), ylim=(-.965,1.43), xticks=[], yticks=[])
            assert z[j,...,0].min()>-1.52 and z[j,...,0].max()<1.52
            assert z[j,...,1].min()>-.965 and z[j,...,1].max()<1.43
            for spine in ax.spines.values():
                spine.set_color('#ced9e1')
                spine.set_linewidth(.75)
            if not i:
                box = ax.get_position()
                fig.text((box.x0+box.x1)/2,.966,
                         ['Without semantic fit','GAST-Mean','Ideal specialist response'][j],
                         fontsize=13,weight='bold',va='center',ha='center',
                         color='#007365' if j==1 else INK)
            triangle(ax,stars,'#9baab7',True)
            triangle(ax,z[j].mean(0),['#8993ac','#1b998b','#5775b3'][j])
            for k,(c,word) in enumerate(zip(HUES,labels)):
                xy = z[j,:,k]
                ax.scatter(*xy.T, s=17, facecolor=c, alpha=.38, linewidth=.22,
                           edgecolor='white',zorder=4)
                ax.scatter(*stars[k], marker='*', s=175, facecolor=c, edgecolor='white',
                           linewidth=.9,zorder=5)
                ax.text(stars[k,0],1.285 if k==1 else -.784,word,fontsize=10.8,weight='bold',
                        color=c,ha='center',va='center')
    fig.add_artist(Line2D([.024,.976],[.931,.931],lw=.8,color='#d3dfe6',transform=fig.transFigure))
    handles = [Line2D([],[],marker='o',ms=7,ls='',color='#496579',mew=0,label='Response to alternate wording'),
               Line2D([],[],lw=1.5,color='#1b998b',label='Mean response'),
               Line2D([],[],marker='*',ms=12,ls='--',lw=1,color='#667f91',mew=.5,mec='white',
                      label='Original specialist target')]
    fig.legend(handles=handles,frameon=False,loc='lower center',bbox_to_anchor=(.50,.002),
               ncol=3,fontsize=10.5,handletextpad=.6,columnspacing=2.1)
    return fig


if __name__ == '__main__':
    save(figure(),'semantic-alignment')
