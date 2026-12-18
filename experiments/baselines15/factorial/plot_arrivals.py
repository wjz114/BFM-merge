"""Compare matched trial margins and multivariate response distributions at stage five."""
import csv
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from project_arrivals import TASKS, read
from plot_maps import (HERE, OUT, PAPER, TRACKS, TITLES, CMAP, INK, digest, frame, save,
                       mpl, plt, gaussian_filter)

NATIVE = PAPER / 'data/fig4-expert-recovery.csv'
HUES = ['#df3e5e', '#f09b06', '#00a57c', '#8450bd']
RANGE = 2.55


def matched():
    with NATIVE.open() as f:
        original = {(r['backbone'], r['arrival'], int(r['seed']), r['cell']): r for r in csv.DictReader(f)}
    records, labels = [], {}
    groups = {d: [] for d in TASKS}
    for t, name in TRACKS.items():
        for d, y, z in read(t):
            np.testing.assert_array_equal(labels.setdefault(d, y), y)
            z = z.astype(float)
            pred = z.argmax(-1)
            # True class versus its strongest alternative, both from the same model.
            margin = z[:, :, np.arange(len(y)), y].copy()
            alt = z.copy()
            alt[:, :, np.arange(len(y)), y] = -np.inf
            margin -= alt.max(-1)
            assert np.isfinite(margin).all()
            assert not np.any(margin == 0)
            np.testing.assert_array_equal(margin > 0, pred == y)
            rms = np.sqrt(np.mean(margin[-1]**2, axis=1, keepdims=True))
            margins = margin / rms
            groups[d].append(margins)
            for s in range(3):
                for k, cell in enumerate(['000','100','111']):
                    row = original[t, d, s, cell]
                    correct = pred[k,s] == y
                    bacc = np.mean([correct[y == i].mean() for i in np.unique(y)]) * 100
                    np.testing.assert_allclose(bacc, float(row['merged_bacc']), atol=1e-4)
                    matches = np.count_nonzero(pred[k,s] == pred[-1,s])
                    delta = z[k,s] - z[-1,s]
                    l2 = np.linalg.norm(delta - delta.mean(1, keepdims=True), axis=1).mean()
                    mae = np.abs(margins[k,s] - margins[-1,s]).mean()
                    records.append([d, name, s, TITLES[k], len(y), matches, matches/len(y),
                                    l2, rms[s,0], mae, bacc])
    return {d: np.concatenate(v, axis=1).reshape(4,-1) for d, v in groups.items()}, records


def paired(groups):
    fig, axes = plt.subplots(3, 5, figsize=(10.40, 6.88))
    fig.subplots_adjust(left=.076, right=.991, bottom=.092, top=.88, wspace=.052, hspace=.067)
    limits = (-RANGE, RANGE)
    grid = np.linspace(*limits, 301)
    centers = (grid[1:] + grid[:-1]) / 2
    for i, (d, data) in enumerate(groups.items()):
        m = np.arcsinh(data)
        assert abs(m).max() < RANGE
        for j, ax in enumerate(axes[:,i]):
            hist = np.histogram2d(m[-1], m[j], bins=[grid,grid])[0].T
            assert hist.sum() == m.shape[-1]
            pdf = gaussian_filter(hist, sigma=.095 / np.diff(grid)[0], mode='constant')
            pdf /= pdf.max()
            ax.imshow(pdf, extent=limits*2, origin='lower', cmap=CMAP,
                      norm=mpl.colors.PowerNorm(.52, vmin=0, vmax=1))
            ax.contour(centers, centers, pdf, levels=[.06,.2,.45,.75],
                       colors='white', linewidths=.52, alpha=.8)
            ax.axhline(0, lw=.58, color='#809aaa', alpha=.78)
            ax.axvline(0, lw=.58, color='#809aaa', alpha=.78)
            ax.plot(limits, limits, lw=1.1, color='#f47739', ls=(0,(4,2.8)))
            frame(ax)
            ax.set(xlim=limits, ylim=limits)
            ax.tick_params(length=0, pad=3, labelsize=9.5, colors='#465e70')
            if j == 2:
                ax.set_xticks(np.arcsinh([-3,0,3]), ['−3','0','3'])
            if not i:
                ax.set_yticks(np.arcsinh([-3,0,3]), ['−3','0','3'])
                ax.set_ylabel(TITLES[j],
                              weight='bold', fontsize=11.4, labelpad=6,
                              color=INK if j < 2 else '#006852')
            if not j:
                ax.set_title(TASKS[d][0], weight='bold', fontsize=12.6, pad=7)
    fig.text(.013,.485,"Merged margin", rotation=90, ha="center", va="center", weight="bold", fontsize=11.7)
    fig.text(.534,.011,'Specialist margin', ha='center', va='bottom', weight='bold', fontsize=11.7)
    legend = fig.add_axes([0,.934,1,.064])
    legend.set(xlim=(0,1), ylim=(0,1))
    legend.set_axis_off()
    legend.plot([.065,.109],[.5,.5],color='#f47739',lw=1.5,ls=(0,(4,2.8)))
    legend.text(.119,.5,'Equal margins', va='center', fontsize=11)
    legend.plot([.305,.341],[.5,.5],color='#809aaa',lw=.85)
    legend.text(.35,.5,'Decision boundary', va='center', fontsize=11)
    legend.text(.575,.5,'Relative density', va='center', weight='bold', fontsize=11)
    legend.text(.743,.5,'Low', ha='right', va='center', fontsize=10.5)
    legend.imshow(np.linspace(0, 1, 256)[None, :]**.52, extent=(.752,.923,.33,.67),
                  aspect='auto', cmap=CMAP, interpolation='bilinear')
    legend.text(.933,.5,'High', va='center', fontsize=10.5)
    return fig


def write_checks(records):
    with (PAPER/'data/fig5-response-checks.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['dataset','backbone','seed','method','n_trials','matches_specialist',
                         'agreement','mean_centered_logit_l2','specialist_margin_rms',
                         'normalized_margin_mae','merged_bacc_pct'])
        writer.writerows(records)


def response_page(t):
    fig, axes = plt.subplots(5, 4, figsize=(10.2, 8.55))
    fig.subplots_adjust(left=.161, right=.994, bottom=.012, top=.898, wspace=.045, hspace=.071)
    fig.text(.014,.963,TRACKS[t],weight='bold',fontsize=15,va='center')
    fig.text(.161,.963,'Specialist class centers',weight='bold',va='center',fontsize=11)
    fig.text(.343,.963,'marked by stars',va='center',fontsize=10.5)
    fig.text(.62,.963,'Relative density',weight='bold',va='center',fontsize=11)
    fig.text(.772,.963,'Low',ha='right',va='center')
    grad = fig.add_axes([.78,.957,.15,.012])
    grad.imshow(np.linspace(0,1,256)[None,:]**.62, aspect='auto', cmap=CMAP)
    grad.set_axis_off()
    fig.text(.939,.963,'High',va='center')
    fig.add_artist(mpl.lines.Line2D([.012,.994],[.939,.939],transform=fig.transFigure,
                                   color='#c6d2dc',lw=.7))
    for ax, title in zip(axes[0], TITLES):
        ax.set_title(title, weight='bold', pad=6, fontsize=11, color=INK if title!='GAST-Mean' else '#006852')
    for i,(d,y,_) in enumerate(read(t)):
        title, classes = TASKS[d]
        with np.load(OUT/f'{t}_{d}_joint.npz') as u:
            assert str(u['sha']) == digest(OUT/f'{t}_arrivals.npz')
            assert str(u['script']) == digest(HERE/'project_arrivals.py')
            idx, z = u['idx'], u['xy']
        idx_expected = (np.random.default_rng(42).choice(len(y),1800,replace=False)
                        if len(y)>1800 else np.arange(len(y)))
        np.testing.assert_array_equal(idx, idx_expected)
        y = y[idx]
        assert z.shape == (4,len(y),2) and np.isfinite(z).all()
        bounds = axes[i,0].get_position()
        label = fig.add_axes([.012,bounds.y0,.145,bounds.height])
        label.set(xlim=(0,1),ylim=(0,1))
        label.set_axis_off()
        label.text(.02,.91,title,va='center',weight='bold',fontsize=11.6)
        label.text(.02,.742,f'{len(y):,} trials',va='center',color='#516c80',fontsize=9.5)
        for k, name in enumerate(classes):
            label.scatter(.075,.545-.145*k,marker='*',c=HUES[k],s=104,lw=0)
            name = {'Cylin':'Cylindrical','Sphe':'Spherical'}.get(name,name)
            label.text(.17,.545-.145*k,name,va='center',fontsize=9.6)
        span = np.ptp(z,axis=(0,1))
        mid = (z.max((0,1))+z.min((0,1)))/2
        ratio = axes[i,0].get_window_extent().width / axes[i,0].get_window_extent().height
        bw = max(span)*.029
        height = max(span/[ratio,1])+6*bw
        b = mid + np.outer([-.5,.5],[ratio,1])*height
        x, v = [np.linspace(*lim,n+1) for lim,n in zip(b.T,[375,275])]
        centers = np.array([z[-1,y==k].mean(0) for k in range(len(classes))])
        # Reduce the entire row's marker size if two centers coincide at print scale.
        distances = np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
        nearest = distances[np.triu_indices(len(classes),1)].min()
        size = np.clip(nearest/height * bounds.height * fig.get_figheight()*72*1.06, 6, 11.8)
        for ax, points in zip(axes[i], z):
            bins = np.histogram2d(*points.T,bins=[x,v])[0].T
            assert bins.sum()==len(y)
            density = gaussian_filter(bins,(bw/np.diff(v)[0],bw/np.diff(x)[0]),mode='constant')
            density /= density.max()
            ax.imshow(density,extent=b.T.flatten(),origin='lower',aspect='auto',cmap=CMAP,
                      norm=mpl.colors.PowerNorm(.62,vmin=0,vmax=1))
            ax.contour((x[:-1]+x[1:])/2,(v[:-1]+v[1:])/2,density,levels=[.06,.2,.45,.75],
                       colors='white',linewidths=.5,alpha=.8)
            for center,c in zip(centers,HUES):
                ax.scatter(*center,marker='*',s=size**2,c=c,edgecolors='white',lw=.06*size,zorder=5)
            ax.set(xlim=b[:,0],ylim=b[:,1])
            frame(ax)
    return fig


if __name__ == '__main__':
    data, records = matched()
    with PdfPages(PAPER/'figures/results/arrival-response-maps.pdf') as pdf:
        for track in TRACKS:
            fig = response_page(track)
            pdf.savefig(fig, dpi=250)
            if track == 'cb':
                fig.savefig(PAPER/'figures/results/arrival-response-maps-cbramod.png', dpi=260)
            plt.close(fig)
    save(paired(data), 'fig5-response-geometry')
    write_checks(records)
