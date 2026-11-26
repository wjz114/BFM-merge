"""Summarize locked outputs only. Running this script performs no EEG inference."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data import HERE, OUT, SOURCE, EXPERT, OOD, LABELS
from experiment import ORDERS,METHODS,TASKS
from prepare import sha

RESULT=HERE/'results'
TRAIN=SOURCE+EXPERT
SEEDS=range(3)


def load(p):
    return json.loads(p.read_text())


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def save(path,rows):
    rows=list(rows)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def avg(a):
    return f'{np.mean(a)*100:.2f}'


def stat(a):
    return f'{np.mean(a)*100:.2f} ± {np.std(a,ddof=1)*100:.2f}'


def plot(vals):
    fig,axes=plt.subplots(2,2,figsize=(12,7.4),layout='constrained')
    for col,(order,seq) in enumerate(ORDERS.items()):
        keys=['source']+[f'{order}/language/{i}' for i in range(1,6)]
        for ax,sets,title in [(axes[0,col],{'Source (5)':SOURCE,'Incremental (5)':EXPERT,'External (5)':OOD},'Dataset macros'),
                              (axes[1,col],{d.replace('MI_',''):[d] for d in OOD},'Zero-shot external datasets')]:
            for label,tasks in sets.items():
                v=np.array([vals(k,tasks) for k in keys])*100
                ax.plot(range(6),v.mean(1),marker='o',ms=3,label=label)
                ax.fill_between(range(6),v.min(1),v.max(1),alpha=.08)
            ax.set_title(title+' — '+order)
            ax.set_xticks(range(6),['Source']+[{'MI_BCIC_IV2a':'IV2a','MI_BCIC_Upperlimb':'Grasp','EMO_SEED_3_seg4':'SEED-3','Workload':'Load','ADHD_AliMotie':'ADHD'}[d] for d in seq])
            ax.set_ylabel('Balanced accuracy (%)')
            ax.grid(axis='y',alpha=.2)
            ax.legend(fontsize=8,ncol=2)
    fig.savefig(RESULT/'trajectories.png',dpi=150)
    plt.close(fig)


def case_table():
    rows=[]
    lines=[]
    for split in ('dev','final'):
        result=load(HERE/'case_study/outputs'/f'{split}.json')
        for d in ['MI_BCIC_IV2a','MI_HighGamma']:
            for mode in ['before','generic','explicit']:
                bacc,share,rec,prec=[],[],[],[]
                for seed in SEEDS:
                    r=result[str(seed)][mode][d]
                    cm=np.asarray(r['confusion'])
                    precision=cm[2,2]/cm[:,2].sum() if cm[:,2].sum() else np.nan
                    bacc.append(r['bacc'])
                    share.append(r['prediction_share'][2])
                    rec.append(r['recall'][2])
                    prec.append(precision)
                    rows.append(dict(split=split,seed=seed,dataset=d,condition=mode,bacc=bacc[-1],foot_share=share[-1],
                                     foot_recall=rec[-1],foot_precision=precision,confusion=json.dumps(r['confusion'])))
                lines.append([split,d,mode,stat(bacc),avg(share),avg(rec),avg(prec)])
    save(HERE/'case_study/results.csv',rows)
    return table(['划分','任务','条件','BAcc','脚预测占比','脚召回','脚精确率'],lines)


def main():
    RESULT.mkdir(exist_ok=True)
    dec=load(HERE/'development_decision.json')
    arch=dec['arch']
    dev=[load(OUT/f'seed{s}'/arch/'development_all.json') for s in SEEDS]
    paths=load(OUT/'official/complete.json')
    assert set(paths)==set(TASKS)
    final={}
    for d,checksum in paths.items():
        p=OUT/'official'/f'{d}.json'
        assert sha(p)==checksum
        final[d]=load(p)
    def get(split,s,k,d):
        return final[d]['seeds'][str(s)][k] if split=='final' else dev[s][k]['tasks'][d]
    def vals(k,tasks,metric='bacc',split='final'):
        def value(r):
            return r[metric] if metric=='bacc' else r[metric]['bacc']
        return np.array([np.mean([value(get(split,s,k,d)) for d in tasks]) for s in SEEDS])
    all_rows,arrivals,ledger=[],[],[]
    for split in ['dev','final']:
        for s in SEEDS:
            for key in dev[s]:
                for d in TASKS:
                    r=get(split,s,key,d)
                    cm=np.asarray(r['confusion'])
                    assert cm.shape==(len(LABELS[d]),len(LABELS[d]))
                    np.testing.assert_allclose(cm.diagonal()/cm.sum(1),r['recall'],atol=1e-6)
                    assert abs(np.mean(r['recall'])-r['bacc'])<1e-6
                    if split=='final':
                        assert np.array_equal(cm.sum(1),final[d]['counts'])
                    all_rows.append(dict(split=split,seed=s,state=key,task=d,bacc=r['bacc'],
                        recall=json.dumps(r['recall']),confusion=json.dumps(r['confusion']),
                        prediction_share=json.dumps(r['prediction_share']),
                        mean_logit=json.dumps(r['mean_logit']),binary_nll=r['binary_nll'],
                        coarse=r.get('coarse',{}).get('bacc'),negative=r.get('negative',{}).get('bacc'),
                        weibo_subject_bacc=json.dumps(r.get('subject_bacc',{}))))
                if split=='dev':
                    ledger.append(dict(seed=s,state=key,**dev[s][key]['bytes']))
            for order,seq in ORDERS.items():
                for method in METHODS:
                    for i,d in enumerate(seq,1):
                        now=f'{order}/{method}/{i}'
                        pre=f'{order}/{method}/{i-1}' if i>1 else 'source'
                        def v(k,t=d):
                            return get(split,s,k,t)['bacc']
                        b,base=v(now),v('source')
                        def recovery(k):
                            gain=v(k)-base
                            return (b-base)/gain if gain>0 else None
                        prior=seq[:i-1]
                        arrivals.append(dict(split=split,seed=s,order=order,method=method,stage=i,task=d,
                            bacc=b,immediate=b-v(pre),gain=b-base,expert_recovery=recovery(f'{order}/patch/{i}'),
                            joint_recovery=recovery('joint10'),source_mean=np.mean([v(now,t) for t in SOURCE]),
                            source_change=np.mean([v(now,t)-v('source',t) for t in SOURCE]),
                            prior_change=np.mean([v(now,t)-v(pre,t) for t in prior]) if prior else None))
    save(RESULT/'states.csv',all_rows)
    save(RESULT/'arrivals.csv',arrivals)
    save(RESULT/'bytes.csv',ledger)
    end='main/language/5'
    patch='main/patch/5'
    text=['# 干净 Tower 持续整合 · 5 源、5 增量、5 域外',
          f"三个训练 seed 的终测中，真实语言关系合并的十任务宏平均 BAcc 为 **{stat(vals(end,TRAIN))}%**，分块合并为 {stat(vals('main/blockwise/5',TRAIN))}%，独立补丁为 {stat(vals(patch,TRAIN))}%。五源从 {avg(vals('source',SOURCE))}% 变为 {avg(vals(end,SOURCE))}%，五增量从 {avg(vals('source',EXPERT))}% 变为 {avg(vals(end,EXPERT))}%，五域外从 {avg(vals('source',OOD))}% 变为 {avg(vals(end,OOD))}%。",
          '表内 BAcc、召回与预测占比以百分比计，差值以百分点计。± 为三个训练 seed 的样本标准差，同一批受试者用于各 seed。源和五个独立专家按原发布 SHA-256 比对，十任务 Joint 使用同一冻结 Tower、同一结构和每任务 384 个均衡批次重新训练。主实验不使用 Speech 的数据或参数，也不使用 HighGamma 专家。原终测队列在上一轮已评过，本轮所有选择均限于 seed 0 开发集。',
          '## 十个训练任务的终测',
          table(['组','数据集','终测试次','Source_0','接完五专家','独立补丁','Joint 10'],[
              ['源' if d in SOURCE else '增量',d,sum(final[d]['counts']),*[stat(vals(k,[d])) for k in ['source',end,patch,'joint10']]] for d in TRAIN]+[['宏平均','十任务','—',*[stat(vals(k,TRAIN)) for k in ['source',end,patch,'joint10']]]]),
          '## seed 0 开发选择',
          '预设校准候选将每个试次的类别 logits 中心化，再施加学习得到的全局温度、偏置及由文本生成的类偏置，并加入均衡的一对其余类先验。阻尼候选保留源权重，给所有非文本层的平均更新乘 0.5。两项候选均未满足预设联合判据，最终使用原 BCE 打分与普通非文本层平均。']
    probes=dec['probes']
    text.append(table(['候选','五源保持','十任务终点','主序即时吸收','逆序即时吸收','IV2a 脚/舌最大预测占比'],[
        [k,*[avg([r['main'][v]]) for v in ('sources','macro','absorption')],avg([r['reverse']['absorption']]),avg([r['main']['iv_new']])] for k,r in probes.items()]))
    text.append(table(['Joint 开发条件','源 MI','BAcc','占优类预测占比','BCE'],[
        [a,d,avg([r['bacc']]),avg([max(r['prediction_share'])]),f"{r['binary_nll']:.3f}"]
        for a in ['base','calibrated'] for d,r in probes[a]['joint_mi'].items()]))
    text.append('校准减少了单边预测，但 OpenBMI 的最大类别份额仍为 95.83%，且合并十任务均值下降。原 Source_0 在 IV2a 开发试次上给左右手、脚、舌的均值 logits 分别为 0.59、0.68、−1.78、−1.39，脚与舌的初始预测份额均为零。原先假设的“未见类初始约零且高于已见类”在此检查中没有出现。减半非文本更新改善五源保持，同时降低吸收及十任务总分。')
    text.append(table(['承载力检查','开发 BAcc 增益','配对 95% 区间（百分点）','重采样单位'],[
        [d,avg([z['gain']]),' – '.join(f'{v*100:.2f}' for v in z['ci95']),z['unit']] for d,z in dec['gains'].items()]))
    text.append(f"Source_0 五源开发宏 BAcc 为 {100*dec['source']:.2f}%，干净 Q-Former 参考为 {100*dec['qformer']:.2f}%。ADHD 的分组信息已在原 HDF5 中展平，试次区间可低估按人不确定性。")
    text+=['## Gate 3、分块和补丁参照',
        table(['条件','seed 0 开发十任务','终测十任务','终测五源','终测五增量','终测五域外'],[
          [m,avg([vals(f'main/{m}/5',TRAIN,split='dev')[0]]),*[stat(vals(f'main/{m}/5',g)) for g in [TRAIN,SOURCE,EXPERT,OOD]]] for m in METHODS]),
        '四种关系条件共用源和专家权重、物理读写方向、正确类别读出及相同的非文本层更新。求解器仅改变跨任务 Gram 关系。语言优势限于这个坐标系及这些对照。补丁在已知任务上路由至对应专家，域外回退源模型。']
    for order,seq in ORDERS.items():
        text.append('## '+('主序' if order=='main' else '逆序')+'终测轨迹')
        def gathered(i,metric):
            return [r[metric] for r in arrivals if r['split']=='final' and r['order']==order and r['method']=='language' and r['stage']==i and r[metric] is not None]
        def rec(i,metric):
            vs=gathered(i,metric)
            return f'{avg(vs)}% ({len(vs)}/3)' if vs else '—'
        text.append(table(['接入','即时 BAcc 跳升','专家回收','Joint 回收','五源 BAcc','相对 Source_0','早期专家即时变化'],[
            [d,stat(gathered(i,'immediate')),rec(i,'expert_recovery'),rec(i,'joint_recovery'),stat(gathered(i,'source_mean')),
             stat(gathered(i,'source_change')),stat(gathered(i,'prior_change')) if i>1 else '—'] for i,d in enumerate(seq,1)]))
        text.append(table(['零样本域外集','Source_0',*seq],[
            [d,avg(vals('source',[d])),*[avg(vals(f'{order}/language/{i}',[d])) for i in range(1,6)]] for d in OOD]))
    text+=['每次接入跳升对照上一步。回收率使用相对 Source_0 的提升，除以独立专家或 Joint 相对 Source_0 的同任务提升，再对分母为正的 seed 求均值。高于 100% 表示超过实测参考增益，接近零的分母会放大比率。',
           'HighGamma 按仓库协议先过滤 y=2，再对前十个受试者的保留行每五取一，开发集 475 左、466 右。终测使用后四人。Weibo 前五人开发、后五人终测，采用本研究的受试者拆分。',
           '![逐阶段终测轨迹](results/trajectories.png)','曲线为三个 seed 的均值，阴影覆盖三个 seed 的范围。',
           '## SEED-3 接入前后，在同一批细类终测试次上评估',
           table(['次序','数据集','读出','接入前','接入后','变化'],[
               [o,d,k,stat(vals(f'{o}/language/2',[d],k)),stat(vals(f'{o}/language/3',[d],k)),
                stat(vals(f'{o}/language/3',[d],k)-vals(f'{o}/language/2',[d],k))]
               for o in ORDERS for d in SOURCE[2:4] for k in ['coarse','negative']]),
           '粗效价由细类读出聚合，负性组内 BAcc 仅在负性试次及其候选类上计算。',
           '## 接入与部署字节账本',
           table(['方法','单次传输','五次累计','最终服务器','实际部署','保留已接入头的同预算部署¹'],[
               [m,*[f"{dev[0][f'main/{m}/5']['bytes'][v]:,}" for v in ['transmit','total_transmit','server','deployed','with_arrived_heads']]] for m in METHODS]),
           '¹ 最后一列是统一保留五个额外头时的容量换算。实际部署列按所需张量计，四个关系条件一致；独立补丁需要额外专家参数。固定任务描述随系统提供，接入传输只含模型头，无 EEG、试次标签、激活或校准集。字节按张量元素宽度计，忽略文件容器及通用运行时。',
           '## 独立案例的开发及终测对照',
           '案例对已接入 IV2a 的副本加入三分类 HighGamma，generic 共享 Foot，explicit 用 MPNet 编码执行脚趾收缩和想象双脚运动两段描述。只改变求解使用的跨任务关系，始终保留相同任务内 Gram、专家权重和正确读出。before 为仅接入 IV2a 时的副本。以下数字完全独立于主实验。',
           case_table(),
           '显式描述把 IV2a 的终测脚预测占比从 75.58% 降到 58.42%，BAcc 从 36.14% 回升到 41.06%，仍低于接入前三 seed 的 51.04%。同一变更将三分类 HighGamma 终测 BAcc 从 47.85% 降至 38.66%。开发集也呈现这个取舍。结果支持锚点描述可以调节伪同义干扰，尚不能把干扰归因于特定生理或幅值机制。',
           '[主实验协议](PROTOCOL.md) · [主实验锁](LOCK.md) · [源及专家哈希](shared_inputs.json) · [三 seed 统一头与字节校验](outputs/release/release.json) · [案例锁](case_study/LOCK.md) · [案例逐 seed 结果](case_study/results.csv)',
           '[全任务、逐 seed、逐阶段的开发与终测读出](results/states.csv) · [逐次吸收与回收率](results/arrivals.csv) · [逐阶段字节](results/bytes.csv)']
    plot(vals)
    (HERE/'README.md').write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    main()
