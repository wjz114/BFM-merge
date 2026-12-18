"""Generate the report from completed development and final metrics only."""
import csv
import json
from pathlib import Path

import numpy as np

from data import HERE, OUT, SOURCE, EXPERT, OOD, LABELS
from locked_run import LOCKED, sha
from gate1 import paired_gain
import torch
from merge import METHODS
from tables import TASKS, development, save_csv, recovery

REPORT = HERE/'results'
SEEDS = range(3)
NAMES = {'language':'真实语言','task_id':'仅任务 ID','manual':'人工语义表','shuffle':'打乱对应',
         'patch':'独立补丁','arithmetic':'任务算术','uniform':'均匀平均','blockwise':'分块合并'}
GROUPS = {'五源':SOURCE,'七专家':EXPERT,'四个域外集':OOD,'十二任务':SOURCE+EXPERT}


def read(p):
    return json.loads(p.read_text())


def percent(seq):
    a = 100*np.asarray(seq)
    return f'{a.mean():.2f} ± {a.std(ddof=1):.2f}'


def fmt(v):
    return f'{100*v:.2f}'


def md_table(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |',
                      *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def method_key(method):
    return method if method in ('joint11','joint12','qformer/source','spectrum/source') else f'main/{method}/7'


def main():
    REPORT.mkdir(exist_ok=True)
    complete = read(LOCKED/'official/complete.json')
    assert set(complete)==set(TASKS)
    for d,h in complete.items():
        assert sha(LOCKED/'official'/f'{d}.json')==h
    dev=OUT/'seed0/spectrum'
    gate=read(dev/'gate1.json')
    assert gate['pass']
    held={d:read(LOCKED/'official'/f'{d}.json') for d in TASKS}

    def values(d,key,metric='bacc'):
        rows=[held[d]['seeds'][str(seed)][key] for seed in SEEDS]
        if metric in ('coarse','negative'):
            return np.array([r[metric]['bacc'] for r in rows])
        if metric=='foot':
            return np.array([r['recall'][LABELS[d].index('Foot')] for r in rows])
        return np.array([r[metric] for r in rows])

    def macro(tasks,key):
        return np.mean([values(d,key) for d in tasks],axis=0)

    def role(d):
        return '源' if d in SOURCE else '增量' if d in EXPERT else '域外'

    dev_stage,dev_arr=[],[]
    for seed in SEEDS:
        root=LOCKED/f'seed{seed}/spectrum'
        development(root)
        for acc,f in [(dev_stage,'stages.csv'),(dev_arr,'arrival.csv')]:
            with (root/f).open() as src:
                acc.extend(dict(seed=seed,**r) for r in csv.DictReader(src))
    save_csv(REPORT/'development_stages.csv',dev_stage)
    save_csv(REPORT/'development_arrivals.csv',dev_arr)
    paired=[]
    for d in EXPERT:
        val=torch.load(OUT/'tokens'/f'{d}_val.pt',weights_only=True)
        y=val['y'].numpy()
        g=val['groups']
        if d=='EMO_SEED_3_seg4':
            starts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1]
            assert np.array_equal(y[starts],np.tile([2,1,0],15))
            g=np.repeat(np.arange(15),np.diff(np.r_[starts[::3],len(y)]))
        for seed in SEEDS:
            folder=LOCKED/f'seed{seed}'/'spectrum'/d
            before=torch.load(folder/'source_logits.pt',weights_only=True)[d]
            after=torch.load(folder/'val_logits.pt',weights_only=True)[d]
            delta=paired_gain(y,before,after,g)
            paired.append(dict(seed=seed,dataset=d,gain=delta['gain'],lower=delta['ci95'][0],
                               upper=delta['ci95'][1],unit=delta['unit'],n=len(y)))
    save_csv(REPORT/'expert_development.csv',paired)
    perseed,official_stages,official_arrivals=[],[],[]
    for seed in SEEDS:
        get=lambda d,k:held[d]['seeds'][str(seed)][k]
        for method in ['spectrum/source','qformer/source','joint12','joint11',*METHODS]:
            k=method_key(method)
            for d in TASKS:
                perseed.append(dict(seed=seed,method=method,group=role(d),dataset=d,bacc=get(d,k)['bacc']))
        for order,arrivals in [('main',EXPERT),('reverse',EXPERT[::-1])]:
            for method in METHODS:
                high={}
                for i,d_in in enumerate([None,*arrivals]):
                    k=f'{order}/{method}/{i}' if i else 'spectrum/source'
                    prev=f'{order}/{method}/{i-1}' if i>1 else 'spectrum/source'
                    for d in TASKS:
                        row=get(d,k)
                        b=row['bacc']
                        src=get(d,'spectrum/source')['bacc']
                        old=get(d,prev)['bacc']
                        high[d]=max(high.get(d,b),b)
                        official_stages.append(dict(seed=seed,order=order,method=method,stage=i,arrival=d_in,
                            dataset=d,group=role(d),bacc=b,delta=b-old,change_from_source=b-src,forgetting=high[d]-b,
                            recall=json.dumps(row['recall']),counts=json.dumps(held[d]['counts']),
                            coarse=row.get('coarse',{}).get('bacc'),negative=row.get('negative',{}).get('bacc'),
                            weibo_subjects=json.dumps(row.get('subject_bacc',{}))))
                        if d==d_in:
                            official_arrivals.append(dict(seed=seed,order=order,method=method,stage=i,dataset=d,bacc=b,
                                jump=b-old,expert_recovery=recovery(b,src,get(d,'main/patch/7')['bacc']),
                                joint12_recovery=recovery(b,src,get(d,'joint12')['bacc'])))
    save_csv(REPORT/'final_per_seed.csv',perseed)
    save_csv(REPORT/'final_stages.csv',official_stages)
    save_csv(REPORT/'final_arrivals.csv',official_arrivals)

    text=['# 干净 Tower 上的语言引导 EEG 专家整合',
          '从发布的自监督 Tower 独立训练五源模型、七个单任务专家和两种集中训练对照。下文终测结果为三个训练 seed 的平衡准确率（BAcc，百分比）均值 ± 样本标准差。每项任务等权。原版 Q-Former 只用于同条件架构对照。同轮架构对照共享 MPNet 文本、训练试次、划分和每数据集预算。频谱头额外使用同一试次的固定频谱描述，因此五源差值代表整个模块的效果。独立补丁按已知任务 ID 路由。',
          '三个 seed 的终测中，十二任务语言合并达到 47.37% ± 0.84%，高于人工表 4.87 个百分点、高于分块合并 3.32 个百分点，低于独立补丁 6.74 个百分点。与 Source_0 相比，七增量均值提升 9.54 个百分点，五源均值下降 1.83 个百分点，四域外均值下降 1.53 个百分点。优势主要体现为同一模型在已接入任务间的取舍，四个域外数据集未显示平均提升。',
          '## 方法',
          '对每个候选类别，将其 MPNet 向量减去同任务类别均值并归一化，再各加 0.35 倍原类别向量和任务提示，最后归一化为查询。当前缓存中 Left/Right 原向量的余弦为 0.350，在二分类、HighGamma 三分类和 IV2a 四分类的查询空间中分别为 −0.725、−0.260 和 −0.069。文本查询从冻结 Tower 的多窗口 token 与六个电极频谱协方差描述中提取证据，独立 sigmoid 对每个候选评分。',
          '整合时，对每个以文本为输入的权重矩阵，计算专家参数变化在本专家类别方向上的作用。五源方向的目标变化为零。将这些局部目标堆叠，使用指定跨专家关系的 Gram 矩阵与 0.1 岭惩罚求解系数，再沿各自正确的文本方向写回一个矩阵。其他层在源和已接入专家间平均。手工表共享同名类别，并按约定把粗效价映射至细类。四种条件只改变求解使用的跨任务关系，评测标签读出和接入权重相同。',
          '## 三 seed 终测',
          md_table(['模型','五源','七增量','四域外','十二训练任务'],
            [[NAMES.get(m,{'spectrum/source':'Source_0','qformer/source':'Q-Former 源模型','joint11':'Joint 11（不含 Speech）','joint12':'Joint 12'}.get(m,m)),
              *[percent(macro(group,method_key(m))) for group in GROUPS.values()]]
             for m in ['qformer/source','spectrum/source','uniform','blockwise','arithmetic','task_id','shuffle','manual','language','patch','joint12','joint11']]),
          'Joint 11 的十二任务栏包含一个未对其训练的 Speech 读出。两种 Joint 都按同预算实际训练，其得分是经验参考。',
          '## 逐数据集终测',
          md_table(['角色','数据集','试次','Source_0','语言合并','独立补丁','Joint 12','Joint 11'],[
               [role(d),d,sum(held[d]['counts']),*[percent(values(d,k)) for k in ['spectrum/source','main/language/7','main/patch/7','joint12','joint11']]] for d in TASKS]),
          '四个域外数据集均只做评测。Weibo 使用 S01–S05 开发、S06–S10 终测。开发集 800 个试次，终测 780 个试次（S06 有 140 个，其余四人各 160 个），两侧各自左右手均衡。其终测数字使用本研究五人划分。LEAF 公布的评测汇总十人。上海大学原始标签 1 和 2 对应左、右，预处理减一。类别顺序记录在 data.py。[LEAF 域外协议](https://leaf-bci.github.io/docs/datasets/held-out.html) · [ShanghaiU 数据说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC9436944/)',
          '## 开发集选择与专家验证']
    srcrows=[]
    for arch in ['qformer','first','moments','temporal','spectrum']:
        r=max(read(OUT/f'seed0/{arch}/source/development.json'),key=lambda v:v['macro'])
        srcrows.append([arch,r['round'],*[fmt(r['tasks'][d]['bacc']) for d in SOURCE],fmt(r['macro'])])
    text.append(md_table(['候选','选择轮次',*SOURCE,'宏平均'],srcrows))
    text.append(md_table(['专家','接入前','独立专家','配对增益','95% 区间（百分点）','重采样单位'],[
        [d,fmt(r['before']),fmt(r['after']),fmt(r['gain']),f"{fmt(r['ci95'][0])} 至 {fmt(r['ci95'][1])}",r['unit']]
        for d,r in gate['experts'].items()]))
    text.append('普通一阶查询未达到基线。加入时序方差提升了源宏平均，但 Speech 增益区间仍包含零。保留时序顺序与非对角协方差的 Tower 头也未通过 Speech 门。最终候选引入电极间分频段协方差，在相同预算下通过七项开发比较。SEED-3 按预处理的 15 人拼接顺序重建分组。ADHD 的验证文件没有逐人边界，使用类别分层的试次重采样，区间可能偏窄。开发区间未校正模型选择和多重比较。Speech 在三个 seed 的独立专家上都有开发增益，但 seed 1 和 2 的按人区间均跨零。[三 seed 专家配对结果](results/expert_development.csv)')
    main_dev=read(dev/'trajectory/main/language.json')
    text.extend(['### seed 0 开发轨迹',
        md_table(['接入后','五源均值','IV2a 脚类召回',*OOD],[
            [r['arrival'] or 'Source_0',fmt(np.mean([r['tasks'][d]['bacc'] for d in SOURCE])),
             fmt(r['tasks']['MI_BCIC_IV2a']['recall'][2]),*[fmt(r['tasks'][d]['bacc']) for d in OOD]] for r in main_dev]),
        md_table(['SEED-3 接入时','接入前','接入后','变化（百分点）'],[
            [d+' '+label,fmt(main_dev[3]['tasks'][d][k]['bacc']),fmt(main_dev[4]['tasks'][d][k]['bacc']),
             fmt(main_dev[4]['tasks'][d][k]['bacc']-main_dev[3]['tasks'][d][k]['bacc'])]
            for d in SOURCE[2:4] for k,label in [('coarse','粗效价'),('negative','负性组内')]])])
    text.extend(['## 逐次接入、保持和外推',
        '主序中每个单元格使用相同终测试次。跳升为接入后减接入前的 BAcc 百分点。两种回收率衡量模型相对 Source_0 的增益占独立专家或 Joint 12 增益的比例。分母不大于零时，CSV 留空。'])
    for order,arrivals in [('main',EXPERT),('reverse',EXPERT[::-1])]:
        ar=[]
        for i,d in enumerate(arrivals,1):
            key=f'{order}/language/{i}'
            prev=f'{order}/language/{i-1}' if i>1 else 'spectrum/source'
            cur=values(d,key)
            base=values(d,'spectrum/source')
            def rec(m):
                rr=[recovery(b,s,t) for b,s,t in zip(cur,base,values(d,m))]
                valid=[r for r in rr if r is not None]
                return f'{100*np.mean(valid):.1f}% ({len(valid)}/3)' if valid else '—'
            prior=arrivals[:i-1]
            ar.append([d,percent(cur-values(d,prev)),rec('main/patch/7'),rec('joint12'),
                       percent(macro(SOURCE,key)),percent(macro(prior,key)-macro(prior,prev)) if prior else '—',
                       percent(macro(OOD,key))])
        text.append(('主序' if order=='main' else '逆序')+'终测')
        text.append(md_table(['接入','即时跳升','专家回收','Joint 回收','五源 BAcc','已接入旧任务变化','四域外 BAcc'],ar))
    text.append('## 阶梯扩类和情绪层级')
    text.append(md_table(['终测指标','接入前','接入后','配对变化'],[
        [label,percent(values(d,pre,metric)),percent(values(d,post,metric)),percent(values(d,post,metric)-values(d,pre,metric))]
        for label,d,pre,post,metric in [
            ('HighGamma 接入时 IV2a 脚类召回','MI_BCIC_IV2a','spectrum/source','main/language/1','foot'),
            ('IV2a 自身接入时脚类召回','MI_BCIC_IV2a','main/language/1','main/language/2','foot'),
            *[(d+' '+name,d,'main/language/3','main/language/4',metric) for d in SOURCE[2:4] for metric,name in [('coarse','三效价 BAcc'),('negative','负性组内 BAcc')]]]]))
    text.append('主序在 HighGamma 后立即接入 IV2a。该轨迹可测先前任务对脚类读出的迁移，逆序同时改变了其他到达任务，不能单独识别 HighGamma 对后续训练的因果贡献。接入 HighGamma 后，模型把 91.46% 的 IV2a 试次预测为脚，脚类精确率仅 26.86%，四类 BAcc 从 34.17% 降至 29.05%。这解释了单看脚类召回为何会高估迁移。接入 IV2a 后四类 BAcc 回升至 36.14%，整合结束时为 31.48%。情绪评估在相同细类试次上计算，两套数据的粗效价终测均改善，SEED-5 负性组内 BAcc 下降 0.14 个百分点。')
    text.append('## 接入权限与字节')
    stats=read(dev/'trajectory/main/language.json')[-1]['bytes']
    text.append('每次接入仅传输已训练模块的 float32 参数，完全不传输 EEG、试次标签或激活。字节以张量元素数乘以元素宽度计。文本按 16 个任务实际使用的提示和类别张量计，塔包含发布状态中的参数及缓冲区。数值不含容器、Python 对象、序列化头和通用运行时代码。峰值是相对该步开始时 CUDA 已分配张量的额外分配，包含接收参数和生成合并头，评测缓存独立。')
    text.append(md_table(['方法','每次传输','七次传输','最终服务器保留','最终部署','主序额外工作峰值¹'],[
        [NAMES[m],*[f"{read(dev/f'trajectory/main/{m}.json')[-1]['bytes'][k]:,}" for k in ['transmitted','cumulative_transmitted','retained_server','deployed']],
         f"{max(r['bytes']['peak_additional_cuda_bytes'] for r in read(dev/f'trajectory/main/{m}.json')):,}"] for m in METHODS]))
    text.append(f"¹ seed 0 开发测量。共享 Tower {stats['shared_tower']:,} B，源头 {stats['base_head']:,} B，文本 {stats['text']:,} B。四种关系条件使用等长通信、持久状态与部署参数，构建虚拟关系时的临时 CUDA 分配略有不同。")
    from plot_trajectories import plot
    plot()
    text+=['![三 seed 终测轨迹](results/final_trajectories.png)',
      '曲线为三个 seed 的均值，阴影为最小至最大值。主序自 Source_0 起，依次接入 HighGamma、IV2a、Upperlimb、SEED-3、Workload、Speech、ADHD。',
      '## 复核入口',
      '数据划分、开发判据、方法来源见 [PROTOCOL.md](PROTOCOL.md)。三 seed 的锁定命令、模型配置与输入哈希见 [LOCK.md](LOCK.md) 和 [locked_files.json](locked_files.json)。全部 BAcc、召回及回收率在 CSV 中使用 0–1 标度。',
      '[开发逐步结果和字节](results/development_stages.csv) · [开发接入与回收](results/development_arrivals.csv) · [终测逐 seed 分任务](results/final_per_seed.csv) · [终测逐步结果与受试者明细](results/final_stages.csv) · [终测接入与回收](results/final_arrivals.csv)',
      '原始混淆矩阵、逐类召回、受试者计数及终测结果摘要在 outputs/locked/official/。每个 seed 的十一份权重由 outputs/locked/seed*/ready.json 校验。可直接加载的三个最终统一头、源模型路径与 SHA-256 位于 [release.json](outputs/locked/release/release.json)。合并后的头与原始自监督 Tower 配套使用。导出前后权重逐张量相同，16 个开发集的导出前后混淆矩阵也一致。独立重新构建相对于已归档开发运行，单任务 BAcc 最大绝对差异为 0.053 个百分点，详见清单中的 development_replay。发布 Tower 的监督暴露约束可就本研究训练代码核实，公开自监督预训练材料没有逐记录清单。']
    for path in REPORT.glob('*.csv'):
        path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
    (HERE/'README.md').write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    main()
