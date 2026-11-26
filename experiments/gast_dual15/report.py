"""Aggregate identical subject splits across three training seeds (sample SD)."""
import json
from pathlib import Path
import numpy as np
from banks import location
from data import BLIND, CASE, EXPERT, HERE, IV, OOD, SOURCE, TASKS, dump, sha
from engine import DEPTH, MAIN, TRACKS
from integration import CASE_METHODS, METHODS

NAMES={'source':'Source_0','joint10':'Joint 10-task','oracle':'Oracle Patch',
       'arithmetic':'Task Arithmetic','ties':'TIES-Merging','dare_ties':'DARE-TIES',
       'tsv_global':'TSV-Global','blockwise':'Blockwise','naive':'Naive Semantic KRR',
       'no_transport':'GAST w/o Transport','gast_mean':'GAST Full · LoRA-Mean',
       'gast_tsv':'GAST Full · LoRA-TSV','gast_task_id':'GAST · task_id',
       'gast_manual':'GAST · manual','gast_shuffle':'GAST · shuffle',
       'explicit':'Naive KRR · explicit','gast_tikhonov':'GAST Full + Tikhonov',
       'frozen':'Frozen + neural head','top':'Top-2 + neural head','tokenizer':'Tokenizer + Top-2 + neural head'}
ALL=('source','joint10','oracle',*METHODS)
FIELDS=('source','arrival','ten','ood','blind')
DISPLAY=('Source','Arrival','10-task','5 OOD','8 blind')

def row_id(method,k,d,blind=False):
    if method=='oracle':
        return d if not blind and d in EXPERT[:k] else 'source'
    if method in ('source','joint10'):
        return method
    return f'{method}/{k}' if k else 'source'

def avg(x):
    return float(np.mean(x))

def stats(x):
    a=np.asarray(x,dtype=float)
    assert len(a)==3 and np.isfinite(a).all()
    return dict(seeds=a.tolist(),mean=float(a.mean()),sd=float(a.std(ddof=1)))

def cell(x,scale=100):
    return f"{scale*x['mean']:.2f} ± {scale*x['sd']:.2f}"

def foot(m):
    cm=np.asarray(m['confusion'])
    return float((cm[:,2].sum()-cm[2].sum())/cm.sum())

def summarize(split):
    from audit_results import validate
    validate(split)
    raw={t:json.loads((HERE/'results'/split/f'{t}.json').read_text()) for t in TRACKS}
    result={'backbones':{},'depth':{},'case':{}}
    for track in MAIN:
        records=raw[track]
        table={}
        receipts=[json.loads(location(track,s).with_suffix('.json').read_text()) for s in range(3)]
        for method in ALL:
            curve=[]
            for k in range(6):
                def metric(d,s,blind=False):
                    key=row_id(method,k,d,blind)
                    return records[d][s][key]['blind' if blind else 'native']['bacc']
                curve.append({field:stats([avg([metric(d,s,field=='blind') for d in pop]) for s in range(3)])
                              for field,pop in zip(FIELDS,(SOURCE,EXPERT,SOURCE+EXPERT,OOD,BLIND))})
            auc=stats([float(np.trapezoid([p['ten']['seeds'][s] for p in curve],dx=.2)) for s in range(3)])
            native={d:stats([records[d][s][row_id(method,5,d)]['native']['bacc'] for s in range(3)]) for d in TASKS}
            blind_by_ds={d:stats([records[d][s][row_id(method,5,d,True)]['blind']['bacc'] for s in range(3)]) for d in BLIND}
            table[method]=dict(curve=curve,auc=auc,native=native,blind_datasets=blind_by_ds,
                               max_order_diff=max(r['order'].get(method,0) for r in receipts),
                               mb=(receipts[0]['model_bytes']+(5*receipts[0]['patch_bytes'] if method=='oracle' else 0))/1e6,
                               forwards=1)
        result['backbones'][track]=table
    for track in DEPTH:
        per_expert={d:stats([r[d]['native']['bacc'] for r in raw[track][d]]) for d in EXPERT}
        specialist=[avg([per_expert[d]['seeds'][s] for d in EXPERT]) for s in range(3)]
        merged=[avg([raw[track][d][s]['gast_mean/5']['native']['bacc'] for d in EXPERT]) for s in range(3)]
        result['depth'][track]=dict(experts=per_expert,specialist=stats(specialist),merged=stats(merged),
                                    retention=stats(np.divide(merged,specialist)))
    for m in CASE_METHODS:
        score={}
        for d in (IV,CASE):
            ms=[r['case/'+m]['native'] for r in raw['leaf'][d]]
            score[d]=stats([x['bacc'] for x in ms])
            score[d+'_foot_bias']=stats([foot(x) for x in ms])
        score['pair']=stats([(a+b)/2 for a,b in zip(score[IV]['seeds'],score[CASE]['seeds'])])
        result['case'][m]=score
    return result

def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',
            *['| '+' | '.join(map(str,r))+' |' for r in rows],'']

def paired(a,b):
    return stats(np.subtract(a['seeds'],b['seeds']))

def render(result):
    lines=['# 双底座持续专家整合终测','',
           '两张主表均使用预注册终点 k=5。BAcc 按数据集等权平均，单位为 %。误差为三个训练种子的样本标准差。AUC 是 k=0 至 5 的十任务曲线梯形积分除以 5。','',
           '协议提交 `ac111c1`。[预注册协议](PROTOCOL.md) · [行划分摘要](split_sha256.json) · [终测被试清单摘要](cohort_sha256.json) · [终测放行清单](release.json) · [逐种子开发汇总](results/dev_summary.json) · [逐种子终测汇总](results/final_summary.json)。','',
           '### 与 Oracle Patch 的配对差值','']
    for track,data in result['backbones'].items():
        endpoint=lambda m:data[m]['curve'][-1]
        changes=[paired(endpoint('gast_mean')[f],endpoint('oracle')[f]) for f in ('ood','blind')]
        transport=paired(endpoint('gast_mean')['ten'],endpoint('no_transport')['ten'])
        lines.append(f"- {track.upper() if track=='leaf' else 'CBraMod'} 主变体在 5 OOD 上为 {cell(changes[0])} pp，在 8 blind 上为 {cell(changes[1])} pp；闭式传输对十任务的配对变化为 {cell(transport)} pp。")
    lines+=['','Oracle 在 blind 和 OOD 均回退同一 Source_0。Joint 使用全部十任务数据。各列比较共用同一底座、任务头和专家检查点。','']
    for i,(track,data) in enumerate(result['backbones'].items(),1):
        lines += [f"## 表 {i}　"+('LEAF' if track=='leaf' else '原生 CBraMod'),'']
        rows=[]
        for m,v in data.items():
            ep=v['curve'][-1]
            rows.append([NAMES[m],*[cell(ep[f]) for f in FIELDS],cell(v['auc']),f"{v['mb']:.2f}",v['forwards'],
                         f"{v['max_order_diff']:.2g}" if m in METHODS else '—'])
        lines+=table(['方法',*DISPLAY,'AUC','部署 MB','前向','max_order_diff'],rows)
        endpoint=lambda m:data[m]['curve'][-1]
        control_diffs=[paired(endpoint('gast_mean')['ten'],endpoint('gast_'+m)['ten']) for m in ('task_id','shuffle','manual')]
        lines+=['language 核相对 task_id、shuffle、manual 核的十任务配对差依次为 '+
                '、'.join(cell(x)+' pp' for x in control_diffs)+'。',
                f"相对全数据 Joint，GAST Full 的五源差值为 {cell(paired(endpoint('gast_mean')['source'],endpoint('joint10')['source']))} pp，五到达差值为 {cell(paired(endpoint('gast_mean')['arrival'],endpoint('joint10')['arrival']))} pp。",'']
        lines+=['### 增量曲线（十任务 BAcc）','']
        lines+=table(['方法',*map(str,range(6))],[[NAMES[m],*[cell(p['ten']) for p in v['curve']]] for m,v in data.items()])
        lines+=['较细的来源、到达、OOD 与 blind 逐步曲线及八域 blind 分项在汇总 JSON 中。所有 GAST 变体的顶层低秩增量在部署前折叠，适配器额外占用 0 B。MB 为部署张量字节数除以 10⁶，含共享前缀和文本向量。','',
                '### 各数据集终点 BAcc','']
        for pop in [SOURCE,EXPERT,OOD]:
            lines+=table(['方法',*pop],[[NAMES[m],*[cell(v['native'][d]) for d in pop]] for m,v in data.items()])
    lines+=['## LEAF 深度消融','',
            '每个独立专家仅评估自己的任务。保留率为每个 seed 的五到达合并均分除以同 seed 的五专家均分。','']
    lines+=table(['架构',*EXPERT,'专家均分','合并均分','保留率 %'],
                 [[NAMES[m],*[cell(v['experts'][d]) for d in EXPERT],*[cell(v[f]) for f in ('specialist','merged','retention')]]
                  for m,v in result['depth'].items()])
    dep=result['depth']
    lines+=[f"放开分词器后，相对仅适配顶层，独立专家均分变化 {cell(paired(dep['tokenizer']['specialist'],dep['top']['specialist']))} pp，合并均分变化 {cell(paired(dep['tokenizer']['merged'],dep['top']['merged']))} pp。",'',
            '## Foot 语义冲突病例','',
            '每种方法共享 IV2a 与独立三类 HighGamma 专家。只有 explicit 对照改写关系描述，物理预测提示始终使用 Foot。偏差是预测 Foot 占比减真实 Foot 占比（pp）。','']
    lines+=table(['方法','IV2a BAcc','HighGamma3 BAcc','双任务均分','IV2a Foot 偏差','HighGamma3 Foot 偏差'],
                 [[NAMES.get(m,m),*[cell(v[f]) for f in (IV,CASE,'pair',IV+'_foot_bias',CASE+'_foot_bias')]] for m,v in result['case'].items()])
    case=result['case']
    for m in ('explicit','s12_tsv0.85_soft_0.5_0.35','gast_tikhonov'):
        delta=paired(case[m]['pair'],case['naive']['pair'])
        lines += [f"- {NAMES.get(m,m)} 相对通用提示 Naive KRR 的双任务差值为 {cell(delta)} pp。"]
    lines+=['','病例中的普通 KRR、命名原型和完整 GAST 同时在非文本合并或传输上有差异，这些终点差值不能单独归因于谱滤波。','']
    lines+=['## 解释范围与复核','',
            '三组种子使用相同被试和划分，标准差反映训练随机性。四个预分割 HDF5 仅提供分区和行号。SEED-3/4/5 的建库代码在同一被试内按 trial 切分，ADHD 的建库代码按被试列表切分。不能将 15 个终测分区一概解释为未见被试。既往研究已评估这些测试队列。未在这里估计新被试总体的置信区间。','',
            'OOD 五域全为运动范式，运行结果对其他任务族的外推仍需独立验证。三种深度设置只在 LEAF 比较。主表中 LEAF 的固定频谱分支供全部方法共用；原生 CBraMod 使用其预训练分块编码器和神经读出。两个底座间的绝对值差异同时包含编码器及其配套头的差异。','',
            'Oracle 的 ID 优势限于已到达专家的原生任务评估。blind 协议给所有模型相同的 Motor 指令和 Left/Right 标签。HighGamma3 病例使用专用开发专家，其权重与结果仅进入病例表。','',
            '### 运行记录','',
            '所有命令使用 /home/jingzhou/miniconda3/bin/python。split 校验入口为 splits.py，训练为 train_dev.py，权重整合为 banks.py，开发评估为 evaluate_locked.py，放行为 release.py，唯一终测为 campaign.py。每个终测数据集有独占领取记录，完成的结果在同一放行摘要下复用。','',
            '逐数据集混淆矩阵、原生和 blind BAcc、每类召回及所有条件均保存在 [开发结果](results/dev) 和 [终测结果](results/final)。',
            '']
    return '\n'.join(lines)

if __name__=='__main__':
    for split in ('dev','final'):
        r=summarize(split)
        dump(HERE/'results'/f'{split}_summary.json',r)
    (HERE/'README.md').write_text(render(r))
