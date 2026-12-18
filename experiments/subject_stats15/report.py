"""Readable subject-level statistics tables and paired effect-size forest plots."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
A=HERE/"analysis"
TRACKS={"leaf":"LEAF","cb":"CBraMod","reve":"REVE-base"}
TASKS={
 "MI_OpenBMI":"MI OpenBMI", "MI_Cho2017":"Cho2017", "EMO_SEED_4_seg4":"SEED-4",
 "EMO_SEED_5_seg4":"SEED-5", "SSVEP_OpenBMI":"SSVEP OpenBMI", "MI_BCIC_IV2a":"BCIC IV-2a",
 "MI_BCIC_Upperlimb":"BCIC Upperlimb", "EMO_SEED_3_seg4":"SEED-3", "Workload":"Workload", "ADHD_AliMotie":"ADHD"
}
METRICS={"ten":"Ten-task endpoint","auc":"Ten-task AUC","retention":"Retention","plasticity":"Plasticity","fwt":"Forward transfer","bwt":"Backward transfer"}

def fmtp(p):
    return f"{float(p):.4f}" if float(p)>=.0001 else "<0.0001"

def effect(row):
    return f"{float(row['delta_pp']):+.2f} [{float(row['ci_low']):+.2f}, {float(row['ci_high']):+.2f}]"

def errorbar(ax,row,i,**kwargs):
    x=row["delta_pp"]
    # On skewed small cohorts a percentile interval need not contain the estimate.
    ax.plot([row["ci_low"],row["ci_high"]],[i,i],lw=1.8,**kwargs)
    ax.scatter(x,i,s=35,zorder=3,**kwargs)

def plot_primary(primary):
    fig,ax=plt.subplots(figsize=(8.5,3.5))
    for i,row in enumerate(primary):
        errorbar(ax,row,i,color="#007d64")
        ax.text(1.03,i,f"p={fmtp(row['p_primary_holm'])} (Holm)",va="center",transform=ax.get_yaxis_transform(),fontsize=10)
    ax.set_yticks(np.arange(len(primary)),[TRACKS[r["backbone"]] for r in primary])
    ax.invert_yaxis(); ax.axvline(0,color="#abb3ae",linestyle="--"); ax.grid(axis="x",alpha=.25)
    ax.set_xlabel("GAST-Mean − Naive Semantic KRR (BAcc percentage points)")
    ax.set_title("Ten-task consolidation: participant-cluster effect and 95% CI",loc="left",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    fig.subplots_adjust(left=.16,right=.72,bottom=.2,top=.82)
    for suffix in ("png","svg"):fig.savefig(A/f"primary_forest.{suffix}",dpi=160,bbox_inches="tight")
    plt.close(fig)

def plot_tasks(local):
    fig,axes=plt.subplots(1,3,figsize=(13,6),sharex=True,sharey=True)
    for ax,(track,title) in zip(axes,TRACKS.items()):
        rows=[r for r in local if r["backbone"]==track]
        rows.sort(key=lambda r:list(TASKS).index(r["dataset"]))
        for i,r in enumerate(rows):
            errorbar(ax,r,i,color="#007d64" if r["delta_pp"]>=0 else "#ac503e")
        ax.axvline(0,color="#abb3ae",linestyle="--");ax.grid(axis="x",alpha=.22)
        ax.set_title(title,fontweight="bold");ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("Paired change (pp)")
    axes[0].set_yticks(np.arange(len(TASKS)),[f"{TASKS[r['dataset']]} (n={r['n_subjects']})" for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Within-dataset participant effects: GAST-Mean vs Naive KRR",fontweight="bold")
    fig.text(.5,.017,"95% participant bootstrap CI · ADHD = within-person window accuracy · 3 seeds averaged within each participant",ha="center",fontsize=10)
    fig.subplots_adjust(left=.16,right=.98,bottom=.12,top=.88,wspace=.12)
    for suffix in ("png","svg"):fig.savefig(A/f"dataset_forest.{suffix}",dpi=150,bbox_inches="tight")
    plt.close(fig)

def main():
    primary=json.loads((A/"primary.json").read_text())
    primary.sort(key=lambda r:list(TRACKS).index(r["backbone"]))
    local=[r for r in json.loads((A/"subject_task_contrasts.json").read_text()) if r["method"]=="gast_mean" and r["baseline"]=="naive"]
    with (A/"macro_contrasts.csv").open() as f: macro=list(csv.DictReader(f))
    mismatch=json.loads((A/"parity.json").read_text())
    lines=[
      "# GAST 被试级补充统计分析","",
      "原正式终测 9ce5278 的固定模型、三个种子和十任务原测试分区；补充分析为事后统计，非新的独立测试集。参见 [补充协议](PROTOCOL.md)。","",
      "## 主检验：固定 GAST-Mean vs Naive Semantic KRR","",
      "先在同一被试内平均三个种子的混淆矩阵，按原数据集内类别等权、十任务等权的 BAcc 口径计算差异。整被试配对符号置换，10 万次，双侧；10,000 次分层配对被试 bootstrap 95% CI。OpenBMI MI/SSVEP 共享被试统一置换与抽样；130 个被试×任务记录形成 118 个已知簇（独立性假设见下）。Holm 校正横跨三底座主检验。","",
      "| 底座 | 增益 pp [95% CI] | p（双侧） | Holm p | SEED 同序依赖敏感性 Holm p |","|---|---:|---:|---:|---:|"
    ]
    for r in primary:
        lines.append(f"| {TRACKS[r['backbone']]} | {effect(r)} | {fmtp(r['p'])} | {fmtp(r['p_primary_holm'])} | {fmtp(r['sensitivity_p_primary_holm'])} |")
    lines+=["","![主检验森林图](analysis/primary_forest.png)","","## 逐数据集：被试内平均三个种子后配对","",
      "| 底座 | 数据集 | n | 平均被试增益 pp [95% CI] | p | Holm p |","|---|---|---:|---:|---:|---:|"]
    for r in local:
        lines.append(f"| {TRACKS[r['backbone']]} | {TASKS[r['dataset']]} | {r['n_subjects']} | {effect(r)} | {fmtp(r['p'])} | {fmtp(r['p_holm'])} |")
    lines+=["","![逐数据集森林图](analysis/dataset_forest.png)","",
      "逐数据集的效果量以被试等权；与锁定表的 pooled trial BAcc 并非完全相同。ADHD 单人只有一个诊断类别，因此该行是被试内 window 正确率，并非每位被试的二类 BAcc；按类别分层抽样。n=2/4 的任务检验分辨率很低。","",
      "## 五类曲线与终点的探索性对照","",
      "固定 GAST-Mean vs Naive；AUC 使用归一化梯形积分，Retention/Plasticity/FWT/BWT 按预定义可用阶段等权平均。探索性 Holm 按每一指标、三底座和全部单模型合并对比校正（不含不同信息或部署约束的参照）。","",
      "| 底座 | 指标 | 增益 pp [95% CI] | p | 探索性 Holm p |","|---|---|---:|---:|---:|"]
    for tr in TRACKS:
        for m,name in METRICS.items():
            r=next(r for r in macro if r["backbone"]==tr and r["metric"]==m and r["method"]=="gast_mean" and r["baseline"]=="naive")
            lines.append(f"| {TRACKS[tr]} | {name} | {effect(r)} | {fmtp(r['p'])} | {fmtp(r['p_exploratory_holm'])} |")
    lines+=["","## 其他锁定 GAST 变体（探索性终点）","",
      "| 底座 | 方法 | vs Naive 增益 pp [95% CI] | p | 探索性 Holm p |","|---|---|---:|---:|---:|"]
    for tr in TRACKS:
        for method in ("gast_tsv","gast_cov"):
            r=next(r for r in macro if r["backbone"]==tr and r["metric"]=="ten" and r["method"]==method and r["baseline"]=="naive")
            lines.append(f"| {TRACKS[tr]} | {method} | {effect(r)} | {fmtp(r['p'])} | {fmtp(r['p_exploratory_holm'])} |")
    lines+=["","## 完整数据与边界","",
       f"- 30 个补充推理分片；原混淆矩阵不匹配数：{mismatch['mismatch_count']}。详见 [parity.json](analysis/parity.json)。",
       "- [全部宏观配对检验 CSV](analysis/macro_contrasts.csv)；[逐任务配对检验 CSV](analysis/subject_task_contrasts.csv)。",
       "- [被试映射](subject_map.json) 已按已封存 cohort IDs、原 MAT 尺寸／时间戳、完整标签序列复核。未使用原始 EEG 输出数据作为统计样本。",
       "- OpenBMI 跨范式被试重叠已明确建模；SEED 各数据集被试编号不能证明身份相同或不同，额外报告相同顺序编号共同置换／抽样的相关性敏感性场景（88 簇，未经身份确认）。",
       "- SEED 的已划分记录来自相同被试的不同试次，不能表述为跨未见被试泛化。重复窗口和种子不作为独立样本。所有 p 值为已锁定记录的事后补充检验；不能用于事后选参或当作独立确认性验证。",
       "- n 很小的任务，bootstrap 百分位 CI 尽管可计算也不能替代更大独立队列。原论文报告的训练种子 SD 与此被试 CI 分别衡量不同来源的不确定性。",""
    ]
    (HERE/"README.md").write_text("\n".join(lines)+"\n")
    plot_primary(primary);plot_tasks(local)

if __name__=="__main__":main()
