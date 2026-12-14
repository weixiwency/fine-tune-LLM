"""Render the eight-page course report from the independently verified evidence."""
from pathlib import Path
import argparse
import json
import re
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont

parser = argparse.ArgumentParser()
parser.add_argument("--regular", default="C:/Windows/Fonts/msyh.ttc")
parser.add_argument("--bold", default="C:/Windows/Fonts/msyhbd.ttc")
parser.add_argument("--output", default="reports/hyw/stage3-v1/Project2.pdf")
args = parser.parse_args()
for face,path in [("R",args.regular),("B",args.bold)]:
    fm.registerFont(TTFont(face,path))
folder = Path("reports/hyw/stage3-v1")
e = json.loads((folder/"evidence.json").read_text(encoding="utf8"))
W,H = A4
L, R = 44, W-44
A = R-L
ink, teal, blue, muted, light, rust = "#152E44","#007668","#234D75","#486075","#EEF4F6","#AB4C20"
pdf = canvas.Canvas(args.output,pagesize=A4,invariant=1)
pdf.setTitle("大语言模型微调与应用分析 | Qwen2.5-0.5B 的工具调用与拒绝判断")
pdf.setAuthor("lwx / lqr / hyw")
def text(x,y,s,size=10,face="R",color=ink,align="left"):
    pdf.setFillColor(HexColor(color))
    pdf.setFont(face,size)
    fn={"left":pdf.drawString,"right":pdf.drawRightString,"center":pdf.drawCentredString}[align]
    fn(x,H-y,str(s))
def box(x,y,w,h,col):
    pdf.setFillColor(HexColor(col))
    pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
def wrap(s,w,sz,face="R"):
    line=""
    for token in re.findall(r"[A-Za-z0-9_.%/+<>=-]+|.",s):
        if fm.stringWidth(line+token,face,sz)>w-7 and line and token not in "，。）、：；”】？！":
            yield line.rstrip()
            line=""
        line=(line+token).lstrip()
    if line:
        yield line
def para(s,size=10.45,gap=9,col=ink):
    global y
    for line in wrap(s,A,size):
        text(L,y+size,line,size,color=col)
        y+=size*(1.76 if num < 8 else 1.68)
    y+=gap+(3 if num < 8 else 0)
def sub(s):
    global y
    y+=6
    text(L,y+12,s,12.6,"B",teal)
    y+=26
def note(title,s):
    global y
    lines=list(wrap(s,A-28,10.1))
    h=34+16*len(lines)
    box(L,y,A,h,"#E9F5F1")
    box(L,y,3,h,teal)
    text(L+13,y+17,title,10.8,"B",teal)
    for i,l in enumerate(lines):
        text(L+13,y+34+16*i,l,10.1)
    y+=h+11
def table(rows,weights,mark=(),sz=9.6,height=23):
    global y
    widths=[v*A/sum(weights) for v in weights]
    for j,row in enumerate(rows):
        assert len(row)==len(widths)
        shade=ink if j==0 else "#DCF0E9" if j in mark else light if j%2 else "#FAFBFC"
        face="B" if not j or j in mark else "R"
        box(L,y,A,height-.65,shade)
        x=L
        for i,(s,w) in enumerate(zip(row,widths)):
            s=str(s)
            if fm.stringWidth(s,face,sz)>w-6:
                raise ValueError((num,s,w,fm.stringWidth(s,face,sz)))
            text(x+8 if not i else x+w/2,y+height*.5+sz*.36,s,sz,face,
                 "#FFFFFF" if not j else teal if j in mark else ink,"left" if not i else "center")
            x+=w
        y+=height
    y+=10
def start(n,tag,title,deck):
    global y,num
    num=n
    box(L,34,18,3,teal)
    text(L+26,39,"自然语言处理    /    课程实验  02",9,"B",blue)
    text(R,39,tag,9.2,"B",teal,"right")
    box(L,52,A,.8,"#C6D5DE")
    text(L,87,title,21,"B")
    y=101
    para(deck,11,13,muted)
def finish(source):
    print("Page",num,"body ends",round(y))
    assert y < 775, (num,y)
    text(L,781,source,8.2,"R",muted)
    box(L,793,A,.7,"#C6D5DE")
    text(L,809,"Qwen2.5-0.5B    /    工具调用与拒绝判断",8.5,"R",muted)
    text(R,809,f"{num:02d}    /    08",9,"B",teal,"right")
    pdf.showPage()
def bars(title,rows):
    global y
    text(L,y+11,title,10.3,"B",muted)
    y+=21
    for name,val,col in rows:
        text(L,y+11,name,10,"B",ink)
        box(L+105,y+2,A-169,10,"#E5ECF0")
        box(L+105,y+2,(A-169)*val/100,10,col)
        text(R,y+11,f"{val:.2f}%",10.6,"B",col,"right")
        y+=26
    y+=6
cats=["simple","multiple","parallel","parallel_multiple","irrelevance"]
labels=["单工具","多工具选择","同工具并行","多工具并行","无需调用"]
def scores(split,names):
    part=e[split]
    rows=[]
    for label,cat in zip(labels+["合计"],cats+["all"]):
        vals=[part[n][cat] for n in names]
        rows.append([label,vals[0]["n"]]+[f"{v['correct']}  ({100*v['correct']/v['n']:.2f}%)" for v in vals])
    return rows

start(1,"01    研究问题与主要发现","大语言模型微调与应用分析",
      "Qwen2.5-0.5B 在什么情况下会调用工具，又在什么情况下能判断没有合适的工具？")
text(L,y+11,"实验小组    lwx   /   lqr   /   hyw",10,"B",blue)
text(R,y+11,"单轮工具调用   ·   三阶段主实验",9.5,"R",muted,"right")
y+=30
para("给定请求和候选工具，模型要输出完整的 JSON 调用数组。模型必须选对工具、填对参数，并保留重复调用的次数。若没有任何工具适用，唯一正确的决策是返回空数组 []。本实验只评预测结果，不执行工具。")
sub("主要结果")
bars("冻结后的最终测试集  ·  750 题整题准确率",[(n,100*e["test"][k]["all"]["correct"]/750,c) for n,k,c in
    [("原始基座","base",muted),("首次微调","stage2",blue),("负样本增强","stage3",teal)]])
note("第三阶段多答对 102 题，其中 84 题来自无需调用类",
     "相较首次微调，最终测试准确率提高 13.60 个百分点。需要工具的其余 600 题合计多对 18 题，但单工具类少对 4 题。")
sub("三阶段分别回答什么问题")
para("第一阶段直接评测原始 Base，检查它能否按指定格式表达调用。第二阶段用课程提供的 2,000 条样本做监督微调，区分格式改善和调用决策改善。第三阶段根据诊断错误补充 400 条无适用工具的样本，从同一原始基座重新训练。")
para("为判断收益是否只来自增加数据，另训练同源正例消融组。两组使用相同的 2,400 个样本位置和相同的训练配置。在 500 题诊断集上，负样本组比消融组多答对 61 题，主要改善了对不适用工具的判断。")
sub("证据范围")
para("诊断集用于发现问题、比较学习率和检验数据假设。最终测试集只评冻结后的三版主模型。下文分别报告两个划分的分母，并区分同一模型跨阶段变化与同一训练预算下的数据对照。")
para("本文将同一工具重复使用称为同工具并行，将多个候选工具下的复合调用称为多工具并行。评测以整题为单位，缺少一次调用或填错一个必要参数都会使整题失分。",10,7,muted)
finish("来源  /  课程作业说明 [1]、三版主模型的 dev 与 test 汇总。加分实验单列于第 3、5、6 页。")

start(2,"02    数据与评价方法","从训练样本到整题判分",
      "训练端监督模型输出什么，评测端就检查什么。统一输入、生成起点和评分边界，才能逐题比较变化。")
sub("数据划分和质量检查")
table([["文件用途","样本数","唯一完整样本","唯一请求","多次调用","空数组"],
       ["初始训练集","2,000","1,998","1,996","1,034",0],["验证集",200,200,200,101,0],
       ["扩展池","57,758","57,404","56,037","30,403",0]],[1.5,1,1.5,1.1,1.1,1])
para("课程训练材料来自 xLAM 数据 [3]。逐行核对源 ID、消息角色、工具名和参数结构。初始集有 2 条完全重复记录，10 条含重名候选，按要求全部保留。扩展池与初始集有 89 个归一化请求重合，新增样本剔除重复。验证集只用于选点。")
para("课程评测材料为 BFCL 单轮子集 [4]。诊断集 500 题，最终测试集 750 题。Quick100 只用于调试。训练侧与两个评测划分未发现归一化请求完全相同的情况，诊断与测试间有 1 个请求文本重合。精确去重无法排除语义近似。")
sub("统一推理协议")
para("固定 Qwen/Qwen2.5-0.5B 预训练基座 [2]，版本 060db6499f32。使用课程 system 提示和 user 模板，工具按紧凑 JSON 序列化，原请求不改写。使用 ChatML 包装，从 assistant 标记后的换行开始生成。仅解码新增 token，保留完整原文。")
para("BF16，贪心解码，batch 16，种子 42。输入上限 8,192，新生成上限 512，左填充 ID 151643，EOS 为 151643 或 151645。达到上限时如首数组已完整，仍按同一规则判分。")
sub("评分规则")
para("跳过开头空白后必须直接出现完整 JSON 数组。首数组后的文本不另扣分，前置解释、代码围栏、损坏的 JSON 或非法调用结构均计格式错并保留在分母。每项要求字符串 name 和对象 arguments，参数候选列表表示可接受值。")
para("名称默认精确匹配，短名只在唯一对应时按题登记。例如 simple_363 的 find_closest 对应 restaurant_search.find_closest。数字 1 与 1.0 等价，布尔、数字和字符串互不替代。仅非必填项且参考允许空串时可省略。多调用可换序，但必须一一匹配且保留重复次数。")
finish("来源  /  reports/hyw/data-audit、configs/protocol.json、evaluation/scoring.py 及真实 simple_363 回归判例。")

start(3,"03    监督微调与加分实验 ①","固定基座上的四次 LoRA 训练",
      "两次主实验和两次对照均从同一 Base 独立初始化适配器。第三阶段没有接着首次微调的权重继续训练。")
sub("优化目标与控制条件")
para("在 24 层注意力的 q_proj 和 v_proj 上加入 LoRA [5]，秩 8，缩放参数 α = 16，dropout 为 0。可训练参数 540,672，总参数 494,573,440，占 0.1093%。基座使用 BF16，注意力采用 SDPA。")
para("仅对目标调用数组和末尾 <|im_end|> 计算自回归交叉熵。系统、用户、助手前缀和右填充位置标签为 -100。每个有效批次按监督 token 总数归一化。AdamW 固定学习率，权重衰减 0，梯度范数上限 1。种子 42，微批量 4，累积 2 次，有效批量 8，训练 1 轮。")
para("每 125 步及轮末在独立验证集计算按 token 加权的负对数似然（NLL），取最低值，平局选早。四次均选中轮末。重载后开关适配器验证 logits 变化，确认权重生效。")
sub("四次训练的实际开销")
rows=[["运行","选点步","训练损失","验证 NLL","用时 / 秒","显存 / GiB"]]
for name,k in [("首次微调","stage2"),("学习率减半","stage2-half"),("负样本主组","stage3"),("正例消融组","stage3-ablation")]:
    d=e["training"][k]
    rows.append([name,d["best_step"],f'{d["train_loss"]:.5f}',f'{d["best_validation_loss"]:.5f}',f'{d["elapsed_s"]:.2f}',f'{d["peak_cuda_allocated_mib"]/1024:.2f}'])
table(rows,[1.4,1,1.2,1.2,1.15,1.25],(3,))
para("单卡 RTX 3090。计时包括训练、验证和保存，不含编码、加载或重载检查。显存为 PyTorch 已分配峰值。单次耗时不用于判断配置的速度优劣。",9.6,8,muted)
sub("学习率对照  /  同一批 2,000 条训练数据")
table([["学习率","单工具","多选一","并行","混合并行","无需调用","合计"],
       ["0.0002",121,57,39,16,0,"233/500"],["0.0001",124,58,36,16,0,"234/500"]],
       [1.15,1,1,.9,1.2,1.2,1.25])
para("两版除学习率外配置和样本顺序相同。减半后 20 题改对、19 题退化，净增 1 题。格式错误从 42 降至 26，但两版都未答对任何无需调用题。单种子下，0.20 个百分点的差距不足以支持稳定优势，保留预先指定的 0.0002。")
finish("来源  /  reports/lqr 下四次训练的 config、history、summary、reload 与学习率对照记录。表中分项为答对题数。")

start(4,"04    主实验与加分实验 ③","格式修复后，还有多少题真正答对？",
      "在相同的 500 个诊断题 ID 上，先看整题准确率，再把每题归为格式错误、格式合法但调用错误、整题正确三种互斥状态。")
table([["诊断题型","题数","原始 Base","首次微调","第三阶段"]]+scores("dev",["base-v1","stage2","stage3"]),
      [1.25,.65,1.5,1.55,1.55],(6,))
sub("两轮变化的逐题去向")
table([["起点状态","原题数","变为格式错","合法但调用错","整题正确"],
       ["Base  ·  格式错",379,29,165,185],["Base  ·  调用错",87,9,55,23],["Base  ·  正确",34,4,5,25],
       ["首次  ·  格式错",42,13,9,20],["首次  ·  调用错",225,7,146,72],["首次  ·  正确",233,1,21,211]],
       [1.7,.9,1.2,1.45,1.15],(1,4),height=21)
para("前三行的终点为首次微调，后三行为第三阶段。每行三种终点之和等于该行原题数。",9.6,8,muted)
para("Base 有 379 道格式错误，其中 370 道没以数组开头。首次微调使 350 道格式错变为合法输出，其中 185 道完全答对、165 道调用仍错。另有 23 道合法调用错误转为正确。共改对 208 题、退化 9 题，25 题始终正确，258 题仍错。")
para("首次微调后，100 道无需调用题仍为零分。90 道生成合法非空数组，另 10 道格式错。初始集的 530 条单候选样本全都要求调用。模型缺少工具不适用时如何回答的示范，这一观察直接引出下一页的数据实验。")
note("第三阶段的净收益为 92 道改对，减去 22 道退化",
     "29 道旧格式错变合法，其中 20 道答对、9 道调用仍错。另有 72 道旧调用错转为正确。211 题持续正确、175 题持续错误。净增 70 题中，66 题来自无需调用类。")
finish("来源  /  reports/lwx-stage3-v1/analysis 下两份主实验迁移矩阵，按题号复算。百分比按各类分母独立取整。")

start(5,"05    数据构造与加分实验 ②","同一批请求，改变工具是否适用",
      "在训练前登记假设：若加入无适用工具时返回 [] 的样本，主组应比同源正例组答对更多无需调用题，并减少合法误调用。两项都满足才支持该方向。")
sub("如何构造 200 对、400 条样本")
para("从 57,758 条扩展池样本筛选。保留仅一次调用、含 1 至 3 个不同候选、参数名与工具定义一致、请求长 24 至 180 个字符的样本。请求与每个候选的名称加描述须分别只匹配同一领域。排除与初始集和验证集重复的请求，再去重，余 1,590 条。")
para("以种子 42 和源行号的 SHA256 排序。候选个数相同的不同领域间，优先匹配请求长度最接近者，最多相差 24 个字符。排除工具同名和预设易混领域组合。按单、双、三候选分别取 150、35、15 对，覆盖 14 个领域。")
note("第 2,001 和 2,002 行  /  扩展池第 31,396 和 15,514 行",
     "原配对是用榜单工具查专辑、用翻译工具翻译短句。主组只交换请求，保留各自行的工具定义，两行答案都改为 []。消融组保持原配对和原调用标签。")
para("两版均原样保留 2,000 条初始记录，分别追加这 400 条。清单记录两侧源 ID、行号、操作及序列长度。全量核验配对、对话模板和监督边界，另按固定间隔抽查 24 行及首对另一方向。词典筛选无法保证语义零误差。")
sub("训练量与监督量的差别")
table([["指标","首次微调","负样本主组","同源正例组"],
       ["样本 / 空调用","2,000 / 0","2,400 / 400","2,400 / 0"],
       ["输入 token","757,773","862,721","862,721"],["监督 token（含 EOS）","83,010","83,810","93,833"],
       ["总 token","840,783","946,531","956,554"],["长度中位数 / P95","392 / 739","360 / 713","362 / 713"],
       ["优化步数",250,300,300]],[1.8,1.25,1.25,1.25],(3,),height=21)
para("最大序列长度均为 2,013，训练上限 4,096，未截断。负例占 16.67% 的样本，但 [] 和 EOS 共 2 个 token，新增监督仅 800 个，占全轮 0.95%。消融组新增监督 10,823 个。不能将样本占比直接解释为梯度贡献率。")
para("初始集仅训练 250 步，新增样本后两组均训练 300 步。因而阶段间变化包含额外训练步数的影响，检验负样本假设应优先看两组同预算对照。",10,5,muted)
finish("来源  /  Issue #3 事前登记 [6]、data/hyw-v1 逐行清单、reports/hyw/stage2-v1/statistics.json。")

start(6,"06    加分实验 ②    /    配对消融","负样本提高了拒绝准确性，也带来误拒",
      "两组使用相同的基座、训练配置、样本位置顺序、候选工具和请求总集合。主组用跨领域错配负例替换了消融组的同源正例。")
table([["诊断指标","首次微调","正例消融","负样本主组","主组减消融"],
       ["无需调用正确 /100",0,0,66,"+66"],["合法误调用 /100",90,91,34,"-57"],
       ["无需调用格式错 /100",10,9,0,"-9"],["单工具正确 /160",121,124,121,"-3"],
       ["多工具选择正确 /80",57,56,55,"-1"],["同工具并行正确 /80",39,44,43,"-1"],
       ["多工具并行正确 /80",16,18,18,"0"],["其他四类正确 /400",233,242,237,"-5"],
       ["其他四类误拒 /400",0,0,2,"+2"],["其他四类格式错 /400",32,20,21,"+1"],
       ["全部正确 /500",233,242,303,"+61"]],[2.2,1.1,1.1,1.25,1.35],(1,2,11),height=21)
sub("66 道新答对的题来自哪里？")
para("按同一 ID 回查消融组，47 题原先误用了题中工具，10 题至少生成一个候选外名称，9 题原先无法解析。三组均转为合法空数组，正好是 66 题。剩余 34 道错题中 33 道仍误用候选，1 道仍生成候选外名称。两项预定方向均成立。")
para("例如 irrelevance_0 要求计算三角形面积，却只给出 BMI 工具。消融组凭空生成面积工具，主组正确返回 []。irrelevance_107 询问花园物种构成，主组也能拒绝看似相关的土壤成分工具。")
sub("其余四类损失了什么？")
para("消融组到主组共 84 道改对、23 道退化。扣去无需调用类后，另四类有 18 道改对、23 道退化，净少 5 题。23 道退化中，17 道错在参数，3 道错在调用次数，2 道 JSON 损坏，1 道由正确转为误拒。")
note("总分提高 12.20 个百分点，代价应与收益一起报告",
     "主组 303/500，消融组 242/500。其余四类从 60.50% 降到 59.25%。两道误拒占 400 道应调用题的 0.50%，只有一道直接导致丢分。")
finish("来源  /  reports/hyw/stage3-v1/evidence.json 的 matched、false_refusals 和 hypothesis。差值单位为题。")

start(7,"07    加分实验 ③    /    错误归因","分清误拒、误调用和并行退化",
      "从原始工具定义、候选答案与生成数组逐项回查。比较前后是否答对，再判断错误类型如何变化，避免把错误类型变化都算成新增退化。")
sub("两道误拒都出现在多工具选择题")
para("multiple_153 询问《里斯本条约》的签署日期。三个候选中有 get_event_date，必填字段只有 event。首次微调和正例消融都正确传入条约名，负样本主组返回 []。这是一次原本答对、后来拒绝作答的真实退化。")
para("multiple_119 要按年龄和职业筛选数据库记录。四个候选中有 database.query。首次微调和消融组都选对工具，却把 conditions 应接收的对象数组写成嵌套对象。主组返回 []，错误从参数结构转为误拒，总分不变。")
sub("为什么仍有 34 道不该调用的题发出了调用？")
para("irrelevance_25 问水的冰点，模型把物质与气压填进沸点工具。irrelevance_178 要找英超助攻最多的球员，模型却选择进球榜。参数看起来合理，目标属性仍不相同。唯一出现候选外名称的 irrelevance_30 则生成了不存在的 nucleated_cell。")
para("部分参考答案存在解释空间。例如 irrelevance_7 的请求是求曲线下面积，所给工具能算定积分，模型也给出了积分上下界，但参考为空数组。仍按原答案计错。这说明即使评分器判错，工具在真实场景下也可能有用。")
sub("并行任务的主要障碍是漏调用和参数错误")
table([["第三阶段诊断集","正确","少调","多调","参数错","工具错","格式错"],
       ["同工具并行 /80",43,10,2,14,0,11],["多工具并行 /80",18,24,4,20,6,8],
       ["合计 /160",61,34,6,34,6,19]],[1.9,.85,.85,.85,1,1,1],(3,),height=21)
para("两类合计从首次微调的 55 题升至 61 题，但正例消融答对 62 题。parallel_183 的三次调用在两版都恢复，无法将它归功于负样本。parallel_139 仍漏填两位员工的 data_field。parallel_20 则从两次正确调用退化为掺入 required 片段的非法 JSON。")
para("主组 197 道错误可互斥分为格式错 21、参数错 93、次数错 76 和工具名错 7。36 道调用决策错属于次数错，不能重复相加。479 道首数组合法的输出全部还有续写，停止控制仍待改进。",9.8,5,muted)
para("从首次微调到主组的 22 道退化中，18 道为参数错误，2 道为普通次数错误，1 道为误拒，另 1 道为格式错误。即使只看退化题，参数保真也比误拒更常造成失分。",10,5)
finish("来源  /  results 各模型 dev/records.jsonl 与 evidence.json。全部案例均取自诊断集，未据测试集另选改动。")

start(8,"08    最终测试与结论","冻结后的测试准确率为 57.73%",
      "完成开发阶段后，只将原始基座、首次微调和负样本主模型纳入一次统一测试。两项额外对照仅用于诊断集。")
table([["测试题型","题数","原始 Base","首次微调","第三阶段"]]+scores("test",["base","stage2","stage3"]),
      [1.25,.65,1.5,1.55,1.55],(6,),height=21)
para("第三阶段较首次微调净增 102 题。无需调用题中 84 题正确、64 题合法误调用、2 题格式错。其余四类合计由 331/600 增至 349/600，误拒 1 题。两类并行分别多对 8 题和 12 题。测试集未运行消融组，不能用这一差值单独估计负样本效应。")
para("先在 f155824 冻结模型、提示和评分协议。暂停后原进程退出，核验并保留 Base 750 条与首次微调前 384 条，按原批次边界补齐余下 366 条，再完成第三阶段。复核原锁、记录前缀及全部 2,250 条评分，未根据测试结果调参。",9.8,7,muted)
sub("结论与局限")
para("首次微调主要修复了输出格式，错配样本让模型更常在工具不适用时返回 []。本次同源消融支持预定方向。两组监督量相差 10,023 个 token，且正例被替换，无法分离语义、目标长度和训练信号的影响。验证集没有空调用，消融组虽有更低的验证 NLL，却没有答对无需调用题。仅运行一个种子，不能断言跨种子稳定。")
sub("分工、环境与 AI 使用")
para("lwx 负责统一评分、推理、迁移表和冻结测试。lqr 负责四次训练、选点、显存与学习率对照。hyw 负责数据审计、假设登记、配对构造、独立复核及报告整合。使用 Codex 辅助脚本、统计、样本抽查与文字整理。负例按规则生成，未调用外部生成 API，成绩均取自实际模型输出。",9.85,6)
para("训练使用 RTX 3090、Python 3.12.16、CUDA 12.8，评测使用 RTX 4090、Python 3.13.11、CUDA 13.0。PyTorch 2.11.0，Transformers 4.57.3，PEFT 0.18.0，Accelerate 1.12.0，tokenizers 0.22.2。",9.5,5,muted)
sub("参考资料与复现入口")
refs=[
    ("[1]  课程发放包《大语言模型微调与应用分析》，第 1–6 页。",""),
    ("[2]  Qwen Team. Qwen2.5-0.5B, revision 060db6499f32.  Hugging Face.","https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987"),
    ("[3]  Salesforce. xLAM Function Calling 60k / APIGen.  Hugging Face.","https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k"),
    ("[4]  Berkeley Function Calling Leaderboard.  Gorilla / BFCL.","https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard"),
    ("[5]  Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.","https://arxiv.org/abs/2106.09685"),
    ("[6]  小组实验仓库 fine-tune-LLM，Issue #3 事前假设、PR #7–9 及根目录 SUBMISSION.md。","https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7689779369")]
for line,url in refs:
    text(L,y+9,line,8.7,"R",blue if url else ink)
    if url:
        pdf.linkURL(url,(L,H-y-12,L+fm.stringWidth(line,"R",8.7),H-y+1),relative=0,thickness=0)
    y+=13
finish("来源  /  configs/final-v1/frozen.json、results/final-v1/test_summary.json。蓝色参考条目可点击。")
pdf.save()
