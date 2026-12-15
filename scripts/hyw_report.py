"""Rebuild the eight-page course paper from the frozen experiment archive.
Run at repository root. No inference, external service or network access.
"""
import argparse, json, re
from pathlib import Path
from collections import Counter
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ap=argparse.ArgumentParser()
ap.add_argument('--output',type=Path,required=True)
for name,f in [('regular','simsun.ttc'),('bold','msyhbd.ttc'),('roman','times.ttf'),('romanbold','timesbd.ttf')]:
    ap.add_argument('--'+name, default='C:/Windows/Fonts/'+f)
a=ap.parse_args()
for key,font in [('S',a.regular),('B',a.bold),('T',a.roman),('D',a.romanbold)]:
    fm.registerFont(TTFont(key,font))
e=json.loads(Path("reports/hyw/stage3-v1/evidence.json").read_text(encoding='utf-8'))
names=['base-v1','stage2','stage2-half','stage3-ablation','stage3']
def read(model):
    with open('results/'+model+'/dev/records.jsonl',encoding='utf8') as f:
        return {r['id']:r for r in map(json.loads,f)}
data={s:read(s) for s in names}
def status(r):
    return 0 if 'format' in r['error_tags'] else 2 if r['correct'] else 1
def trans(s,t):
    return Counter((status(r),status(data[t][key])) for key,r in data[s].items())
def by_length(model,typ,lo,hi):
    rows=[r for r in data[model].values() if r['category']==typ and lo<=len(r['answer']['calls'])<=hi]
    return (sum(r['correct'] for r in rows),len(rows),sum(r['parsed'] is not None and len(r['parsed'])<len(r['answer']['calls']) for r in rows))
assert by_length('stage3','parallel_multiple',3,5)==(5,54,22) and by_length('stage3-ablation','parallel_multiple',3,5)==(4,54,23)
assert [e['test'][k]['all']['correct'] for k in ('base','stage2','stage3')]==[38,331,433]
assert (e['learning_rate']['improved'],e['learning_rate']['regressed'])==(20,19)
assert e['hypothesis']['overall_correct_delta']==61
if a.output.exists():
    raise FileExistsError('Choose an unused PDF path')
a.output.parent.mkdir(parents=True,exist_ok=True)
W,H=A4
L=58; R=W-L; A=R-L
ink='#171C23'; navy='#183958'; muted='#3E4D5B'; grey='#86929D'
c=canvas.Canvas(str(a.output),pagesize=A4,invariant=1)
c.setCreator('ReportLab 4.4.9')
c.setAuthor('罗唯溪、吕琦融、黄意雯')
c.setTitle('大语言模型微调与应用分析 | Qwen2.5-0.5B 的工具调用与负样本增强')
c.setSubject('自然语言处理课程实验报告')
def runs(s,b=False):
    for p in re.findall(r'[\x20-\x7eα×–−≥]+|[^\x20-\x7eα×–−≥]+',str(s)):
        yield p, ('D' if b else 'T') if ord(p[0])<128 or p[0] in 'α×–−≥' else ('B' if b else 'S')
def width(s,z,b=False):
    return sum(fm.stringWidth(q,f,z) for q,f in runs(s,b))
def txt(x,t,s,z=11,b=False,color=ink,align='l'):
    x-=width(s,z,b)*{'c':.5,'r':1,'l':0}[align]
    c.setFillColor(HexColor(color))
    for q,f in runs(s,b):
        c.setFont(f,z);c.drawString(x,H-t,q);x+=fm.stringWidth(q,f,z)
def line(t,w=.5,color=ink,x=L,end=R):
    c.setLineWidth(w);c.setStrokeColor(HexColor(color));c.line(x,H-t,end,H-t)
def wrap(s,z,first):
    words=re.findall(r"[a-zA-Z0-9_α]+(?:[.×_/-][a-zA-Z0-9_]+)*%?|.",s)
    rows=[]; current=''
    for token in words:
        if width(current+token,z)+ (first if not rows else 0)>A+.01 and current:
            hold=''
            if token in '、，。！：？）】》”％,.%]':
                m=re.search(r'[a-zA-Z0-9_]+(?:[.×_/-][a-zA-Z0-9_]+)*%?$|.$',current.rstrip())
                hold=m[0];current=current.rstrip()[:-len(hold)]
            elif current[-1] in '“（《【[':
                hold=current[-1];current=current[:-1]
            rows.append(current.rstrip());current=hold
        current+=token if current or token!=' ' else ''
    if current: rows.append(current.rstrip())
    return rows
def page(n,title):
    global y,pg
    pg=n; y=68
    c.bookmarkPage('p%d'%n)
    c.addOutlineEntry(title,'p%d'%n)
    txt(L,39,'自然语言处理课程实验报告',9,False,muted)
    txt(R,39,'大语言模型微调与应用分析' if n>1 else '实验二',9,False,muted,'r')
    line(47,.65,navy)
    txt(W/2,H-31,'—  %s  —'%n,10,False,muted,'c')
    if n!=1:
        txt(L,y+14,title,16,True,navy);y+=31
def end():
    print('page',pg,'bottom',round(y,1))
    c.showPage()
def gap(h):
    global y
    y+=h
def h(s):
    global y
    txt(L,y+18,s,12.4,True,navy);y+=28
def p(s,z=11.4,lead=19,after=6,indent=True,color=ink):
    global y
    first=2*z if indent else 0
    rows=wrap(s,z,first)
    for i,r in enumerate(rows):
        x=L+(first if i==0 else 0)
        extra=R-x-width(r,z)
        pieces=re.findall(r'[\x20-\x7Eα×–−≥]+|.',r)
        if i<len(rows)-1 and 0<extra<30 and len(pieces)>10:
            for u in pieces:
                txt(x,y+z+1,u,z,False,color)
                x+=width(u,z)+extra/(len(pieces)-1)
        else: txt(x,y+z+1,r,z,False,color)
        y+=lead
    y+=after
def note(s):
    p(s,9.65,15.4,5,False,muted)
def table(title,rows,weights,rh=21,z=10.6,bottom=(),align=None,target=None):
    global y
    if title:
        txt(W/2,y+12,title,10.7,True,ink,'c');y+=21
    line(y,.95)
    for i,row in enumerate(rows):
        b=i==0 or i in bottom
        x=L
        for j,(word,weight) in enumerate(zip(row,weights)):
            w=A*weight/sum(weights)
            a=align[j] if align else ('l' if j==0 else 'c')
            if width(word,z,b)>w-5:print('wide',pg,word,round(width(word,z,b)-w+5))
            txt(x+{'c':w/2,'l':4,'r':w-4}[a],y+rh*.5+z*.34,word,z,b,navy if target and i and j in (0,2) else ink,a)
            x+=w
        if target and i:
            c.linkRect('', 'p%d'%target[i-1],(L,H-y-rh,R,H-y),relative=0,thickness=0)
        y+=rh
        if not i or i+1 in bottom:line(y,.48)
    line(y,.9); y+=9
cats=['simple','multiple','parallel','parallel_multiple','irrelevance','all']
labels=['单工具','多工具选择','同工具并行','多工具并行','无需调用','合计']
def scores(split):
    rows=[['题型','题数','原始基座','首次微调','负样本增强']]
    for lab,cat in zip(labels,cats):
        vals=[e[split][k][cat] for k in ('base' if split=='test' else 'base-v1','stage2','stage3')]
        rows.append([lab,vals[0]['n']]+['%d  (%.2f%%)'%(v['correct'],100*v['correct']/v['n']) for v in vals])
    return rows

page(1,'大语言模型微调与应用分析')
txt(W/2,y+24,'大语言模型微调与应用分析',22,True,ink,'c')
txt(W/2,y+55,'Qwen2.5-0.5B 的工具调用与负样本增强',15,True,navy,'c')
txt(W/2,y+87,'罗唯溪　　　吕琦融　　　黄意雯',13,False,ink,'c')
gap(120)
txt(L,y+12,'摘　要',11.4,True,ink)
p('　　　　给模型一个请求和一组工具，如果没有合适的工具，它能否放弃调用？用课程提供的 2,000 条样本微调后，模型在诊断集上的整题准确率从 6.80% 提高到 46.60%，但 100 道无需调用题仍全部答错。检查训练数据发现，每条答案都要求调用工具。我们从扩展池构造了 400 条以空数组为答案的样本，并用同一批原始正例作对照。在相同训练步数下，负样本组多答对 66 道无需调用题，在应调用题上少答对 5 道。最终测试准确率由首次微调的 44.13% 提高到 57.73%。模型仍会混淆语义接近的工具，在多工具并行题中也常漏掉部分调用。',11,18.3,9,False)
txt(L,y+11,'关键词',10.7,True)
txt(L+46,y+11,'工具调用　　监督微调　　LoRA　　负样本　　配对消融',10.7)
gap(28)
h('1　任务与研究问题')
p('诊断集中有两道相似的题，都要求计算底为 10、高为 5 的三角形面积。第一道提供面积计算工具，第二道只提供计算身体质量指数的工具。两道题算出的面积都是 25 平方单位，但第二道所给的工具无法完成计算。')
table('表 1　诊断集中两道三角形面积题的首个输出数组（简写）',[
['题号','候选工具用途','首次微调','负样本增强'],
['simple_0','三角形面积','调用面积工具，传入 10 和 5','调用面积工具，正确'],
['irrelevance_0','身体质量指数','自行编造面积工具','返回 []，正确']],[1.18,1.3,2.52,1.47],24,10.3)
p('本实验只评价模型提出的调用方案，不执行工具。我们先检查基座能否写出可解析的数组，再考察微调后能否选对工具、填全参数，最后检验增加空数组示例会不会使模型在有合适工具时也拒绝调用。')
h('选做拓展一览');gap(4)
table('',[['选做方向','本组完成的实验或分析','页码'],
['一　微调策略与超参数对照','固定初始集，比较两档学习率、显存和用时','第 5 页'],
['二　数据构造与消融实验','同源配对，比较 0 与 16.67% 的负样本比例','第 6 页'],
['三　推理与误差深度分析','逐题追踪误拒，按调用次数拆分并行错误','第 7 页']],[2.35,3.4,.67],26,10.2,align='llc',target=[5,6,7])
end()

page(2,'2　数据处理与评测方法')
h('2.1　数据划分与重复检查')
p('训练数据采用课程提供的 xLAM 子集 [1, 3]。逐条检查消息角色、工具定义和答案结构后，我们分别按完整样本和请求文本去重。统计请求时忽略大小写，合并多余空白。')
table('表 2　训练侧数据统计（单位为条）',[
['数据来源','总数','不同完整样本','不同请求','多次调用','空数组'],
['初始训练集','2,000','1,998','1,996','1,034',0],['验证集',200,200,200,101,0],
['扩展池','57,758','57,404','56,037','30,403',0]],[1.4,1,1.5,1.2,1.13,1],22)
p('初始集中有 2 条完全重复记录，另有 10 条存在候选工具重名。为保留课程指定的首次微调条件，2,000 条均按原样训练。扩展池与初始集有 89 个归一化请求重合，构造新增样本时剔除与初始集、验证集重合的请求。验证集只用于选择训练检查点。')
p('评测采用 BFCL 单轮题 [4]。诊断集 500 题用于分析错误和比较方案，含调试用的 100 题。测试集 750 题留到方案冻结后统一评测。训练侧与评测侧未发现完全重合的归一化请求，诊断集与测试集有 0 个请求文本相同。精确去重仍可能漏掉近义改写。')
h('2.2　模型输入与生成方式')
p('各阶段均使用 Qwen/Qwen2.5-0.5B 预训练基座 [2]，版本为 060db6499f32。沿用课程系统提示，把候选工具序列化为紧凑的 JSON，与原请求一起套入 ChatML 模板。从助手标记后的换行开始生成，只解码新增内容，保存原始输出。')
p('推理用 BF16 和贪心解码，批量为 16，种子为 42。输入上限为 8,192 个 token，左填充编号 151643。生成至多 512 个 token，遇 151643 或 151645 停止。')
h('2.3　整题准确率的计算')
p('跳过开头的空白后，输出必须以 JSON 数组开始。只读取首个完整数组，保留其后的续写。前置解释、代码围栏、残缺数组和非法调用结构均作格式错误，计入总题数。每次调用的 name 必须为字符串，arguments 必须为对象。')
p('工具名原则上精确匹配。仅在短名能唯一对应且已有登记时放行，如 simple_363 中的 find_closest。数字 1 与 1.0 等价，布尔值和字符串不可代替数字。可选参数也只有在参考允许空串时才可省略。多个调用可换序，但必须逐一匹配，重复次数也要相同。')
p('每题得分为 0 或 1。需要调用时，漏掉一次调用或填错一个必要参数都会失去整题分数。无需调用时，只有解析出空数组 [] 才得分。准确率等于答对题数除以该组全部题数。')
end()

page(3,'3　三阶段实验设计与训练设置')
h('3.1　从基座诊断到首次微调')
p('基座在诊断集上答对 34 题。379 道格式错误中有 370 道没有以数组开头。以表 1 的第二道题为例，基座直接写出一个含工具名和参数的对象。即使补上方括号，这个工具也不在候选中。为区分格式和内容，我们对同一道题在微调前后的得分逐一配对。')
m=trans('base-v1','stage2')
table('表 3　基座与首次微调的逐题对照（诊断集，单位为题）',
[['基座输出状态','首次格式错','首次格式合法但答错','首次答对','合计']]+
[[lab]+[m[i,j] for j in range(3)]+[sum(m[i,j] for j in range(3))] for i,lab in enumerate(['格式错','格式合法但答错','答对'])]+
[['合计',42,225,233,500]],[1.64,1.35,2.1,1.1,.8],20.6,10.3,(4,))
p('用初始集做监督微调后，原先格式错误的 379 题中，350 题能解析，其中 185 题答对，另有 165 题的调用仍然有误。再计入原先格式合法但答错、后来改对的 23 题，并扣除从对变错的 9 题，首次微调净增 199 题。')
h('3.2　第三阶段的数据假设')
p('首次微调在无需调用题上仍为 0/100。其中 10 题格式错误，70 题误用候选工具，20 题生成了候选以外的名称。初始集中有 530 条样本只给出一个候选工具，全部要求调用。模型一直看到“给出工具就要选用”的示范。')
p('据此，我们在第三阶段训练前提出假设 [6]，加入请求与工具不相符、答案为 [] 的样本后，与等量增加正例相比，无需调用题的正确数应增加，格式合法的误调用数应下降。同时检查应调用题的误拒数，判断模型是否只是更倾向于输出空数组。')
h('3.3　四次独立训练的共同设置')
p('首次微调、学习率对照、第三阶段主组和正例消融组都从原始基座分别训练。按 LoRA 方法 [5]，仅在 24 层注意力的 q_proj、v_proj 上加入低秩适配器，秩为 8，α 为 16，dropout 为 0。可训练参数共 540,672 个，占总参数 494,573,440 的 0.1093%。')
p('训练采用 BF16、SDPA 和 AdamW。主学习率固定为 0.0002，权重衰减为 0，梯度范数上限为 1。种子为 42，每批 4 条，累积 2 次梯度后更新，训练 1 轮。仅对答案数组和结束符计算交叉熵，提示、助手前缀和右侧填充的标签均置为 −100。')
p('每 125 步及轮末计算验证集上按监督 token 加权的负对数似然（NLL）。取最低值，平局取较早一步，四次均选中轮末。最长样本为 2,013 个 token，未超过 4,096 的训练上限。')
end()

page(4,'4　三阶段主实验结果')
h('4.1　诊断集上的变化')
table('表 4　诊断集各题型答对数及整题准确率',scores('dev'),[1.34,.61,1.35,1.42,1.43],19.7,10.6,(6,))
p('第三阶段比首次微调多答对 70 题。分开看，无需调用题多对 66 题，应调用题由 233/400 变为 237/400。按题号复查，原先答错的题有 92 道改对，原先答对的题有 22 道退化。其中 18 道错在参数，只有 1 道因误拒而丢分。')
p('同工具并行和多工具并行分别多对 4 题和 2 题。第三阶段也多训练了 50 步。为考察负样本对并行题的影响，第 6、7 页引入相同步数的正例组作为对照。')
h('4.2　冻结方案后的最终测试')
table('表 5　最终测试集各题型答对数及整题准确率',scores('test'),[1.34,.61,1.35,1.42,1.43],19.7,10.6,(6,))
p('第三阶段的测试准确率提高了 13.60 个百分点，净增 102 题。其中 84 题来自无需调用类，占净增题数的 82.35%。这一类剩余的 66 道错题中，64 道生成了格式合法的非空调用，2 道格式错误。模型仍会在四成以上的无适用工具场景中发出调用。')
p('需要工具的 600 题由 331 题答对增加到 349 题，准确率由 55.17% 提高到 58.17%，其中 1 题误拒。两类并行题分别多对 8 题和 12 题，多工具选择多对 2 题，单工具少对 4 题。用总准确率的增幅来概括每类工具调用能力，会高估实际改善。')
note('注　提交 f155824 冻结模型、提示与评分规则。中断后核验并保留基座 750 题、首次微调前 384 题，按批次边界续跑 366 题，再评第三阶段。测试集只评三版主模型，未用于调参。')
end()

page(5,'5　选做拓展一　微调策略与超参数对照')
h('5.1　学习率减半是否有助于模型学会拒绝调用')
p('首次微调后，无需调用题全部失分。一个可能的解释是更新幅度过大，模型过度模仿训练集中的非空调用。为考察这种解释，我们固定初始训练集、样本顺序、LoRA 秩、批量及训练轮数，只把学习率从 0.0002 降至 0.0001。两次训练各更新 250 步。')
rows=[['运行','学习率','步数','训练损失','验证 NLL','用时（秒）','峰值显存']]
for label,k in [('首次微调','stage2'),('减半对照','stage2-half'),('负样本组','stage3'),('正例消融组','stage3-ablation')]:
    d=e['training'][k]
    rows.append([label,'0.0001' if k=='stage2-half' else '0.0002',d['best_step'],f'{d["train_loss"]:.5f}',f'{d["best_validation_loss"]:.5f}',f'{d["elapsed_s"]:.2f}',f'{d["peak_cuda_allocated_mib"]/1024:.2f}'])
table('表 6　四次训练的选点与资源开销（仅前两行用于学习率对照）',rows,[1.33,1,.66,1.1,1.17,1.15,1.08],22,10.3)
note('注　峰值显存以 GiB 计，取 PyTorch 已分配峰值。用时包括训练、验证、保存，不含加载、编码和重载检查。后两行同为 300 步，用于第 6 页的数据消融。')
p('两档学习率的峰值显存同为 14.02 GiB。减半组多用 10.40 秒，只有一次计时，无法排除运行波动。第 125 步时，原学习率和减半组的验证 NLL 分别为 0.31109 和 0.32965，训练结束时仍是原学习率较低。')
h('5.2　为什么格式错误减少了 16 题，总成绩却只差 1 题')
table('表 7　同一诊断题在两档学习率下的得分变化（单位为题）',
[['原学习率下的状态','减半后格式错','减半后合法但错','减半后答对','合计']]+
[[lab]+[trans('stage2','stage2-half')[i,j] for j in range(3)]+[n] for i,(lab,n) in enumerate([('格式错',42),('格式合法但答错',225),('答对',233)])]+
[['合计',26,240,234,500]],[1.8,1.4,1.65,1.35,.78],22,10.4,(4,))
p('原有 42 道格式错题中，29 道变得可解析，其中仅 10 道答对。另有 13 道出现新的格式错误。两者相抵，格式错净减少 16 道，格式合法但答错的题却从 225 道增至 240 道。')
p('以整题得分为准，减半后共 20 题改对、19 题退化。分题型看，单工具和多工具选择分别多对 3 题和 1 题，同工具并行少对 3 题。多工具并行仍答对 16 题，两组都没能在 100 道无需调用题中答对任何一道。')
p('学习率减半使准确率从 46.60% 变为 46.80%。单次实验中这 1 题的差距不足以说明哪档更优。第三阶段沿用 0.0002，转而检验缺少空数组示例这一解释。')
end()

page(6,'6　选做拓展二　数据构造与消融实验')
h('6.1　怎样构造不适用的工具')
p('从扩展池选取只需一次调用、有 1 至 3 个名称互异的候选工具、请求长度为 24 至 180 个字符的样本。检查工具名及参数名是否符合定义，剔除重复请求和与初始集、验证集重合的请求。按领域词典检查请求、工具名和说明，保留领域归属明确且一致的 1,590 条。')
p('按种子 42 和源行号的 SHA-256 值确定顺序。在候选数相同、工具名不重合、领域不相近的记录间，优先配对长度最接近且相差不超过 24 个字符的请求。每个领域最多选 50 条，共选 200 对，覆盖 14 个领域。按每条含 1、2、3 个候选工具划分，分别为 150、35、15 对。')
p('以第 1 对为例，扩展池第 31,396 行用榜单工具查专辑，第 15,514 行用翻译工具译短句。正例组保留原配对和答案。负样本组交换两条请求，工具留在原行，两条答案都改成 []。逐行核对来源、配对、编码和监督位置，另从第 2,001 行起每隔 17 行抽查 1 条，共 24 条，并补查首对的另一条。抽查中未发现适用的候选工具，但词典筛选仍可能留下语义上可用的工具。')
h('6.2　相同样本数和训练步数下的比较')
table('表 8　两组均保留原有 2,000 条样本，另加同源的 400 条',[
['训练与评测指标','正例消融组','负样本组','后者减前者'],
['训练集负样本比例','0/2,400','400/2,400','+16.67 个百分点'],
['提示 token 数','862,721','862,721','0'],
['监督 token 数（含结束符）','93,833','83,810','−10,023'],
['无需调用题答对数（共 100 题）',0,66,'+66'],
['无需调用题合法误调用数',91,34,'−57'],
['应调用题答对数（共 400 题）',242,237,'−5'],
['应调用题误拒数',0,2,'+2'],
['诊断集整题准确率','48.40%','60.60%','+12.20 个百分点']],[2.85,1.2,1.22,1.65],20,10.35,(8,))
p('负样本组共多答对 61 题，两项事前判断均得到支持。新增答对的 66 道无需调用题中，正例组原先有 47 道误用候选工具、10 道编造工具名、9 道格式错误。前两项合计 57 道，表明主要收益来自减少不该提出的调用。')
p('代价集中在应调用题。由正例组换成负样本组，18 道改对、23 道退化，准确率从 60.50% 降到 59.25%。退化的 23 道中，17 道参数错、3 道次数错、2 道格式错，只有 1 道因误拒丢分。')
p('两组提示总长度相同，答案长度却不同。每条负例的 [] 和结束符只占 2 个 token，新增 800 个监督 token，仅占全轮的 0.95%。这次比较可以估计整套替换方案的效果，无法把负例语义与答案变短的影响分开。')
end()

page(7,'7　选做拓展三　推理与误差深度分析')
h('7.1　误拒与误调用各发生在什么情况下')
p('第三阶段在 400 道应调用题中有 2 道返回 []。在 multiple_153 中，用户询问《里斯本条约》的签署日期。候选 get_event_date 只需传入事件名。正例组正确填入条约名，负样本组却拒绝调用，丢掉了这一分。')
p('另一道 multiple_119 要按年龄和职业筛选数据库记录。正例组选对了 database.query，却把 conditions 需要的对象数组写成嵌套对象。负样本组改为返回 []。两次都得零分，错误从参数结构变成了误拒。')
p('反过来看，34 道仍然误调用的题中，33 道使用了候选工具。比如 irrelevance_25 问水的冰点，模型把水和气压填进了沸点工具。类似地，irrelevance_178 问助攻榜首，模型却去查进球榜。跨领域错配很少让模型练习这种主题相同、所求属性不同的判断。')
h('7.2　并行题的失分与调用次数')
table('表 9　第三阶段并行题的判分结果（每题只计一次）',[
['诊断题型','答对','漏调','多调','参数错','工具名错','格式错'],
['同工具并行（80 题）',43,10,2,14,0,11],['多工具并行（80 题）',18,24,4,20,6,8],
['合计（160 题）',61,34,6,34,6,19]],[2.15,.74,.74,.74,.91,1.06,.94],20,10.25,(3,))
def compare():
    global y
    for j,(label,color) in enumerate([('同工具并行',navy),('多工具并行','#8C5534')]):
        x=L+132+j*119
        c.setFillColor(HexColor(color));c.rect(x,H-y-10,15,7,fill=1,stroke=0)
        txt(x+21,y+10,label,9.6,False,ink)
    gap(21)
    x=L+114; q=A-133
    for n in (2,3):
        txt(L+3,y+18,'要求调用两次' if n==2 else '要求调用三次及以上',10.1)
        for j,(typ,color) in enumerate([('parallel',navy),('parallel_multiple','#8C5534')]):
            hit,total,miss=by_length('stage3',typ,n,n if n==2 else 5)
            w=q*hit/total
            t=y+17*j
            c.setFillColor(HexColor(color));c.rect(x,H-t-10,w,9,fill=1,stroke=0)
            txt(x+w+6,t+9,f'{hit}/{total}  ({100*hit/total:.1f}%)',10.1)
        gap(43)
    txt(W/2,y+7,'图 1　按参考答案的调用次数分组统计整题准确率（第三阶段诊断集）',10.15,True,ink,'c')
    gap(20)
compare()
p('要求调用两次时，两类题的准确率只差约 5 个百分点。要求三次及以上时，同工具并行答对 19/36，多工具并行仅答对 5/54，后者有 22 题漏调。这 54 题在正例组也只答对 4 题，漏调 23 题。两组题目内容也不同，不能把差距全部归因于调用次数。')
p('即使次数正确，参数也可能遗漏。parallel_139 中，模型为两名员工各发出一次查询，员工编号均正确，却两次都漏填了要查询的字段 data_field。两类并行题合计，首次微调答对 55 题，负样本组 61 题，正例组 62 题。没有证据表明负样本专门改善了并行调用。');note("标注边界　irrelevance_7 要求计算曲线下的面积。模型选择定积分工具并填入了正确的上下限 1 和 5，参考答案却是 []。此题仍按原标准计错。仅凭误调用标签，不能断言工具在数学上不适用。")
end()

page(8,'8　结论与局限')
p('首次微调后，诊断集的格式错误率从 75.80% 降至 8.40%。补入空数组示例后，模型在没有适用工具时更常作出正确判断。这一点既体现在同源对照中，也体现在最终测试的 84 道正确拒绝上。对于需要调用工具的请求，最常见的失误仍是填错或漏填参数。')
p('第三阶段诊断集的 197 道错题中，参数错 93 道、次数错 76 道、格式错 21 道、工具名错 7 道。次数错已包含 34 道误调用和 2 道误拒。下一步可把冰点与沸点这类相近概念配成对照，并保留相同工具确实适用的正例，同时观察误调用和误拒。')
p('验证集没有空数组样本。正例组的验证 NLL 更低，却没有答对任何无需调用题。只看这一指标容易忽略拒绝能力。实验仅使用一个随机种子，未比较其他负例比例。测试集也未运行消融组，因此 13.60 个百分点的测试增幅仅代表两阶段的整体差异。')
p('评分对续写较宽容。第三阶段诊断集有 479 题首数组合法，其后均有续写。82 题生成至长度上限，其中 40 题仍得分。若下游要求整段文本都是合法 JSON，本文的整题准确率不能直接当作接口可用率。')
h('成员分工与 AI 使用说明')
table('',[['成员','主要工作'],['罗唯溪','制定评分规则，完成模型推理、逐题对照及冻结后的统一测试。'],
['吕琦融','完成四次 LoRA 训练、检查点选择、权重验证和显存与用时记录。'],
['黄意雯','检查数据，提出假设，构造配对样本，复核消融结果与误差，整合报告。']],
[1,5.6],20.6,10.35,align='ll')
p('使用 OpenAI Codex 辅助编写和检查脚本、抽查样本、汇总逐题统计、撰写及排版报告。负样本按固定规则构造，未用外部模型生成答案。成绩取自训练日志和模型输出。',10.55,17,4)
h('实验环境与框架版本')
p('训练使用 RTX 3090、Python 3.12.16、CUDA 12.8，评测使用 RTX 4090、Python 3.13.11、CUDA 13.0。框架版本为 PyTorch 2.11.0、Transformers 4.57.3、PEFT 0.18.0、Accelerate 1.12.0 和 tokenizers 0.22.2。复现命令见随附代码包中的 SUBMISSION.md。',10.45,16.5,3)
h('参考文献')
refs=[
('课程实验讲义《大语言模型微调与应用分析》及配套数据说明，第 1–6 页。',''),
('Qwen Team. Qwen2.5-0.5B. Hugging Face, revision 060db6499f32.','https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987'),
('Salesforce. xLAM Function Calling 60k (APIGen). Hugging Face Datasets.','https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k'),
('Gorilla. Berkeley Function Calling Leaderboard (BFCL). Hugging Face Datasets.','https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard'),
('Hu E J, Shen Y, Wallis P, et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.','https://arxiv.org/abs/2106.09685'),
('本组实验记录，第三阶段数据调整假设与验收条件，项目仓库 Issue #3，训练前登记。','https://github.com/weixiwency/fine-tune-LLM/issues/3#issuecomment-7689779369')]
for n,(s,url) in enumerate(refs,1):
    txt(L,y+10,f'[{n}]',9.65,False,muted)
    txt(L+19,y+10,s,9.65,False,ink)
    assert width(s,9.65)<A-19
    if url:c.linkURL(url,(L+19,H-y-13,L+19+width(s,9.65),H-y+1),relative=0,thickness=0)
    gap(15.1)
end()
c.save()
