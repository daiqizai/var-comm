"""Eight-page Chinese research note. All graphics are native vector objects."""
import os,csv
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
D=Path(os.environ.get('LIULU_PFS','.'))/'analysis/csi_joint_repair_20261215/fonts'
here=Path(__file__).resolve().parent
for name,w,key in [('R',430,'CN_FONT'),('B',680,'CN_BOLD')]:
    pdfmetrics.registerFont(TTFont(name,os.environ.get(key,str(D/f'z{w}.ttf'))))
W,H=A4
ink='#142f46';gray='#486275';teal='#006b62';blue='#225a91';rust='#a14820';line='#cedde4';pale='#e9f5f2';mist='#eef4f8';blush='#fbefe7';white='#ffffff'
c=canvas.Canvas(str(here/'研究简报.pdf'),pagesize=A4,invariant=1,pageCompression=1)
c.setTitle('八字节里的判决与复核')
c.setAuthor('语义通信研究 · 接收端记忆')
def label(x,y,txt,size=11,bold=False,color=ink,align='left',limit=None):
    font='B' if bold else 'R'
    width=pdfmetrics.stringWidth(txt,font,size)
    if limit is not None:assert width<=limit+0.2,(txt,width,limit)
    start=x if align=='left' else (x-width/2 if align=='center' else x-width)
    assert start>11 and start+width<W-11,(start,y,width,txt)
    c.setFillColor(HexColor(color));c.setFont(font,size)
    c.drawString(start,H-y,txt)
def rect(x,y,w,h,color,round=0):
    c.setFillColor(HexColor(color));c.roundRect(x,H-y-h,w,h,round,fill=1,stroke=0)
def bar(x,y,a,b,color=line,size=.7):
    c.setStrokeColor(HexColor(color));c.setLineWidth(size);c.line(x,H-y,a,H-b)
def section(y,number,title):
    label(38,y,number,11,True,teal);label(65,y,title,14,True)
def top(n,title,sub):
    rect(0,0,W,5,teal)
    label(38,36,'语义通信  /  单片交付与接收端记忆',10,True,teal)
    label(W-38,36,'故事二     ·     2026.12.27',9.3,True,gray,'right')
    label(38,82,title,23.8,True)
    label(39,112,sub,11.6,False,gray,limit=518)
    bar(38,790,W-38,790)
    label(38,812,'语义通信研究简报     /     第 84 至 97 轮',8.6,False,gray)
    label(W-38,812,f'{n}    /    8',9.2,True,teal,'right')
def para(y,lines,size=10.9,space=18):
    for i,s in enumerate(lines):label(38,y+space*i,s,size,False,ink,limit=519)
def link(x,y,text,target):
    label(x,y,text,8.5,False,blue)
    c.linkURL(target,(x,H-y-2,x+pdfmetrics.stringWidth(text,'R',8.5),H-y+9),relative=0,thickness=0)
def table(y,widths,titles,rows,h=24,hi=-1):
    assert abs(sum(widths)-519)<.1
    for i,row in enumerate([titles]+rows):
        ypos=y+i*h
        if i==0 or i==hi:rect(38,ypos,519,h,mist if i==0 else pale)
        x=38
        for j,(w,s) in enumerate(zip(widths,row)):
            label(x+(w-8 if j>0 else 8),ypos+h*.68,str(s),9.6 if not i else 10.2,i in (0,hi),
                    teal if i==hi else ink,'right' if j else 'left',w-13)
            x+=w
        bar(38,ypos+h,557,ypos+h)
def box(y,a,b,co=teal,bg=pale):
    rect(38,y,519,67,bg,7)
    label(51,y+24,a,11.8,True,co,limit=493)
    label(51,y+48,b,10.4,False,ink,limit=493)
def kpi(x,v,s,co=teal):
    label(x,177,v,24,True,co)
    label(x,201,s,10.4,False,gray,limit=162)
from data import *
def note(y,txt):
    label(38,y,txt,9.5,False,gray,limit=519)
def interval_bar(x0,x1,y,a,b,mid,scale,lo,co):
    pos=lambda x:x0+(x-lo)/scale*(x1-x0)
    bar(pos(a),y,pos(b),y,co,1.5)
    for x in [pos(a),pos(b)]:bar(x,y-4,x,y+4,co,1.0)
    c.setFillColor(HexColor(co));c.circle(pos(mid),H-y,3.35,stroke=0,fill=1)
def dot(x,y,col,r=3):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,stroke=0,fill=1)
def curve(pts,col):
    for p,q in zip(pts,pts[1:]):bar(*p,*q,col,2)
    for p in pts:dot(*p,col)
def legend(x,y,s,col):
    bar(x,y-3,x+19,y-3,col,1.8);dot(x+9.5,y-3,col,2.6);label(x+24,y,s,9.3,True,col)
def pct_interval(a,key=''):
    return pct(a[key+'rel'])+'   ['+fmt(100*float(a[key+'lo']),2)+', '+fmt(100*float(a[key+'hi']),2)+']'
def gapstr(s):
    a=quota(s)
    return fmt(a['gap'])+'   ['+fmt(a['lo'])+', '+fmt(a['hi'])+']'
def act(x,y,t,s):
    label(x,y,t,13.5,True,teal);label(x,y+21,s,10.6,False,ink,limit=517)
top(1,'八字节里的判决与复核','同一片消息要能恢复旧字段、复现发送方判决，还要尽量留下一秒前的特征，供日后复核。')
rect(38,138,519,93,teal,7)
label(54,165,'研究主线     /     记录缺失时，接收方还可以给出几种判断？',13.1,True,white)
label(54,192,'如果同一组旧字段有时能留档，缺档时只能给一个默认判断，何时会吃亏？',11.3,False,white)
label(54,212,'只规定最低留档量时，额外特征至少要有五种取值才有可能。这一门槛可以达到。',11.3,False,white)
section(268,'01','相同首发留档量，能多复现多少次判决')
table(290,[126,95,103,195],['数据集','额外记录','联合码错配','少错配次数与 95% 区间'],
   [[s,fmt(cut(s)['z']),fmt(cut(s)['miss']),gapstr(s)] for s in names],28)
para(398,['单位均为每千个总问题。对照可以在 42 种逐行切换码之间混合，交付量至少与联合码相等。',
          '这里衡量的是能否复现发送端的判断。与专用判决位相比，真实动作多判对的次数仍很少。'],10.6)
section(457,'02','留下的记录，对一个新问题有帮助吗')
table(478,[126,111,99,183],['数据集','最终额外记录','有测量值','复核误差降幅与 95% 区间'],
  [[s,fmt(cut(s,'final')['z'],4),fmt(cut(s,'final')['scored'],4),pct_interval(cut(s,'final'),'ridge_')] for s in names],28)
para(584,['第四次尝试后，仅在普通副本仍缺失、额外记录可解、且有胸部实测值的事件上比较。',
          '用手臂和脚踝数据估计胸部运动强度。两组都已知原判决，只有一组能读取留档特征。'],10.6)
box(644,'如果接收方可以等四次，额外记录就很少了。','约 99% 的早期额外记录随后被普通片补齐。表中的降幅仅适用于仍有独有记录的样本。',rust,blush)
note(742,'下页给出最小分离例。第 3 至 4 页说明发包与重传。第 5 至 6 页检验复核，第 7 至 8 页给出上界。')
note(763,'实验使用两套穿戴传感器数据和独立链路回放。区间按参与者配对重抽，均为探索性结果。')
c.showPage()
top(2,'为什么恰好是五种取值？','先把问题缩到两种旧消息、五种特征值和四个可用码字。每个格子是一种输入，数字是概率权重。')
section(153,'01','一个能复算的例子')
for j,x in enumerate([155,236,317,398,479]):
    label(x+36,186,'Z = '+str(j),10,True,gray,'center')
    for i,v in enumerate([8,[20,5,5,5,5][j]]):
        y=198+i*57;co=(mist if not i else (pale if j==0 else (mist if j<3 else blush)))
        rect(x,y,72,48,co,4)
        label(x+36,y+20,str(v),14,True,teal if i and j==0 else ink,'center')
        label(x+36,y+37,'动作 '+str(int(i>0 and j in [1,2])),9.1,False,gray,'center')
for i,s in enumerate(['旧消息甲','旧消息乙']):
    label(39,226+i*57,s,11.6,True)
for x,w,s,col in [(155,72,'留档',teal),(236,153,'缺档时给动作 1',blue),(398,153,'缺档时给动作 0',rust)]:
    bar(x,312,x+w,312,col,1.4);label(x+w/2,330,s,9.5,True,col,'center')
para(358,['权重和为 80。甲只用一个码字。乙用三个码字，精确保留权重为 20 的那一格，另两个码字',
          '分别给出动作 1 和动作 0。于是留档 25%，所有动作都能复现。逐行切换只允许一个缺档动作。'],10.4)
section(418,'02','两种方案都能自己挑选记录，允许超额交付')
x0=79;x1=536;y0=600;y1=465
X=lambda z:x0+(x1-x0)*z/35
Y=lambda a:y0-(y0-y1)*(a-86)/14
for v in (88,92,96,100):
    y=Y(v);bar(x0,y,x1,y);label(x0-8,y+3,str(v)+'%',9,False,gray,'right')
for v in [0,12.5,25,31.25,35]:
    x=X(v);label(x,618,str(v)+'%',9,False,gray,'center')
bar(X(25),y1,X(25),y0,gray)
curve([(X(u),Y(a)) for u,a in [(0,100),(12.5,100),(31.25,93.75),(35,87.5)]],rust)
curve([(X(u),Y(a)) for u,a in [(0,100),(25,100),(31.25,93.75),(35,87.5)]],teal)
dot(X(25),Y(100*23/24),rust,3.8)
legend(349,440,'联合编码',teal);legend(449,440,'逐行切换',rust)
label(42,443,'最优判决一致率',9.5,False,gray)
label(X(25)-9,Y(100*23/24)+14,'23/24 = 95.83%',10,True,rust,'right')
label(303,640,'最低留档概率',9.4,False,gray,'center')
box(655,'若只有四种取值，联合码的优势总能被追平。','一格已留档，最多还剩三格。分给两种缺档动作，必有一格单独占码，可直接改成留档。')
note(749,'一般地，允许 K 种缺档动作，严格优势至少需要 2K+3 种取值及 K+1 个额外码字，两者能同时达到。')
note(768,'本页是构造分布的精确最优解。固定留档身份时不能随意改格，英文稿第 5 节另给公式。')
c.showPage()
top(3,'一片消息里怎样安排两种服务','假定接收端知道当前片的位置，缓存也已对齐。旧应用仍需完整恢复原有字段。')
section(151,'01','64 位原长回复')
x=38
for w,s,col in [(87,'标志与回显',gray),(345,'旧字段 X 或可逆序号  ·  48 位',teal),(87,'残差 R0',blue)]:
    rect(x,173,w-2,39,col,3);label(x+(w-2)/2,198,s,10.9,True,white,'center',w-6);x+=w
label(39,234,'标志为 1，原样传 X。标志为 0，按下图解释 48 位序号。回显和 R0 保持不变。',10.3,False,gray)
rect(38,250,388,34,pale,4);rect(428,250,129,34,blush,4)
label(232,272,'前 3/4   ·   同时恢复 X 和一秒前的特征 Z',10.7,True,teal,'center')
label(492,272,'余下   ·   X 和动作',10.1,True,rust,'center')
para(313,['旧字段 X 包含四秒前、两秒前和当前的三个 16 位特征。缓存里已有六秒前的特征。',
          '有 Z 时能重算发送端判决 D。缺档时，可用剩余序号告诉接收方应选哪个候选动作。',
          '同一行指固定旧字段和共享上下文。若这行能留任何一份记录，对照在缺档时只给一个动作。'],10.5,18)
section(387,'02','两边都只用训练组的数据分配可用序号')
para(414,['每个备选动作各自学习旧字段的可逆排序，把余量分成 256 块，按需要该动作的开发样本数',
          '和接收机会加权，用动态规划分配。两边先固定完全相同的留档，再放宽到只需达到相同数量。'],10.5,18)
table(452,[207,156,156],['每千问的首发判决错配次数','MHEALTH','PAMAP2'],
  [[s]+[fmt(float(a)) for a in v] for s,v in [
    ('逐行切换，固定相同记录',[cut(n)['switch_miss'] for n in names]),
    ('联合码，固定相同记录',[cut(n)['miss'] for n in names]),
    ('只传动作，额外记录为零',[opts(n)[0]['miss'] for n in names])]],25,2)
section(593,'03','两个会改变结论的对照')
para(622,['不要求留档时，动作专用方案的错配更少。若只关心真实标签，联合码相对专用二选一位',
          '每千问分别多判对 0.012 和 0.013 次。两组区间分别为 [−0.011, 0.037] 和 [−0.024, 0.042]。',
          '再允许事后记住每个测试旧字段的最优答案，固定声明下的经验必错数约为 0 和 0.00048。',
          '旧字段很少重复，实测对照的差距不能用来证明所有逐行切换码都会输。'],10.55,19)
note(735,'每次请求 1 字节，回复两片各 8 字节。这里的一片是当前片。另一片照常携带 Z 和其余残差。')
note(756,'发包与解包已在软件中检查。缓存失配、片位识别、两端推理一致性和硬件运行开销仍待实测。')
c.showPage()
top(4,'首发和最终的独有记录数相差近百倍','固定片位策略、缓存和试验起点，只改变截止时刻。普通副本一到，额外记录就不再计数。')
section(153,'01','每千问仍有多少份独有记录')
legend(373,152,'MHEALTH',teal);legend(474,152,'PAMAP2',blue)
for i,(k,a) in enumerate(zip(stages,['首发后','第二次后','第三次后','第四次后'])):
    y=195+59*i
    label(39,y+13,a,10.8,i in (0,3))
    bar(124,y-7,124,y+29,gray)
    for j,(s,co) in enumerate(zip(names,[teal,blue])):
        v=float(cut(s,k)['z']);end=124+7.32*v
        rect(124,y-3+j*17,end-124,10,co,1)
        label(end+8,y+6+j*17,fmt(v,4 if i==3 else 3),9.9,True,co)
note(427,'条形共用线性刻度。首发和第四次额外记录的交集，分别只有每千问 0.4467 和 0.4709 份。')
section(467,'02','首发与最终的关系可以逐项核对')
table(485,[220,149,150],['每千问','MHEALTH','PAMAP2'],
   [[a]+[fmt(cut(s,k)['z'],4) for s in names] for k,a in [('early_only','首发已有，后来普通副本补齐'),
     ('both','首发已有，最终仍独有'),('late_only','首发没有，后来才获得独有记录'),('final','第四次仍独有，等于中间两行之和')]],24.5,4)
para(635,['先前单独为第四次优化片位，得到 0.5378 和 0.5669。该数字对应另一种部署，不能接在',
          '首发之后当作同一批包的结果。固定策略后，判决复现优势也降至每千问 0.0150 和 0.0134。'],10.6,18)
box(690,'这里衡量的是接收机会。尝试序号不能换算成节省的毫秒。','10 次共享链路试验、2,615 个重叠起点。每次重传均计费，没有实测延迟、功耗或取消重传。',rust,blush)
c.showPage()
top(5,'换一个传感器，记录还有用吗？','传输只用手臂和脚踝。胸部数据不参与发包、动作训练和留档选择，只用于事后复核。')
section(155,'01','收益最大的时点正好对应留档特征')
label(39,184,'相对均方误差降幅',9.9,True,gray)
legend(365,184,'MHEALTH',teal);legend(467,184,'PAMAP2',blue)
X=lambda x:86+(2000+x)*.218
Y=lambda a:394-13.2*a
for i in (0,3,6,9,12):
    bar(77,Y(i),534,Y(i));label(68,Y(i)+3,str(i)+'%',9.3,False,gray,'right')
for s,col in zip(names,[teal,blue]):
    r=timing(s);points=[(X(float(t['offset'])),Y(float(t['rel'])*100)) for t in r]
    curve(points,col)
    x,y=points[3];label(x,y-13,pct(r[3]['rel']),10.5,True,col,'center')
for t in timing(names[0]):
    v=int(t['offset']);label(X(v),414,('%g'%(v/1000)).replace('-','−'),9.8,v==-1000,teal if v==-1000 else gray,'center')
label(295,438,'测量窗口结束时间相对提问的秒数',9.5,False,gray,'center')
note(465,'仅为时间定位检验。七个窗口均可评分，沿用单独优化第四次片位的试验。点间连线仅帮助阅读。')
para(494,['两组都已知发送端判决。岭回归估计 400 毫秒内胸部加速度模长的标准差 S，目标取 log(1+S)。',
          '七个窗口都有效时，PAMAP2 的样本从 98,247 减至 89,962，因此峰值 9.19% 与主表的 8.69% 不同。'],10.1,18)
section(555,'02','双方都先猜出缺失特征，实收值能否再改善估计')
table(574,[155,182,182],['同来源，跨人检验','岭回归降幅与区间','树模型降幅与区间'],
      [[s,pct_interval(result(s)),pct_interval(result(s,'local','trees'))] for s in names],26)
para(682,['两组都拿到由旧字段和判决估计出的历史特征。再加入真实特征，岭回归在 19 人中逐人改善。',
          '仅统计有独有记录且胸部数据可用的事件。原主检验按所有问题算，每千问累计减少的对数',
          '平方误差分别为 0.003738 和 0.003009。以上是传感器量的估计，不能解释为健康结论。'],10.5,18)
note(761,'同一批窗口另给双方真实动作标注或未知类别，留档时点仍有 11.08% 和 11.07% 的相对降幅。')
c.showPage()
top(6,'换来源后，树模型出现反例','只迁移事后复核模型。动作编码器仍在各自来源上训练，图中未用目标来源的胸部测量校准。')
section(155,'01','新记录降低了多少误差')
label(40,186,'训练到测试的方向',9.5,True,gray);label(517,186,'相对变化及区间',9.5,True,gray,'right')
start=187;end=388;left=-32;span=52
for tick in [-30,-20,-10,0,10,20]:
    x=start+(tick-left)/span*(end-start)
    bar(x,203,x,356,gray if tick==0 else line,1 if tick==0 else .6)
    label(x,375,(str(tick)+'%').replace('-','−'),8,False,gray,'center')
for i,(s,r,txt) in enumerate([('PAMAP2','ridge','M 至 P  ·  岭回归'),('PAMAP2','trees','M 至 P  ·  树模型'),('MHEALTH','ridge','P 至 M  ·  岭回归'),('MHEALTH','trees','P 至 M  ·  树模型')]):
    a=sh(s,r);v,mn,mx=[100*float(a[x]) for x in ['rel','lo','hi']];co=teal if v>0 else rust;y=220+40*i
    label(40,y+4,txt,10.6,True,co)
    interval_bar(start,end,y,mn,mx,v,span,left,co)
    label(556,y+4,fmt(v,2)+'%  ['+fmt(mn,2)+', '+fmt(mx,2)+']',9.6,True,co,'right',157)
note(402,'M 表示 MHEALTH，P 表示 PAMAP2。负号表示误差升高。区间重抽测试人员一万次，不重新拟合。')
section(444,'02','校准和更强对照改变了结果的解释')
para(473,['从 P 到 M，树模型的均方误差由 0.07279 增至 0.08372。主要变化来自残差波动增大。',
          '只改偏移量仍变差 17.28%。用目标域训练组的实测值做仿射校正，再把两套预测加权，',
          '相对单个森林模型的降幅变为 16.68%。这一步额外使用了目标域测量和第二个模型。'],10.65,18)
table(530,[242,139,138],['都允许两个模型和校准','M 至 P','P 至 M'],
   [['用实收值替代估计值的降幅']+[pct(blend(s)['rel']) for s in names[::-1]],
    ['按人重抽 95% 区间']+['['+pct(blend(s)['lo'])+', '+pct(blend(s)['hi'])+']' for s in names[::-1]]],24.5)
para(633,['两组区间都覆盖零。另一方面，双方都有预测值且不校准时，反向树模型再加实收值仍变差',
          '9.31%。同一来源内跨人复核的结果较一致，跨来源迁移则依赖所选模型。'],10.45,18)
bar(38,678,557,678);label(38,703,'来源与方法',10.2,True,teal)
for x,y,s,url in [(38,728,'UCI  ·  MHEALTH','https://archive.ics.uci.edu/dataset/319/mhealth%2Bdataset'),
 (190,728,'UCI  ·  PAMAP2','https://archive.ics.uci.edu/dataset/231/pamap2%2Bphysical%2Bactivity%2Bmonitoring'),
 (352,728,'TSCH  ·  无线事务','https://doi.org/10.5281/zenodo.24248281'),
 (38,751,'IEEE JSAC 2025  ·  多目标压缩','https://ieeexplore.ieee.org/abstract/document/10960410'),
 (240,751,'IEEE JSAC 2025  ·  分类后压缩','https://ieeexplore.ieee.org/abstract/document/10960320/')]:link(x,y,s,url)
c.showPage()
top(7,'五种取值时，最坏能差多少？','固定两种等概率旧消息、五种特征值和四个码字。改变输入分布、动作与最低留档量，找最大差距。')
section(151,'01','逐行切换相对联合码，最多损失多少判决一致率')
table(173,[238,126,155],['条件','例中的最低留档率','差距，百分点'],[
 ['第 2 页二动作例，允许随机选码','25.000%','4.16667'],
 ['二动作最坏分布，允许随机选码','26.330%','4.20204'],
 ['三动作最坏分布，允许随机选码','16.667%','5.55556'],
 ['三动作最坏分布，固定单一码表','10.000%','10.00000']],28,3)
note(336,'随机选码指双方在看到输入前共同选定整张码表。每张表都必须放得下。各行达到上界的条件不同。')
section(380,'02','三种动作的最坏分布只需六份权重')
para(411,['甲行五个值等可能，动作恒定。乙行用下图的权重，合计六份。重值单独对应动作 0，',
          '另外四个值两两一组，对应动作 1 和 2。乙行用三个码字就能留下重值并区分另两种动作。'],10.65)
for j,(v,a,col,bg) in enumerate([(2,0,teal,pale),(1,1,blue,mist),(1,1,blue,mist),(1,2,rust,blush),(1,2,rust,blush)]):
    x=38+105*j
    rect(x,456,99,62,bg,4);label(x+49,481,'权重 '+str(v),12.8,True,col,'center');label(x+49,502,'动作 '+str(a),10.6,False,ink,'center')
para(549,['联合码在全部输入中交付 1/6，判决全对。逐行切换可以用三分之一的时间只传动作，其余',
          '时间声明重值和一个轻值，另一个轻值可能判错。最优错配是 2/3 乘 1/12，等于 1/18。',
          '只有两种动作时，重值必然和某组轻值共享动作。可先留下另一整对，还能保持判决全对。',
          '这个更强的零损失方案，把二动作最大差距压到了约 4.202 个百分点。'],10.55,19)
box(653,'原来的 4.167 个百分点仍是该例的精确结果。','第 2 页固定一个二动作分布。本页取不同分布上的最大值，并给出了达到它们的例子。')
note(750,'实测特征是 16 位，共 65,536 种取值。本页的数值上界仅针对最小字母表，不能外推至穿戴数据。')
c.showPage()
top(8,'上界从哪里来，论文应当讲什么','在最小字母表中，删去能改成留档的单例后，只剩一种真正会被缺档动作数限制的结构。')
section(150,'01','一个声明，多对缺档输入')
para(180,['设缺档限 K 种动作，特征值恰有 2K+3 种。若仍有冲突，必然是一个声明和 K+1 对缺档输入。',
          '把该行的概率归一化，原声明占 p。最轻的缺档输入占 e，同一对的另一个输入占 w。'],10.6,18)
for i,(s,t,co,bg) in enumerate([('选择一   ·   全部改成缺档','保留每个原判决，不再留档。',teal,pale),('选择二   ·   多声明一个输入','留下 p 和 w，最多新增 e 的错配。',blue,mist)]):
    x=38+i*265
    rect(x,225,254,67,bg,5)
    label(x+12,250,s,11.7,True,co,limit=230);label(x+12,273,t,10,False,ink,limit=230)
para(323,['以 p/(p+w) 的概率采用第二种，交付量和原来相同。若 p 为零，直接采用第一种即可。',
          '令 n = 2K+2。由于 w 至少和 e 一样大，且 n 个缺档输入的总概率为 1−p，能得到以下上界。'],10.45,18)
rect(38,362,519,46,ink,5)
label(297,391,'该行新增错配率   ≤   p e / (p+w)   ≤   1 / (1+√n)²',13.2,True,white,'center')
para(437,['每个冲突行至少比旧消息多占 K+1 个码字。按预算能容纳的最大行数，从高到低加总这些行',
          '的概率，再乘上式右端。若动作总数只有 K+1 种，右端的 n 可换为 n+2。详证见英文稿 3A。'],10.45,18)
section(500,'02','最值得写入摘要的贡献')
para(531,['相近文献已有多目标压缩、分类后压缩的性能损失，以及部分恢复的研究。本文可以直接说明',
          '旧字段逐例恢复时，缺档动作数何时成为限制，并给出首次出现差距时的精确最坏损失。',
          '这项限制有具体接口含义。一个空值只让接收端给出一种默认判断。如果还保留其他可读标志，',
          '就要把这些标志能区分的动作和占用的码字都计入。'],10.45,18)
box(620,'需要另行验证的系统问题','在真实设备上，最先到的一片是否赶上了判决，独有记录在普通片补齐前有没有被使用？',rust,blush)
link(38,719,'IEEE TCOM 2025  ·  隐源和可见源重建','https://doi.org/10.1109/TCOMM.2024.3507636')
link(275,719,'IEEE TIT 2026  ·  可变包错误数下的恢复','https://doi.org/10.1109/TIT.2026.3708323')
note(750,'复现包附文献短评、英文证明和独立核查程序。理论没有给出真实数据的最低错配率或真实标签增益。')
c.showPage()
c.save()
