"""Build the Chinese research note using the supplied font directory and the verified rational calculator."""
from pathlib import Path
import sys,math
from fractions import Fraction as F
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'checks'))
from exact import calc,phi,show
from four_words import verify,loss
from quota_scale import profile
fonts=Path(sys.argv[1])
for name,filename in [('reg','z430.ttf'),('bold','z680.ttf')]:
    fm.registerFont(TTFont(name,str(fonts/filename)))
W,H=A4; L=43;R=W-L
ink='#152940';teal='#006B68';accent='#B44420';gray='#516678';line='#CFDADF';wash='#EDF6F5';paper='#FFFFFF'
pdf=Canvas(sys.argv[2],pagesize=A4,invariant=1,pageCompression=1)
pdf.setTitle('极低留档率下，缺档时只给一种判决会损失多少？')
pdf.setAuthor('研究工作稿 · 待独立复核')
def text(x,y,s,size=10.7,col=ink,b=False,align='left'):
    font='bold' if b else 'reg'
    w=fm.stringWidth(s,font,size)
    if align=='right':x-=w
    if align=='center':x-=w/2
    assert x>=10 and x+w<=W-10,(s,w,x)
    assert all(ord(g) in fm.getFont(font).face.charToGlyph for g in s if g!=' '),s
    pdf.setFont(font,size);pdf.setFillColor(HexColor(col));pdf.drawString(x,H-y,s)
def rule(x,y,x2,y2,col=line,width=.7):
    pdf.setStrokeColor(HexColor(col));pdf.setLineWidth(width);pdf.line(x,H-y,x2,H-y2)
def box(x,y,w,h,color):
    pdf.setFillColor(HexColor(color));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
def para(y,ss,size=10.7,step=18,x=L,col=ink):
    for k,s in enumerate(ss):
        width=fm.stringWidth(s,'reg',size)
        assert x+width<R+7,(s,width,R-x)
        text(x,y+k*step,s,size,col)
def title(i,sub,heading):
    text(L,39,'语义通信   /   有限规模分析',9,teal,True)
    text(R,39,sub,9,gray,False,'right');rule(L,51,R,51)
    text(L,91,heading,22.8,ink,True)
    rule(L,791,R,791)
    text(L,810,'研究工作稿     2026.12.28     ·     推导与复算均有 AI 辅助，待独立审阅',8.4,gray)
    text(R,810,'0%d    /    06'%i,9,teal,True,'right')
def h(y,s):text(L,y,s,14,ink,True)
def formula(y,s):text(L+14,y,s,11.6,teal,True)
def lead_page():
    title(1,'图 1   /   推论 22','只要求留档 5%，为何会多错 12.5 个百分点？')
    para(120,['主字段 A、B 各占一半，必须无误传回。接收端还要立即复现发送端的判决。辅助记录可以',
              '缺档，留档时必须完全正确。每本码书只有四个码字，双方可以预先随机选用一本。'])
    box(L,158,R-L,56,wash)
    text(L+12,180,'单一默认判决的规则',11,teal,True)
    text(L+12,200,'A、B 各占一行。某行能留档时，该行缺档只能给一种判决。整行不留档时可给多种判决。',10.4)
    h(248,'同一张信源表，三本码书')
    para(272,['每行有 20 种记录。A 行中，一条占 10% 的记录对应判决 0，判决 1 和 2 各占 45%。',
              '在 B 行，20 种记录等概率，判决全是 0。下表的留档率和错误率均按全部输入计算。'])
    joint,switch=verify(20,exhaustive=False)
    rows=[('联合码',teal,['A0','A1','A2','B0'],{0},joint,F(1)),
          ('低留档码',accent,['A1','A2','B0','B0'],{2},switch,F(1,2)),
          ('高留档码',accent,['A0','A1','A2','B0'],{0,1},switch,F(3,2))]
    assert [loss(front,20,r) for *_,front,r in rows]==[0,F(1,20),F(1,5)]
    assert loss(switch,20,F(1))-loss(joint,20,F(1))==F(1,8)
    for x,s in [(L+4,'码书'),(L+113,'四个码字分别传回的主字段和判决'),(R-119,'留档率'),(R-45,'错误率')]:
        text(x,320,s,9.6,gray)
    rule(L,330,R,330)
    for j,(label,color,words,declared,front,r) in enumerate(rows):
        y=354+33*j
        text(L+4,y,label,11,color,True)
        for i,word in enumerate(words):
            x=L+89+58*i
            box(x,y-16,50,22,ink if i in declared else wash)
            text(x+25,y-1,word,11.2,paper if i in declared else ink,True,'center')
        text(R-94,y,f'{float(100*r/20):g}%',10.8,ink,True,'right')
        text(R-17,y,f'{float(100*loss(front,20,r)):g}%',10.8,ink,True,'right')
    rule(L,435,R,435)
    text(L,454,'A1 表示主字段 A 和判决 1。深色码字还原一条记录，浅色码字表示缺档。',9.6,gray)
    h(492,'留档的记录很少，受影响的判决却很多')
    para(516,['联合码留住 A 行的特殊记录，用另两个码字区分两大组，判决全对。单一默认判决下，若在',
              'A 行留档，缺档时只能照顾一个大组。高留档码多留下一条占 5% 的记录，仍会错过 40% 的',
              'A 行输入。若改在 B 行留档，A 行只剩两个码字，低留档码只好放弃特殊记录的判决。'])
    box(L,576,R-L,53,wash)
    text(L+12,597,'低、高留档码各用一半。平均留档率为 5%，最低错误率为 (5% + 20%) / 2 = 12.5%。',10.7,teal,True)
    text(L+12,616,'论文第一节证明，换别的留档记录或混合更多码书也无法再降。取消留档要求，两者均能全对。',9.7)
    h(664,'这一个例子离最坏情况有多远？')
    para(689,['对每个 q ≥ 16 都有一张这样的表。最低留档率为 1/q 时，差距恰好是 1/8。两行模型对',
              '所有信源取最坏值，q = 17 时约为 12.8083 个百分点，随着 q 增大也趋于 12.5 个百分点。'])
    para(739,['在三个运动数据集上，无缓存报文回放的首次尝试中，相比为每人从六种对照中事后选出的最佳',
              '方案，联合码每千次查询少约 2.38 至 3.55 次判决不一致。活动识别准确率需另作比较。'],9.8,16,L,gray)
    pdf.showPage()
def parity_page():
    title(2,'定理 23   /   附录 M','从两行到三行，为何最坏损失反而下降？')
    para(120,['把主字段扩展到 m 个等概率的取值，每个取值对应一行。每本码书有 2m 个码字。固定最低',
              '留档率 u = 1/q，分别在每种规模下对所有信源取最坏值，记作 W。'])
    box(L,158,R-L,58,wash)
    text(L+12,180,'当记录种数 q 趋于无穷，偶数行的 W 趋于 1/8，奇数行的 W 趋于 (1 − 1/m²) / 8。',11,teal,True)
    text(L+12,201,'例如两行和四行的极限都是 12.5 个百分点，三行为 11.1111 个百分点，五行为 12 个百分点。',10.2)
    h(251,'记录为 16 位时，已经能看出差异')
    for x,s in [(L+4,'行数 m'),(L+95,'极限值'),(L+211,'q = 65,536 时的有限规模结果'),(R-69,'结果类型')]:
        text(x,280,s,9.6,gray)
    rule(L,291,R,291)
    q=65536
    for i,m in enumerate(range(2,7)):
        y=313+29*i
        result=calc(m,q,F(1,q))
        lo,hi=result['lower'],result['upper']
        col=accent if m%2 else teal
        text(L+7,y,str(m),11,col,True)
        text(L+96,y,str(profile(m,1)),11,col,True)
        if result['status']=='exact_algebraic':
            value=f"约 {100*float(lo):.6f}"
            status='代数精确值'
        else:
            assert result['status']=='bounds'
            value=f"{math.floor(lo*10**7)/10**5:.5f} 至 {math.ceil(hi*10**7)/10**5:.5f}"
            status='上下界'
        text(L+211,y,value,10.6,ink,True)
        text(R-69,y,status,9.8,gray)
        rule(L,y+9,R,y+9)
    text(L,460,'有限规模结果以百分点计，区间向外舍入。极限值以概率计。两行的代数精确值由定理 21 给出。',9.5,gray)
    h(500,'多用一个码字，就要有一行少用一个')
    para(525,['主字段必须无误传回，所以每行至少占一个码字。某行既留档，又用两种判决区分缺档输入，',
              '就至少要占三个码字。于是，必有另一行只能占一个。若把码字挪到后者，至少可以留住它',
              '最常见的一条记录。上界证明比较了挪与不挪的代价，而且允许每本码书采用不同的配对。'])
    para(596,['偶数行可以全部配对。奇数行多出的一行还能传递判决，但在配额 1/q 下无法再组成一对。',
              '只要 q ≥ 217，三行的上界就低于两行与四行的下界。这个门槛是充分条件。'])
    h(662,'配额继续提高时，三行可以合用')
    para(687,['令 k 为 m/2 的整数下取整，T = mqu。最坏损失的近似公式在 2k 和 3k 处分段。超过 3k 后，',
              '奇数行的构造把一对和余下的一行合为三行，让其中一行区分三种缺档判决。定理 23 给出',
              '各段误差界，适用于 q ≥ 16、u ≤ 1/4。它还没有给出所有有限规模参数下的精确最坏值。'],10.3,17)
    text(L,765,'可复算例子     python checks/exact.py 3 65536 1/65536',10.1,teal,True)
    pdf.showPage()
def chart():
    x1=81;x2=R-15;y1=259;y2=425
    def X(u):return x1+(x2-x1)*(u-.07)/.03
    def Y(p):return y2-(y2-y1)*(p-.08)/.04
    text(L,237,'最坏判决错误率增量（百分点）',9,gray)
    for x,col,s,dash in [(326,teal,'两行精确值',False),(431,accent,'大规模曲线',True)]:
        if dash:pdf.setDash(4,2)
        rule(x,233,x+19,233,col,1.9);pdf.setDash()
        text(x+25,237,s,9,col,True)
    for j in range(8,13):
        y=Y(j/100);rule(x1,y,x2,y,'#DCE3E8')
        text(x1-10,y+3,str(j),9,gray,False,'right')
    for j in [7,8,9,10]:
        x=X(j/100);rule(x,y2,x,y2+4)
        text(x,y2+17,str(j)+'%',9,gray,False,'center')
    text((x1+x2)/2,462,'最低留档率 u',9,gray,False,'center')
    u0=1/12
    xs=[F(7,100)+F(i,10000) for i in range(301)]
    pts=[]
    for u in xs:
        a=calc(2,11,u)
        assert a['status']=='exact'
        b=phi(5,u)
        pts.append((float(u),float(a['lower']),float(b[0])))
    for i,color in [(1,teal),(2,accent)]:
        if i==2:pdf.setDash(4,3)
        path=pdf.beginPath();path.moveTo(x1,H-Y(pts[0][i]))
        for row in pts[1:]:path.lineTo(X(row[0]),H-Y(row[i]))
        pdf.setStrokeColor(HexColor(color));pdf.setLineWidth(2 if i==1 else 1.6)
        pdf.drawPath(path,fill=0,stroke=1);pdf.setDash()
    x=X(u0);a=Y(1/9);b=Y(5/48)
    rule(x,a,x,b,gray,1.3)
    for y,c in [(a,teal),(b,accent)]:
        pdf.setFillColor(HexColor(c));pdf.setStrokeColor(HexColor(paper));pdf.setLineWidth(.8)
        pdf.circle(x,H-y,3.5,fill=1,stroke=1)
    text(x-9,a-8,'1/9',11,teal,True,'right');text(x+8,b+14,'5/48',11,accent,True)
    text(x,415,'u = 1/12',9.5,gray,True,'center')
    pdf.setDash(1.5,2);rule(x,b+4,x,401,gray,.6);pdf.setDash()
def page1():
    title(3,'定理 8 复核  /  命题 10','最坏值会偏离大规模近似')
    para(120,['同样的码字预算和最低留档率下，如果一行里有记录可以留档，那么该行缺档时只允许给出',
              '一种判决，最多会多错多少？这里比较双方重新优化后的结果，取所有允许信源中的最坏值。'])
    box(L,158,R-L,49,wash)
    text(L+12,179,'m = 2，q = 11，最低留档率为 1/12',11,teal,True)
    text(L+12,196,'精确最坏损失为 1/9，即 11.1111 个百分点，比大规模曲线高 0.6944 个百分点。',10.4,ink)
    chart()
    para(487,['图中只画了已证明的局部区间。两条曲线在约 9.14% 的留档率处接合。数值表示相对不限制',
              '缺档判决数量时，限制为一种判决所引入的额外错误。'],9.4,15,L,gray)
    h(540,'怎样证明没有另一张表更差')
    para(564,['一张信源表的损失达到 1/9，已经足以说明大规模曲线会低估损失。要确定最坏值，还需',
              '证明所有信源表上的损失都不超过 1/9。命题 10 给出这一上界，下面的信源表恰好取等。'])
    para(615,['第一行的 11 种记录等概率，判决相同。第二行的权重是 2 和十个 1，归一化后总质量为 1。',
              '权重为 2 的记录独占一种判决，其余记录每五个共享一种。共四个码字，第一行只用一个，',
              '第二行用三个，恰能留住高权重记录并区分另两种判决。'])
    h(697,'结论的适用范围')
    para(719,['必传字段 X 均匀取 m 个值，每行有 q 种记录，码字总数为 2m，至少有三种判决。每次抽到',
              '的码本都要满足硬预算。双方可预先共享随机性，留档率只需平均达标。判决准确性按发送端',
              '的目标计算。这些最坏值不能当作实测数据上的收益。'],10.3,17)
    pdf.showPage()
def page2():
    title(4,'定理 9、11、19','哪些参数已经有精确答案')
    para(121,['设 d 是 (q − 1)/2 的整数下取整，b = √d，S = m(1 − u)。以下假定 q ≥ 5。用一个函数',
              '表示在一行中以概率 p 留住关键记录所对应的最坏损失。'])
    box(L,157,R-L,36,wash);formula(180,'ψ(p) = (d − 1)p(1 − p) / [1 + (2d − 1)p]')
    h(226,'01    峰值附近有整段精确解')
    para(250,['当 m 为偶数，且 q 为奇数或 S ≥ 8 时，下面整个区间都能取到精确值。'])
    formula(275,'1/(2 + 4b) ≤ u ≤ 1/(2 + 2b)          W(u) = ψ(2u) / 2')
    para(300,['以 48 位必传字段、16 位可选记录为例，这一段从约 0.1377% 到 0.2747%，覆盖最坏',
              '损失的峰值。对偶数 q 和偶数 m ≥ 4，峰值及其左侧子区间还可去掉 S ≥ 8 的条件。'],10.2,16)
    h(351,'02    高留档率时，整数决定能不能碰到上界')
    para(375,['当 u ≥ 1/(2 + 2b)，且 q 为奇数或 S ≥ 8，直线上界为 (1 − u)(d − 1)/(1 + 2b)²。',
              '仅当 h* = S(1 + b)/(1 + 2b) 为整数时才达到它。若 u < 1 且满足下列规模条件，',
              '比较 h* 向下和向上取整的两个候选就能算出精确值，删去小于 1 或大于 m/2 的候选。'])
    box(L,431,R-L,73,wash)
    text(L+13,450,'充分条件     d ≥ 7 时 S ≥ 64(1 + b)，3 ≤ d ≤ 6 时 S ≥ 65,536(1 + b)。',10.3,ink,True)
    text(L+13,470,'d = 2 时 S ≥ 268,435,456(1 + b)。d ≥ 7 时还可用定理 19 检查门槛以下的实例。',10.2,ink)
    text(L+13,491,'对每个候选 h，算 p = 2 − S/h。取 h ψ(p) / m 的较大值。',10.9,teal,True)
    h(531,'03    48 位必传字段，16 位记录，最低留档率 25%')
    data=calc(2**48,65536,F(1,4));assert data['status']=='exact'
    xx=[L,L+198]
    text(xx[0],558,'使用两枚额外码字的行数 h',9,gray)
    text(xx[1],558,'与直线上界相差的概率',9,gray)
    rule(L,568,R,568)
    from exact import upperline
    G=upperline(32767,F(1,4))[0]
    for j,s in enumerate(data['candidate_sources']):
        col=teal if s['h']==data['h'] else ink
        text(xx[0],587+j*26,f"{s['h']:,}",11,col,j==1)
        mantissa,exponent=show(G-s['value'],7).split('E-')
        text(xx[1],587+j*26,mantissa+'  ×  10',11,col,j==1)
        text(xx[1]+fm.stringWidth(mantissa+'  ×  10','bold' if j==1 else 'reg',11)+1,582+j*26,'−'+exponent,8.2,col,j==1)
        if j==1:text(R,613,'取这个值',9.6,teal,True,'right')
        rule(L,594+j*26,R,594+j*26)
    text(L,650,'精确分数',10,gray)
    text(L+62,650,str(data['lower']).replace('/',' / '),10,ink,True)
    text(L,678,'换成百分点约为 18.6462768420。两项用整数分数比较，普通双精度无法可靠区分。',10.6,teal,True)
    para(712,['为何随机混合仍有整数限制？不同码本必须作用于同一个信源。若最坏损失接近上界，',
              '可以从信源中数出一类特殊行。每次抽到的码本中，使用两个额外码字的违规行数一旦偏离',
              '这个数，就会拉大损失与上界的差距。由此可以排除其余整数。'],10.3,17)
    pdf.showPage()
def page3():
    title(5,'证明审计  /  可复算结果','定理 8 的复核结论与证据边界')
    para(120,['逐段重推后，未发现必须更改定理 8 结论的问题。定理适用于全部留档率，误差在概率',
              '单位下小于 1.5/m。这里列出最可能影响结论的四个环节。'])
    for i,(key,a,b) in enumerate([
      ('留档率','对联合码，把已声明的记录改成缺档并保持其判决。与原码按比例混合，','就能把超额留档降至目标值，同时保持原错误率。'),
      ('整数预算','先把每行预算放宽成平均预算。基本最优解最多有一行混合。取整时，','整行全部留档可多声明一个记录，额外质量至多为 1/q，原界已计入。'),
      ('逐行不等式','重算两种以上缺档判决的消元，检查 d 为 2、3、4、5 的边界。把价格','函数与其极大值的差写成平方，显式验证两段曲线的斜率与相接位置。'),
      ('下界构造','分别核对均匀行、中性行和点质量行的价格。奇数行数的补行会消耗预算。','偶数 q 需拆分一个未声明记录，合并时按原概率预先抽取副本。')]):
        y=180+i*63;rule(L,y-16,R,y-16)
        text(L,y+2,key,10.6,teal,True);para(y+2,[a,b],10.15,17,L+93)
    h(450,'复算做了什么')
    para(475,['独立程序按声明子集枚举，使用整数质量与分数运算。它独立于论文实验所用的前沿求解器。'])
    for i,(n,s) in enumerate([
        ('37 + 17','原定理与新证明的符号恒等式或符号检查。'),
        ('562,002','逐行比较，另检查 3,163 次整数预算与平均预算之差，其中 201 次严格为正。'),
        ('202,468','九组小规模网格上的信源表，未发现违反所用上界的网格点。'),
        ('431','构造的损失均与公式一致，其中 368 项有全局最优证明。'),
        ('2,160','针对 d = 2 的三、四、五行分组压力测试，包含近等号情形。'),
        ('480','大规模参数例，共核对 9,120 个候选值，检查整数选择与分数计算。')]):
        y=505+i*23;text(L,y,n,10.4,teal,True);text(L+72,y,s,9.7)
    rule(L,639,R,639)
    h(672,'怎样读新增的结果')
    para(697,['下一页给出高留档率的精确公式和两行模型的完整算例。独立程序核对了 228 组构造。',
              '另核对 483 组代数参数、129 和 71 组低留档率构造。数值检查不能代替连续空间上的证明。',
              '本轮没有新增无线设备测量，也没有经过独立同行审阅。'],10.3,17)
    text(L,769,'完整检查     make check                         有理数与代数数算例     make smoke',9.8,teal,True)
    pdf.showPage()
def page4():
    title(6,'定理 14 至 21  /  新解','最后一个单位的缺档量')
    para(120,['令 S = m(1 − u)。当 0 ≤ S ≤ 1 时，最坏损失有一个与记录数 q 无关的精确公式。',
              '这里仍要求 m ≥ 2、q ≥ 5。总码字数是 2m，至少有三种判决。'])
    box(L,159,R-L,59,wash)
    formula(181,'mW = max  (S − r) r (1 − r) / [2 (2 − r)]          0 ≤ r ≤ S')
    text(L+14,203,'满留档附近，mW 的首项为 S² / 16。把 S 减半，损失约降到四分之一。',10.2,ink)
    h(252,'为什么五种记录就够')
    para(276,['只让一行携带五种有正概率的记录。第一种的质量是 1 − r，其余四种各占 r / 4，两两共享',
              '一种判决。其他行都是点质量。两本码书面对同一张信源表，每一本都恰好用满预算。'])
    for i,(tag,prob,desc) in enumerate([
        ('高留档码书','1 − S + r','每行声明一项。特殊行缺档时只能猜一组，损失 r / 2。'),
        ('低留档码书','S − r','从另一行借一个码字，区分两组缺档判决，损失为零。')]):
        y=331+i*35
        rule(L,y-16,R,y-16)
        text(L,y,tag,10.4,teal,True);text(L+85,y,prob,10.5,ink,True);text(L+173,y,desc,10.1)
    rule(L,382,R,382)
    para(402,['表中损失按各行求和。上界证明把特殊行和借字的行一起比较，排除了多行同时借字、',
              '临时改换声明内容等方案。最后只需找一元三次方程在指定区间里的唯一根。'],10.1,17)
    h(458,'同样是两行，六种记录与五种记录的答案不同')
    for i,(q,u,formula_text) in enumerate([(5,'1/6','1 / 18'),(6,'1/6','(13 − √57) / 84'),(6,'1/2','(5√5 − 11) / 8')]):
        y=492+i*32
        result=calc(2,q,u)
        rule(L,y-16,R,y-16)
        text(L,y,'q = '+str(q)+'，u = '+u,10.6,ink,True)
        text(L+169,y,formula_text,10.5,ink)
        text(R,y,f"{float(result['lower'])*100:.5f} 个百分点",10.4,teal,True,'right')
    rule(L,571,R,571)
    para(595,['两行时，q 从 5 到 14 都已覆盖全部留档率。更大的 q 也覆盖 u ≥ 1/q。即便只有两行，',
              '固定 u = 1/q 并让 q 增大，最坏损失仍趋于 1/8。q = 65,536 时约 12.500095 个百分点。'],10.3,17)
    h(655,'规模没有达到门槛，也能算出精确值吗')
    medium=calc(100,16,'1/4')
    assert medium['h']==43 and medium['lower']==medium['upper']==F(88,775)
    para(680,['m = 100、q = 16、u = 1/4 时，S = 75。定理 19 的局部条件成立。比较 h = 43 和 44，',
              '前者给出最坏损失 88/775，约 11.35484 个百分点。把 m 改成 40，仍只能给出上下界。',
              'm = 2、q = 15、u = 1/100 时，已将范围缩小到 1.94466 至 2.00021 个百分点。'],10.1,17)
    text(L,763,'可复算例子     python checks/exact.py 100 16 1/4',10.1,teal,True)
    pdf.showPage()
for f in (lead_page,parity_page,page1,page2,page3,page4):f()
pdf.save()
