from pathlib import Path
from markdown_it import MarkdownIt
from html.parser import HTMLParser
import base64,hashlib,csv,os,json,re,sys,html
ROOT=Path(__file__).parent.resolve()
md=MarkdownIt('commonmark',{'html':False}).enable('table')
def fonts(plain):
    from fontTools import subset
    from fontTools.ttLib import TTFont
    css=''
    plain=plain+(''.join(chr(i) for i in range(32,127)))+'−￥×∈≠≥≤→“”【】·…收丢失时点问包长短位重排次秒总计固定复用了这两种安排的位数相同。'
    chars=''.join(sorted(set(plain)))
    (ROOT/'type').mkdir(exist_ok=True)
    for wt,key in [(400,430),(700,680)]:
        file=ROOT/'type'/('R'+str(key)+'.woff')
        stamp=hashlib.sha256(chars.encode()).hexdigest()
        if not file.exists() or ('--reuse-font' not in sys.argv and (not file.with_suffix('.txt').exists() or file.with_suffix('.txt').read_text()!=stamp)):
            path=Path(os.environ.get('CN_BOLD' if wt==700 else 'CN_FONT',str(Path(os.environ.get('LIULU_PFS','.'))/'analysis/csi_joint_repair_20261215/fonts'/('z'+str(key)+'.ttf'))))
            f=TTFont(path);opt=subset.Options();opt.hinting=False;opt.name_IDs=[0,1,2,3,4,5,6,13,14];opt.layout_features=[]
            sub=subset.Subsetter(options=opt);sub.populate(text=chars);sub.subset(f)
            f.flavor='woff';f.save(file);file.with_suffix('.txt').write_text(stamp)
        css+='@font-face{font-family:ReportSC;font-style:normal;font-weight:'+str(wt)+';font-display:swap;src:url(data:font/woff;base64,'+base64.b64encode(file.read_bytes()).decode()+') format("woff")}\n'
        main=TTFont(file)
        absent=''.join(ch for ch in chars if ord(ch)>31 and ord(ch) not in main.getBestCmap())
        if absent:
            alt=ROOT/'type'/('S'+str(key)+'.woff')
            if not alt.exists() or '--reuse-font' not in sys.argv:
                import matplotlib
                base=Path(matplotlib.get_data_path())/'fonts'/'ttf'
                sym=TTFont(base/('DejaVuSans-Bold.ttf' if wt==700 else 'DejaVuSans.ttf'))
                parts=subset.Options();parts.hinting=False;parts.layout_features=[];parts.name_IDs=[0,1,2,3,4,5,6,13,14]
                take=subset.Subsetter(options=parts);take.populate(text=absent);take.subset(sym)
                sym.flavor='woff';sym.save(alt)
            assert all(ord(ch) in TTFont(alt).getBestCmap() for ch in absent)
            css+='@font-face{font-family:ReportSymbols;font-style:normal;font-weight:'+str(wt)+';font-display:swap;src:url(data:font/woff;base64,'+base64.b64encode(alt.read_bytes()).decode()+') format("woff")}\n'
    return css
def buttons(id,title,items):
    return f'<div class="controls" id="{id}" role="group" aria-label="{title}"><b>{title}</b>'+''.join(f'<button type="button" data-key="{k}">{text}</button>' for k,text in items)+'</div>'
def metrics(pairs):
    return '<div class="metrics">'+''.join(f'<div><span>{v}</span><b id="{k}"></b></div>' for k,v in pairs)+'</div>'
from data import graph,names,timing,pct,rows
heading='记录没留下，判决还能传对吗？'
lead='一片八字节消息，怎样兼顾即时判决和日后复核？从四个码字的最小例子出发，读懂严格差距，再用两套穿戴传感器数据检查它在什么条件下有用。'
titles=['最小例子','理论门槛','四次截止','同额交付','独立复核','研究边界']
d=graph()
for name in names:
    d[name]['menu']=[r for r in rows('quota91',name+'_options') if r['policy']!='joint_both']
    assert len(d[name]['menu'])==42
s=(ROOT/'story.md').read_text()
t='\n'.join('| '+('%g 秒'%(int(a['offset'])/1000)).replace('-','−')+' | '+pct(a['rel'])+' | '+pct(b['rel'])+' |' for a,b in zip(*map(timing,names)))
s=s.replace('TIME_DATA',t)
def box(title,inputs,values,txt):
    return '<section class="panel" aria-label="'+title+'">'+''.join(buttons(*i) for i in inputs)+'<div aria-live="polite">'+metrics(values)+txt+'</div></section>'
src=list(zip(names,names))
blocks={}
blocks['TOYBOX']=box('四个码字的联合编码',[('old','旧消息',[(0,'甲'),(1,'乙')]),('record','记录值',[(i,str(i)) for i in range(5)])],[('word','两位码字'),('action','接收动作'),('stored','记录结果')],'<p class="desc" id="restore"></p>')
blocks['FAMILYBOX']=box('严格分离曲线',[('cap','最多 K 种缺档动作',[(i,i) for i in range(1,7)]),('over','取值数 q',[(i,'门槛'+('' if not i else ' + '+str(i))) for i in range(5)])],[('demand','至少交付'),('full','联合一致率'),('limited','受限一致率')],'<label for="slider" class="small">拖动最低留档量，横轴从 0 到本段的右端点</label><input id="slider" type="range" min="0" max="1000" step="1" value="800"><div class="presets"><button id="low">零差距起点</button><button id="peak">最大差距</button><button id="end">右端点</button></div><div id="families"></div><div class="desc" id="familymsg"></div>')
blocks['STAGEBOX']=box('固定部署的四个时点',[('source','数据集',src),('stage','尝试次数',[(i,'第'+str(i+1)+'次') for i in range(4)])],[('records','额外留档'),('gain','多复现判决'),('obs','可评分留档')],'<div id="bars">'+''.join('<div>'+txt+'<span><i id="bar'+str(i)+'"></i></span><b id="n'+str(i)+'"></b></div>' for i,txt in enumerate(['首发后','第二次后','第三次后','第四次后']))+'</div><div id="stagemsg" class="desc"></div>')
blocks['BUDGETBOX']=box('逐行切换的记录预算',[('budgetdata','数据集',src),('share','记录份额',[(j,str(j)+'/8') for j in range(9)])],[('count','切换码留档'),('miss','切换码错配'),('ref','联合码错配')],'<div id="frontier"></div><p class="desc" id="budgetmsg"></p><div class="small">横轴为首发额外记录，纵轴为判决错配。均按每千问计。绿色菱形为固定联合码，橙色圈为所选切换方案。</div>')
blocks['READERBOX']=box('不同训练和测试来源',[('test','测试来源',src),('domain','训练来源',[('local','同一来源，换人'),('transfer','另一来源')]),('model','复核模型',[('ridge','岭回归'),('trees','树模型')]),('proxy','历史特征',[('raw','原主对照'),('pro','双方先估计')])],[('base','对照误差'),('extra','加入记录'),('rel','相对降幅')],'<p id="readermsg" class="desc"></p>')
static=s
body=md.render(s).replace('<table>','<div class="sheet"><table>').replace('</table>','</table></div>')
for key,b in blocks.items():
    assert '<p>'+key+'</p>' in body
    body=body.replace('<p>'+key+'</p>',b)
    static=static.replace(key,'')
static=static.replace('上方交互面板的“双方先估计”','交互版的“双方先估计”').replace('下面可查看九个份额的代表方案。图中全部灰点来自 42 种候选，连线表示允许事先随机混合后，在给定最低交付量下能达到的最小错配。纵坐标越小越好。','交互版展示 42 个候选和同额度下的最小错配。').replace('界面只展示','交互版只展示')
(ROOT/'report.md').write_text('# '+heading+'\n\n'+lead+'\n\n'+static)
assert body.count('class="panel"')==5
assert body.count('<h2>')==len(titles)
for i in range(1,len(titles)+1):body=body.replace('<h2>',f'<h2 id="s{i:02d}"><span class="number">{i:02d}　</span>',1)
nav=''.join(f'<a href="#s{k:02d}">{v}</a>' for k,v in enumerate(titles,1))
js=(ROOT/'page.js').read_text()
data=json.dumps(d,ensure_ascii=False,separators=(',',':'))
page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{heading}</title><style>FONTDATA{(ROOT/'page.css').read_text()}</style></head>
<body><header><div class="eyebrow">语义通信　/　故事二　·　第 84 至 96 轮　·　2026.12.27</div><h1>{heading}</h1><p>{lead}</p><nav>{nav}</nav></header>
<main><article>{body}</article></main><footer>接收端记忆研究　/　交互数据已内嵌，阅读无需联网。　<a href="#s01">回到最小例子</a></footer><script>const raw={data};{js}</script></body></html>'''
plain=html.unescape(re.sub('<[^>]+>','',page.split('<body>')[1].split('<script>')[0]))+js+'−→'
css=fonts(plain)
license_text='\n'.join((ROOT/f).read_text() for f in ('font-license.txt','symbol-license.txt')).replace('--','—')
(ROOT/'report.html').write_text(page.replace('FONTDATA',css)+'\n<!--\n'+license_text+'\n-->\n')
print('Built report',len(plain),len(page),len(css))
