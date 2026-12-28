"""Single-file browser note. Pass extension, font directory and HTML destination. Fonts are local and subset."""
from pathlib import Path
import json,csv,base64,os,sys,io
from fontTools import subset
from fontTools.ttLib import TTFont
root=Path(__file__).resolve().parent
src=Path(sys.argv[1]);fonts=Path(sys.argv[2]);out=Path(sys.argv[3])
def table(name):
    return list(csv.DictReader((src/name).open()))
summary=table('tables/summary.csv')
oracle=table('tables/oracle.csv')
D={}
for item in summary:
    k=item['deadline']
    if k not in ('1','4') or item['mode']!='fixed':continue
    key=item['target']
    r=next(o for o in oracle if o['deadline']==k and o['target']==key and o['source']==item['source'])
    D.setdefault(key,{}).setdefault(k,{})[item['source']]={m:float(v) for m,v in (item|r).items() if
               m in ['records','miss','pair_miss','veto','vs_pair','vs_pair_lo','vs_pair_hi','match','best','best_lo','best_hi','oracle','same']}
D['timing']=[float(o['median_us']) for o in table('decoder/results/timing.csv') if o['type']=='total']
html=(root/'note.html').read_text().replace('JS_HEAD',(root/'app.js').read_text()).replace('__DATA__',json.dumps(D,separators=(',',':')))
css=''
chars='采样窗口最坏损失均匀留档率百分个点字段原判决线性交付上限记录大小位置低高约低于零检查通讯计算个人重抽区间机会强对照判决差额联合每千次误差选择过滤额外恢复一秒√π×−≤≥≈→%％｜…·，。' +html+''.join(map(chr,range(32,127)))
for w,file in [(400,'z430.ttf'),(700,'z680.ttf')]:
    font=TTFont(fonts/file,recalcTimestamp=False)
    ops=subset.Options();ops.name_IDs=[0,1,2,3,4,5,6,13,14]
    s=subset.Subsetter(options=ops);s.populate(text=chars);s.subset(font)
    for r in font['name'].names:
        if r.nameID in (1,2,3,4,6):
            word={1:'RecordSC',2:'Regular' if w==400 else 'Bold',3:'RecordSC'+str(w),4:'RecordSC '+str(w),6:'RecordSC-'+str(w)}[r.nameID]
            r.string=word.encode(r.getEncoding())
    tmp=io.BytesIO();font.save(tmp)
    css+="@font-face{font-family:RecordSC;font-style:normal;font-weight:%s;src:url(data:font/ttf;base64,%s) format('truetype')}"%(w,base64.b64encode(tmp.getvalue()).decode())
lic=(root/'font-license.txt').read_text()
out.write_text(html.replace('__FONTS__',css).replace('<!-- __LICENSE__ -->','<script type="text/plain" id="font-rights">'+lic+'</script>'))
