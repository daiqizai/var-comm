const D=__DATA__, el=x=>document.getElementById(x),cname=['MHEALTH','PAMAP2','DSADS'],fmt=(x,p=2)=>x.toFixed(p),pp=x=>fmt(100*x,4)+' 个百分点'
let q=65536,u=1/q
function curve(q,u){
 const d=Math.floor((q-1)/2),b=Math.sqrt(d),x1=1/(2+4*b),x0=Math.min(x1,1/(2+2*d)),x2=1/(2+2*b)
 if(u<=x0)return (d<=4?b-1:d/4)*u
 if(u<=x1)return (1-2*u)/4*(1-(1-2*u)/(4*d*u))
 if(u<=x2)return (d-1)*u*(1-2*u)/(1+(4*d-2)*u)
 return (1-u)*(d-1)/(1+2*b)**2
}
const peak=q=>1/(2+2*Math.sqrt(2*Math.floor((q-1)/2)))
const at=(p)=>fmt(p*100,5).replace(/\.?0+$/,'')+'%'
function plot(rare){
 const x=v=>42+280*(rare?(Math.log(v*q)+Math.log(10))/Math.log(160):v),y=v=>161-v*530
 const ticks=rare?[.1,.25,1,4,16]:[0,25,50,75,100]
 let html='<text x="10" y="15" font-size="12" fill="#385366">损失（百分点）</text>'
 for(let a of [0,5,10,15,20,25])html+='<path d="M42 '+y(a/100)+'h280" stroke="#cedadd"/><text x="32" y="'+(4+y(a/100))+'" font-size="12" text-anchor="end" fill="#385366">'+a+'</text>'
 for(let a of ticks)html+='<text x="'+x(a/(rare?q:100))+'" y="180" font-size="12" text-anchor="middle" fill="#385366">'+a+'</text>'
 let points=[]
 for(let i=0;i<=1100;i++){
   let z=rare?.1*Math.pow(160,i/1100)/q:Math.pow(i/1100,3)
   points.push(x(z).toFixed(3)+','+y(curve(q,z)).toFixed(3))
 }
 html+='<polyline fill="none" stroke="#00634f" stroke-width="2.8" points="'+points.join(' ')+'"/><text text-anchor="middle" font-size="12" fill="#34576d" x="182" y="202">'+(rare?'记录取值数 × 最低留档率':'最低留档率（%）')+'</text>'
 if(rare)html+='<circle cx="'+x(1/q)+'" cy="'+y(curve(q,1/q))+'" r="5.6" fill="#a13c12"/>'
 if(!rare||(u*q>=.1&&u*q<=16)){
   let X=x(u),Y=y(curve(q,u))
   html+='<path d="M'+X+' '+Y+'V161" stroke="#125a98" stroke-width="1.3" stroke-dasharray="3 3"/><circle cx="'+X+'" cy="'+Y+'" r="7" fill="none" stroke="#125a98" stroke-width="1.6"/>'
 }
 el(rare?'rare':'whole').innerHTML=html
}
function selectU(v){
 u=v; el('u').value=10000*Math.pow(v,1/3)
 el('loss').textContent=pp(curve(q,u));el('peak').textContent=pp(curve(q,peak(q)));el('quarter').textContent=pp(curve(q,.25))
 el('quota').textContent='最低留档率 '+at(u);el('at').textContent='出现在 '+at(peak(q))
 el('u').setAttribute('aria-valuetext',at(u))
 plot(true);plot(false)
 for(let btn of el('presets').children)btn.setAttribute('aria-pressed',Math.abs(u-btn.targetU())<1e-12)
}
for(const [str,fn] of [['1/q',()=>1/q],['2/q',()=>2/q],['峰值',()=>peak(q)],['25%',()=>.25],['50%',()=>.5]]){
 const b=document.createElement('button');b.innerText=str;b.style.marginRight='4px';b.style.marginTop='3px';b.targetU=fn;b.onclick=()=>selectU(fn());el('presets').appendChild(b)
}
el('q').onchange=()=>{q=+el('q').value;selectU(1/q)}
el('u').oninput=()=>selectU((+el('u').value/10000)**3)
function tab(a){return '<tr>'+a.map((x,i)=>'<td class="'+(i==a.length-1?'em':'')+'">'+x+'</td>').join('')+'</tr>'}
function show(){
 let key=el('setting').value,k=el('deadline').value,T=D[key][k]
 el('desc').textContent=({local:'两端重新拟合不读旧缓存的模型，发送端目标随之改变。',original:'沿用原发送端。只有接收端拿到记录后能复现原判决时，才允许留档。',no_veto:'沿用原发送端。所有能装进地址区间的记录都留档。收到记录后仍然判错的情形，双方同样计错。'})[key]+(k=='1'?' 统计首发。':' 统计第四次尝试后仍有增量的情形。')
 let digits=k=='1'?3:4
 el('mainData').innerHTML=cname.map(name=>tab([name,...['records','miss','oracle','best'].map(a=>fmt(T[name][a],digits))])).join('')
 el('bounds').innerHTML=cname.map(name=>'<div><small>'+name+'　减少错配</small><strong style="font-size:1.14em">['+fmt(T[name].best_lo,digits-1)+', '+fmt(T[name].best_hi,digits-1)+']</strong><small>95% 配对区间</small></div>').join('')
 el('compare').innerHTML=[['local','两端均去掉旧前缀'],['original','一致才留档'],['no_veto','取消筛选']].map(([v,t])=>tab([t,...cname.map(z=>fmt(D[v]['1'][z].best,3))])).join('')
 el('mem').innerHTML=cname.map((name,i)=>tab([name,['1,675,224 B','2,512,824 B','2,652,424 B'][i],['9,448 B','10,264 B','10,400 B'][i],fmt(D.timing[i],1)+' μs'])).join('')
}
el('setting').onchange=show;el('deadline').onchange=show
function reset(){q=65536;el('q').value=q;el('setting').value='no_veto';el('deadline').value=1;selectU(1/q);show()}
reset()
