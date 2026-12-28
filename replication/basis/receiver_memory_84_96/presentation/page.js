'use strict';
const el=id=>document.getElementById(id),set=(id,v)=>{el(id).textContent=v};
const fmt=(x,n=3)=>Number(x).toFixed(n).replace('-','−'),pct=(x,n=2)=>fmt(100*x,n)+'%';
const ui={old:1,record:0,cap:1,over:0,source:'MHEALTH',stage:0,budgetdata:'MHEALTH',share:6,test:'MHEALTH',domain:'local',model:'ridge',proxy:'raw'};
const teal='#006b62',ink='#19364e',gray='#687e8f',line='#cbd9de',rust='#ac491f';
function svg(name,content){return '<svg role="img" aria-label="'+name+'" viewBox="0 0 530 245" xmlns="http://www.w3.org/2000/svg">'+content+'</svg>'}
function label(x,y,t,c=gray,align='middle'){return '<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="16" text-anchor="'+align+'">'+t+'</text>'}
function path(p,c=line,w=1){return '<polyline points="'+p.map(q=>q.join(',')).join(' ')+'" stroke="'+c+'" fill="none" stroke-width="'+w+'" stroke-linejoin="round"/>'}
function dot(x,y,c,r=4){return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
let preset='peak';
function family(){
 const k=+ui.cap,q=2*k+3+Number(ui.over),m=k+1,g=1/(2*(q-1)),max=q*g/m,top=.5/m,min=2*g/m;
 const u=({low:min,peak:top,end:max})[preset]??(+el('slider').value/1000*max);
 if(preset)el('slider').value=Math.round(u/max*1000);
 const J=x=>Math.max(0,x-top),R=x=>Math.max(0,x-min)/(q-2);
 set('demand',pct(u,3));set('full',pct(1-J(u),3));set('limited',pct(1-R(u),3));
 set('familymsg','K = '+k+'，共 '+m+' 行、'+q+' 种特征值、'+(2*m)+' 个码字。此时两者相差 '+fmt((R(u)-J(u))*100,3)+' 个百分点。最低交付量为 '+pct(top,3)+' 时，本段差距最大。');
 const X=x=>90+390*x/max,Y=y=>48+145*y/(g/m);
 let a=label(90,22,'联合一致率',teal,'start')+label(231,22,'受限一致率',rust,'start')+label(478,22,'最低交付量',ink,'end');
 for(let i=0;i<=2;i++){let t=g/m*i/2;a+=path([[90,Y(t)],[480,Y(t)]])+label(81,Y(t)+5,pct(1-t,2),gray,'end')}
 for(let t of [0,max/2,max])a+=label(X(t),222,pct(t,2));
 for(let [v,f,c] of [[min,R,rust],[top,J,teal]])a+=path([0,v,max].map(x=>[X(x),Y(f(x))]),c,3);
 a+=path([[X(u),39],[X(u),197]],gray,1.5)+dot(X(u),Y(R(u)),rust,6)+dot(X(u),Y(J(u)),teal,4);
 el('families').innerHTML=svg('两类码最优一致率随最低留档量改变',a)
}
function envelope(menu){
 const sorted=menu.map(x=>[+x.first,+x.miss]).sort((a,b)=>b[0]-a[0]||a[1]-b[1]);
 let points=[],last=Infinity;
 for(let p of sorted)if(p[1]<last){points.push(p);last=p[1]}
 let h=[];
 for(let p of points.reverse()){
   while(h.length>1){
    let a=h.at(-2),b=h.at(-1);
    if((b[0]-a[0])*(p[1]-b[1])>(b[1]-a[1])*(p[0]-b[0]))break;
    h.pop()
   }h.push(p)
 }
 return h
}
function budget(){
 const v=raw[ui.budgetdata],a=v.options[ui.share],b=v.cut[0],q=v.quota;
 set('count',fmt(a.first));set('miss',fmt(a.miss));set('ref',fmt(b.miss));
 const X=x=>54+446*x/50,Y=y=>205-170*y/5;
 let s=label(56,19,'错配数',ink,'start')+label(500,19,'42 种切换方案的最优混合',ink,'end');
 for(let i=0;i<=5;i++)s+=label(39,Y(i)+5,i)+path([[54,Y(i)],[500,Y(i)]]);
 for(let i=0;i<=50;i+=10)s+=label(X(i),230,i);
 for(let p of v.menu)s+=dot(X(p.first),Y(p.miss),'#99acb8',3);
 const h=envelope(v.menu);
 s+=path(h.map(([x,y])=>[X(x),Y(y)]),ink,2);
 const x=X(b.z),y=Y(b.miss);
 s+=path([[x,y-7],[x+7,y],[x,y+7],[x-7,y],[x,y-7]],teal,4)+dot(X(a.first),Y(a.miss),rust,7)+dot(X(a.first),Y(a.miss),'white',3);
 el('frontier').innerHTML=svg('每千问的额外记录与错配数',s);
 const d=Number(a.first)-Number(b.z);
 const comp=Math.abs(d)<1e-7?'所选切换码和联合码留档量相同。':'所选切换码比联合码'+(d<0?'少':'多')+'留 '+fmt(Math.abs(d))+' 份，当前两点的交付量不同。';
 set('budgetmsg',comp+' 固定联合码留档 '+fmt(b.z)+' 份。要求至少达到这一数量时，切换码在全部候选间最优混合仍多错配 '+fmt(q.gap)+' 次。')
}
function stage(){
 const v=raw[ui.source].cut,a=v[ui.stage];
 set('records',fmt(a.z,4));set('gain',fmt(a.match,4));set('obs',fmt(a.scored,4));
 for(let i=0;i<4;i++){
  set('n'+i,fmt(v[i].z,3));el('bar'+i).style.width=(100*v[i].z/50)+'%';
  el('n'+i).parentElement.classList.toggle('active',+ui.stage===i)
 }
 set('stagemsg','每千问有 '+fmt(a.opportunity)+' 次仅收到当前片且缓存有效。留档完全相同时，逐行切换错配 '+fmt(a.switch_miss,4)+' 次，联合码错配 '+fmt(a.miss,4)+' 次。相对专用二选一位，真实动作多判对 '+fmt(a.pair_gap,5)+' 次。')
}
function reader(){
 const t=ui.test,v=raw[t],r=ui.model,p=ui.proxy==='pro',x=ui.domain==='transfer';
 const a=p?v.pro[ui.domain+r]:x?v.raw[r]:v.cut[3];
 const fields=p?['control','extra','rel','lo','hi']:x?['mse0','mse1','rel','lo','hi']:['base','extra','rel','lo','hi'].map(z=>r+'_'+z);
 let [old,extra,ratio,lo,hi]=fields.map(f=>+a[f]);
 if(!p&&!x){old/=a.scored;extra/=a.scored}
 set('base',fmt(old,5));set('extra',fmt(extra,5));set('rel',pct(ratio));
 el('rel').style.color=ratio<0?rust:teal;
 set('readermsg',(x?(t==='PAMAP2'?'MHEALTH':'PAMAP2'):t)+' 训练，'+t+' 测试。95% 区间为 ['+pct(lo)+', '+pct(hi)+']。'+(ratio<0?'误差升高。':'误差下降。')+(p?'两组都拿到旧字段预测的 24 维历史表示，实验组再加实收记录。':'对照只能读到旧字段、判决及记录可用状态。')+' 这里的误差为第四次仍可评分的独有记录上的均方误差。')
}
function toy(){
 const r=+ui.record,b=+ui.old,a=Number(b&&r>0&&r<3),code=b?(r===0?1:a?2:3):0;
 set('word',code.toString(2).padStart(2,'0'));set('action',a);set('stored',code===1?'Z = 0':'缺档');
 set('restore','解码后恢复旧消息'+(b?'乙':'甲')+'，判决与发送方相同。该输入权重为 '+(b?(r?5:20):8)+'/80。'+(code===1?'这份特征可以精确恢复。':'码字只保证旧消息和动作，无法确定具体记录。'))
}
function draw(){
 for(let b of document.querySelectorAll('button[data-key]'))b.setAttribute('aria-pressed',String(ui[b.parentElement.id])===b.dataset.key?'true':'false');
 toy();family();stage();budget();reader()
}
for(let b of document.querySelectorAll('button[data-key]'))b.addEventListener('click',()=>{const id=b.parentElement.id;ui[id]=b.dataset.key;if(['cap','over'].includes(id))preset='peak';draw()});
el('slider').addEventListener('input',()=>{preset=null;family()});
for(let k of ['low','peak','end'])el(k).addEventListener('click',()=>{preset=k;family()});
draw();
