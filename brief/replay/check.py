from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
src,pdf,dest=map(lambda s:Path(s).resolve(),sys.argv[1:])
dest.mkdir(exist_ok=True,parents=True)
with sync_playwright() as pw:
    b=pw.chromium.launch(args=['--no-sandbox'])
    for width in [1240,390,340]:
        p=b.new_page(viewport={'width':width,'height':980},offline=True)
        err=[];p.on('pageerror',lambda ex:err.append(str(ex)))
        p.goto(src.as_uri());p.evaluate('document.fonts.ready')
        p.screenshot(path=str(dest/('summary'+str(width)+'.png')))
        assert not err,err
        assert '12.4996' in p.inner_text('#loss')
        p.locator('#presets button').nth(1).click();assert '18.7490' in p.inner_text('#loss')
        p.locator('#presets button').nth(2).click();assert '24.8051' in p.inner_text('#loss')
        assert '18.6463' in p.inner_text('#quarter')
        for q in ('16','256','65536'):
            p.select_option('#q',q)
            for bp in ('0','10000'):
                p.eval_on_selector('#u','(e,v)=>{e.value=v;e.dispatchEvent(new Event("input"))}',bp)
                assert '0.0000' in p.inner_text('#loss')
        for opt,num in zip(('local','original','no_veto'),('2.709','5.792','3.233')):
            p.select_option('#setting',opt)
            for k in ['1','4']:
                p.select_option('#deadline',k)
                assert not err and p.evaluate('document.body.scrollWidth')<=width,(width,p.evaluate('document.body.scrollWidth'),err)
                if k=='1':assert num in p.inner_text('#mainData')
        p.evaluate('reset()')
        if width>800:
            p.emulate_media(media='print')
            p.evaluate('document.fonts.ready')
            print(p.evaluate('[...document.querySelectorAll("section")].map(s=>s.querySelector("footer").getBoundingClientRect().top-s.querySelector("footer").previousElementSibling.getBoundingClientRect().bottom)'))
            p.pdf(path=str(pdf),print_background=True,prefer_css_page_size=True,tagged=True)
        p.close()
    b.close()
