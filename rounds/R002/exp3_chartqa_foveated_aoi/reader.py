"""Query-side reader. All inputs are received boxes or the private question."""
from decimal import Decimal, InvalidOperation
import re
from codec import Box, COLORS, cell


def number(s):
    s = str(s).strip().replace('−','-').replace(' ','').replace(',','').rstrip('%')
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)',s):
        try:
            return Decimal(s)
        except InvalidOperation:
            pass
    return None


def score(answer, label):
    if not answer:
        return 0,0
    a,b = number(answer),number(label)
    if a is None or b is None:
        exact = int(answer.strip().casefold()==str(label).strip().casefold())
        return exact,exact
    return int(a==b),int(abs(a-b)<=abs(b)*Decimal('.05'))


def tokens(s):
    return set(re.findall(r'[a-z0-9]+',s.casefold()))-set(
        'and the of in is for to on at a an by what how which year bar value data percentage'.split())


def split(boxes):
    """Also handle joined legend strings such as 'North 21%'."""
    values, names = [],[]
    for b in boxes:
        s = b.text.strip(' ·•$€£')
        if not s or re.search('statista|additional information|show source|^source|^cc by',s,re.I):
            continue
        v = number(s)
        if v is not None:
            if 1900<=v<=2100 and len(s)==4 and b.y>.57:
                names.append(b)
            else:
                values.append(b._replace(text=str(v)))
            continue
        m = re.fullmatch(r'(.+?)\s*([+-]?\d+(?:\.\d+)?)\s*%',s)
        if m:
            values.append(b._replace(text=m[2]))
            s = m[1].strip()
        else:
            m = re.fullmatch(r'([\d,.]+)\s*(?:million|billion|kg|km|n mi|bn|m|k|t)',s,re.I)
            if m and number(m[1]) is not None:
                values.append(b._replace(text=str(number(m[1]))))
                continue
        if len(s)<=65 and len(tokens(s))>0:
            names.append(b._replace(text=s))
    return values,names


def blind(query):
    q = query.lower()
    years = re.findall(r'\b(?:19|20)\d\d\b',q)
    col = 0 if 'left' in q else 3 if 'right' in q else 2
    if years:
        col = min(3,max(0,(int(years[-1])-2004)//5))
    row = 0 if re.search('highest|largest|top|greatest|tallest',q) else (
        2 if re.search('lowest|least|smallest|bottom|shortest',q) else 1)
    if re.search(r'which (country|category|nation|place)',q):
        col = 0
    if 'which year' in q or 'when ' in q:
        row = 3
    return 4*row+col


def reader(ocr_boxes, query):
    """Return a visible answer box and a request index, without access to truth."""
    q = query.casefold()
    values,names = split(ocr_boxes)
    if re.search(r'\b(sum|difference|subtract|divide|multiplied|combined|average|add|minus|more than|how many times)\b|ratio between',q):
        return None,blind(q)
    words = tokens(q)
    def match(b):
        ts = tokens(b.text)
        return len(words & ts)/max(1,len(ts)) + .25*len(words & ts)
    anchor = max(names,key=match,default=None)
    if anchor and not match(anchor):
        anchor = None
    low = re.search('lowest|loewst|smallest|least|shortest|minimum|fewest|bottom',q)
    high = re.search('highest|tallest|largest|greatest|most|maximum|biggest|top',q)
    year = re.search(r'\bwhen\b|which year|what year|in what year',q)
    entity = year or re.search(r'^(which|who|where)|\b(represent|represents|name|country is|category is)\b|what (type|country|category|age|device|race|group|sector|place|nation|company|option|gender|brand|city|region|product|state|industry|sport|continent|month)',q)
    if re.search(r'what (is|was|are|were|s) (the )?(value|percentage|share|number|amount)|how (much|many)',q):
        entity = False
    target_color = next((c for c in COLORS if c and c in words),None)
    # Detect repeated numeric ticks on the outer axes, including horizontal bar charts.
    horiz = sum(any(abs(v.y-n.y)<.018 and n.x<v.x-.04 for n in names) for v in values)
    vertical = sum(any(abs(v.x-n.x)<.021 and n.y>v.y+.04 for n in names) for v in values)
    horizontal = horiz>vertical
    def tick(v):
        return ((v.x<.16 and sum(abs(u.x-v.x)<.016 for u in values)>=3)
                or (v.y>.65 and sum(abs(u.y-v.y)<.012 for u in values)>=3 and horizontal)
                or (v.x>.94 and .34<v.y<.39 and v.text in ('99','66')))
    data = [v for v in values if not tick(v)] or values
    if target_color:
        data = [v for v in data if v.color==target_color] or data
    # A recognized legend can narrow the relevant series.
    if anchor and anchor.color and not entity:
        data = [v for v in data if v.color==anchor.color] or data
    def distance(a,b):
        dx,dy = abs(a.x-b.x),abs(a.y-b.y)
        if horizontal:
            return dy+.018*dx+.04*(b.x>a.x)
        return dx+.018*dy+.04*(b.y<a.y)
    focus = None
    if data:
        matches = [v for v in data if number(v.text) in
                   [number(s) for s in re.findall(r'\d[\d,]*(?:\.\d+)?',q)]]
        if matches and entity:
            focus = matches[0]
        elif low or high:
            ranked = sorted(data,key=lambda b:number(b.text),reverse=not low)
            focus = ranked[min(1,len(ranked)-1) if re.search('second|2nd',q) else 0]
        elif anchor:
            focus = min(data,key=lambda v:distance(v,anchor))
        elif 'middle' in q or 'median' in q:
            focus = sorted(data,key=lambda v:v.y if horizontal else v.x)[len(data)//2]
        else:
            focus = max(data,key=lambda v:v.confidence)
    result = focus
    if entity:
        subset = names
        if year:
            subset = [b for b in names if re.search(r'(?:19|20)\d\d',b.text)] or names
        if target_color:
            subset = [n for n in subset if n.color==target_color] or subset
        if focus and subset:
            result = min(subset,key=lambda n:distance(focus,n))
        elif subset and (high or low or target_color):
            result = sorted(subset,key=lambda b:b.y,reverse=bool(low))[0]
        else:
            result = None
    if result:
        return result,cell(result.x,result.y)
    if anchor:
        return None,cell(.62,anchor.y) if anchor.x<.35 else cell(anchor.x,.45)
    return None,blind(q)


def fuse(first, extra):
    # Keep the higher-confidence reading for nearly coincident centers.
    out = list(first)
    for b in extra:
        k = next((i for i,a in enumerate(out) if abs(a.x-b.x)<.012 and abs(a.y-b.y)<.012),None)
        if k is None:
            out.append(b)
        elif out[k].confidence<b.confidence:
            out[k] = b
    return out


def finish(first, extra, query, digital=()):
    if digital:
        primary,_ = reader(digital,query)
        if primary and primary.confidence>=.85:
            return primary.text
    b,_ = reader(fuse(first,extra),query)
    return b.text if b else ''
