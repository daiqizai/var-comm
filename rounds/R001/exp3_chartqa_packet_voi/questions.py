"""Small lexical grammar. Program operands are numeric slots in the visible schema."""
from dataclasses import dataclass
import re
import numpy as np

from packets import number


@dataclass(frozen=True)
class Program:
    op: str
    ids: tuple
    names: tuple = ()
    threshold: float = 0.
    weights: tuple = ()

    def predict(self, x):
        # Last axis is already projected onto ids. Leading axes batch MC worlds.
        op = self.op
        if op == 'lookup':
            return x[..., 0]
        if op == 'diff':
            return abs(x[..., 0]-x[..., 1])
        if op == 'ratio':
            a, b = x[..., 0], x[..., 1]
            return np.divide(a, b, out=np.full_like(a, np.nan), where=b != 0)
        if op == 'range':
            return np.ptp(x, axis=-1)
        if op == 'extreme_sum':
            return x.min(-1)+x.max(-1)
        if op == 'sum':
            return x.sum(-1)
        if op == 'mean':
            return x.mean(-1)
        if op == 'compare':
            return (x @ self.weights) > self.threshold
        if op == 'count_gt':
            return (x > self.threshold).sum(-1)
        if op == 'count_lt':
            return (x < self.threshold).sum(-1)
        if op == 'argmax':
            return x.argmax(-1)
        if op == 'argmin':
            return x.argmin(-1)
        if op == 'max':
            return x.max(-1)
        if op == 'min':
            return x.min(-1)
        raise ValueError(op)

    def render(self, y):
        if self.names:
            return self.names[int(y)]
        if self.op == 'compare':
            return 'Yes' if y else 'No'
        return float(y) if np.isfinite(y) else None

    def matches(self, pred, label):
        if isinstance(pred, str):
            return pred.strip().casefold() == label.strip().casefold()
        target = number(label)
        return pred is not None and target is not None and abs(pred-target) <= .05*abs(target)

    def correct(self, pred, truth):
        if self.names or self.op == 'compare':
            return pred == truth
        return abs(pred-truth) <= .05*abs(truth)


def norm(s):
    return ' '.join(re.findall(r"\w+(?:\.\d+)?", s.casefold().replace('’', "'")))


def mentions(labels, q):
    # Longest non-overlapping word spans. Never disambiguate with the answer.
    if len(labels) == 1:
        return []
    matches = []
    for i, name in enumerate(labels):
        token = norm(name)
        if not token or token in {'a', 'the', 'in', 'of', 'and', 'to', 'all'}:
            continue
        for m in re.finditer(r'(?<!\w)' + re.escape(token) + r'(?!\w)', q):
            matches.append((m.start(), m.end(), i))
    chosen = []
    for a, b, i in sorted(matches, key=lambda t: t[0]-t[1]):
        if any(a == c and b == d and i != j for c, d, j in chosen):
            return None
        if not any(a < d and b > c for c, d, _ in chosen):
            chosen.append((a, b, i))
    return sorted(chosen)


HIGH = r'\b(highest|largest|biggest|greatest|tallest|longest|maximum|max|peak|most)\b'
LOW = r'\b(lowest|smallest|least|minimum|min|shortest|tiniest)\b'
CMP = (r'\b(?:(more|greater|higher|larger|bigger|less|lower|smaller) th[ae]n'
       r'|(above|below|over|under|exceeds?|exceeding))\b')
SUM = r'\b(sum|add|total|combined|addition)\b'
AVG = r'\b(average|mean)\b'
DIFF = r'\b(differe?nce|different|gap|minus|fewer|how much more|how many more)\b'
RATIO = r'\b(ratio|divide|divided|how many times)\b'


def parse(s, query):
    q = norm(re.sub(r'(?<=\d),(?=\d{3}\b)', '', query))
    if re.search(r'\b(colou?r\w*|blue|green|red|brown|purple|black|grey|gray|pink|yellow|'
                 r'orange|navy|cyan|dotted|leftmost|rightmost|middle|first|last|second|third|'
                 r'\d+(?:st|nd|rd|th)|mode|median|product|multiply|times two|rounded|'
                 r'intersect\w*|increas\w*|decreas\w*|growth|decline|change|other than)\b', q):
        return
    rows, cols = s.rows, s.headers[1:]
    rm, cm = mentions(rows, q), mentions(cols, q)
    if rm is None or cm is None or any(a < d and b > c for a,b,_ in rm for c,d,_ in cm):
        return
    rr, cc = [m[2] for m in rm], [m[2] for m in cm]
    if len(set(rr)) != len(rr) or len(set(cc)) != len(cc):
        return
    # Do not treat words inside entity names as operators.
    for a,b,_ in rm + cm:
        q = q[:a] + '@' * (b-a) + q[b:]
    high, low = bool(re.search(HIGH, q)), bool(re.search(LOW, q))
    diff, ratio = bool(re.search(DIFF, q)), bool(re.search(RATIO, q))
    avg, total = bool(re.search(AVG, q)), bool(re.search(SUM, q))
    entity = re.search(r'\b(which|when|who|what (?:year|category|country|type|age|place|company|'
                       r'month|group|sector|region|does|option|name|occupied|response))\b', q)
    boolean = re.match(r'^(is|are|does|do|was|were|would|did)\b', q)
    count = re.search(r'\bhow many\b', q) and not (diff or ratio)
    if len(rr) > 1 and len(cc) > 1:
        return
    if re.search(r'\b(?:two|three|four|five|2|3|4|5) (?:largest|smallest|highest|lowest)\b'
                 r'|\b(?:largest|smallest|highest|lowest) (?:two|three|four|five|2|3|4|5)\b', q):
        return
    index = {ij: k for k, ij in enumerate(s.cells)}
    if len(rr) == 2 and (avg or total or high or low) and re.search(r'\b(from|between)\b', q):
        if all(re.fullmatch(r'\d{4}\*?', rows[i]) for i in rr):
            rr = list(range(min(rr), max(rr)+1))
    sel = [(i, j) for i in rr or range(len(rows)) for j in cc or range(len(cols))]
    if not sel or any(ij not in index for ij in sel):
        return
    ids = tuple(index[ij] for ij in sel)
    n = len(ids)
    line = len(rr or rows) == 1 or len(cc or cols) == 1
    cmp = re.search(CMP, q)
    if boolean or count:
        if not cmp or high or low or diff or ratio or not line or len(re.findall(CMP,q)) != 1:
            return
        if re.search(r'\band\b', q) and max(len(rr), len(cc)) < 2:
            return
        sign = -1 if cmp[1] in ('less','lower','smaller') or cmp[2] in ('below','under') else 1
        threshold = re.match(r'\s*(\d+(?:\.\d+)?)\b', q[cmp.end():])
        if count:
            if threshold and n > 1:
                return Program('count_gt' if sign > 0 else 'count_lt', ids, threshold=float(threshold[1]))
            return
        axis = rm if len(rr) > 1 else cm if len(cc) > 1 else []
        cut = sum(a < cmp.start() for a, _, _ in axis)
        if threshold:
            cut = n
        elif len(axis) != n or not 0 < cut < n:
            return
        if any(re.search(r'\band\b', part) and k < 2 for part, k in
               [(q[:cmp.start()], cut), (q[cmp.end():], n-cut)]):
            return
        weights = []
        for part, size, factor in [(q[:cmp.start()], cut, sign), (q[cmp.end():], n-cut, -sign)]:
            if size > 1 and not re.search(AVG+'|'+SUM, part):
                return
            if size:
                weights.extend([factor/size if re.search(AVG, part) else factor]*size)
        return Program('compare', ids, threshold=sign*float(threshold[1]) if threshold else 0.,
                       weights=tuple(weights))
    if high or low:
        if n < 2 or ratio or re.search(r'\b(all years|every year|each year|always|two years)\b', q):
            return
        if high and low:
            if not line:
                return
            if diff:
                return Program('range', ids)
            if total and not avg:
                return Program('extreme_sum', ids)
            return
        if diff or re.search(r'\b(sum|add|combined|average of|mean of)\b', q):
            return
        op = 'max' if high else 'min'
        if entity:
            if not line:
                return
            names = tuple(rows[i] if len(cc or cols)==1 else cols[j] for i,j in sel)
            if len(set(map(norm, names))) != n or not all(map(norm, names)):
                return
            return Program('arg'+op, ids, names)
        return Program(op, ids)
    if entity or (cmp and not (diff or ratio)):
        return
    if diff or ratio:
        if n != 2 or not line or (diff and ratio) or re.search(r'\b(sum|add|combined)\b', q):
            return
        if ratio and (max(len(rr), len(cc)) < 2 or re.search(r'\d\s*%', query)):
            return
        return Program('ratio' if ratio else 'diff', ids)
    if n == 1 and (rm or len(rows)==1) and (cm or len(cols)==1):
        if not re.search(r'\b(sum|add|combined|and|versus)\b', q):
            return Program('lookup', ids)
        return
    if n >= 2 and line and (avg or total):
        if re.search(r'\b(and|versus)\b', q) and max(len(rr),len(cc)) < 2:
            return
        if re.search(r'\b(two|three|four|five)\b', q):
            if re.search(r'\b(two|three|four|five)\b', q)[1] != {2:'two',3:'three',4:'four',5:'five'}.get(n):
                return
        return Program('mean' if avg else 'sum', ids)
