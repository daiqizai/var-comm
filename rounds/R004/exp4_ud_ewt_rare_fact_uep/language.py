"""Surface language model, evaluator alignment and balanced two-state trials."""
import hashlib, math, random, re
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np

SEED = 20261228
CATS = ('NUM','PROPN','NEG')
NEG = set("not n't no never neither nor none nothing nobody nowhere".split())
AFF = set("a an the some any every all both either and or always ever someone somebody something somewhere is are was were do does did can will have has had".split())
PRIORS = ('A0_Uniform','A1_Unigram','A2_Context5gram','A3_ShuffledContext')
def sha(b):
    return hashlib.sha256(b).hexdigest()

def norm(s):
    return s.casefold().replace('’',"'")

def documents(blob, rows, gold=False):
    byid = {}
    for section in blob.decode().split('# newdoc id = ')[1:]:
        key, body = section.split('\n',1)
        assert key not in byid
        byid[key] = body
    docs = []
    for meta in rows:
        key = meta['doc_id']
        sentences, text = [], []
        for part in byid[key].strip().split('\n\n'):
            words, labels = [], []
            line_text = None
            for line in part.splitlines():
                if line.startswith('# text = '):
                    line_text = line[9:]
                if not line.partition('\t')[0].isdigit():
                    continue
                w = line.split('\t',2)[1]
                words.append(w)
                if gold:
                    cols = line.split('\t')
                    labels.append(tuple(c for c in CATS if
                        (c!='NEG' and cols[3]==c) or
                        (c=='NEG' and ('Polarity=Neg' in cols[5] or norm(w) in NEG))))
            assert line_text and words
            text.append(line_text)
            sentences.append((words,labels))
        wire = '\n'.join(text).encode()
        assert (sha(wire),len(wire),len(sentences),sum(len(x) for x,_ in sentences)) == (
            meta['text_sha256'],meta['utf8_bytes'],meta['n_sentences'],meta['n_tokens']), key
        docs.append((key,wire+b'\n',sentences))
    return docs

def windows(words):
    seq = ['<s>']*2 + list(map(norm,words)) + ['</s>']*2
    for i in range(2,len(seq)-2):
        yield (seq[i-1],seq[i+1],seq[i-2],seq[i+2])

class LM:
    def __init__(self, train):
        self.freq, self.chars = Counter(),Counter()
        self.tables = defaultdict(Counter)
        for _,wire,sents in train:
            self.chars.update(wire.decode())
            for words,_ in sents:
                for w,c in zip(map(norm, words),windows(words)):
                    self.freq[w] += 1
                    for n in range(1,5):
                        self.tables[c[:n]][w] += 1
        self.mass = {c:sum(t.values())+len(t) for c,t in self.tables.items()}
        total = sum(self.freq.values())+1
        self.uni = {w:n/total for w,n in self.freq.items()}
        self.unk = 1/total
        self.mode = self.freq.most_common(1)[0][0]
        self.width = round(sum(self.chars.values())/sum(self.freq.values()))
    def unigram(self,w):
        return self.uni.get(w,self.unk)
    def prob(self,w,c):
        p = self.unigram(w)
        for n in range(1,5):
            k = c[:n]
            t = self.tables.get(k)
            if not t:
                break
            p = (t[w]+len(t)*p)/self.mass[k]
        return p
    @lru_cache(maxsize=120000)
    def predict(self,c,mix):
        # All nonzero backoff terms add to a nonnegative scaled unigram.
        # Only the first-order support and global mode can win.
        if (c[0],) not in self.tables:
            return self.mode,self.uni[self.mode]
        masses = []
        for n in range(1,5):
            k = c[:n]
            if k not in self.tables:
                break
            masses.append((self.tables[k],self.mass[k]))
        scores = Counter()
        a = 1-mix
        for t,z in reversed(masses):
            b = a/z
            for w,v in t.items():
                scores[w] += b*v
            a = b*len(t)
        scores[self.mode] += 0
        return max(((w,s+(a+mix)*self.uni[w]) for w,s in scores.items()),key=lambda x:x[1])

def align(docs,lm, gold):
    """Offline offsets. Whitespace is retained in wire, excluded from UD forms."""
    data, spans, facts = bytearray(), [], []
    sid = 0
    for d,(_,wire,sents) in enumerate(docs):
        a = pos = len(data)
        data.extend(wire)
        for words,labels in sents:
            for j,(surface,c) in enumerate(zip(words,windows(words))):
                while data[pos] in b' \t\n\r':
                    pos += 1
                end = pos+len(surface.encode())
                assert data[pos:end]==surface.encode(),(d,sid,surface)
                w = norm(surface)
                count = lm.freq[w]
                st = 'OOV' if not count else 'R' if count<=2 else 'C' if count>=20 else 'mid'
                facts.append((d,sid,pos,end,w,st,labels[j] if gold else (),c))
                pos = end
            sid += 1
        spans.append((a,len(data)))
    return bytes(data),spans,facts

def tune_receiver(lm,tokens):
    candidates = []
    for mix in (0.,.15,.45,.8):
        guesses = [(lm.predict(c,mix),w) for _,_,_,_,w,_,_,c in tokens]
        for threshold in (0.,.05,.15,.3):
            loss = sum(.85 if p<threshold else int(pred!=w) for (pred,p),w in guesses)
            candidates.append([loss/len(tokens),mix,threshold])
    _,mix,t = min(candidates)
    return dict(unigram_mix=mix,abstain=t,grid=candidates)

def stage_a(lm,tokens,n):
    rng = random.Random(SEED)
    pools = defaultdict(set)
    for _,_,_,_,w,st,cats,_ in tokens:
        for cat in cats:
            pools[cat,st].add(w)
        if w in AFF and st=='C':
            pools['AFF','C'].add(w)
    pools = {k:sorted(v) for k,v in pools.items()}
    # Permute all windows bijectively. A cyclic shift of shuffled
    # sentence groups by at least the longest group forbids self matches.
    contexts = defaultdict(list)
    for i,t in enumerate(tokens):
        contexts[t[1]].append(i)
    ids = list(contexts)
    rng.shuffle(ids)
    for indices in contexts.values():
        rng.shuffle(indices)
    order = [i for sid in ids for i in contexts[sid]]
    width = max(map(len,contexts.values()))
    shift = rng.randint(width,len(order)-width)
    shuffled = dict(zip(order,order[shift:]+order[:shift]))
    assert all(tokens[i][1]!=tokens[j][1] for i,j in shuffled.items())
    out = [defaultdict(lambda:np.zeros((4,4))) for _ in range(n)]
    for token_id,(d,sid,_,_,w,st,cats,c) in enumerate(tokens):
        for cat in cats:
            trials = []
            if st in ('R','C','OOV'):
                opposite = pools.get((cat,'R' if st=='C' else 'C'))
                if opposite:
                    u = rng.choice(opposite)
                    trials.append((('OOV_' if st=='OOV' else '')+cat,
                                   u if st=='C' else w,w if st=='C' else u))
            if cat=='NEG':
                trials.append(('NEG_vs_affirmative',w,rng.choice(pools['AFF','C'])))
            for group,r,h in trials:
                sc = tokens[shuffled[token_id]][-1]
                for j,ctx in enumerate((None,None,c,sc)):
                    a,b = ((1.,1.) if j==0 else (lm.unigram(r),lm.unigram(h)) if j==1
                           else (lm.prob(r,ctx),lm.prob(h,ctx)))
                    # Erasure likelihood = 1 in both trials, lambda = 1.
                    pc = b/(a+b)
                    # Average the two deterministic orders for MAP ties.
                    mc = 1. if b>a else 0. if b<a else .5
                    for g in ([group,'pooled'] if group in CATS else [group]):
                        out[d][g][j] += (pc,1-pc,mc,1-mc)
    return [{k:v.tolist() for k,v in x.items()} for x in out],{
        cat:{st:len(pools.get((cat,st),())) for st in ('R','C','OOV','mid')} for cat in CATS}
