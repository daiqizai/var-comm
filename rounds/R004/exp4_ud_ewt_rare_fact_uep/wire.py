"""CPU-only systematic packet codecs. Decoding has no access to source annotations."""
import math, re, random
from functools import lru_cache
import numpy as np
from language import SEED, NEG, norm

K, P = 104,60
SIZE = K*P
BUDGETS = (1,2,5)
ARMS = ['T0_Unprotected','T1_Equal_RS','T2_Random_UEP','T3_Regex_UEP',
        'T4_Surprisal_UEP','T5_Packet_Joint_RS_UEP','T6_Subpacket_Compact_UEP',
        'T7_Equal_Plus_RxCalib','T8_BestUEP_Plus_RxCalib','T_oracle_gold']
CHANNELS = {('iid' if L==1 else 'GE'+str(L))+'_'+str(p): (p/100,L)
            for L in (1,3,2,4) for p in (5,10)}
def count(k,b):
    return k*b//100

def masks(block,k,ch):
    p,L = CHANNELS[ch]
    rng = np.random.default_rng([SEED,block,list(CHANNELS).index(ch)])
    u = rng.random((8,k+5))
    bad = u<p
    if L>1:
        for j in range(1,k+5):
            bad[:,j] = u[:,j]<np.where(bad[:,j-1],1-1/L,p/(L*(1-p)))
    return bad

# GF(256), primitive modulus 0x11d. A single Cauchy check row per
# disjoint stripe is an [m+1,m] systematic MDS code.
def multiply(x,y):
    s = 0
    while y:
        if y&1:
            s ^= x
        x = (x<<1) ^ (0x11d if x&128 else 0)
        y >>= 1
    return s

GF = [bytes(multiply(i,j) for j in range(256)) for i in range(256)]
INV = [0]+[row.index(1) for row in GF[1:]]
def parity(indexed,acc=0):
    for i,payload in indexed:
        acc ^= int.from_bytes(payload.translate(GF[INV[i+1]]),'little')
    return acc.to_bytes(P,'little')

def sources(bid,buf):
    return [bid.to_bytes(2,'big') + bytes([i,len(x)]) + x.ljust(P,b'\0')
            for i,x in enumerate(buf[a:a+P] for a in range(0,len(buf),P))]

def features(lm,data):
    # Full-stream sender tokenization permits cross-packet and UTF-8 splits.
    text = data.decode()
    last = offset = 0
    blocks = [[] for _ in range(math.ceil(len(data)/SIZE))]
    for match in re.finditer(r"\w+(?:['’]\w+)*|[^\s\w]",text):
        gap = text[last:match.start()]
        offset += len(gap.encode())
        x = match[0]
        w = norm(x)
        flag = int(any(z.isdigit() for z in x) or w in NEG or w.endswith("n't") or
                   (x[0].isupper() and last>0 and '\n' not in gap))
        s = -math.log2(lm.unigram(w))
        b = x.encode()
        end = offset+len(b)
        while offset<end:
            i,t = divmod(offset,P)
            m = min(end-offset,P-t,57)
            blocks[i//K].append((i%K,t,data[offset:offset+m],s,flag))
            offset += m
        last = match.end()
    return blocks

def compact(bid,ranked,r):
    # r-1 independently readable data tables plus one erasure parity.
    rows = [bytearray() for _ in range(max(1,r-1))]
    for i,t,x in ranked:
        for row in rows:
            if len(row)+3+len(x)<=P:
                row.extend(bytes([i,t,len(x)])+x)
                break
    tables = [bytes(row).ljust(P,b'\0') for row in rows]
    if r>1:
        tables.append(parity(enumerate(tables)))
    return [bytes([bid,j,len(rows),r])+v for j,v in enumerate(tables)]

def encode(src,feats,arm,r,weight,oracle=None):
    if r==0:
        return []
    bid,k = src[0][1],len(src)
    if arm==6:
        ranked = sorted(feats,key=lambda x:x[3]+weight*x[4],reverse=True)
        return compact(bid,[x[:3] for x in ranked],r)
    order = list(range(k))
    if arm==2:
        random.Random(SEED+bid).shuffle(order)
    elif arm==9:
        order.sort(key=lambda i:-oracle[i])
    elif arm!=1:
        risk = [0.]*k
        for i,t,x,s,f in feats:
            risk[i] += f if arm==3 else s if arm==4 else s+weight*f
        order.sort(key=lambda i:-risk[i])
    extra = []
    for j in range(r):
        if arm==1:
            indices = order[j::r]
            header = bytes([bid,j,k,r])
        else:
            indices = order[3*j:3*j+3]
            h = (j<<21) | (indices[0]<<14) | (indices[1]<<7) | indices[2]
            header = bytes([bid])+h.to_bytes(3,'big')
        extra.append(header+parity((i,src[i][4:]) for i in indices))
    return extra

def receive(source,checks,arm):
    """Separate streams are identified by scheduled time slots, not a side map."""
    buf = bytearray(SIZE)
    seen = set()
    for pkt in source:
        i = pkt[2]
        buf[i*P:(i+1)*P] = pkt[4:]
        seen.add(i)
    if arm==6 and checks:
        n,r = checks[0][2:4]
        tables = {p[1]:p[4:] for p in checks}
        missing = set(range(n))-tables.keys()
        if len(missing)==1 and r>1 and n in tables:
            i = missing.pop()
            tables[i] = parity(((q,x) for q,x in tables.items() if q<n),
                               int.from_bytes(tables[n],'little')).translate(GF[i+1])
        for q,row in tables.items():
            if q==n:
                continue
            j = 0
            while j+3<=P and row[j+2]:
                i,t,size = row[j:j+3]
                assert t+size<=P and j+3+size<=P
                if i not in seen:
                    buf[i*P+t:i*P+t+size] = row[j+3:j+3+size]
                j += 3+size
    elif arm!=6:
        for packet in checks:
            if arm==1:
                j,k,r = packet[1:4]
                group = range(j,k,r)
            else:
                h = int.from_bytes(packet[1:4],'big')
                group = [(h>>n)&127 for n in (14,7,0)]
            missing = [i for i in group if i not in seen]
            if len(missing)==1:
                i = missing[0]
                rem = parity(((q,bytes(buf[q*P:(q+1)*P])) for q in group if q!=i),
                             int.from_bytes(packet[4:],'little'))
                buf[i*P:(i+1)*P] = rem.translate(GF[i+1])
                seen.add(i)
    return bytes(buf)

def infer(lm,received,mix,threshold):
    """Fill NUL runs without token boundaries. A space marks abstention."""
    out = bytearray(received)
    active = bytearray(len(out))
    for hole in re.finditer(b'\0+',received):
        a,b = hole.span()
        left = received[max(0,a-96):a].split(b'\0')[-1].decode(errors='ignore')
        right = received[b:b+96].split(b'\0')[0].decode(errors='ignore')
        l = ['<s>']*2+norm(left.split('\n')[-1]).split()
        r = norm(right.split('\n')[0]).split()+['</s>']*2
        # Predict alternately inward from both edges with bidirectional cloze.
        parts,back = [],[]
        for j in range(max(1,round((b-a)/lm.width))):
            w,p = lm.predict((l[-1],r[0],l[-2],r[1]),mix)
            if p<threshold:
                break
            if j%2:
                back.append(w)
                r.insert(0,w)
            else:
                parts.append(w)
                l.append(w)
        x = ' '.join(parts+back[::-1]).encode()[:b-a]
        x = x.decode(errors='ignore').encode().ljust(b-a,b' ')
        out[a:b] = x
        active[a:b] = x.translate(ACTIVE)
    return bytes(out),bytes(active)
ACTIVE = bytes(int(i>32) for i in range(256))
