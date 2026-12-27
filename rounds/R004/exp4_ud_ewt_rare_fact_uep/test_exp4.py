"""Deterministic codec, alignment metric and guard tests using synthetic inputs."""
import random
import unittest
from run_exp4 import distance, guard
from wire import K,P,SIZE,compact,encode,receive,sources,count,GF,INV

class Tests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(20261228)
        self.data = bytes(rng.randrange(1,256) for _ in range(SIZE))
        self.src = sources(13,self.data)

    def test_guard(self):
        for path in ('x/holdout_locked/file','file-ud-test.conllu'):
            with self.assertRaises(ValueError):
                guard(path)

    def test_budget_and_tail(self):
        for k in range(1,K+1):
            for b in (0,1,2,5):
                self.assertLessEqual(100*count(k,b),b*k)
        self.assertEqual([count(K,b) for b in (0,1,2,5)],[0,1,2,5])
        for n in (1,59,60,61,4800,SIZE-1):
            src = sources(1,self.data[:n])
            self.assertTrue(all(len(p)==64 for p in src))
            self.assertEqual(b''.join(p[4:4+p[3]] for p in src),self.data[:n])

    def test_field_and_stripes(self):
        for i in range(1,256):
            self.assertEqual(GF[i][INV[i]],1)
        for r in (1,2,5):
            for arm in (1,2,3,4,5,9):
                extra = encode(self.src,[],arm,r,10,[0]*K)
                self.assertTrue(all(len(x)==64 for x in extra))
                for j,pkt in enumerate(extra):
                    if arm==1:
                        stripe = list(range(j,K,r))
                    else:
                        h = int.from_bytes(pkt[1:4],'big')
                        stripe = [(h>>s)&127 for s in (14,7,0)]
                    for i in stripe:
                        surviving = self.src[:i]+self.src[i+1:]
                        self.assertEqual(receive(surviving,extra,arm),self.data)
                        self.assertNotEqual(receive(surviving,extra[:j]+extra[j+1:],arm),self.data)
                    two = [p for i,p in enumerate(self.src) if i not in stripe[:2]]
                    self.assertNotEqual(receive(two,extra,arm),self.data)

    def test_compact_and_utf8(self):
        records = [(i,1,self.data[i*P+1:i*P+58]) for i in range(4)]
        for r in (1,2,5):
            extra = compact(13,records,r)
            self.assertTrue(all(len(x)==64 for x in extra))
            for j in range(r):
                got = receive([],extra[:j]+extra[j+1:] if r>1 else extra,6)
                for i in range(max(1,r-1)):
                    self.assertEqual(got[i*P+1:i*P+58],records[i][2])
            self.assertEqual(receive([],[],6),bytes(SIZE))
        split = '界'.encode()
        extra = compact(13,[(0,59,split[:1]),(1,0,split[1:])],2)
        self.assertEqual(receive([],extra[1:],6)[59:62],split)

    def test_word_edit_distance(self):
        rng = random.Random(20261228)
        for _ in range(300):
            a,b = [[rng.randrange(5) for _ in range(rng.randrange(90))] for _ in range(2)]
            u = list(range(len(a)+1))
            for i,y in enumerate(b,1):
                v = [i]
                for j,x in enumerate(a,1):
                    v.append(min(1+v[-1],1+u[j],u[j-1]+(x!=y)))
                u = v
            self.assertEqual(u[-1],distance(a,b))

if __name__=='__main__':
    unittest.main()
