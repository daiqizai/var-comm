"""Local regression tests. No data files required."""
import unittest

import numpy as np

from packets import read_table, budget, encode, decode, receive
from questions import Program, parse
from receiver import certificate, decisions, forecast, terminal, KILLER, TRUE, SWAP


class TestPackets(unittest.TestCase):
    def test_round_trip(self):
        s,x = read_table('Key,P,Q\nÁ,"$ 1,200",5%\nBeta,0,5%\nGamma,nan,5%\n'.encode())
        np.testing.assert_array_equal(x,[1200,5,0,5,5])
        z,a,b = encode(s,x)
        self.assertEqual(len(a), len(b))
        info = budget(s,x,(z,a,b))
        self.assertEqual(info['bits_Z_indices'],10)
        self.assertEqual(info['bits_Z_pad'],6)
        self.assertEqual(info['bits_B_pad'],8)
        self.assertEqual(info['bits_Z'],info['bits_Z_header']+16)
        schema,l,h = decode(z)
        self.assertEqual(s,schema)
        np.testing.assert_array_equal(h-l,[300,0,300,0,0])
        for mask in range(4):
            lo,hi = receive(l,h,a if mask&1 else None,b if mask&2 else None)
            self.assertTrue(np.all((lo<=x)&(x<=hi)))
            sent = mask & (1 << (np.arange(len(x))%2))
            np.testing.assert_allclose(hi-lo,(h-l)/np.where(sent,256,1))

    def test_visible(self):
        s,x = read_table(b'Name,Sales\nAlpha,0\nBeta,35\nGamma,78\nDelta,100\n')
        z,a,b = encode(s,x)
        z2,a2,b2 = encode(s,np.array([0.,43.,94.,100.]))
        self.assertEqual(z,z2)
        self.assertNotEqual(a,a2)
        self.assertNotEqual(b,b2)
        q = 'What is the value of Beta?'
        self.assertEqual(terminal(z,q,a),terminal(z2,q,a2))
        self.assertNotEqual(terminal(z,q,None,b),terminal(z2,q,None,b2))
        f = forecast(z,q)
        self.assertEqual(f['unresolved'],[0,1])
        d = decisions(f,(.9,.2))[1]
        self.assertAlmostEqual(d[KILLER],.05)
        self.assertLess(d[TRUE],d[SWAP])
        self.assertEqual(d[SWAP],decisions(f,(.2,.9))[1][TRUE])


class TestPrograms(unittest.TestCase):
    def test_grammar(self):
        s,x = read_table(b'Country,Sales\nBrazil,10\nChile,15\nSpain,25\n')
        tests = [('What is the value of Chile?',15),
                 ('Which country has highest sales?', 'Spain'),
                 ('Which country has lowest sales?', 'Brazil'),
                 ('What is the difference between Spain and Chile?',10),
                 ('What is the sum of Brazil and Chile?',25),
                 ('What is the average of Spain and Chile?',20),
                 ('What is the ratio of Spain to Brazil?',2.5),
                 ('Is Brazil lower than Spain?', 'Yes'),
                 ('Is the sum of Brazil and Chile higher than Spain?', 'No'),
                 ('How many countries exceed 12?',2)]
        for q,expected in tests:
            with self.subTest(q=q):
                p = parse(s,q)
                self.assertEqual(p.render(p.predict(x[list(p.ids)])),expected)
        self.assertIsNone(parse(s,'What is the value of the blue bar?'))
        dup,_ = read_table(b'Country,Sales\nBrazil,10\nBrazil,15\nSpain,25\n')
        self.assertIsNone(parse(dup,'What is the value of Brazil?'))

    def test_bounds(self):
        def check(op,a,b,**kwargs):
            p = Program(op,tuple(range(len(a))),**kwargs)
            return certificate(p,np.array(a,dtype=float),np.array(b,dtype=float))
        self.assertTrue(check('lookup',[100],[110])[0])
        self.assertFalse(check('lookup',[99],[109])[0])
        self.assertFalse(check('ratio',[1,-1],[2,1])[0])
        self.assertEqual(check('range',[0,4],[10,5])[2]['bounds'],[0,6])
        self.assertTrue(check('argmax',[4,2],[5,3],names=('a','b'))[0])
        self.assertFalse(check('argmax',[3,2],[5,3],names=('a','b'))[0])
        self.assertTrue(check('compare',[1,2],[2,3],weights=(1,-1))[0])
        self.assertFalse(check('compare',[1,2],[3,3],weights=(1,-1))[0])


if __name__=='__main__':
    unittest.main()
