"""Independent integration over the absolute difference of two uniform draws."""
import guard
import numpy as np
from scipy.integrate import quad_vec


def integrate(width, folded):
    def integrand(t):
        value = np.zeros(3)
        for offset in ([0, np.pi/2] if folded else [0]):
            d = t*width + offset
            value += np.array([6-2*np.cos(2*d)-4*np.cos(4*d),
                               2-2*abs(np.cos(d)), 1-np.cos(2*d)])
        return 2*(1-t)*value/(2 if folded else 1)
    return quad_vec(integrand, 0, 1, epsabs=1e-13, epsrel=1e-13)[0]


def run():
    rows = []
    for m in (1,2,4,8,16,32,64):
        w = np.pi/(2*m)
        closed = [6-4*np.sinc(2*w/np.pi)**2,
                  2-2*(1-np.cos(w)+w-np.sin(w))/w**2, 1.]
        numeric = integrate(w, True)
        np.testing.assert_allclose(closed, numeric, rtol=0, atol=1e-12)
        rows.append(dict(m=m, bits=m.bit_length()-1, closed=closed, quadrature=numeric.tolist()))
    change = np.array(rows[-1]['closed'])/rows[0]['closed']-1
    v = np.pi/4
    direct = [6-2*np.sinc(v/np.pi)**2-4*np.sinc(2*v/np.pi)**2,
              2-4*(1-np.cos(v))/v**2, 1-np.sinc(v/np.pi)**2]
    np.testing.assert_allclose(direct, integrate(v,False), rtol=0, atol=1e-12)
    ratio = rows[2]['closed'][1]/direct[1]
    assert abs(direct[0]-rows[2]['closed'][0]) < 1e-12
    theta = np.arange(4)*v
    d = theta[:,None]-theta
    axis = 2-2*abs(np.cos(d))
    z = np.array([1,-1,1,-1])
    witness = [z@a@z for a in (axis, 1-np.cos(2*d), np.sqrt(axis))]
    np.testing.assert_allclose(witness, [3.3137085,0,-.4660807], rtol=0, atol=5e-8)
    np.testing.assert_allclose([*change,ratio], [-.666131,.364781,0,8.7660067],
                               rtol=0,atol=5e-7)
    result = dict(columns=['mse','axis','cnd'],folded=rows, change=change.tolist(),
                  direct4=direct, direct4_quad=integrate(v,False).tolist(),
                  ratio=ratio, witness_axis_cnd_sqrt=witness)
    guard.save('stage_a_summary.json',result)
    print(change,ratio,witness)


if __name__ == '__main__':
    run()
