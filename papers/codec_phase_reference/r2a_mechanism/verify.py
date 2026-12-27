"""Recheck the serialized release and the paths used for the landscape figure."""
from audit import *
out=json.loads(OUT.read_text())
assert out['protocol']['sha256']==manifest()['sha256']
a=out['audit']
for label,k in [('intact',CP),('mean_removed','zm'),('hidden_physical','hidden'),('F_plus','F_plus')]:
    e=np.array(a['err_rad'][k])
    assert e.shape==(1122,4)
    for db in DB:
        actual=phase_witness_metrics(e[DBS==db],db)
        saved=out['A2'][label]['by_snr_db'][str(db)]
        for field,v in actual.items():assert abs(v-saved[field])<1e-9
for j,sl in enumerate(out['A4']['landscapes']):
    assert sl['dataset']=='coco' and sl['db']==4
    axis=np.array(sl['axis_rad'])
    assert len(axis)==65 and axis[0]>-pi and axis[-1]==pi and (np.diff(axis)>0).all()
    for key in ['initial','true']:
        v=np.array(sl[key]['J'])
        assert v.shape==(65,65) and np.isfinite(v).all()
        assert tuple(sl[key]['minimum_ij'])==np.unravel_index(v.argmin(),v.shape)
        assert v[-1,-1]==sl[key]['exact_0_pi'][1][1]
    i=sl['index']
    np.testing.assert_array_equal(a['phi'][i],sl['truth'])
    np.testing.assert_array_equal(a['path'][i]+a['pool_four_rad'][i][53:],sl['path_rad'])
    good=(abs(np.array(sl['path_error_rad']))<pi/4).all(1)
    assert (not good[5]) and bool(good[8])==(j==0)
assert np.array(out['A4']['signed_m_pi']).shape==(1122,4,3)
assert out['A4']['divergence']['outcomes']==checkdiv()['outcomes']
assert '@@' not in (HERE/'report.md').read_text()
print('Verified release, provenance, phase metrics, shortlist transitions and landscape paths.')
