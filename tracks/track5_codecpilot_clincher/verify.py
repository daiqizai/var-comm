"""Check the saved artifact against source rows and repeat pooled PSNR inference."""
import json
import numpy as np
from tier12_common import paired_bootstrap_ci
from protocol import SIZES, T1, CACHE, SWIN_DATA, load, FC, D, O, U, OG, OF, FLOW, WIENER
from summarize_track5 import OUTPUT, CONFIG, IMAGE

def main():
    root = json.loads(OUTPUT.read_text())
    json.dumps(root,allow_nan=False)
    results = root['experiments']
    assert set(results)==set(CONFIG)
    track1 = json.loads((T1/'cache'/'Rayleigh_6dB.json').read_text())
    stats = []
    for label,(proposed,dbs) in CONFIG.items():
        block = results[label]
        pooled = block['pooled']
        assert block['proposed']==proposed
        assert pooled['n_images']==(374 if label=='A' else 124)
        assert pooled['n_transmissions']==pooled['n_images']*len(dbs)
        methods = pooled['methods']
        chunks = []
        for name,ds in block['datasets'].items():
            n = SIZES[name] if label=='A' else min(100,SIZES[name])
            snr = []
            for db in dbs:
                sample = ds['by_snr_db'][str(db)]
                raw = sample['per_image']
                stats.append(raw['peak_GiB'])
                fields = raw['channel']
                if 'peak_fit_GiB' in fields:
                    stats.append(fields['peak_fit_GiB'])
                if label=='A':
                    ref = load(SWIN_DATA/f'metrics-{name}-{db}.pt')['B']
                    for k in [FC,D,O,U]:
                        for key in IMAGE:
                            np.testing.assert_array_equal(raw['metrics'][k][key],ref['metrics'][k][key].numpy())
                if label=='B':
                    assert np.all((.5<=np.array(fields['alpha']))&(np.array(fields['alpha'])<=1.8))
                    assert sample['methods'][OG]['gain_mae']==0
                    np.testing.assert_array_equal(fields['phase_rad'],results['A']['datasets'][name]['by_snr_db'][str(db)]['per_image']['channel']['phase_rad'][:n])
                if label=='C':
                    assert abs(np.mean(fields['impulse_rate'])-.08)<.005
                    assert abs(np.mean(fields['impulse_power'])-25)<1
                if label.startswith('D'):
                    assert sample['methods'][OF]['block_accuracy']==1
                    np.testing.assert_array_equal(fields['est_phase_rad'][FLOW],fields['est_phase_rad'][WIENER])
                    np.testing.assert_allclose(fields['gamma'],np.array(track1['gamma'])[fields['index']],rtol=1e-6)
                assert set(raw['metrics'])==set(methods)
                values = np.array([[raw['metrics'][m][k] for k in IMAGE] for m in methods])
                assert values.shape==(len(methods),5,n) and np.isfinite(values).all()
                snr.append(values)
            chunks.append(np.mean(snr,axis=0))
        values = np.concatenate(chunks,axis=-1)
        for i,m in enumerate(methods):
            np.testing.assert_allclose(values[i].mean(-1),[methods[m][k] for k in IMAGE],rtol=1e-9)
            if m!=proposed:
                diff = values[list(methods).index(proposed),0]-values[i,0]
                np.testing.assert_allclose([diff.mean(),*paired_bootstrap_ci(diff)],pooled['proposed_minus_baseline_ci95'][m]['psnr'],atol=1e-10)
        print(label,pooled['n_transmissions'],'paired rows verified')
    assert max(stats)<16
    print('Peak PyTorch reservation',max(stats),'GiB')

if __name__=='__main__':
    main()
