import guard
import numpy as np
from representation import data,features
from run_stage_c import fold_run

# Replace the entire held-out signal with independent noise. This may change
# losses, but must leave every recorded training choice and bit map invariant.
if __name__ == '__main__':
    X,ids,act,folds = data()
    rng = np.random.default_rng(712)
    results = []
    for scope in ['locomotion','raw_locomotion']:
        keep = act<=3
        x,i,k = X[keep],ids[keep],folds[keep]
        w = (k!=0)/np.bincount(i)[i]/18
        noisy = x.copy()
        noisy[k==0] = rng.normal(size=noisy[k==0].shape)
        original = features(x,w,scope.startswith('raw'))
        changed = features(noisy,w,scope.startswith('raw'))
        for j in [0,1,3,4]:
            np.testing.assert_array_equal(original[j][k!=0],changed[j][k!=0])
        assert original[-1]==changed[-1]
        first,second = [],[]
        assert fold_run(x,i,k,0,scope,first)==fold_run(noisy,i,k,0,scope,second)
        assert first!=second
        # At fixed training fit, changing only the final sample cannot affect
        # any remote lag. Raw controls end at anchors no later than 127.
        edited = x.copy()
        edited[k==0,-1,:] += 10
        again = features(edited,w,scope.startswith('raw'))
        np.testing.assert_array_equal(original[1],again[1])
        results.append(dict(scope=scope,fold=0,train_choices_unchanged=True,
                            lag_buffer_invariant_to_last_sample=True))
    guard.save('freeze_check.json',results)
    guard.done = True
