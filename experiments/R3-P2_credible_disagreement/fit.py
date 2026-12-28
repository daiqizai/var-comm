import pickle
import numpy as np
import views
from inputs import TRAIN, SPEAKERS


def freeze(name, model):
    with open(f'frozen/{name}.pkl','wb') as f:
        pickle.dump(model,f,protocol=5)


def fit(data):
    rows = data.read(TRAIN,15095)
    x, labels = views.text_data(rows)
    assert len(views.ROUTE)==75 and views.ROUTE < set(labels) and len(set(labels))==151
    tr, cal = views.split(labels)
    print('text train/cal',len(tr),len(cal),flush=True)
    model = views.train_text(x[tr],labels[tr])
    freeze('text',model)
    pred = views.predict_text(model,x[cal],labels[cal])
    splits = {'text':dict(model_train=tr.tolist(),cal_fit=cal.tolist())}
    for name,a in pred.items():
        print(name, (a[1:]==a[0]).mean(1),flush=True)
    print('audio features',flush=True)
    files, spk, digits, features = data.speech()
    for speaker in SPEAKERS+['all']:
        idx = np.flatnonzero(spk!=speaker)
        name = 'speech_'+speaker
        # Nested LOSO. Each likelihood observation comes from a speaker unseen
        # by the model that produced it, including inside each outer fold.
        folds, predictions = [], []
        for inner in np.unique(spk[idx]):
            tr = idx[spk[idx]!=inner]
            cal = idx[spk[idx]==inner]
            folds.append(dict(model_train=files[tr].tolist(),cal_fit=files[cal].tolist()))
            model = views.train_audio(features,digits,tr)
            predictions.append(views.predict_audio(model,features,digits,cal))
        freeze(name,views.train_audio(features,digits,idx))
        splits[name]=dict(model_train=files[idx].tolist(),inner=folds)
        pred[name]=np.hstack(predictions)
        print(name,(pred[name][1:]==pred[name][0]).mean(1),flush=True)
    return pred,splits,(files,spk,digits,features)
