from base import *
from design import *
def snapshot():
    dev={dev_id(c):json.loads(Path('dev',dev_id(c)+'.json').read_text()) for c in cells()}
    for key,row in dev.items():
        assert row['prediction']==classify(row['Pi_Flip_SNR'],row['Local_Curvature_Kappa'])
    return dict(rule=RULE,cells=[label(c) for c in cells()],dev=dev,
                files={p:sha(p) for p in ['base.py','conv.py','dev.py','design.py','train.py','standard.pt','odd.pt','stats.pt','prepare.py']})
if __name__=='__main__':
    path=Path('predictions.json')
    data=snapshot()
    if path.exists(): assert json.loads(path.read_text())==data
    else: dump(data,path)
    print('prediction manifest',sha(path),len(data['dev']))
