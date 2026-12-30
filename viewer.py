"""Export a standalone, local explorer using derived optical-flow magnitudes."""
from pathlib import Path
import base64
import json
import numpy as np
import pandas as pd
from data_kth import NAMES,ACTIONS,STEPS,WIDTH,HEIGHT,build_dataset

def create():
    out=Path('results')
    x,meta=build_dataset()
    test=meta[meta.split=='test']
    records=pd.read_csv(out/'predictions.csv')
    assert test.id.tolist()==records.id.tolist()
    config=json.loads((out/'config.json').read_text())
    stats=pd.read_csv(out/'metrics.csv')
    probs=np.load(out/'probabilities.npz')
    scores={m:np.round(10000*probs[m]).astype(int).tolist() for m in stats.model}
    pred={m:probs[m].argmax(1).tolist() for m in stats.model}
    # Fixed-scale 4-bit motion intensity. No camera images are stored.
    vel=x[test.index.to_numpy(),:,1:].astype('float32')
    speed=np.sqrt((vel*vel).sum(2))
    heat=np.rint(np.sqrt(np.clip(speed/1.6,0,1))*15).astype('uint8').ravel()
    packed=heat[::2]*16+heat[1::2]
    data=dict(heat=base64.b64encode(packed.tobytes()).decode(),n=STEPS,w=WIDTH,h=HEIGHT,
              selected=config['selected'],names=NAMES,models=stats.model.tolist(),
              probs=scores,pred=pred,metrics=stats.set_index('model').round(5).to_dict('index'),
              ids=test.id.tolist(),labels=[ACTIONS.index(a) for a in test.action],
              scenes=test.scene.tolist(),people=test.person.tolist())
    template=Path('viewer.template.html').read_text()
    Path('Activity_explorer.html').write_text(template.replace('/*DATA*/',json.dumps(data,separators=(',',':'))))

if __name__=='__main__':
    create()
