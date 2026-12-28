"""Run from benchmarks with PYTHONPATH=.. . Reuse a single strip fit per input."""
from benchmark import target, warp
from refine import variants
from multiprocessing import Pool
from PIL import Image
from pathlib import Path
import csv
import numpy as np
from scipy.stats import rankdata


def run(case):
    image=case['image']
    amp=float(case['amplitude'])
    truth=target(image)
    rgba=np.asarray(warp(truth,amp,12).convert("RGBA"))
    rows=[]
    for variant,out,score in variants(rgba,(80,80)):
        bad=(out[...,:3]!=truth).any(axis=2)
        n=int(bad.sum())
        if variant=='B':
            assert n==int(case['adaptive_errors']),case
        # Compare ranking with remaining errors (pre-correction for non-C rows).
        ranks=rankdata(score.ravel()).reshape(score.shape)
        auc=(ranks[bad].sum()-n*(n+1)/2)/(n*(6400-n)) if 0<n<6400 else ''
        top=np.argsort(score.ravel(),kind='stable')[-640:]
        hits=int(bad.ravel()[top].sum())
        rows.append(dict(image=image,amplitude=amp,variant=variant,errors=n,
                         accuracy=100*(6400-n)/6400,auc=auc,hits_top10=hits))
        if amp in (.69,1.,1.5,2.,2.4,3.):
            stem='frames/'+image+str(round(amp*100))+variant
            Image.fromarray(out[...,:3]).save(stem+'.png')
            Image.fromarray(np.uint8(score*255)).save(stem+'-risk.png')
    return rows


if __name__=='__main__':
    Path('frames').mkdir(exist_ok=True)
    with open('accuracy.csv') as f:
        cases=list(csv.DictReader(f))
    with Pool(5) as pool,open('ablation.csv','w',newline='') as f:
        for i,results in enumerate(pool.imap(run,cases)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=results[0])
                writer.writeheader()
            writer.writerows(results)
            f.flush()
