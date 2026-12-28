"""Run python benchmark.py in this directory. Amplitude in source grid cells."""
from pathlib import Path
import csv
from multiprocessing import Pool
import numpy as np
from PIL import Image
from pixelgrid import recover
from test_pixelgrid import warp

def target(name):
    if name=='portrait':
        return np.array(Image.open(Path(__file__).resolve().parents[1]/"examples"/"MonaLisa-80.png").convert("RGB"))
    rng=np.random.default_rng(42)
    pal=np.array([[21,47,71],[35,93,120],[25,157,149],[90,201,163],[254,237,191],[250,183,85],[232,100,66],[153,64,89]],dtype='uint8')
    return pal[rng.integers(0,len(pal),(80,80))]

def test(case):
    name,k=case
    t=target(name)
    im=warp(t, k/100, pitch=12)
    row=dict(image=name,amplitude=k/100)
    for mode in ('uniform','adaptive'):
        rgba,info=recover(im,grid=(80,80),mode=mode)
        err=np.any(rgba[...,:3]!=t,axis=2)
        row[mode+'_errors']=int(err.sum())
        row[mode+'_pct']=round(100*(1-err.mean()),6)
        if name=='portrait':
            Image.fromarray(rgba[...,:3]).save('frames/'+mode+str(k)+'.png')
    auto=info['fft_estimates']
    row['auto_grid']='failed' if min(info['fft_strength'])<.12 or None in auto else '%dx%d'%tuple(auto)
    return row

if __name__=='__main__':
    Path('frames').mkdir(exist_ok=True)
    steps=sorted(set(range(0,301,5)) | set(range(35,86)) | set(range(115,136)) | set(range(225,246)))
    with Pool(5) as pool,open('accuracy.csv','w',newline='') as f:
        for i,row in enumerate(pool.imap(test,[(name,k) for name in ('portrait','mosaic') for k in steps])):
            if not i:
                writer=csv.DictWriter(f,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i%10==0: print(i,row,flush=True)
