"""Experimental refinements of the pixelgrid strip solver. Coordinates in cells."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from pixelgrid import edge_maps, fit_axis, sample


def blur(d, sigma):
    return gaussian_filter(d, (sigma, sigma, 0), mode="nearest")


def pyramid(d):
    """Robust coarse-to-fine displacement pyramid, retaining full-pixel residuals."""
    estimate = None
    for scale in (4, 2, 1):
        level = blur(d, scale * .45)[::scale, ::scale]
        if estimate is None:
            estimate = level
            continue
        v, u = np.indices(level.shape[:2]) / 2
        prior = np.stack([map_coordinates(z, (v, u), order=1, mode="nearest")
                          for z in estimate.transpose(2, 0, 1)], -1)
        delta = level - prior
        # Different strips can lock onto adjacent cycles. Only transfer the
        # integer correction when the finer level disagrees by over half a cell.
        estimate = level - np.rint(delta)
    return estimate


def mesh(d):
    """Fit a 2-D vector displacement mesh by robust Laplacian relaxation.

    Adjacent nodes share a smoothness term. Both components share the same
    robust data weight, so a bad match on one axis weakens the anchor in both.
    """
    z = blur(d, 1.)
    for _ in range(12):
        residual = ((z-d)**2).sum(-1, keepdims=True)
        weight = .38 / (1 + residual/.055)
        neighbors = uniform_filter(z, size=(3,3,1), mode="nearest")
        z = (neighbors + weight*d) / (1 + weight)
    return z


def risk(d, raw, rgba):
    """Label-free risk score. Combines geometric and local color disagreement."""
    h,w = d.shape[:2]
    y,x = np.indices((h,w)) + .5
    v,u = (y+d[...,1])*rgba.shape[0]/h, (x+d[...,0])*rgba.shape[1]/w
    patches = [rgba[np.clip((v + j*rgba.shape[0]/h).astype(int),0,rgba.shape[0]-1),
                    np.clip((u + i*rgba.shape[1]/w).astype(int),0,rgba.shape[1]-1)]
               for i in (-.32,.32) for j in (-.32,.32)]
    spread = np.ptp(patches,axis=0).max(-1).astype(float)
    texture = np.minimum(1, spread/40)
    rough = np.linalg.norm(raw-blur(raw,1.25), axis=-1)
    disagreement = np.linalg.norm(d-raw, axis=-1)
    return 1 - np.exp(-1.3*texture-3*rough-1.5*disagreement)


def correct(d, score):
    """Use reliable neighbours as anchors for uncertain displacements."""
    weights = (1-score[...,None])**2 + .03
    prior = blur(d*weights,1.3)/blur(weights,1.3)
    return d + (prior-d)*score[...,None]**2


def lines(d, xbase, ybase, x, y):
    def convert(z, base, original):
        # Convert center offsets back to an ordered family of boundary curves.
        out = original.copy()
        out[:,1:-1] += (z[:,1:]+z[:,:-1]) * (.5*base[1])
        # Restore monotonicity with at least a quarter pitch between boundaries.
        margin = base*.25
        return np.maximum.accumulate(np.clip(out-margin,0,base[-1]*.75),axis=1)+margin
    return convert(d[...,0],xbase,x), convert(d[...,1].T,ybase,y)


def variants(rgba, grid, selected=None):
    """Yield variant name, RGBA output, pre-correction risk. No access to labels."""
    w,h=grid
    ih,iw=rgba.shape[:2]
    if not (2<=w<=iw//2 and 2<=h<=ih//2):
        raise ValueError("Expected at least two source pixels per cell and two cells per axis")
    ex,ey=edge_maps(rgba)
    x,y=fit_axis(ex,w,h,True),fit_axis(ey,h,w,True)
    bx,by=np.linspace(0,iw,w+1),np.linspace(0,ih,h+1)
    dx,dy=(x-bx)/bx[1],(y-by)/by[1]
    raw=np.stack([.5*(dx[:,1:]+dx[:,:-1]),.5*(dy[:,1:]+dy[:,:-1]).T],-1)
    for p in (False,True):
        if selected and not any(('P' in s)==p for s in selected):
            continue
        level=pyramid(raw) if p else raw
        for m in (False,True):
            key=('M' if m else '')+('P' if p else '')
            if selected and not {key or 'B',key+'C'}.intersection(selected):
                continue
            d=mesh(level) if m else level
            score=risk(d,raw,rgba)
            for c in (False,True):
                name=(key+('C' if c else '')) or 'B'
                if selected and name not in selected:
                    continue
                # Apply only changes in displacement. A zero change must leave
                # the original boundaries unchanged, including high frequencies.
                delta=(correct(d,score) if c else d)-raw
                lx,ly=(x,y) if name=='B' else lines(delta,bx,by,x,y)
                yield name,sample(rgba,lx,ly),score


if __name__=='__main__':
    import argparse
    from PIL import Image, ImageOps
    from pixelgrid import parse_grid
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source")
    cli.add_argument("--grid",type=parse_grid,required=True)
    cli.add_argument("--variant",choices=["B","M","P","C","MP","MC","PC","MPC"],default="MPC")
    cli.add_argument("--output",default="refined.png")
    cli.add_argument("--risk",help="Optional grayscale PNG. Bright pixels indicate high risk.")
    args=cli.parse_args()
    with Image.open(args.source) as im:
        rgba=np.array(ImageOps.exif_transpose(im).convert("RGBA"))
    rgba[rgba[...,3]==0]=0
    _,out,scores=next(variants(rgba,args.grid,{args.variant}))
    Image.fromarray(out).save(args.output,format="PNG")
    if args.risk:
        Image.fromarray(np.rint(scores*255).astype('uint8')).save(args.risk,format="PNG")
