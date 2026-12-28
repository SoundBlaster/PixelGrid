"""Send the identical source bytes to the compiled TS for comparison."""
from benchmark import target, warp
import csv,sys
with open('benchmarks/accuracy.csv') as f:
    for case in csv.DictReader(f):
        t=target(case['image'])
        im=warp(t,float(case['amplitude']),12)
        sys.stdout.buffer.write(t.tobytes()+im.convert('RGBA').tobytes())
