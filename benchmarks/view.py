from benchmark import *
import base64,json,io
rows=[r for r in csv.DictReader(open('accuracy.csv')) if r['image']=='portrait']
def encode(im):
    f=io.BytesIO()
    im.save(f,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()
t=target('portrait')
for row in rows:
    k=round(100*float(row['amplitude']))
    row['images']=[encode(warp(t,k/100))]
    row['masks']=[]
    for key in ('uniform','adaptive'):
        im=Image.open(f'frames/{key}{k}.png')
        row['images'].append(encode(im))
        a=np.array(im)
        mask=(a!=t).any(-1)
        assert mask.sum()==int(row[key+'_errors'])
        a[~mask]=(a[~mask]*.32+160).astype('uint8')
        a[mask]=[207,32,68]
        row['masks'].append(encode(Image.fromarray(a)))
html=open('template.html').read().replace('DATAHERE',json.dumps(rows,separators=(',',':')))
open('PixelGrid-Explorer.html','w').write(html)
