"""Summarize completed runs in this folder. All amplitudes have units of cells."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

data=list(csv.DictReader(open('ablation.csv')))
cases=list(csv.DictReader(open('accuracy.csv')))
keys=['B','M','P','C','MP','MC','PC','MPC']
names=['Базовый','Сетка 2D','Пирамида','Коррекция по риску','Сетка + пирамида','Сетка + риск','Пирамида + риск','Все три']
assert len(data)==8*len(cases)==2128
stats={}
for image in ('portrait','mosaic'):
    for code in keys:
        rows=[r for r in data if r['image']==image and r['variant']==code]
        a=np.array([float(r['accuracy']) for r in rows])
        x=np.array([float(r['amplitude']) for r in rows])
        assert len(x)==133 and (np.diff(x)>0).all()
        n=sum(int(r['errors']) for r in rows)
        mean=np.sum((a[1:]+a[:-1])*.5*np.diff(x))/3
        auc=np.mean([float(r['auc']) for r in rows if r['auc']])
        recall=sum(int(r['hits_top10']) for r in rows)/n
        stats[image,code]=dict(image=image,variant=code,area_mean=round(mean,6),
            first_error=x[a<100][0],mean_auc=round(auc,5),top10_recall=round(recall,5))
with open('summary.csv','w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=stats['portrait','B'])
    writer.writeheader()
    writer.writerows(stats.values())

bg='#f6f6f1'
ink='#172e34'
teal='#006f6d'
rust='#b44720'
def text(x,y,s,size=30,col=ink,bold=False,anchor='lt'):
    font=ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',size)
    d.text((x,y),s,fill=col,font=font,anchor=anchor)
def fmt(v,n=2):
    return f'{v:.{n}f}'.replace('.',',')
img=Image.new('RGB',(1510,915),bg)
d=ImageDraw.Draw(img)
text(44,40,'Что меняют три доработки',52,bold=True)
text(46,116,'Средняя точность по диапазону 0–3 ячейки и разница с базовым методом в п. п.',30)
for j,(image,title) in enumerate([('portrait','Портрет'),('mosaic','Мозаика')]):
    x=464+528*j
    text(x,204,title,34,teal,True)
    text(x+460,211,'Δ, п. п.',24,ink,False,'rt')
    base=stats[image,'B']['area_mean']
    for i,key in enumerate(keys):
        y=266+i*72
        if not j:
            if i in (0,7): d.rectangle((24,y-16,1486,y+51),fill='#e2ede9')
            text(48,y,names[i],29,bold=i in (0,7))
        value=stats[image,key]['area_mean']
        text(x,y,fmt(value)+'%',29,bold=i in (0,7))
        if i:
            end=x+300
            d.rectangle((end-140*(base-value),y+4,end,y+24),fill=rust)
            text(x+460,y,fmt(value-base,3).replace('-','−'),28,rust,True,'rt')
text(48,861,'266 входов × 8 вариантов   /   Размер сетки задан   /   Единый масштаб полос',25)
img.save('PixelGrid-Ablation.png')
img=Image.new('RGB',(1520,954),bg)
d=ImageDraw.Draw(img)
text(36,28,'Где помогает карта риска',46,bold=True)
for j,label in enumerate(['Эталон','Базовый метод','Риск до коррекции','Ошибки метода']):
    text(36+j*372,107,label,28,ink,True)
for i,(name,k,title) in enumerate([('portrait',100,'Портрет · 1,00'),('mosaic',240,'Мозаика · 2,40')]):
    from benchmark import target
    t=target(name)
    pre='frames/'+name+str(k)+'B'
    b=np.array(Image.open(pre+'.png'))
    score=np.array(Image.open(pre+'-risk.png'))/255
    def tint(v):
        return np.uint8(np.array([231,235,227])*(1-v[...,None])+np.array([191,43,25])*v[...,None])
    for j,im in enumerate([t,b,tint(score),tint((b!=t).any(-1).astype(float))]):
        img.paste(Image.fromarray(im).resize((352,352),0),(36+j*372,152+i*402))
    text(36,515+i*402,title+'    ·    Чем темнее красный, тем выше риск. Справа отмечены все несовпадения RGB.',21)
img.save('PixelGrid-Risk.png')
