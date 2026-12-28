from benchmark import *
from PIL import ImageDraw,ImageFont
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
rows=list(csv.DictReader(open('accuracy.csv')))
ink='#192e39';green='#00796e';orange='#c4501f';bg='#f9f8f4'
plt.rcParams.update({'font.size':14,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
fig,axs=plt.subplots(2,1,figsize=(11,8.8),dpi=150,facecolor=bg)
fig.subplots_adjust(top=.84,left=.084,right=.965,hspace=.56,bottom=.105)
fig.text(.025,.942,'Точность восстановления сетки',size=24,weight='bold')
for idx,(ax,n,ttl) in enumerate(zip(axs,['portrait','mosaic'],['Портрет','Цветная мозаика'])):
 data=[r for r in rows if r['image']==n]
 x=[float(r['amplitude']) for r in data]
 ax.set_facecolor(bg);ax.set_xlim(-.01,3.03);ax.set_ylim((69,102) if not idx else (0,106))
 ax.set_yticks([70,80,90,100] if not idx else [0,25,50,75,100])
 ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:.0f}%'))
 ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'.replace('.',',')))
 ax.grid(axis='y',color='#cdd5d3',lw=.85);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
 ax.set_title(ttl,loc='left',weight='bold',fontsize=17,pad=11)
 for j,(key,color,label) in enumerate([('uniform',orange,'Равномерная'),('adaptive',green,'Адаптивная')]):
    y=[float(r[key+'_pct']) for r in data]
    ax.plot(x,y,linewidth=3.2,color=color,label=label,linestyle='-' if j else (0,(4,2)))
    k=next(i for i,val in enumerate(y) if val<100)
    ax.scatter(x[k],y[k],color=color,s=70,edgecolor=bg,zorder=5)
    ax.annotate(str(x[k]).replace('.',','),(x[k],y[k]),xytext=((x[k]-.32 if not j else x[k]+.16), (92 if not idx and j else 95 if not idx else 82)),fontsize=14,color=color,weight='bold',arrowprops=dict(arrowstyle='-',color=color,lw=1.1))
 if not idx:
    fig.legend(*ax.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.012,.935),ncol=2,frameon=False)
fig.text(.625,.902,'●  Первое несовпадение',fontsize=14)
fig.text(.52,.026,'Амплитуда смещения по каждой оси, в ячейках',ha='center')
fig.savefig('PixelGrid-Accuracy.png')
def font(s,b=False):return ImageFont.truetype('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf',s)
w=340; img=Image.new('RGB',(1240,4*370+86),bg);d=ImageDraw.Draw(img)
for j,(label,color) in enumerate([('Сдвиг',ink),('Вход',ink),('Равномерная',orange),('Адаптивная',green)]):
 d.text(([16,166,526,886][j],12),label,font=font(33,True),fill=color)
for i,k in enumerate([60,80,125,200]):
 a=k/100;y=80+370*i
 r=next(r for r in rows if float(r['amplitude'])==a)
 d.text((14,y+5),f'{a:.2f}'.replace('.',','),font=font(41,True),fill=ink)
 for j,mode in enumerate(['input','uniform','adaptive']):
    step=1 if j else 12
    pic=Image.open('frames/'+mode+str(k)+'.png') if j else warp(target('portrait'),a)
    pic=pic.crop(tuple(t*step for t in [27,11,47,31])).resize((w,w),0)
    img.paste(pic,(166+360*j,y))
    if j:
        color=[ink,orange,green][j]
        d.text((15,y+112+62*j),('%0.1f'%float(r[mode+'_pct'])).replace('.',',')+'%',font=font(28,True),fill=color)
img.save('PixelGrid-Examples.png')
for f in ['Accuracy','Examples']:
 im=Image.open('PixelGrid-'+f+'.png');im.thumbnail((800,950));im.save(f+'.png')
