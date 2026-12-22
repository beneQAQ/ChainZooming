from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
seeds=[42,43,44]
x,y=pd.read_csv(p/'Figure6_ranks.csv').iloc[:,2:].to_numpy(int).reshape(2,4,3)
assert x[2].tolist()==[8,11,40] and y[3].tolist()==[188,166,190]
labels=['Structural','Temporal','Long-range','Fusion']
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','font.size':11})
fig=plt.figure(figsize=(9,5.8),facecolor='white')
navy='#143657';teal='#007565'; ink='#22394c'; cs=['#205695','#c75414','#795792']
for h,(data,title) in enumerate([(x,'(a)  Initial follow-up'),(y,'(b)  Extended follow-up')]):
    bottom=.575-.425*h
    ax=fig.add_axes([.165,bottom,.46,.312])
    ax.set_xscale('log');ax.set_xlim(1,120000);ax.set_ylim(3.55,-.55)
    ax.axvspan(1,200,color='#def3ee')
    ax.axvline(200,color=teal,ls='--',lw=1.2)
    ax.text(80,-.82,'Top 200',color=teal,ha='center',weight='bold',fontsize=10)
    fig.text(.011,bottom+.335,title,color=navy,weight='bold',fontsize=12)
    for i,row in enumerate(data):
        ax.text(-.032,i,labels[i],transform=ax.get_yaxis_transform(),ha='right',va='center',color=ink,weight='bold' if i==3 else 'normal')
        ax.axhline(i+.5,color='#dae2e8',lw=.65,zorder=0)
        for j,r in enumerate(row):
            ax.plot(r,i+(j-1)*.235,marker=['o','s','^'][j],color=cs[j],ms=6.6,mec='white',mew=.55)
            pos=.697+.119*j
            if i==0:fig.text(pos,bottom+.335,'Seed '+str(seeds[j]),ha='center',fontsize=10,color=cs[j],weight='bold')
            fig.text(pos,bottom+.312*(3.55-i)/4.1,format(r,','),ha='center',va='center',color=teal if r<=200 else ink,weight='bold' if r<=200 else 'normal')
    ax.set_yticks([]);ax.set_xticks([1,10,100,1000,10000,100000]);ax.set_xticklabels(['1','10','100','1k','10k','100k'])
    ax.tick_params(axis='x',labelsize=9,colors=ink,length=3)
    ax.minorticks_off()
    for side in ax.spines:ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_visible(True);ax.spines['bottom'].set_color('#8093a0')
fig.text(.395,.059,'Address rank (log scale, lower is better)',ha='center',color=ink,fontsize=10)
fig.legend(handles=[Line2D([],[],marker=m,color=c,ls='',label=str(s),ms=6) for m,c,s in zip(['o','s','^'],cs,seeds)],loc='lower right',bbox_to_anchor=(.986,.038),ncol=3,frameon=False,handletextpad=.1,columnspacing=.7,fontsize=10)
for ext in ['png','svg']:fig.savefig(p/('Figure6.'+ext),dpi=400,bbox_inches='tight',pad_inches=.1)
fig.savefig(p/'preview.png',dpi=108,bbox_inches='tight',pad_inches=.1)

