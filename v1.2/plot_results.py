from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results'
backends=['opencv','scalar','avx2','clbt','clblock'];labels=['OpenCV\n3WAY','Custom\nScalar','Custom\nAVX2','GPU BT\n+ CPU','GPU BT+Block\n+ CPU']
data=[json.loads((R/f'long-{b}-t4.json').read_text()) for b in backends]
fig,axes=plt.subplots(1,2,figsize=(11,4.2))
colors=['#425b76','#939a9f','#4c86bd','#d69b3d','#bc735a']
axes[0].bar(labels,[d['processing_ms']['mean'] for d in data],color=colors)
axes[0].scatter(labels,[d['processing_ms']['p95'] for d in data],color='black',s=20,label='P95')
for i,d in enumerate(data):axes[0].text(i,d['processing_ms']['mean']-9,f"{d['processing_ms']['mean']:.1f}",ha='center',fontsize=9,color='white' if i in [0,2] else 'black')
axes[0].set_ylabel('ms per stereo pair');axes[0].set_title('Complete pipeline: mean, P95 dots');axes[0].legend(frameon=False)
vals=[data[i]['stages']['bt_ms' if i<3 else 'bt_gpu']['mean'] for i in range(1,5)]
axes[1].bar(labels[1:],vals,color=colors[1:])
for i,v in enumerate(vals):axes[1].text(i,v+.3,f'{v:.2f}',ha='center',fontsize=9)
axes[1].set_ylabel('ms per stereo pair');axes[1].set_title('BT: CPU stage / completed GPU events')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
fig.suptitle('816x608, D128, K5, three paths, 525 repeated frames / backend',fontsize=11)
fig.tight_layout();fig.savefig(R/'latency.png',dpi=160);fig.savefig(R/'latency.svg')
