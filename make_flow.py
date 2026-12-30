import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(8,2.0));ax.set_xlim(0,8);ax.set_ylim(0,2);ax.axis('off')
labels=['Sampled signal\n128 points','Candidate pair\n(f1, f2)','Linear LS\n4 coefficients','Residual MSE\nfitness','GA update\n80 generations','Best pair\nfrequency + fit']
for i,s in enumerate(labels):
 x=.05+i*1.31
 ax.add_patch(FancyBboxPatch((x,.64),1.17,.78,boxstyle='round,pad=.03',fc='#eef5f4',ec='#35685b',lw=1.2))
 ax.text(x+.585,1.03,s,ha='center',va='center',fontsize=8)
 if i<5: ax.annotate('',(x+1.3,1.03),(x+1.18,1.03),arrowprops={'arrowstyle':'->','color':'#35685b'})
ax.annotate('iterate fitness and population',xy=(1.94,.60),xytext=(5.88,.23),ha='center',fontsize=8,arrowprops=dict(arrowstyle='->',connectionstyle='arc3,rad=-.12'))
fig.savefig('figures/flow.png',dpi=230,bbox_inches='tight')
