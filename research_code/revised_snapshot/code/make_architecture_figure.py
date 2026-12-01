import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'figures'
fig,ax=plt.subplots(figsize=(13.0,5.9));ax.set_xlim(0,13);ax.set_ylim(0,6);ax.axis('off')
def bx(x,y,w,h,title,detail):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06,rounding_size=0.10',facecolor='#f5f7f8',edgecolor='#748188',linewidth=1.0))
 ax.text(x+w/2,y+h*.67,title,ha='center',va='center',fontsize=10,fontweight='bold')
 ax.text(x+w/2,y+h*.27,detail,ha='center',va='center',fontsize=8.5)
def ar(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,linewidth=1.3,color='#889399'))
ax.text(.45,5.57,'Revised MedPulse experimental design',fontsize=17,fontweight='bold')
ax.text(.45,5.20,'Original synthetic-claims benchmark is audited separately from the harder stochastic stress test',fontsize=10)
bx(.4,3.5,2.55,1.20,'CMS DE-SynPUF','1000 patients / original claims');bx(3.40,3.5,2.75,1.20,'Disjoint patient cohorts','600 train | 200 validation | 200 test');bx(6.62,3.5,2.75,1.20,'Stochastic feature snapshots','Overlapping drift and benign mimics');bx(9.83,3.5,2.78,1.20,'Generalization stress tests','Shifted environment + unseen family')
for a,b in [((2.95,4.1),(3.40,4.1)),((6.15,4.1),(6.62,4.1)),((9.37,4.1),(9.83,4.1))]:ar(a,b)
bx(.4,1.25,3.35,1.25,'Simple baselines','Explicit rules + shallow decision tree');bx(4.47,1.25,3.65,1.25,'Leakage-resistant hybrid','RF + XGBoost / GroupKFold OOF logistic stack');bx(8.85,1.25,3.77,1.25,'Evaluation and explanation','Calibrated thresholds / SHAP / bootstrap')
for a,b in [((7.97,3.45),(7.97,2.76)),((7.97,2.76),(6.3,2.56)),((6.5,3.45),(2.2,2.55))]:ar(a,b)
ar((3.75,1.88),(4.47,1.88));ar((8.12,1.88),(8.85,1.88))
ax.text(.5,.48,'Claim boundary: simulated latent outcomes and perturbed event-feature snapshots; not independent clinical validation.',fontsize=9.5,fontweight='bold')
fig.tight_layout();fig.savefig(out/'Figure1_Revised_Study_Design.png',dpi=180,bbox_inches='tight');plt.close(fig)
