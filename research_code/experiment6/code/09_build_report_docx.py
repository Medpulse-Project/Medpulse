"""Concise publication-style Experiment 6 supplementary report (Word, PDF via renderer)."""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results';FIG=ROOT/'figures'
O=ROOT/'MedPulse_Experiment6_Technical_Report.docx'
primary=pd.read_csv(R/'primary_model_comparison.csv')
ci=pd.read_csv(R/'patient_cluster_bootstrap_95ci.csv')
pairs=pd.read_csv(R/'paired_patient_cluster_auroc_contrasts.csv')
sens=pd.read_csv(R/'generator_parameter_sensitivity.csv')
lofo=pd.read_csv(R/'leave_one_mechanism_family_out.csv')
cal=pd.read_csv(R/'test_descriptive_calibration.csv')
sh=pd.read_csv(R/'experiment6_xgboost_shap_global.csv')

D=Document();sec=D.sections[0]
sec.top_margin=Inches(.76);sec.bottom_margin=Inches(.7);sec.left_margin=Inches(.78);sec.right_margin=Inches(.78)
normal=D.styles['Normal'];normal.font.name='Aptos';normal.font.size=Pt(9.5)
normal.paragraph_format.space_after=Pt(5);normal.paragraph_format.line_spacing=1.14
for n,z in [('Title',19),('Heading 1',13),('Heading 2',10.5)]:
 st=D.styles[n];st.font.name='Aptos Display' if n!='Heading 2' else 'Aptos';st.font.size=Pt(z);st.font.color.rgb=RGBColor(31,41,55);st.font.bold=True
D.styles['Caption'].font.name='Aptos';D.styles['Caption'].font.size=Pt(8);D.styles['Caption'].font.italic=True

header=sec.header.paragraphs[0];header.text='MEDPULSE  |  EXPERIMENT 6 RESEARCH AUDIT';header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
for r in header.runs:r.font.size=Pt(7.5);r.font.color.rgb=RGBColor(110,118,130)
footer=sec.footer.paragraphs[0];footer.text='Exploratory synthetic trajectory evaluation  |  Not clinical validation';footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
for r in footer.runs:r.font.size=Pt(7)

def title(t):
 p=D.add_paragraph(style='Title');p.alignment=WD_ALIGN_PARAGRAPH.LEFT;p.add_run(t)
def h(t,level=1):D.add_heading(t,level=level)
def par(s,italic=False,bold=False):
 p=D.add_paragraph();r=p.add_run(s);r.italic=italic;r.bold=bold;return p

def bullet(s):D.add_paragraph(s,style='List Bullet')
def fig(name,caption,width=6.6):
 p=D.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(2)
 p.add_run().add_picture(str(FIG/name),width=Inches(width))
 cp=D.add_paragraph(caption,style='Caption');cp.paragraph_format.space_after=Pt(10)

def table(headers,rows,caption=''):
 if caption.startswith('Table 6.'):
  D.add_page_break()
 if caption:par(caption,bold=True)
 t=D.add_table(rows=1,cols=len(headers));t.style='Light Shading Accent 1';t.alignment=WD_TABLE_ALIGNMENT.CENTER
 for i,x in enumerate(headers):t.rows[0].cells[i].text=str(x)
 trPr=t.rows[0]._tr.get_or_add_trPr();r=OxmlElement('w:tblHeader');r.set(qn('w:val'),'true');trPr.append(r)
 for row in rows:
  cells=t.add_row().cells
  for j,v in enumerate(row):cells[j].text=str(v)
 for row in t.rows:
  for cell in row.cells:
   cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for pp in cell.paragraphs:
    pp.paragraph_format.space_after=Pt(1)
    for rr in pp.runs:rr.font.size=Pt(8)
 D.add_paragraph().paragraph_format.space_after=Pt(1)

def m(name,k):return float(primary[primary.model==name][k].iloc[0])
def pct(v):return f'{v*100:.1f}%'
def f3(v):return f'{v:.3f}'

p=D.add_paragraph();p.paragraph_format.space_before=Pt(18)
title('MedPulse — Experiment 6')
p=D.add_paragraph();r=p.add_run('Time-ordered dispensing-trajectory stress evaluation');r.bold=True;r.font.size=Pt(12)
p=D.add_paragraph();p.add_run('Research addendum  |  18 October 2026  |  Computational pilot completed')
p=D.add_paragraph();r=p.add_run('CONTROLLED SIMULATION · NO CLINICAL OUTCOMES');r.bold=True;r.font.color.rgb=RGBColor(165,72,40)

h('Summary of verified findings')
par('The revised test constructs date-ordered, synthetic dispensing events after each patient’s original CMS DE-SynPUF history prefix, recomputes predictors from completed event sequences, and compares reduced short-window predictors with additional trajectory-derived features. It was explicitly designed to test a limitation of the earlier feature-snapshot analysis. Every outcome is a latent simulator assignment, not observed medication misuse.')
for b in [
 f'Longitudinal XGBoost AUROC {m("XGB","AUROC"):.3f}, compared with {m("XGB_snapshot","AUROC"):.3f} using limited-window predictors.',
 'Paired patient-bootstrap AUROC gain +0.050 (95% CI +0.021 to +0.078) for the additional trajectory feature set.',
 f'Hybrid AUROC {m("hybrid","AUROC"):.3f} versus Random Forest {m("RF","AUROC"):.3f}; hybrid advantage is not established.',
 'Leave-one-mechanism-family-out novelty sensitivity remained weak; no current evidence supports deployment for new-pattern discovery.',
 'Independent clinical/payer validation is NOT completed and must not be inferred from these results.'
]:bullet(b)

h('1. Cohort and event-level design')
rows=[['Raw PDE records, selected CMS patients','84,516'],['Supply-valid original events','82,764'],['Original modeling events after 2/patient warm-up','80,764'],['Disjoint train/validation/test patients','600 / 200 / 200'],['Trajectory worlds (training/validation/test)','3,600 / 1,200 / 1,200'],['Index test worlds labelled positive by simulation','399 / 1,200 (33.25%)']]
table(['Source / analysis stage','Count'],rows,'Table 1. Reconciled dataset lineage and episode-level evaluation units.')
par('A source patient’s first ~73% of supply-valid events is an immutable historical prefix. Each of six mutually exclusive synthetic “worlds” appends five same-drug target fills and three or more dated background medication events. Index features are recomputed solely from events at or before the last target fill; 21 predictors include refill sequence summaries, dose trends, medication diversification and historical baselines. The limited-window XGBoost comparator uses nine current or short-window variables. The new data are not a naturally observed clinical trajectory, and worlds cannot be treated as independent patients.')
fig('Figure1_Chronological_Example.png','Figure 1. Matched benign and timing-drift counterfactual sequences after the same held-out patient prefix.')

h('2. Model development and leakage safeguards')
par('Tree and ensemble training uses 600 patients only. The hybrid receives 4-fold patient-group out-of-fold supervised probabilities, three frozen prefix-trained anomaly scores, and one rule-count signal. A first group of 100 validation patients fits sigmoid probability calibration; another non-overlapping 100 validation patients determines an operating threshold capped at 5% alerts among their synthetic negative controls. Test patients are untouched until evaluation. Recalibration or model refitting on test rows is not performed. Reported 95% confidence intervals resample whole patient IDs (1,250 draws).')
par('A separate chronology audit compared full-history recomputation with a faster independent computation on 132 generated patient-world sequences and found identical results. In total, 156 quality gates passed, including split independence, timestamp monotonicity, consistent outcomes across parameter regimes, and successful model-bundle reload.')

h('3. Main held-out results')
rows=[]
for n,label in [('XGB_snapshot','XGB limited-window'),('tree','Shallow tree'),('XGB','XGB longitudinal'),('RF','RF longitudinal'),('hybrid','Hybrid OOF'),('IF_score','Isolation Forest'),('MD_score','Mahalanobis')]:
 rows.append([label,f3(m(n,'AUROC')),f3(m(n,'AUPRC')),pct(m(n,'recall')),pct(m(n,'specificity')),f3(m(n,'F1'))])
table(['Model','AUROC','AUPRC','Recall','Specificity','F1'],rows,'Table 2. Synthetic latent-assignment performance on 1,200 held-out episode worlds.')
fig('Figure2_Main_Comparisons.png','Figure 2. Patient-cluster bootstrap intervals for baseline and trajectory-enhanced models.')

h('4. Paired inference and generator sensitivity')
rows=[]
for _,r in pairs.iterrows():
 rows.append([r['contrast'],f"{r.delta_AUROC:+.4f}",f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]"])
table(['Paired patient-group comparison','Δ AUROC','95% CI'],rows,'Table 3. Paired contrasts use identical patient bootstrap draws.')
par('Order-specific control: removing dose and refill trend slopes changed XGBoost AUROC from 0.71150 to 0.71109, a gain of only +0.00041 for the full model (patient-cluster 95% CI -0.00877 to +0.00926). Therefore the demonstrated value concerns additional historical summaries, not verified sequence-order learning.')
par('A larger history-derived feature set improves the synthetic XGBoost result under the base generator, but the hybrid–RF contrast is compatible with zero. Generator parameters were varied without retraining. Three repeated base test draws retained the same patient IDs and latent assignments but regenerated event-level noise; the test AUROCs therefore measure sensitivity to simulation realization rather than independent cohort replication.')
rows=[]
for nm,rep,disp in [('base',0,'Base draw 0'),('base',1,'Base draw 1'),('base',2,'Base draw 2'),('attenuated',0,'Attenuated'),('amplified',0,'Amplified'),('shifted',0,'Higher-noise shift')]:
 x=sens[(sens.model=='hybrid')&(sens.regime==nm)&(sens.replicate==rep)].iloc[0]
 rows.append([disp,f3(x.AUROC),pct(x.recall),pct(x.FAR)])
table(['Scenario','Hybrid AUROC','Recall','Control FAR'],rows,'Table 4. Frozen-model parameter-sensitivity results, not external transportability.')
fig('Figure3_Generator_Sensitivity.png','Figure 3. Alternative simulator parameter regimes and random future-event realizations.')

h('5. Unknown mechanism families')
par('In each LOFO analysis the mechanism family was omitted from supervised training, calibration and threshold selection. Test positives from that family were compared with original-reference and benign-mimic test controls. The anomaly detector remained fitted to native training-patient prefixes.')
rows=[]
for family in ['timing','intensity','diversification','combined']:
 sel=lofo[lofo.withheld_family==family]
 rows.append([family]+[pct(sel[sel.model==n].recall.iloc[0]) for n in ['XGB','hybrid','IF_score']])
table(['Withheld family','XGB recall','Hybrid recall','IF recall'],rows,'Table 5. Recalibrated leave-one-mechanism-family-out recall.')
fig('Figure4_LOFO_Recall.png','Figure 4. Very limited sensitivity to completely withheld synthetic mechanism families.')

h('6. Calibration and interpretability')
par('The calibration slope and calibration-in-the-large are descriptive measurements on the held-out synthetic test set; no fitted test adjustment was reused. The observed positive fraction is 33.25% by construction, so the estimated score is not a clinical medication-misuse risk.')
fig('Figure5_Calibration.png','Figure 5. Calibration by quantile bin; models were sigmoid-calibrated on separate validation patients.')
par('TreeSHAP was recomputed for the trained longitudinal XGBoost model on 1,000 held-out synthetic episodes. The leading contributors are not clinical risk factors discovered independently; they correspond to the event-generator mechanisms.')
rows=[]
for _,r in sh.head(6).iterrows():rows.append([r.feature,f'{r.importance_share_pct:.1f}%'])
table(['Trajectory feature','Relative mean |SHAP|'],rows,'Table 6. Leading trajectory-level attribution shares.')
fig('Figure7_Trajectory_XGB_SHAP.png','Figure 6. SHAP attribution for the new chronology-derived XGBoost model (not the legacy Experiment 4 model).')

D.add_page_break()
h('7. Conclusions, caveats, and next decisions')
par('This pilot addresses the other-reviewer concern that the revised MedPulse stress test manipulated feature snapshots instead of dispensing-event histories. A matched comparison now indicates that additional trajectory-derived features contribute useful discrimination within this constructed simulator. However, neither the hybrid stack nor frozen anomaly detectors establish robust incremental improvement for unknown patterns; performance deteriorates when generator parameters change.')
for b in [
 'The source is synthetic CMS DE-SynPUF, not real longitudinal patient claims. New target refills and drug codes were generated artificially; only 50 original patient–drug pairs in the selected cohort have any natural repeated fills.',
 'Positive labels were assigned within an invented stochastic generator and not calibrated from clinical pharmacology, independent medical adjudication or actual medication misuse outcomes.',
 'Six counterfactual branches from one source patient are not six real patient follow-ups. All confidence intervals are conditional on this generator and clustered by patient.',
 'The narrow comparator uses nine features, some already temporal; the 21-feature model adds historical information and feature count simultaneously. Removing ordered slope features made essentially no difference. Claims about learned sequence ordering are not supported.',
 'No prescriber or pharmacy identities, clinical indications, geographic access variables or adverse-event outcomes were available.',
 'Any next publication claim needs external or clinically grounded validation; Experiment 6 should be presented as an exploratory time-ordered simulation stress test, not clinical deployment evidence.'
]:bullet(b)
par('Recommended next step: retain the Experiment 6 reproducibility package, integrate its methods/results as a carefully bounded supplementary study after coauthor review, and prioritize a genuine labeled temporal claims dataset. If that data cannot be obtained, the strongest available publication framing is a methodological evaluation of synthetic benchmark validity rather than a superior clinical detection system.',bold=True)

D.save(O)
print(O)
