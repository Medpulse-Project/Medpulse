from pathlib import Path
import ast,csv,json,re,sys
ROOT=Path(__file__).resolve().parents[1]
supp=list((ROOT/'supplementary').glob('S*_*.csv'))+list((ROOT/'supplementary').glob('S*_*.json'))
ids=[]
for p in supp:
 m=re.match(r'^S([0-9]+)_',p.name)
 if not m: continue
 ids.append(int(m.group(1)))
 if p.suffix=='.json': json.loads(p.read_text(encoding='utf-8-sig'))
 else:
  with p.open(encoding='utf-8-sig',newline='') as f:
   row=csv.reader(f);head=next(row);assert head,(p,'empty header');assert next(row,None) is not None,(p,'no data rows')
assert sorted(ids)==list(range(1,42)),('Supplement IDs',ids)
sources=list((ROOT/'research_code').rglob('*.py'))
assert len(sources)>=25,len(sources)
for f in sources: ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
assert (ROOT/'research_code/experiment6/run_experiment6.sh').is_file()
print(f'PASS: {len(ids)} supplementary files S1–S41, {len(sources)} parsed Python scripts, E6 runner present')
print('NOTE: This validates structure only. It does not execute experiment training or grant publication clearance.')
