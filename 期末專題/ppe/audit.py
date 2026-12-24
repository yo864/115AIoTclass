import json
from collections import Counter
from .common import ROOT, DATA, save_json
from .prepare import parse_rows

def main():
    manifest=json.loads((DATA.parent/'manifest.json').read_text(encoding='utf-8'))
    records=manifest['records']; hashes=[r['sha256_pixels'] for r in records]
    if len(hashes)!=len(set(hashes)): raise ValueError('Exact duplicates across split')
    stats={}
    for split in ['train','val','test']:
        images={p.stem for p in (DATA.parent/'images'/split).iterdir()}
        labels={p.stem for p in (DATA.parent/'labels'/split).glob('*.txt')}
        expected={r['sha256_pixels'] for r in records if r['split']==split}
        if images!=labels or images!=expected: raise ValueError(f'Manifest mismatch: {split}')
        classes=Counter()
        for f in (DATA.parent/'labels'/split).glob('*.txt'):
            classes.update(row[0] for row in parse_rows(f.read_text(),{0:0,1:1}))
        stats[split]={'images':len(images),'helmet_boxes':classes[0],'head_boxes':classes[1]}
    save_json(ROOT/'reports/data_audit.json',{'pairing_passed':True,'manifest_exact_duplicates':0,'splits':stats,'limits':'Does not verify image authenticity or near-duplicate scenes.'}); print(stats)
if __name__=='__main__': main()
