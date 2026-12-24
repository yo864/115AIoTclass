"""Prepare the manually downloaded Hard Hat Workers v5 raw YOLO ZIP."""
import argparse, hashlib, math, shutil, tempfile, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image
import yaml
from .common import ROOT, NAMES, SOURCE, DATA, save_json
EXPECTED = {'train':4916,'val':1413,'test':706}
EXT = {'.jpg','.jpeg','.png','.webp','.bmp'}

def class_mapping(doc):
    names = doc['names']
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names,key=int)]
    names = [str(x).strip().lower() for x in names]
    if sorted(names) != sorted(NAMES):
        raise ValueError(f'需要 raw_HeadHelmetClasses v5，實際類別 {names}')
    return {i:NAMES.index(name) for i,name in enumerate(names)}

def parse_rows(text, mapping):
    rows=[]
    for line in text.splitlines():
        if not line.strip(): continue
        v=list(map(float,line.split()))
        if len(v)!=5 or not all(map(math.isfinite,v)): raise ValueError('Invalid YOLO label')
        c,x,y,w,h=v
        if not c.is_integer() or int(c) not in mapping: raise ValueError('Invalid class ID')
        if not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1): raise ValueError('Invalid box')
        if min(x-w/2,y-h/2)<-.005 or max(x+w/2,y+h/2)>1.005: raise ValueError('Box outside image')
        # Clip small rounding errors in the original label.
        x1,y1=max(0,x-w/2),max(0,y-h/2); x2,y2=min(1,x+w/2),min(1,y+h/2)
        rows.append((mapping[int(c)],(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1))
    return rows

def prepare(archive):
    archive=Path(archive).resolve()
    if not archive.is_file(): raise FileNotFoundError(f'請下載 v5 YOLO ZIP：{SOURCE}，放置於 {archive}')
    out=DATA.parent
    if out.exists(): raise FileExistsError(f'{out} 已存在；為避免混用切分，請先備份並移除舊資料目錄。')
    with archive.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        temp=Path(td); raw=temp/'raw'; raw.mkdir(); stage=temp/'prepared'; stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if not (raw/info.filename).resolve().is_relative_to(raw.resolve()): raise ValueError('Unsafe ZIP path')
            z.extractall(raw)
        yamls=list(raw.rglob('data.yaml'))
        if len(yamls)!=1: raise ValueError('Expected exactly one data.yaml from Roboflow export')
        meta=yamls[0]; doc=yaml.safe_load(meta.read_text(encoding='utf-8-sig')); mapping=class_mapping(doc)
        rf=doc.get('roboflow') or {}
        if rf.get('version') is not None and str(rf['version'])!='5': raise ValueError('Expected Roboflow version 5')
        if rf.get('project') is not None and rf['project']!='hard-hat-workers': raise ValueError('Unexpected source project')
        source_root=meta.parent
        groups={}
        for split, aliases in {'train':['train'],'val':['valid','val'],'test':['test']}.items():
            dirs=[source_root/a for a in aliases if (source_root/a/'images').is_dir()]
            if len(dirs)!=1: raise ValueError(f'Missing or ambiguous split: {split}')
            d=dirs[0]; images=sorted(p for p in (d/'images').iterdir() if p.suffix.lower() in EXT)
            if len(images)!=EXPECTED[split]: raise ValueError(f'{split} source count {len(images)} != v5 expected {EXPECTED[split]}; inspect downloaded version')
            groups[split]=(d,images)
        records=[]; rejected=[]; seen=set(); stats={}
        # Protect original held-out samples: exact duplicates are excluded from lower-priority splits.
        for split in ['test','val','train']:
            d,images=groups[split]; idir=stage/'images'/split; ldir=stage/'labels'/split
            idir.mkdir(parents=True); ldir.mkdir(parents=True); counts=Counter(); n=0; bg=0
            for img in images:
                label=d/'labels'/f'{img.stem}.txt'
                try:
                    with Image.open(img) as im:
                        im.load(); rgb=im.convert('RGB'); h=hashlib.sha256(rgb.tobytes()+str(rgb.size).encode()).hexdigest()
                    if not label.exists(): raise ValueError('missing label; not assumed negative')
                    rows=parse_rows(label.read_text(encoding='utf-8-sig'),mapping)
                except Exception as e:
                    rejected.append({'file':str(img.relative_to(raw)),'split':split,'reason':str(e)}); continue
                if h in seen:
                    rejected.append({'file':str(img.relative_to(raw)),'split':split,'reason':'duplicate decoded pixels'}); continue
                seen.add(h); dest=h+img.suffix.lower(); shutil.copy2(img,idir/dest)
                (ldir/(h+'.txt')).write_text(''.join(f'{c} {x:.8f} {y:.8f} {w:.8f} {hh:.8f}\n' for c,x,y,w,hh in rows),encoding='utf-8')
                counts.update(NAMES[r[0]] for r in rows); n+=1; bg+=not rows
                records.append({'split':split,'source':str(img.relative_to(raw)),'file':dest,'sha256_pixels':h,'objects':len(rows)})
            if not n or not all(counts[c] for c in NAMES): raise ValueError(f'{split} lacks required classes')
            stats[split]={'images':n,'objects':dict(counts),'empty_labels':bg}
        config={'path':str(out.resolve()),'train':'images/train','val':'images/val','test':'images/test','names':dict(enumerate(NAMES))}
        (stage/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        save_json(stage/'manifest.json',{'source_url':SOURCE,'archive_sha256':digest,'export_metadata':rf,'records':records,'rejected':rejected})
        stage.rename(out)
    save_json(ROOT/'reports/dataset_stats.json',{'source_url':SOURCE,'archive_sha256':digest,'source_counts':EXPECTED,'cleaned':stats,'rejected':rejected,'provenance_note':'v5 source metadata and counts checked; image authenticity and scene independence need human review.'})
    print(stats); print('Rejected:',len(rejected)); print('Prepared:',DATA)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--archive',default=str(ROOT/'data/raw/hard-hat-workers-v5.zip')); args=p.parse_args(); prepare(args.archive)
if __name__=='__main__': main()
