from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]
NAMES = ['helmet', 'head']
ZH = {'helmet':'佩戴安全帽', 'head':'未戴安全帽的頭部'}
SOURCE = 'https://universe.roboflow.com/joseph-nelson/hard-hat-workers/dataset/5'
WEIGHTS = ROOT/'models/helmet_best.pt'
DATA = ROOT/'data/helmet/data.yaml'
def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
def validate_names(names):
    values = list(names.values()) if isinstance(names, dict) else list(names)
    if values != NAMES:
        raise ValueError(f'需要新版雙類模型 {NAMES}，實際為 {values}')
