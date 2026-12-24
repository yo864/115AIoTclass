import argparse, shutil
import torch
import yaml
from ultralytics import YOLO
from .common import ROOT, DATA, WEIGHTS, validate_names, save_json

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=50); p.add_argument('--batch',type=int,default=8); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--device',default=None); args=p.parse_args()
    if not DATA.exists(): raise SystemExit('先執行 python -m ppe.prepare')
    # Refresh absolute path if project was moved.
    doc=yaml.safe_load(DATA.read_text()); doc['path']=str(DATA.parent.resolve()); DATA.write_text(yaml.safe_dump(doc,sort_keys=False))
    device=args.device if args.device is not None else (0 if torch.cuda.is_available() else 'cpu')
    model=YOLO('yolo11n.pt') # COCO pretrained baseline, NOT old PPE weights.
    model.train(data=str(DATA),epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,device=device,workers=0,seed=42,deterministic=True,project=str(ROOT/'runs'),name='helmet_detector',patience=15,plots=True,amp=False,cache=False,mosaic=0,mixup=0,copy_paste=0,cutmix=0,hsv_h=0,hsv_s=0,hsv_v=0,fliplr=0,flipud=0,degrees=0,translate=0,scale=0,shear=0,perspective=0,bgr=0)
    WEIGHTS.parent.mkdir(exist_ok=True); shutil.copy2(model.trainer.best,WEIGHTS)
    detector=YOLO(WEIGHTS); validate_names(detector.names)
    metrics=detector.val(data=str(DATA),split='test',imgsz=args.imgsz,batch=args.batch,device=device,workers=0,project=str(ROOT/'runs'),name='heldout_test',plots=True)
    save_json(ROOT/'reports/detector_metrics.json',{'model':'yolo11n.pt','epochs_requested':args.epochs,'imgsz':args.imgsz,'batch':args.batch,'results':{k:float(v) for k,v in metrics.results_dict.items()},'class_names':detector.names,'per_class_ap50':metrics.box.ap50.tolist(),'per_class_ap':metrics.box.ap.tolist(),'ap_class_index':metrics.box.ap_class_index.tolist(),'training_directory':str(model.trainer.save_dir)})
    print('Model:',WEIGHTS)
if __name__=='__main__': main()
