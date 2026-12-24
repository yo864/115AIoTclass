import argparse
import cv2
from .common import ROOT, WEIGHTS, validate_names, save_json

def analyze(result):
    validate_names(result.names); detections=[]
    for b in result.boxes:
        name=result.names[int(b.cls.item())]
        detections.append({'class':name,'confidence':round(float(b.conf.item()),4),'xyxy':b.xyxy[0].cpu().tolist()})
    warnings=[d for d in detections if d['class']=='head']
    return {'detections':detections,'helmet_boxes':sum(d['class']=='helmet' for d in detections),'head_boxes':len(warnings),'review_required':bool(warnings),'note':'No warning does not certify compliance; occluded or undetected heads remain unknown. Boxes are not unique people.'}

def draw(result,report):
    image=result.orig_img.copy(); h,w=image.shape[:2]
    for d in report['detections']:
        x1,y1,x2,y2=map(round,d['xyxy']); c=(0,170,0) if d['class']=='helmet' else (0,0,255)
        x1,x2=max(0,min(w-1,x1)),max(0,min(w-1,x2)); y1,y2=max(0,min(h-1,y1)),max(0,min(h-1,y2))
        cv2.rectangle(image,(x1,y1),(x2,y2),c,2)
        cv2.putText(image,f"{'Helmet' if d['class']=='helmet' else 'No helmet'} {d['confidence']:.2f}",(x1,max(16,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,c,2)
    return image

def main():
    from ultralytics import YOLO
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--conf',type=float,default=.35); args=p.parse_args()
    model=YOLO(WEIGHTS); validate_names(model.names)
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    for i,result in enumerate(model.predict(int(args.source) if args.source.isdecimal() else args.source,conf=args.conf,stream=True,verbose=False)):
        report=analyze(result); cv2.imwrite(str(out/f'result_{i:05}.jpg'),draw(result,report)); save_json(out/f'result_{i:05}.json',report)
if __name__=='__main__': main()
