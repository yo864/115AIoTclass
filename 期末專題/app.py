import io, json
import streamlit as st
from PIL import Image
from ppe.common import ROOT, WEIGHTS, DATA, ZH, validate_names
from ppe.infer import analyze, draw
from ultralytics import YOLO
st.set_page_config(page_title='工地安全帽穿戴辨識',layout='wide')
st.title('工地安全帽穿戴辨識與違規警示')
st.caption('YOLO11n｜安全帽、未戴安全帽的頭部｜照片辨識')
if not WEIGHTS.exists():
    st.info('尚未訓練新版模型，請依 README 下載資料及訓練。舊 PPE 權重不適用。'); st.stop()
@st.cache_resource
def load_model(stamp):
    m=YOLO(WEIGHTS); validate_names(m.names); return m
model=load_model(WEIGHTS.stat().st_mtime_ns)
conf=st.sidebar.slider('信心分數門檻',.1,.9,.35,.05)
st.sidebar.caption('警示僅供人工複核；未偵測到未戴安全帽不等於全部合格。')
upload=st.file_uploader('上傳工地照片',type=['jpg','jpeg','png','webp'])
examples=sorted((DATA.parent/'images/test').glob('*'))[:30]
choice=st.selectbox('或選擇保留測試圖片',[None]+examples,format_func=lambda p: p.name[:18] if p else '請選擇')
source=upload if upload is not None else choice
if source is not None:
    image=Image.open(source).convert('RGB'); st.image(image,caption='原圖',width=400)
    key=(upload.name, len(upload.getvalue()),hash(upload.getvalue()),conf) if upload is not None else (str(choice),conf)
    if st.button('開始識別',type='primary'):
        result=model.predict(image,conf=conf,verbose=False)[0]; report=analyze(result); annotated=draw(result,report)
        st.session_state['result']=(key,report,annotated)
    saved=st.session_state.get('result')
    if saved and saved[0]==key:
        _,report,annotated=saved
        left,right=st.columns([3,2]); left.image(annotated,channels='BGR',caption='綠框：安全帽；紅框：未戴安全帽')
        with right:
            st.metric('安全帽偵測框',report['helmet_boxes']); st.metric('未戴安全帽候選框',report['head_boxes'])
            if report['review_required']: st.warning('發現未戴安全帽候選，請人工複核。')
            else: st.info('未發現明確未戴安全帽候選，不代表全部合格。')
            st.dataframe([{'類別':ZH[d['class']],'信心分數':d['confidence']} for d in report['detections']])
            st.download_button('下載 JSON',json.dumps(report,ensure_ascii=False,indent=2),'helmet_result.json','application/json')
            buf=io.BytesIO(); Image.fromarray(annotated[:,:,::-1]).save(buf,format='PNG'); st.download_button('下載標註圖片',buf.getvalue(),'helmet_result.png','image/png')
