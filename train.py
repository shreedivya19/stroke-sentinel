"""Train real models from a labelled CSV. Required columns: label, face_0..face_31, speech_0..speech_12.
label: 0=control/typical, 1=clinician-labelled target class. This dataset must be ethically sourced,
consented, representative, and clinically adjudicated. This script does not make a medical device.
"""
import argparse, os, json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, confusion_matrix

def metrics(y,p,threshold=.5):
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'auc':float(roc_auc_score(y,p)) if len(set(y))>1 else None,'sensitivity':float(tp/(tp+fn)) if tp+fn else 0,'specificity':float(tn/(tn+fp)) if tn+fp else 0}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--csv',required=True); ap.add_argument('--out',default='checkpoints'); args=ap.parse_args()
    import pandas as pd
    df=pd.read_csv(args.csv); fc=[f'face_{i}' for i in range(32)]; sc=[f'speech_{i}' for i in range(13)]
    required=['label']+fc+sc; missing=set(required)-set(df.columns)
    if missing: raise SystemExit('Missing columns: '+', '.join(sorted(missing)))
    y=df.label.to_numpy(dtype=int); Xf=df[fc].to_numpy(dtype='float32'); Xs=df[sc].to_numpy(dtype='float32')
    Xftr,Xft, Xstr,Xst,ytr,yt=train_test_split(Xf,Xs,y,test_size=.2,random_state=42,stratify=y)
    Xftr,Xfv,Xstr,Xsv,ytr,yv=train_test_split(Xftr,Xstr,ytr,test_size=.25,random_state=42,stratify=ytr)
    from model.face_cnn import build_face_cnn
    from model.speech_cnn import build_speech_cnn
    os.makedirs(args.out,exist_ok=True)
    fm=build_face_cnn(32); sm=build_speech_cnn(13)
    fm.fit(Xftr,ytr,validation_data=(Xfv,yv),epochs=30,batch_size=32,verbose=1); sm.fit(Xstr,ytr,validation_data=(Xsv,yv),epochs=30,batch_size=32,verbose=1)
    fm.save(os.path.join(args.out,'face_cnn.keras')); sm.save(os.path.join(args.out,'speech_cnn.keras'))
    report={'face_test':metrics(yt,fm.predict(Xft).ravel()),'speech_test':metrics(yt,sm.predict(Xst).ravel()),'split':'60/20/20','n':len(y)}
    with open(os.path.join(args.out,'metrics.json'),'w') as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
