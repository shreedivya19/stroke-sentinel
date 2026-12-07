"""Train on real, consented labelled sessions; never creates synthetic labels.

CSV: user_id, day, label (0/1), facial_symmetry, ear_left, ear_right,
mouth_corner_angle, usable_frames, mfcc_path. mfcc_path points to .npy (13 x T).
One row = one session. Labels must follow a clinician-reviewed protocol. Splits
are by user, not row, to avoid longitudinal leakage. Checkpoints are saved only
when all three splits contain both classes.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, confusion_matrix, recall_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
import torch
from torch import nn
from model.face_cnn import build_face_cnn
from model.speech_cnn import build_speech_cnn

FACE_COLS=['facial_symmetry','ear_left','ear_right','mouth_corner_angle','usable_frames']
REQUIRED={'user_id','day','label','mfcc_path',*FACE_COLS}

def specificity(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return float(tn/(tn+fp)) if tn+fp else 0.0

def load_mfcc(path):
    x=np.load(path).astype('float32')
    if x.ndim!=2 or x.shape[0]!=13: raise ValueError(f'{path}: expected MFCC array shape (13,T)')
    x=x[:,:200]
    return np.pad(x,((0,0),(0,max(0,200-x.shape[1]))))

class HistoryFusion(nn.Module):
    def __init__(self):
        super().__init__();self.lstm=nn.LSTM(64,64,batch_first=True)
        self.proj=nn.ModuleList([nn.Linear(32,64),nn.Linear(32,64),nn.Linear(64,64)])
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,1))
    def forward(self,face,speech,history):
        _,(h,_)=self.lstm(history); tokens=torch.stack([self.proj[0](face),self.proj[1](speech),self.proj[2](h[-1])],1)
        z,_=self.attn(tokens,tokens,tokens,need_weights=False)
        return self.head(z.mean(1)).squeeze(-1)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--csv',required=True);ap.add_argument('--out',default='model/checkpoints');ap.add_argument('--epochs',type=int,default=20);args=ap.parse_args()
    df=pd.read_csv(args.csv)
    missing=REQUIRED-set(df.columns)
    if missing: raise SystemExit(f'Missing required columns: {sorted(missing)}')
    if df.empty or df.label.isna().any() or not set(df.label.unique()).issubset({0,1}):raise SystemExit('Provide non-empty binary labels (0/1).')
    df=df.sort_values(['user_id','day']).reset_index(drop=True)
    mfcc=np.stack([load_mfcc(p) for p in df.mfcc_path])
    face=df[FACE_COLS].to_numpy('float32'); y=df.label.to_numpy('float32')
    split=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42)
    tr,hold=next(split.split(df,y,groups=df.user_id))
    split2=GroupShuffleSplit(n_splits=1,test_size=.50,random_state=43)
    va_rel,te_rel=next(split2.split(df.iloc[hold],y[hold],groups=df.user_id.iloc[hold]))
    va,te=hold[va_rel],hold[te_rel]
    for name,idx in [('train',tr),('validation',va),('test',te)]:
        if len(np.unique(y[idx]))<2:raise SystemExit(f'{name} split lacks one class. Supply more independent labelled users.')
    # Fit preprocessing on training users only.
    scaler=StandardScaler().fit(face[tr]);face=scaler.transform(face).astype('float32')
    face_model=build_face_cnn(input_dim=len(FACE_COLS));face_head=tf.keras.Sequential([face_model,tf.keras.layers.Dense(1,activation='sigmoid')])
    speech_model=build_speech_cnn(input_shape=(13,200));speech_head=tf.keras.Sequential([speech_model,tf.keras.layers.Dense(1,activation='sigmoid')])
    face_head.compile(optimizer='adam',loss='binary_crossentropy',metrics=['AUC']);speech_head.compile(optimizer='adam',loss='binary_crossentropy',metrics=['AUC'])
    face_head.fit(face[tr],y[tr],validation_data=(face[va],y[va]),epochs=args.epochs,batch_size=32,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
    speech_head.fit(mfcc[tr],y[tr],validation_data=(mfcc[va],y[va]),epochs=args.epochs,batch_size=16,verbose=0,callbacks=[tf.keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True)])
    femb=face_model.predict(face,verbose=0);semb=speech_model.predict(mfcc,verbose=0)
    # Build each user's chronological sequence of paired CNN embeddings.
    sequences=[];labels=[];split_names=[]
    user_split={df.iloc[i].user_id:'train' for i in tr}|{df.iloc[i].user_id:'val' for i in va}|{df.iloc[i].user_id:'test' for i in te}
    for uid,grp in df.groupby('user_id',sort=False):
        ids=grp.index.to_numpy();seq=np.concatenate([femb[ids],semb[ids]],axis=1)
        sequences.append(seq);labels.append(float(y[ids[-1]]));split_names.append(user_split[uid])
    maxlen=21;X=np.zeros((len(sequences),maxlen,64),dtype='float32')
    for i,s in enumerate(sequences):X[i,:min(len(s),maxlen)]=s[-maxlen:]
    X=torch.tensor(X);Y=torch.tensor(labels,dtype=torch.float32);model=HistoryFusion();opt=torch.optim.Adam(model.parameters(),lr=1e-3);lossfn=nn.BCEWithLogitsLoss()
    trids=[i for i,v in enumerate(split_names) if v=='train'];valids=[i for i,v in enumerate(split_names) if v=='val']
    # Final-session embeddings are inputs to attention; LSTM sees complete session history.
    F=torch.tensor(np.stack([s[-1,:32] for s in sequences]));S=torch.tensor(np.stack([s[-1,32:] for s in sequences]))
    best=float('inf');best_state=None
    for _ in range(args.epochs):
        model.train();opt.zero_grad();loss=lossfn(model(F[trids],S[trids],X[trids]),Y[trids]);loss.backward();opt.step()
        model.eval()
        with torch.no_grad(): vl=float(lossfn(model(F[valids],S[valids],X[valids]),Y[valids]))
        if vl<best:best=vl;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state);model.eval()
    # Evaluate held-out users.
    with torch.no_grad(): probs=torch.sigmoid(model(F,S,X)).numpy()
    testids=[i for i,v in enumerate(split_names) if v=='test'];pred=(probs[testids]>=.5).astype(int);truth=np.asarray(labels)[testids]
    metrics={'test_auc':float(roc_auc_score(truth,probs[testids])),'sensitivity':float(recall_score(truth,pred,zero_division=0)),'specificity':specificity(truth,pred),'threshold':.5,'train_users':len(trids),'validation_users':len(valids),'test_users':len(testids)}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);face_model.save(out/'face_cnn.keras');speech_model.save(out/'speech_cnn.keras');torch.save(model.state_dict(),out/'risk_model.pt');np.savez(out/'preprocessing.npz',face_mean=scaler.mean_,face_scale=scaler.scale_);(out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2));print(f'Checkpoints saved to {out.resolve()}')
if __name__=='__main__':main()
