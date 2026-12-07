"""Evaluate saved Keras checkpoints against held-out labelled CSV rows."""
import argparse, json
from train import metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',required=True); p.add_argument('--model',required=True); p.add_argument('--prefix',choices=['face','speech'],default='face'); a=p.parse_args()
    import pandas as pd, numpy as np, tensorflow as tf
    cols=[f'{a.prefix}_{i}' for i in range(32 if a.prefix=='face' else 13)]; d=pd.read_csv(a.csv)
    m=tf.keras.models.load_model(a.model); pred=m.predict(d[cols].to_numpy(dtype='float32')).ravel()
    print(json.dumps(metrics(d.label.to_numpy(),pred),indent=2))
if __name__=='__main__': main()
