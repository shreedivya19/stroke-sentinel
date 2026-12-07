"""Prediction entry point: until trained weights are supplied, use transparent baseline fallback."""
import argparse, json
from app.services.scoring import score_session

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); a=p.parse_args(); d=json.load(open(a.input))
    print(json.dumps(score_session(d.get('face',{}),d.get('speech',{}),d.get('recall',{}),d.get('history',[]),d.get('profile',{})),indent=2))
if __name__=='__main__': main()
