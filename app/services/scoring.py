import math
from statistics import mean, pstdev

def zscore(current, history, floor=0.05):
    vals=[float(x) for x in history if x is not None]
    if len(vals)<2: return 0.0
    mu=mean(vals); sd=max(pstdev(vals),floor)
    return (float(current)-mu)/sd

def baseline_complete(history, minimum=7): return len(history)>=minimum

def score_session(face, speech, recall, history, profile=None, minimum=7):
    """Transparent deviation heuristic only; never a stroke/TIA detector."""
    profile=profile or {}; details={}; deviations=[]
    candidates={'face_symmetry':(face.get('symmetry_index'), 'face'),'left_ear':(face.get('left_ear'),'face'),'right_ear':(face.get('right_ear'),'face'),'recall_count':(recall.get('count'),'recall'),'unique_words':(speech.get('unique_words'),'speech')}
    for key,(value,_) in candidates.items():
        prior=[]
        for row in history:
            source=row.get('face',{}) if key in ('face_symmetry','left_ear','right_ear') else (row.get('recall',{}) if key=='recall_count' else row.get('speech',{}))
            v=source.get({'face_symmetry':'symmetry_index','recall_count':'count'}.get(key,key))
            if isinstance(v,(int,float)): prior.append(v)
        if isinstance(value,(int,float)) and len(prior)>=2:
            z=zscore(value,prior); details[key]={'value':value,'z_score':round(z,3),'baseline_n':len(prior)}; deviations.append(min(abs(z),4)/4)
    complete=baseline_complete(history,minimum)
    # No alert before baseline. Risk factors never independently trigger an alert.
    raw=(sum(deviations)/len(deviations)*100) if deviations else 0.0
    score=round(raw if complete else 0.0,1)
    level='Baseline building' if not complete else ('High' if score>=70 else 'Moderate' if score>=35 else 'Low')
    return {'score':score,'level':level,'scorer':'Personal z-score fallback','baseline_complete':complete,'sessions_in_baseline':len(history),'baseline_required':minimum,'details':details,'explanation':{'note':'Deviation from this user’s own history; not a clinical probability. Profile factors do not independently trigger alerts.','profile_features':profile}}
