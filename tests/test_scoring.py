from app.services.scoring import zscore, baseline_complete, score_session

def test_zscore_floor(): assert zscore(2,[1,1,1]) > 0
def test_baseline_gate(): assert not baseline_complete([{}]*6,7) and baseline_complete([{}]*7,7)
def test_no_alert_before_baseline():
    s=score_session({'symmetry_index':1},{'unique_words':3},{'count':2},[{'face':{'symmetry_index':0},'speech':{'unique_words':10},'recall':{'count':10}}]*3,minimum=7)
    assert s['score']==0 and s['level']=='Baseline building'
def test_profile_does_not_trigger_alert():
    s=score_session({}, {}, {}, [], {'age':78,'previous_tia':True},minimum=7)
    assert s['score']==0
