import os, uuid, tempfile
from flask import Blueprint, request, jsonify, current_app, send_file
from ..services.features import speech_features, transcribe_recall
from ..services.scoring import score_session
bp=Blueprint('api',__name__,url_prefix='/api')
def uid(): return request.headers.get('X-User-ID') or request.args.get('user_id') or 'guest-local'
def bad(msg,code=400): return jsonify(error=msg),code
@bp.post('/face')
def face():
    data=request.get_json(silent=True) or {}
    points=data.get('features')
    if not isinstance(points,dict): return bad('Face features are required.')
    for k in ('symmetry_index','left_ear','right_ear','mouth_angle'):
        if k in points and (not isinstance(points[k],(int,float)) or abs(points[k])>10000): return bad('Invalid face feature: '+k)
    return jsonify(status='accepted',features=points)
@bp.post('/speech')
def speech():
    f=request.files.get('audio')
    if not f: return bad('Microphone audio is missing. Check microphone permission.')
    suffix=os.path.splitext(f.filename or 'sample.wav')[1] or '.wav'
    path=None
    try:
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp: f.save(tmp.name); path=tmp.name
        result=speech_features(path,request.form.get('language','auto'))
        return jsonify(features=result)
    finally:
        if path and os.path.exists(path): os.remove(path)
@bp.post('/recall')
def recall():
    typed=request.form.get('typed_words')
    if typed is not None:
        words=list(dict.fromkeys(w.strip().lower() for w in typed.replace(',',' ').split() if w.strip()))
        return jsonify(features={'transcript':typed,'unique_words':words,'count':len(words),'target':10,'mode':'typed'})
    f=request.files.get('audio')
    if not f: return bad('Provide a recall recording or typed words.')
    path=None
    try:
        with tempfile.NamedTemporaryFile(delete=False,suffix='.wav') as tmp: f.save(tmp.name); path=tmp.name
        return jsonify(features=transcribe_recall(path,request.form.get('language','auto')))
    finally:
        if path and os.path.exists(path): os.remove(path)
@bp.post('/profile')
def profile():
    data=request.get_json(silent=True) or {}
    allowed={'age','high_blood_pressure','diabetes','family_history','overweight','smoker','previous_tia','high_cholesterol','irregular_heartbeat','high_stress'}
    clean={k:v for k,v in data.items() if k in allowed}
    if 'age' in clean and (not isinstance(clean['age'],int) or not 1<=clean['age']<=120): return bad('Age must be between 1 and 120.')
    current_app.store.save_profile(uid(),clean); return jsonify(status='saved',profile=clean)
@bp.post('/result')
def result():
    data=request.get_json(silent=True) or {}; face=data.get('face',{}); speech=data.get('speech',{}); recall=data.get('recall',{})
    if not all(isinstance(x,dict) for x in (face,speech,recall)): return bad('Face, speech and recall features must be objects.')
    history=current_app.store.history(uid(),limit=100); profile=current_app.store.get_profile(uid())
    scored=score_session(face,speech,recall,history,profile,int(os.getenv('BASELINE_MIN_SESSIONS','7')))
    sid=current_app.store.add_session(uid(),face,speech,recall,scored)
    return jsonify(session_id=sid,**scored,disclaimer='This experimental wellness tracker is not a medical device and cannot diagnose, predict, or rule out stroke or TIA. Sudden face drooping, arm weakness, speech difficulty or other sudden neurological symptoms require emergency care now. Call your local emergency number (112 in India).')
@bp.get('/history')
def history(): return jsonify(sessions=current_app.store.history(uid(),limit=min(int(request.args.get('limit',70)),100)))
@bp.get('/report')
def report():
    import json, io
    sessions=current_app.store.history(uid(),limit=100)
    payload={'user_id':uid(),'sessions':sessions,'notice':'Not a diagnostic or clinical report.'}
    return current_app.response_class(json.dumps(payload,indent=2),mimetype='application/json',headers={'Content-Disposition':'attachment; filename=stroke-sentinel-report.json'})
@bp.delete('/me')
def delete_me(): current_app.store.delete_user(uid()); return jsonify(status='deleted')
