import json
from app import create_app

def client(tmp_path):
    app=create_app({'TESTING':True,'DATABASE_PATH':str(tmp_path/'test.db')})
    return app.test_client()
def test_health(tmp_path): assert client(tmp_path).get('/health').json['status']=='ok'
def test_face_validation(tmp_path):
    c=client(tmp_path); assert c.post('/api/face',json={}).status_code==400
    assert c.post('/api/face',json={'features':{'symmetry_index':.2}}).status_code==200
def test_profile_and_delete(tmp_path):
    c=client(tmp_path); assert c.post('/api/profile',json={'age':44,'smoker':False}).status_code==200
    assert c.delete('/api/me').json['status']=='deleted'
def test_result_and_history(tmp_path):
    c=client(tmp_path); r=c.post('/api/result',json={'face':{},'speech':{},'recall':{}})
    assert r.status_code==200 and r.json['scorer']=='Personal z-score fallback'
    assert len(c.get('/api/history').json['sessions'])==1
    assert 'not a medical device' in r.json['disclaimer'].lower()
def test_recall_typed(tmp_path):
    c=client(tmp_path); r=c.post('/api/recall',data={'typed_words':'dog, cat, dog'})
    assert r.json['features']['count']==2
