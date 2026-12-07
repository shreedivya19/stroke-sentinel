import math, re, os, tempfile, subprocess
from functools import lru_cache
import numpy as np

# MediaPipe landmark indices (468-point Face Mesh); pairs are approximate homologous points.
SYMMETRY_PAIRS=[(33,263),(133,362),(159,386),(145,374),(70,300),(105,334),(61,291),(0,17),(234,454),(172,397)]
LEFT_EYE=[33,160,158,133,153,144]; RIGHT_EYE=[362,385,387,263,373,380]
def _dist(a,b): return math.dist(a,b)
def eye_aspect_ratio(points, indices):
    p=np.asarray(points,dtype=float); a,b,c,d,e,f=[p[i] for i in indices]
    return (_dist(b,f)+_dist(c,e))/(2*_dist(a,d)+1e-9)
def symmetry_index(points, pairs=SYMMETRY_PAIRS):
    p=np.asarray(points,dtype=float); mid=float(np.mean(p[:,0])); errs=[]
    for l,r in pairs:
        errs.append(abs((mid-p[l,0])-(p[r,0]-mid)))
    return float(np.mean(errs)) if errs else 0.0
def mouth_angle(points):
    p=np.asarray(points,dtype=float); a,b=p[61],p[291]
    return float(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])))
def face_regions(points):
    p=np.asarray(points,dtype=float); mid=float(np.mean(p[:,0]))
    groups={'eyes':[(33,263),(133,362)],'brows':[(70,300),(105,334)],'mouth':[(61,291),(0,17)],'jaw':[(234,454),(172,397)]}
    return {name:float(np.mean([abs((mid-p[l,0])-(p[r,0]-mid)) for l,r in pairs])) for name,pairs in groups.items()}
@lru_cache(maxsize=2)
def _whisper_model(name):
    import whisper
    return whisper.load_model(name)

def _normalise_audio(path):
    """Convert uploads to 16 kHz mono WAV when ffmpeg is available."""
    out=tempfile.NamedTemporaryFile(delete=False,suffix='.wav').name
    try:
        subprocess.run(['ffmpeg','-y','-i',path,'-ac','1','-ar','16000',out],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
        return out
    except Exception:
        if os.path.exists(out): os.remove(out)
        return path

def speech_features(path, language='auto'):
    """Extract optional acoustic features. Heavy packages are lazy-loaded; safe fallback is explicit."""
    result={'mfcc_mean':[],'pitch_mean':None,'pitch_std':None,'speech_rate':None,'articulation_rate':None,'pause_count':None,'transcript':'','language':language,'feature_status':'limited'}
    normalised=_normalise_audio(path)
    try:
        import librosa
        y,sr=librosa.load(normalised,sr=16000,mono=True)
        mfcc=librosa.feature.mfcc(y=y,sr=sr,n_mfcc=13)
        result['mfcc_mean']=np.mean(mfcc,axis=1).astype(float).tolist()
        intervals=librosa.effects.split(y,top_db=30); voiced=sum((b-a) for a,b in intervals)/sr
        duration=len(y)/sr; result['pause_count']=max(0,len(intervals)-1)
        result['duration_seconds']=round(duration,3)
        result['voiced_seconds']=round(voiced,3)
        result['articulation_rate']=round(voiced/duration,3) if duration else None
        result['feature_status']='acoustic'
    except Exception as e: result['feature_error']=str(e)
    try:
        model=_whisper_model(os.getenv('WHISPER_MODEL','tiny'))
        tr=model.transcribe(normalised,language=None if language=='auto' else language,fp16=False)
        result['transcript']=tr.get('text','').strip(); result['language']=tr.get('language',language)
        words=re.findall(r"[\w']+",result['transcript'].lower()); result['unique_words']=len(set(words)); result['word_count']=len(words)
        duration=result.get('duration_seconds')
        if duration: result['speech_rate']=round(len(words)/duration,3)
        voiced=result.get('voiced_seconds')
        if voiced: result['articulation_rate_words_per_second']=round(len(words)/voiced,3)
        try:
            import spacy
            nlp=spacy.load('en_core_web_sm') if language in ('auto','en') else None
            if nlp:
                doc=nlp(result['transcript']); result['valid_unique_words']=len({t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop})
        except Exception: pass
    except Exception as e: result['transcription_error']=str(e)
    try:
        import parselmouth
        snd=parselmouth.Sound(normalised); pitch=snd.to_pitch().selected_array['frequency']; pitch=pitch[pitch>0]
        if len(pitch): result['pitch_mean']=float(np.mean(pitch)); result['pitch_std']=float(np.std(pitch))
    except Exception as e: result['pitch_error']=str(e)
    if normalised != path and os.path.exists(normalised): os.remove(normalised)
    return result
def transcribe_recall(path, language='auto', category_words=None):
    words=[]
    try:
        model=_whisper_model(os.getenv('WHISPER_MODEL','tiny'))
        text=model.transcribe(path,language=None if language=='auto' else language,fp16=False).get('text','')
        words=re.findall(r"[\w']+",text.lower())
    except Exception: pass
    valid=set(w.strip().lower() for w in (category_words or []))
    unique=list(dict.fromkeys(w for w in words if w))
    # If no configured vocabulary, report unique recalled tokens, not a medical diagnosis.
    accepted=[w for w in unique if not valid or w in valid]
    return {'transcript':' '.join(words),'unique_words':accepted,'count':len(accepted),'target':10}
