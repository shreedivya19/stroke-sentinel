import math
from app.services.features import eye_aspect_ratio, symmetry_index, mouth_angle

def sample_points():
    p=[[0.5,0.5,0.0] for _ in range(468)]
    # pair around midline x=.5
    p[33]=[.3,.4,0]; p[263]=[.7,.4,0]
    p[133]=[.35,.42,0]; p[362]=[.65,.42,0]
    p[159]=[.31,.38,0]; p[386]=[.69,.38,0]
    p[145]=[.31,.44,0]; p[374]=[.69,.44,0]
    p[70]=[.32,.3,0]; p[300]=[.68,.3,0]
    p[105]=[.34,.29,0]; p[334]=[.66,.29,0]
    p[61]=[.4,.6,0]; p[291]=[.6,.6,0]
    p[234]=[.2,.7,0]; p[454]=[.8,.7,0]
    p[172]=[.25,.8,0]; p[397]=[.75,.8,0]
    return p

def test_symmetry_balanced(): assert symmetry_index(sample_points()) < 1e-9
def test_mouth_angle_horizontal(): assert abs(mouth_angle(sample_points())) < 1e-9
def test_ear_positive(): assert eye_aspect_ratio(sample_points(),[33,160,158,133,153,144]) >= 0
