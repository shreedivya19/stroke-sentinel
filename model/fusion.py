def build_attention_fusion():
    import torch
    from torch import nn
    class Fusion(nn.Module):
        def __init__(self):
            super().__init__(); self.gate=nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,2)); self.out=nn.Sequential(nn.Linear(2,8),nn.ReLU(),nn.Linear(8,1),nn.Sigmoid())
        def forward(self,face_score,speech_score):
            x=torch.cat([face_score,speech_score],dim=-1); weights=torch.softmax(self.gate(x),dim=-1); return self.out(x*weights),weights
    return Fusion()
