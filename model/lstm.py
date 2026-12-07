def build_lstm(feature_dim, hidden=32):
    import torch
    from torch import nn
    class TrendLSTM(nn.Module):
        def __init__(self):
            super().__init__(); self.lstm=nn.LSTM(feature_dim,hidden,batch_first=True); self.head=nn.Sequential(nn.Linear(hidden,16),nn.ReLU(),nn.Linear(16,1),nn.Sigmoid())
        def forward(self,x): return self.head(self.lstm(x)[0][:,-1,:])
    return TrendLSTM()
