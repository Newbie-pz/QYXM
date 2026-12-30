"""Small local neural estimators; input is training-fold scaled, one-hot design."""
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
from sklearn.preprocessing import SplineTransformer


class Additive(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.w = nn.Parameter(torch.randn(p, 8))
        self.b = nn.Parameter(torch.randn(p, 8) * .25)
        self.v = nn.Parameter(torch.zeros(p, 8))
        self.offset = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h = torch.tanh(x.unsqueeze(-1) * self.w + self.b)
        return (h * self.v).sum((1, 2)) + self.offset


class TinyFT(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.w = nn.Parameter(torch.randn(p, 16) * .2)
        self.b = nn.Parameter(torch.randn(p, 16) * .2)
        self.block = nn.TransformerEncoderLayer(16, 2, 32, .2, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.w + self.b
        return self.out(self.block(tokens).mean(1))


class TabTransformer(nn.Module):
    """Attention on categorical tokens; numeric inputs bypass attention."""
    def __init__(self, nnum, sizes):
        super().__init__()
        self.nnum = nnum
        self.emb = nn.ModuleList(nn.Embedding(k,8) for k in sizes)
        self.layer = nn.TransformerEncoderLayer(8,2,16,.15,batch_first=True)
        self.head = nn.Sequential(nn.Linear(8*len(sizes)+nnum,16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,1))

    def forward(self, x):
        tokens = torch.stack([m(x[:,self.nnum+j].long()) for j,m in enumerate(self.emb)],dim=1)
        return self.head(torch.cat((x[:,:self.nnum],self.layer(tokens).flatten(1)),1))


class SplineLayer(nn.Module):
    def __init__(self,p,q):
        super().__init__()
        self.base=nn.Linear(p,q)
        self.spline=nn.Linear(p*7,q,bias=False)
        self.register_buffer('grid',torch.linspace(-3,3,7))

    def forward(self,x):
        r=(x.unsqueeze(-1)-self.grid).abs()
        b=((2-r).relu()**3-4*(1-r).relu()**3)/6
        return self.base(torch.nn.functional.silu(x))+self.spline(b.flatten(1))


class Neural:
    def __init__(self, name, seed):
        self.name, self.seed = name, seed

    def fit(self, x, y):
        torch.manual_seed(self.seed)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.mu = y.mean()
        if self.name == 'AdditiveKAN':
            # Single sum node, SiLU base and trainable cubic B-spline coefficients.
            self.s = SplineTransformer(n_knots=4, degree=3, include_bias=False).fit(x)
            x = self.basis(x)
        p = x.shape[1]
        if self.name == 'TabTransformer':
            net = TabTransformer(*self.spec)
        elif self.name == 'KAN':
            net = nn.Sequential(SplineLayer(p,4),SplineLayer(4,1))
        elif self.name == 'NAM':
            net = Additive(p)
        elif self.name == 'TinyFT':
            net = TinyFT(p)
        elif self.name == 'AdditiveKAN':
            net = nn.Linear(p, 1)
            nn.init.zeros_(net.weight)
        else:
            net = nn.Sequential(nn.Linear(p,16), nn.ReLU(), nn.Dropout(.25), nn.Linear(16,1))
        self.net = net.to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.03)
        a, b = self.tensor(x), self.tensor(y-self.mu)
        for _ in range(80):
            opt.zero_grad()
            loss = (net(a).flatten()-b).square().mean()
            loss.backward()
            opt.step()
        net.eval()
        return self

    def basis(self, x):
        return np.column_stack((x/(1+np.exp(-np.clip(x,-40,40))), self.s.transform(x)))

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def predict(self, x):
        if self.name == 'AdditiveKAN':
            x = self.basis(x)
        return torch.cat([self.net(a).flatten() for a in self.tensor(x).split(256)]).cpu().numpy()+self.mu
