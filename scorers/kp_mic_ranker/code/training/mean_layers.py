import torch
from torch import nn
from torch.nn import functional as F

class Head(nn.Module):
    """Per-residue head: 36 inputs -> 16 tanh channels (2 x 8), pooled over residues, plus the C-terminal flag, read out to one
    residual in (-.35, .35). attention=False (the only use in this package) pools uniformly; True pools with softmax weights."""

    def __init__(self,attention):
        super().__init__()
        self.channel=nn.Linear(36,16)
        self.readout=nn.Linear(17,1)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)
        self.attention=attention

    def forward(self,x,mask,term):
        h=self.channel(x).tanh().reshape(len(x),x.size(1),2,8)
        uniform=(mask/mask.sum(1,keepdim=True)).unsqueeze(-1).expand(-1,-1,2)
        if self.attention:w=(2*h[:,:,:,0]).masked_fill(~mask[:,:,None],-torch.inf).softmax(dim=1)
        else:w=uniform
        pooled=(h*w[:,:,:,None]).sum(dim=1).reshape(len(x),16)
        val=self.readout(torch.cat([pooled,term[:,None]],1)).squeeze(1)
        res=.35*torch.tanh(val/.35)
        return res,w,uniform

def rank_loss(s,bounds):
    """Mean logistic pair loss softplus(-(s[i] - s[j])) over the index pairs in bounds."""
    i,j=bounds
    return F.softplus(-(s[i]-s[j])).mean()
