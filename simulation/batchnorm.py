import torch
from torch import nn


class MovingBatchNorm1d(nn.Module):
    def __init__(self,num_features,eps=1e-4,decay=.1):
        super().__init__()
        self.eps=eps
        self.decay=decay
        self.weight=nn.Parameter(torch.zeros(num_features))
        self.bias=nn.Parameter(torch.zeros(num_features))
        self.register_buffer('step',torch.zeros(1))
        self.register_buffer('running_mean',torch.zeros(num_features))
        self.register_buffer('running_var',torch.ones(num_features))

    def forward(self,x,logpx):
        mean=self.running_mean.clone().detach()
        var=self.running_var.clone().detach()
        if self.training:
            batch_mean=x.mean(0)
            batch_var=x.var(0)
            self.running_mean.sub_(self.decay*(self.running_mean-batch_mean.detach()))
            self.running_var.sub_(self.decay*(self.running_var-batch_var.detach()))
            self.step+=1
        y=(x-mean)*torch.exp(-.5*torch.log(var+self.eps))
        y=y*torch.exp(self.weight)+self.bias
        logdet=-.5*torch.log(var+self.eps)+self.weight
        return y,logpx-logdet.expand_as(x).sum(1,keepdim=True)
