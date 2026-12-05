"""Vectorized independent PyTorch equations for the existing sparse operators.

The equations are checked against actual pinned consumer source fixtures. All
learned arrays use tinygrad's public (input,output) layout, without transposes
inside the matched benchmark. No tinygrad tensor arithmetic is used here.
"""
import numpy as np
import torch
import torch.nn.functional as F


class OrderedReference:
    def __init__(self,child,parent,graph,*,device='cpu'):
        self.device=device
        self.tables={}
        for name,t in (('child',child),('parent',parent)):
            self.tables[name]=self._table(t.indices,t.mask,t.weights,t.degrees)
        width=graph.indices.shape[1]-1
        indices=graph.indices[:,1:]
        mask=np.arange(width)[None,:]<graph.degrees[:,None]
        self.tables['neighbor']=self._table(indices,mask,np.ones_like(indices,dtype=np.float32),graph.degrees)

    def _table(self,indices,mask,weights,degrees):
        return dict(indices=torch.tensor(indices.astype(np.int64),device=self.device),
            mask=torch.tensor(mask,device=self.device),weights=torch.tensor(weights.astype(np.float32),device=self.device),
            degrees=torch.tensor(degrees.astype(np.int64),device=self.device))

    def messages(self,name,x,visible,slot_mask=None,*,area=True):
        t=self.tables[name]
        valid=t['mask'][None].expand(x.shape[0],-1,-1)
        if visible is not None:valid=valid & visible[:,t['indices']]
        if slot_mask is not None:valid=valid & slot_mask
        safe=torch.where(valid[:,:,:,None],x[:,t['indices']],0.)
        weights=torch.where(valid,t['weights'][None] if area else 1.,0.)
        total=weights.sum(2,keepdim=True)
        denom=torch.where(total>0,total,1.)
        return safe*(weights/denom)[:,:,:,None]

    @staticmethod
    def adjacent(ring,degrees):
        width=ring.shape[2]
        positions=torch.arange(width,device=ring.device)[None,:]
        last=(positions==degrees[:,None]-1)[None,:,:,None]
        first=(positions==0)[None,:,:,None]
        final=torch.where(last,ring,0.).sum(2,keepdim=True)
        previous=torch.where(first,final,ring.roll(1,2))
        following=torch.where(last,ring[:,:,:1],ring.roll(-1,2))
        mask=(positions<degrees[:,None])[None,:,:,None]
        return previous,following,mask

    def neighbor(self,x,visible,params,slot_mask=None):
        ring=self.messages('neighbor',x,visible,slot_mask,area=False)
        prev,nxt,mask=self.adjacent(ring,self.tables['neighbor']['degrees'])
        y=F.gelu(ring@params[0][0]+(prev+nxt)@params[0][1],approximate='none')
        return torch.where(mask,y,0.).sum(2)

    def child(self,x,visible,params,slot_mask=None):
        cw,cb,sw,sb=params
        msg=self.messages('child',x,visible,slot_mask)
        y=msg[:,:,0]@cw+cb
        if msg.shape[2]==1:return y
        sides=msg[:,:,1:]
        prev,nxt,mask=self.adjacent(sides,self.tables['child']['degrees']-1)
        terms=F.gelu(torch.cat((prev,sides,nxt),-1)@sw+sb,approximate='none')
        return y+torch.where(mask,terms,0.).sum(2)

    def parent(self,x,visible,params,slot_mask=None):
        msg=self.messages('parent',x,visible,slot_mask)
        return torch.stack([msg[:,:,k]@params[0][k] for k in range(msg.shape[2])],2).sum(2)

    def prefix(self,x,visible,params,slot_mask=None):
        return self.messages('parent',x,visible,slot_mask).sum(2)


def mean_reference(x,indices,mask,degrees):
    return torch.where(mask[None,:,:,None],x[:,indices],0.).sum(2)/degrees[None,:,None]


def laplacian_reference(x,visible,indices,active,coefficient):
    samples=x[:,indices]
    pair=active[None] & visible[:,indices[:,1:]] & visible[:,indices[:,:1]]
    valid=pair[:,:,:,None]
    difference=torch.where(valid,samples[:,:,1:],0.)-torch.where(valid,samples[:,:,:1],0.)
    return (difference*coefficient[None,:,:,None]).sum(2)
