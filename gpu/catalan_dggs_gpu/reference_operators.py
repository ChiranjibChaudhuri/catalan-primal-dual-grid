"""Host FP64 loop definitions independent of the GPU gather/reverse tables."""
import numpy as np


def reference_reduce(topology,x,reduction="mean"):
    x=np.asarray(x,dtype=np.float64)
    result=np.empty((x.shape[0],topology.output_count,x.shape[-1]),dtype=np.float64)
    for i,(a,b) in enumerate(zip(topology.offsets,topology.offsets[1:])):
        values=x[:,topology.csr_indices[a:b],:]
        if reduction=="mean": result[:,i,:]=values.mean(axis=1)
        elif reduction=="sum": result[:,i,:]=values.sum(axis=1)
        elif reduction=="max": result[:,i,:]=values.max(axis=1)
        else: raise ValueError("invalid reduction")
    return result


def reference_graph(stencil,x,operation="mean",tau=0.5):
    x=np.asarray(x,dtype=np.float64)
    output=np.empty((x.shape[0],stencil.output_count,x.shape[-1]),dtype=np.float64)
    for i,(row,d) in enumerate(zip(stencil.indices,stencil.degrees)):
        values=x[:,row[1:int(d)+1],:]
        if operation=="sum": output[:,i,:]=values.sum(axis=1)
        elif operation=="max": output[:,i,:]=values.max(axis=1)
        elif operation=="mean": output[:,i,:]=values.mean(axis=1)
        elif operation=="laplacian": output[:,i,:]=values.mean(axis=1)-x[:,row[0],:]
        elif operation=="diffusion": output[:,i,:]=(1-tau)*x[:,row[0],:]+tau*values.mean(axis=1)
        else: raise ValueError("invalid graph operation")
    return output


def reference_polynomial(stencil,x,weight,bias=None):
    dtype=np.asarray(x).dtype
    power=np.asarray(x,dtype=np.float64)
    result=np.zeros((x.shape[0],stencil.output_count,weight.shape[-1]),dtype=np.float64)
    for k,w in enumerate(weight):
        if k: power=reference_graph(stencil,power)
        result+=power.astype(dtype).astype(np.float64)@w.astype(np.float64)
    return result if bias is None else result+bias
