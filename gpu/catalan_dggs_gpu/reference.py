"""Independent NumPy forward reference for validation outside GPU timing."""
import numpy as np


def reference_forward(stencil, x, weight, bias=None, *, mode="isotropic", depthwise=False, output_rows=None):
    if mode not in ("isotropic","directional"):
        raise ValueError("unsupported reference mode")
    x,weight = np.asarray(x,dtype=np.float64),np.asarray(weight,dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != stencil.input_count:
        raise ValueError("reference input must be [batch,input_cells,channels]")
    rows = np.arange(stencil.output_count) if output_rows is None else np.asarray(output_rows,dtype=np.int64)
    if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= stencil.output_count):
        raise ValueError("invalid reference output selection")
    indices,degree = stencil.indices[rows],stencil.degrees[rows]
    mask = np.arange(7)[None,:] <= degree[:,None]
    samples = np.where(mask[None,:,:,None],x[:,indices,:],0.0)
    if mode == "isotropic":
        samples = np.stack((samples[:,:,0,:],samples[:,:,1:,:].sum(axis=2)/degree[None,:,None]),axis=2)
    if depthwise:
        result = np.einsum("bnkc,kc->bnc",samples,weight)
    else:
        result = np.einsum("bnkc,kco->bno",samples,weight)
    return result if bias is None else result+np.asarray(bias,dtype=np.float64)
