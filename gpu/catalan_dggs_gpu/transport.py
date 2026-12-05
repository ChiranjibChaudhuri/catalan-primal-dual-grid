"""Checked spin-one tangent transport with complete native one-ring support."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from ._npz import read_safe_npz
from .stencil import Stencil,_integer

SCHEMA='catalan-tangent-transport-v1'
POLICY='least-aligned-axis-v1'
DOMAIN=b'catalan-dggs/tangent-frames/1\0'
TOLERANCE=2e-10

def _identity(stencil,centers,frames):
    h=hashlib.sha256(DOMAIN);h.update(stencil.configuration.encode());h.update(bytes([stencil.level]))
    for rank in stencil.input_ranks:h.update(rank.to_bytes(16,'little'))
    h.update(np.asarray(centers,dtype='<f8').tobytes());h.update(np.asarray(frames,dtype='<f8').tobytes())
    return h.hexdigest()

def _array(value,shape,name):
    def check(row,dims):
        if not dims:
            try:finite=type(row) in (float,int) and math.isfinite(row)
            except OverflowError:finite=False
            if not finite:raise ValueError('nonfinite or nonnumeric '+name)
        else:
            if not isinstance(row,list) or len(row)!=dims[0]:raise ValueError('invalid '+name+' shape')
            for child in row:check(child,dims[1:])
    check(value,shape)
    return np.array(value,dtype=np.float64)

def _rotations(theta):
    c,s=np.cos(theta),np.sin(theta)
    return np.stack((np.stack((c,-s),axis=-1),np.stack((s,c),axis=-1)),axis=-2)

class TransportTopology:
    def __init__(self):raise TypeError('use TransportTopology factories')
    @property
    def input_count(self):return self.stencil.input_count
    @property
    def output_count(self):return self.stencil.output_count

    @classmethod
    def from_document(cls,document,*,max_input_cells=1_000_000,max_output_cells=1_000_000,
                      max_samples=7_000_000,max_transport_values=36_000_000):
        cap=_integer(max_transport_values,1,2**63-1,'transport value cap')
        if not isinstance(document,dict) or document.get('schema')!=SCHEMA or document.get('transport')!='shortest-great-circle-spin-one-v1':
            raise ValueError('unsupported transport schema')
        if document.get('framePolicy') not in (POLICY,'regauged-v1'):raise ValueError('unsupported frame policy')
        stencil=Stencil.from_document(document.get('stencil'),max_input_cells=max_input_cells,
                                      max_output_cells=max_output_cells,max_samples=max_samples)
        stencil.require_complete_support()
        if document.get('configuration')!=stencil.configuration:raise ValueError('transport configuration mismatch')
        ni,no=stencil.input_count,stencil.output_count
        if 9*ni+24*no>cap:raise ValueError('transport arrays exceed allocation cap')
        centers=_array(document.get('inputCenters'),(ni,3),'input centers')
        frames=_array(document.get('inputFrames'),(ni,2,3),'input frames')
        rotations=_array(document.get('rotations'),(no,6,2,2),'rotations')
        if not np.allclose(np.sum(centers*centers,axis=-1),1,atol=2e-12,rtol=0):raise ValueError('centers must be unit directions')
        if not np.allclose(np.einsum('nki,nli->nkl',frames,frames),np.eye(2),atol=TOLERANCE,rtol=0):raise ValueError('frames must be orthonormal')
        if not np.allclose(np.einsum('nki,ni->nk',frames,centers),0,atol=TOLERANCE,rtol=0):raise ValueError('frames must be tangent')
        if not np.allclose(np.cross(frames[:,0],frames[:,1]),centers,atol=TOLERANCE,rtol=0):raise ValueError('frames must be positively oriented')
        if document['framePolicy']==POLICY:
            axis=np.eye(3)[np.argmin(np.abs(centers),axis=-1)]
            e=axis-np.sum(axis*centers,axis=-1,keepdims=True)*centers;e/=np.linalg.norm(e,axis=-1,keepdims=True)
            if not np.allclose(frames[:,0],e,atol=TOLERANCE,rtol=0):raise ValueError('canonical frame policy mismatch')
        identity=_identity(stencil,centers,frames)
        if document.get('frameIdentity')!=identity:raise ValueError('frame identity mismatch')
        selected={int(row[0]):i for i,row in enumerate(stencil.indices)}
        for i,(row,degree) in enumerate(zip(stencil.indices,stencil.degrees)):
            target=int(row[0]);q=centers[target]
            for k in range(6):
                t=rotations[i,k]
                if k>=degree:
                    if np.any(t!=0):raise ValueError('transport padding must be zero')
                    continue
                source=int(row[k+1]);p=centers[source];den=1+np.dot(p,q)
                if den<=1e-10 or np.linalg.norm(p-q)<=256*np.finfo(float).eps:raise ValueError('antipodal or unresolved transport edge')
                moved=frames[source]-np.outer(frames[source]@q,(p+q)/den)
                expected=frames[target]@moved.T
                if not np.allclose(t,expected,atol=TOLERANCE,rtol=0):raise ValueError('incorrect great-circle transport')
                if not np.allclose(t.T@t,np.eye(2),atol=TOLERANCE,rtol=0) or abs(np.linalg.det(t)-1)>TOLERANCE:
                    raise ValueError('transport must be in SO(2)')
                if source in selected:
                    j=selected[source];other=stencil.indices[j];back=np.flatnonzero(other[1:int(stencil.degrees[j])+1]==target)
                    if len(back)!=1 or not np.array_equal(t.view(np.uint64),rotations[j,int(back[0])].T.copy().view(np.uint64)):
                        raise ValueError('transport reciprocal must be an exact transpose')
        result=cls.__new__(cls);result.stencil=stencil;result.input_centers=centers;result.input_frames=frames;result.rotations=rotations
        result.frame_identity=identity;result.frame_policy=document['framePolicy']
        for a in [centers,frames,rotations]:a.setflags(write=False)
        result._cached_meta=(stencil.input_ranks,stencil.output_ranks,stencil.support)
        result._cached_meta_digest=result._hash_meta(stencil.input_ranks,stencil.output_ranks,stencil.support)
        result._seal=result._digest()
        return result

    @staticmethod
    def _hash_meta(input_ranks,output_ranks,support):
        h=hashlib.blake2b(digest_size=32)
        h.update(len(input_ranks).to_bytes(8,'little'))
        h.update(len(output_ranks).to_bytes(8,'little'))
        for r in input_ranks:h.update(int(r).to_bytes(16,'little'))
        for r in output_ranks:h.update(int(r).to_bytes(16,'little'))
        h.update(b'1' if support is not None else b'0')
        if support is not None:
            h.update(json.dumps(support.to_document(),sort_keys=True,separators=(',',':')).encode())
        return h.digest()

    def _document(self):
        s=self.stencil
        stencil=dict(schema='catalan-hex-stencil-v1',layout='center-plus-native-neighbor-slots-v1',configuration=s.configuration,
            level=s.level,inputRanks=[str(r) for r in s.input_ranks],outputRanks=[str(r) for r in s.output_ranks],
            indices=s.indices.tolist(),degrees=s.degrees.tolist(),neighborOrder='native-cyclic-v1',support=s.support.to_document())
        return dict(schema=SCHEMA,configuration=s.configuration,framePolicy=self.frame_policy,frameIdentity=self.frame_identity,
            stencil=stencil,inputCenters=self.input_centers.tolist(),inputFrames=self.input_frames.tolist(),
            rotations=self.rotations.tolist(),transport='shortest-great-circle-spin-one-v1')
    def _digest(self):
        s=self.stencil
        h=hashlib.blake2b(digest_size=32)
        for field in (SCHEMA,s.configuration,self.frame_policy,self.frame_identity):
            raw=field.encode()
            h.update(len(raw).to_bytes(8,'little'));h.update(raw)
        h.update(int(s.level).to_bytes(4,'little'))
        cached=getattr(self,'_cached_meta',None)
        if cached is not None and s.input_ranks is cached[0] and s.output_ranks is cached[1] and s.support is cached[2]:
            h.update(self._cached_meta_digest)
        else:
            h.update(self._hash_meta(s.input_ranks,s.output_ranks,s.support))
        for arr in (s.indices,s.degrees,self.input_centers,self.input_frames,self.rotations):
            a=arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
            h.update(a.dtype.str.encode());h.update(b':');h.update(repr(a.shape).encode());h.update(b':')
            h.update(memoryview(a).cast('B'))
        return h.digest()
    def validate_integrity(self):
        try:valid=self._digest()==self._seal
        except (ValueError,TypeError,AttributeError,OverflowError):valid=False
        if not valid:raise ValueError('transport topology changed after validation')
        return self
    def spin_rotors(self,spin=1):
        """Return compact SO(2) spin-k rotors `(cos(k*theta), sin(k*theta))` `[output, 6, 2]`.

        Active edges have unit rotors computed via exact Chebyshev / complex-power
        recurrence from the validated spin-1 rotations (no trig calls, exact
        reciprocity `R(k*theta_ji) = R(k*theta_ij)^T`). Padding slots are zero.
        """
        self.validate_integrity()
        k=_integer(spin,0,16,'spin weight')
        no=self.output_count
        active=np.arange(6)[None,:]<self.stencil.degrees[:,None]
        if k==0:
            out=np.zeros((no,6,2),dtype=np.float64)
            out[active,0]=1.0
            return out
        c1=self.rotations[:,:,0,0]
        s1=self.rotations[:,:,1,0]
        if k==1:
            out=np.stack((c1,s1),axis=-1)
            out[~active]=0.0
            return out
        # Binary exponentiation of complex unit rotor (c1 + i*s1)^k.
        cr=np.ones((no,6),dtype=np.float64);sr=np.zeros((no,6),dtype=np.float64)
        bc=c1.copy();bs=s1.copy()
        n=k
        while n>0:
            if n&1:
                cr,sr=cr*bc-sr*bs,sr*bc+cr*bs
            n>>=1
            if n>0:
                bc,bs=bc*bc-bs*bs,2.0*bc*bs
        out=np.stack((cr,sr),axis=-1)
        norms=np.hypot(cr,sr)
        out[active]/=norms[active,None]
        out[~active]=0.0
        return out
    def spin_rotations(self,spin=1):
        """Return 2x2 SO(2) spin-k transport matrices `[output, 6, 2, 2]`."""
        rotors=self.spin_rotors(spin)
        c,s=rotors[...,0],rotors[...,1]
        return np.stack((np.stack((c,-s),axis=-1),np.stack((s,c),axis=-1)),axis=-2)
    def to_document(self):self.validate_integrity();return self._document()
    def regauge(self,angles):
        self.validate_integrity()
        raw=np.asarray(angles)
        if raw.dtype.kind not in 'fiu':raise ValueError('finite input-frame angles required')
        theta=raw.astype(np.float64,copy=False)
        if theta.shape!=(self.input_count,) or not np.isfinite(theta).all():raise ValueError('finite input-frame angles required')
        r=_rotations(theta);frames=np.einsum('nji,njk->nik',r,self.input_frames)
        values=np.zeros_like(self.rotations);pairs={}
        s=self.stencil
        for i,(row,degree) in enumerate(zip(s.indices,s.degrees)):
            target=int(row[0])
            for k in range(int(degree)):
                source=int(row[k+1]);lo,hi=sorted((source,target));key=(lo,hi)
                if key not in pairs:
                    old=self.rotations[i,k] if target==hi else self.rotations[i,k].T
                    pairs[key]=r[hi].T@old@r[lo]
                values[i,k]=pairs[key] if target==hi else pairs[key].T
        doc=self._document();doc.update(framePolicy='regauged-v1',inputFrames=frames.tolist(),rotations=values.tolist(),frameIdentity=_identity(s,self.input_centers,frames))
        return type(self).from_document(doc)
    def save(self,path):
        document=self.to_document()
        with Path(path).open('wb') as f:np.savez_compressed(f,document=np.array(json.dumps(document,allow_nan=False)))
    @classmethod
    def load(cls,path,*,max_cache_bytes=256_000_000,**limits):
        cap=_integer(max_cache_bytes,1,2**31-1,'cache byte cap')
        arrays=read_safe_npz(
            path,
            expected_members={'document.npy'},
            array_specs={'document':{'shape':(),'kinds':'U','max_itemsize':cap,'max_bytes':cap}},
            max_metadata_bytes=cap,
        )
        try:
            doc=json.loads(arrays['document'].item())
        except (ValueError,TypeError) as exc:
            raise ValueError('invalid transport cache JSON') from exc
        return cls.from_document(doc,**limits)
    @classmethod
    def from_json(cls,path,**limits):return cls.from_document(json.loads(Path(path).read_text(encoding='utf-8')),**limits)
    @classmethod
    def from_native(cls,executable,level,*,grid_args=(),zones=None,**limits):
        _integer(level,0,30,'level');command=[str(Path(executable).resolve(strict=True)),*grid_args,'transport-stencil',str(level)]
        with tempfile.TemporaryDirectory(prefix='catalan-transport-') as folder:
            if zones is not None:
                path=Path(folder)/'zones.json';path.write_text(json.dumps(list(zones)),encoding='utf-8');command+=['--zones',str(path)]
            result=subprocess.run(command,capture_output=True,timeout=120)
        if result.returncode:raise ValueError('native transport failed: '+result.stderr.decode(errors='replace'))
        return cls.from_document(json.loads(result.stdout),**limits)
