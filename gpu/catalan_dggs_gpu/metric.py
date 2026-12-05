"""Host-only validated two-point geometry on the native spherical dual.

The producer checks actual dual polygons. Loading verifies table consistency,
positivity, reciprocal selected edges and declared full-level area closure;
JSON alone does not authenticate geometry or prove arbitrary-level convergence.
"""
import json
import math
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from ._npz import read_safe_npz
from .stencil import Stencil, _integer

SCHEMA='catalan-finite-volume-v1'
UNITS=dict(areas='steradians',edgeDistances='radians',dualLengths='radians',conductances='dimensionless')
MATCHING=dict(metric='unit-chord',absoluteTolerance=256*np.finfo(float).eps,
              relativeTolerance=1024*np.finfo(float).eps,scale='center-distance-radians',resolutionMargin=32.)
AREA_TOLERANCE=2e-9
_ARRAYS=('inputAreas','outputAreas','edgeDistances','dualLengths','conductances')
_FIELDS={'schema','configuration','level','topology',*_ARRAYS,'radiusMeters','maxStableUnitStep',
         'units','sharedVertexMatching','geometryScope'}


def _number(value,name):
    try:valid=type(value) in (int,float) and value>0 and value<=np.finfo(float).max and math.isfinite(value)
    except OverflowError:valid=False
    if not valid:raise ValueError(f'{name} must be a finite positive number')
    return float(value)


def _array(value,shape,name):
    if not isinstance(value,list) or len(value)!=shape[0]:raise ValueError(f'invalid {name} count')
    rows=value if len(shape)==2 else [value]
    width=shape[1] if len(shape)==2 else shape[0]
    for row in rows:
        try:valid=isinstance(row,list) and len(row)==width and not any(type(v) not in (int,float) or abs(v)>np.finfo(float).max for v in row)
        except OverflowError:valid=False
        if not valid:raise ValueError(f'invalid {name} shape or numeric values')
    result=np.asarray(value,dtype=np.float64)
    if not np.isfinite(result).all():raise ValueError(f'nonfinite {name}')
    return result


class FiniteVolumeTopology:
    def __init__(self):raise TypeError('use FiniteVolumeTopology factories')

    @property
    def input_count(self):return self.topology.input_count
    @property
    def output_count(self):return self.topology.output_count
    @property
    def input_ranks(self):return self.topology.input_ranks
    @property
    def output_ranks(self):return self.topology.output_ranks
    @property
    def support(self):return self.topology.support

    @classmethod
    def from_document(cls,document,*,max_metric_values=20_000_000,**limits):
        _integer(max_metric_values,1,2**31-1,'metric value cap')
        if (not isinstance(document,dict) or set(document)!=_FIELDS or document['schema']!=SCHEMA
                or document['units']!=UNITS or document['sharedVertexMatching']!=MATCHING
                or document['geometryScope']!='locally-checked-native-dual'):
            raise ValueError('unsupported native finite-volume geometry contract')
        raw=document['topology']
        if not isinstance(raw,dict) or raw.get('neighborOrder')!='native-cyclic-v1':
            raise ValueError('finite-volume metrics require native cyclic neighbor slots')
        # Count raw tables before creating reconstructed metric arrays.
        ni,no=raw.get('inputRanks'),raw.get('outputRanks')
        if not isinstance(ni,list) or not isinstance(no,list) or len(ni)+19*len(no)>max_metric_values:
            raise ValueError('finite-volume metric tables exceed allocation cap')
        topology=Stencil.from_document(raw,**limits)
        topology.require_complete_support()
        level=_integer(document['level'],0,30,'metric level')
        if document['configuration']!=topology.configuration or level!=topology.level:
            raise ValueError('finite-volume configuration/level differs from topology')
        ni,no=topology.input_count,topology.output_count
        inputs=_array(document['inputAreas'],(ni,),'input areas')
        outputs=_array(document['outputAreas'],(no,),'output areas')
        if np.any(inputs<=0) or np.any(inputs>4*np.pi) or np.any(outputs<=0) or np.any(outputs>4*np.pi):
            raise ValueError('cell areas must be finite positive steradians')
        if not np.array_equal(outputs,inputs[topology.indices[:,0]]):
            raise ValueError('output areas must equal their actual input-center areas')
        for flag,areas in [(topology.support.input_domain_complete,inputs),(topology.support.output_domain_complete,outputs)]:
            if flag and abs(float(areas.sum())/(4*np.pi)-1)>AREA_TOLERANCE:
                raise ValueError('declared complete native level does not close to 4pi steradians')
        distances=_array(document['edgeDistances'],(no,6),'edge distances')
        lengths=_array(document['dualLengths'],(no,6),'dual lengths')
        conductances=_array(document['conductances'],(no,6),'conductances')
        active=np.arange(6)[None,:]<topology.degrees[:,None]
        for array in (distances,lengths,conductances):
            if np.any(array[active]<=0) or np.any(array[~active]!=0):
                raise ValueError('active edge geometry must be positive and padding exactly zero')
        if np.any(distances[active]>=np.pi) or np.any(lengths[active]>=np.pi):
            raise ValueError('native edge lengths/distances must be minor angles')
        expected=lengths[active]/distances[active]
        if not np.array_equal(conductances[active],expected):
            raise ValueError('conductances disagree with dual length divided by center distance')
        tolerance=MATCHING['absoluteTolerance']+MATCHING['relativeTolerance']*distances[active]
        if (np.any(distances[active]<=MATCHING['resolutionMargin']*tolerance)
                or np.any(2*np.sin(lengths[active]/2)<=MATCHING['resolutionMargin']*tolerance)):
            raise ValueError('native dual edge geometry is numerically unresolved')
        selected={int(row[0]):i for i,row in enumerate(topology.indices)}
        for i,(row,degree) in enumerate(zip(topology.indices,topology.degrees)):
            for k in range(int(degree)):
                neighbor=int(row[k+1])
                if neighbor not in selected:continue
                other=selected[neighbor]
                reverse=np.flatnonzero(topology.indices[other,1:int(topology.degrees[other])+1]==row[0])
                if len(reverse)!=1:raise ValueError('missing reciprocal selected metric edge')
                slot=int(reverse[0])
                if any(array[i,k]!=array[other,slot] for array in (distances,lengths,conductances)):
                    raise ValueError('selected reciprocal edge geometry must be identical')
        radius=_number(document['radiusMeters'],'radius')
        if not math.isfinite(radius*radius) or radius*radius==0:raise ValueError('invalid squared radius')
        step=_number(document['maxStableUnitStep'],'stable unit step')
        calculated=float(np.min(outputs/conductances.sum(axis=1)))
        if not math.isclose(step,calculated,rel_tol=32*np.finfo(float).eps,abs_tol=0):
            raise ValueError('stable step disagrees with the positive finite-volume row sums')
        result=object.__new__(cls)
        result.topology=topology
        result.configuration,result.level=topology.configuration,level
        result.input_areas,result.output_areas=inputs,outputs
        result.edge_distances,result.dual_lengths,result.conductances=distances,lengths,conductances
        result.radius_meters,result.max_stable_unit_step=radius,min(step,calculated)
        result.active=active
        for array in (inputs,outputs,distances,lengths,conductances,active):array.setflags(write=False)
        return result

    def max_stable_step(self,units='unit-sphere'):
        if units not in ('unit-sphere','physical'):raise ValueError('invalid finite-volume units')
        value=self.max_stable_unit_step*(self.radius_meters**2 if units=='physical' else 1.)
        if not math.isfinite(value) or value<=0:raise ValueError('unresolved stable step in requested units')
        return value

    def to_document(self):
        stencil=self.topology
        return dict(schema=SCHEMA,configuration=self.configuration,level=self.level,
            topology=dict(schema='catalan-hex-stencil-v1',layout='center-plus-native-neighbor-slots-v1',
                configuration=self.configuration,level=self.level,inputRanks=[str(r) for r in self.input_ranks],
                outputRanks=[str(r) for r in self.output_ranks],indices=stencil.indices.tolist(),degrees=stencil.degrees.tolist(),
                neighborOrder='native-cyclic-v1',support=stencil.require_complete_support().to_document()),
            inputAreas=self.input_areas.tolist(),outputAreas=self.output_areas.tolist(),
            edgeDistances=self.edge_distances.tolist(),dualLengths=self.dual_lengths.tolist(),conductances=self.conductances.tolist(),
            radiusMeters=self.radius_meters,maxStableUnitStep=self.max_stable_unit_step,
            units=dict(UNITS),sharedVertexMatching=dict(MATCHING),geometryScope='locally-checked-native-dual')

    @classmethod
    def from_native(cls,executable,level,*,grid_args=('--family','hex'),zones=None,**limits):
        _integer(level,0,30,'level')
        command=[str(Path(executable).resolve(strict=True)),*grid_args,'finite-volume-stencil',str(level)]
        with tempfile.TemporaryDirectory(prefix='catalan-finite-volume-') as directory:
            if zones is not None:
                path=Path(directory)/'zones.json';path.write_text(json.dumps(list(zones)),encoding='utf8')
                command+=['--zones',str(path)]
            result=subprocess.run(command,capture_output=True,timeout=120)
            if result.returncode:raise ValueError(f'native finite volume failed: {result.stderr.decode(errors="replace").strip()}')
            return cls.from_document(json.loads(result.stdout),**limits)

    @classmethod
    def from_json(cls,path,**limits):
        return cls.from_document(json.loads(Path(path).read_text(encoding='utf8')),**limits)

    def save(self,path):
        document=self.to_document()
        arrays={name:np.asarray(document.pop(name),dtype=np.float64) for name in _ARRAYS}
        with Path(path).open('wb') as destination:
            np.savez_compressed(destination,metadata=np.array(json.dumps(document,allow_nan=False)),**arrays)

    @classmethod
    def load(cls,path,**limits):
        caps=[('max_input_cells',1_000_000),('max_output_cells',1_000_000),('max_samples',7_000_000),('max_metric_values',20_000_000)]
        checked={name:_integer(limits.get(name,default),1,2**63-1 if name=='max_samples' else 2**31-1,name) for name,default in caps}
        max_meta=min(2**31-1,max(4_194_304,1536*(checked['max_input_cells']+checked['max_output_cells'])))
        holder={}

        def _build_specs(meta_arr):
            try:
                doc=json.loads(meta_arr.item())
            except (ValueError,TypeError) as exc:
                raise ValueError('invalid cached finite-volume metadata JSON') from exc
            raw=doc.get('topology') if isinstance(doc,dict) else None
            if not isinstance(raw,dict) or not isinstance(raw.get('inputRanks'),list) or not isinstance(raw.get('outputRanks'),list):
                raise ValueError('invalid cached finite-volume topology')
            ni,no=len(raw['inputRanks']),len(raw['outputRanks'])
            if (ni>checked['max_input_cells'] or no>checked['max_output_cells'] or 7*no>checked['max_samples']
                    or ni+19*no>checked['max_metric_values']):
                raise ValueError('cached finite-volume tables exceed allocation cap')
            holder['document']=doc
            shapes={'inputAreas':(ni,),'outputAreas':(no,),**{name:(no,6) for name in _ARRAYS[2:]}}
            return {name:{'shape':shapes[name],'kinds':'f','itemsize':8} for name in _ARRAYS}

        arrays=read_safe_npz(
            path,
            expected_members={'metadata.npy',*(name+'.npy' for name in _ARRAYS)},
            array_specs=_build_specs,
            metadata_member='metadata.npy',
            max_metadata_bytes=max_meta,
        )
        document=holder['document']
        for name in _ARRAYS:
            document[name]=arrays[name].tolist()
        return cls.from_document(document,**limits)
