"""Snapshot-backed, host-only handoff for one complete multiresolution patch.

Loading checks identity and interchange consistency. Native construction
validates the mesh and supplies geometric coverage; JSON alone does not prove
intersection geometry or authenticate its producer.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from .stencil import Stencil,_integer
from .geometric import GeometricTopology
from .ordered_topology import OrderedGeometry
from .topology import SparseTopology

SCHEMA='catalan-embedding-patch-v1'


def _canonical(document):
    return json.dumps(document,sort_keys=True,separators=(',',':'),allow_nan=False)


def _bits(text):
    if not isinstance(text,str) or re.fullmatch('[0-9a-f]{16}',text) is None:
        raise ValueError('snapshot must contain exact lower-case binary64 bit strings')
    value=struct.unpack('>d',bytes.fromhex(text))[0]
    if not math.isfinite(value):raise ValueError('snapshot contains nonfinite geometry')
    return int(text,16).to_bytes(8,'little'),value


def snapshot_identity(snapshot,*,max_vertices=200_000,max_faces=100_000):
    """Recompute native-v1 identity from exact mesh bits and the metric policy.

    Native replay checks the slice-and-dice root's metric domain. This host
    check validates the serialization and identity without rebuilding geometry.
    """
    max_vertices=_integer(max_vertices,1,2**32-1,'snapshot vertex cap')
    max_faces=_integer(max_faces,1,2**32-1,'snapshot face cap')
    required={'profile','version','identityScheme','configurationId','family','surface','hexGeometry','mesh'}
    if not isinstance(snapshot,dict) or set(snapshot)!=required or snapshot['profile']!='catalan-dggs/native-configuration':
        raise ValueError('unsupported configuration snapshot')
    _integer(snapshot['version'],1,1,'snapshot version')
    domain='samavati-mbd/native-id/1/centroid-a3/1'
    if snapshot['identityScheme']!=domain:raise ValueError('unsupported identity scheme')
    family=snapshot['family'];kind=family.get('kind') if isinstance(family,dict) else None
    known={'hexagon':(1,'h',3),'hexagon4':(2,'h4',4),'hexagon7':(3,'h7',7),'hexagon13':(5,'h13',13)}
    extra=b''
    if kind=='hex-power':
        if set(family)!={'kind','aperture','steps'}:raise ValueError('invalid grouped family')
        a=_integer(family['aperture'],3,13,'aperture');steps=_integer(family['steps'],2,30,'steps')
        if a not in (3,4,7,13):raise ValueError('unsupported aperture')
        code,tag,ratio=4,'hp',a**steps;extra=bytes([a,steps])
        if ratio>2**64-1:raise ValueError('composite aperture exceeds native u64 domain')
    elif isinstance(kind,str) and kind in known:
        if set(family)!={'kind'}:raise ValueError('invalid family fields')
        code,tag,ratio=known[kind]
    else:raise ValueError('embedding patch requires a hexagonal family')
    surface=snapshot['surface']
    if not isinstance(surface,dict) or set(surface)!={'kind','radiusBits'}:raise ValueError('invalid surface')
    radius_bits,radius=_bits(surface['radiusBits'])
    if radius<=0 or not math.isfinite(4*math.pi*radius*radius) or radius*radius==0:raise ValueError('invalid sphere radius')
    if surface['kind']=='wgs84-authalic':
        if surface['radiusBits']!='41584dafcb942b14':raise ValueError('invalid authalic radius')
        surface_code=1
    elif surface['kind']=='sphere':surface_code=0
    else:raise ValueError('invalid surface kind')
    mesh=snapshot['mesh']
    if not isinstance(mesh,dict) or set(mesh)!={'coordinateEncoding','vertices','faces'} or mesh['coordinateEncoding']!='ieee754-binary64-hex':
        raise ValueError('invalid snapshot mesh encoding')
    vertices,faces=mesh['vertices'],mesh['faces']
    if not isinstance(vertices,list) or not 12<=len(vertices)<=max_vertices or not isinstance(faces,list) or not 20<=len(faces)<=max_faces:
        raise ValueError('snapshot mesh exceeds budget or is empty')
    if len(faces)!=2*len(vertices)-4:raise ValueError('snapshot is not a spherical triangular base')
    if kind=='hex-power' and len(faces)*ratio>2**64-1:
        raise ValueError('composite base exceeds native u64 face domain')
    h=hashlib.sha256(domain.encode());h.update(bytes([code])+extra+bytes([surface_code])+radius_bits)
    h.update(struct.pack('<QQ',len(vertices),len(faces)))
    for vertex in vertices:
        if not isinstance(vertex,list) or len(vertex)!=3:raise ValueError('invalid vertex shape')
        decoded=[_bits(v) for v in vertex]
        if any(abs(v)>1+1e-12 for _,v in decoded) or abs(math.sqrt(sum(v*v for _,v in decoded))-1)>1e-12:
            raise ValueError('snapshot vertices must be unit vectors')
        for bits,_ in decoded:h.update(bits)
    for face in faces:
        if not isinstance(face,list) or len(face)!=3:raise ValueError('invalid face')
        checked=[_integer(vertex,0,len(vertices)-1,'face vertex') for vertex in face]
        if len(set(checked))!=3:raise ValueError('invalid face')
        for vertex in checked:h.update(struct.pack('<I',vertex))
    identity=h.hexdigest()
    geometry=snapshot['hexGeometry']
    if geometry=='intrinsic-equilateral-gnomonic-v1':
        identity=hashlib.sha256(b'catalan-dggs/intrinsic-equilateral-gnomonic/1'+identity.encode()).hexdigest()
    elif geometry=='slice-dice-primal-v1':
        identity=hashlib.sha256(b'catalan-dggs/slice-dice-primal/1'+identity.encode()).hexdigest()
    elif geometry=='smooth-catalan':
        identity=hashlib.sha256(b'catalan-dggs/smooth-catalan-v1'+identity.encode()).hexdigest()
    elif geometry!='interpolating-v1':raise ValueError('unsupported geometry policy')
    if identity!=snapshot['configurationId']:raise ValueError('snapshot fingerprint mismatch')
    return identity,tag,ratio,len(vertices)


class ProviderPatch:
    """Complete fine-neighbor plus fine/coarse/fine hierarchy dependency closure.

    Fine input features use fine_input_ids. FeatureGather on
    select_children/select_neighbors aligns domains with bounded sparse VJPs.
    Parent/child area kernels and parameter-free prefix mixing are unchanged.
    """
    def __init__(self):
        raise TypeError('use ProviderPatch.from_document/from_native/load')

    @classmethod
    def from_document(cls,document,*,max_input_cells=1_000_000,max_output_cells=1_000_000,
                      max_samples=7_000_000,max_edges=7_000_000,max_padded_samples=14_000_000,
                      max_vertices=200_000,max_faces=100_000):
        if not isinstance(document,dict) or set(document)!={'schema','snapshot','neighbors','parents','children'} or document['schema']!=SCHEMA:
            raise ValueError('unsupported provider patch')
        config,tag,ratio,n0=snapshot_identity(document['snapshot'],max_vertices=max_vertices,max_faces=max_faces)
        if not isinstance(document['neighbors'],dict) or document['neighbors'].get('neighborOrder')!='native-cyclic-v1':
            raise ValueError('provider requires native cyclic neighbor order')
        common=dict(max_input_cells=max_input_cells,max_output_cells=max_output_cells)
        csr_limits=dict(**common,max_edges=max_edges,max_padded_samples=max_padded_samples)
        graph=Stencil.from_document(document['neighbors'],**common,max_samples=max_samples)
        parent=GeometricTopology.from_document(document['parents'],**csr_limits)
        child=GeometricTopology.from_document(document['children'],**csr_limits)
        for topology in (graph,parent,child):
            if topology.configuration!=config:raise ValueError('patch configuration mismatch')
            topology.require_complete_support()
        if parent.relation!='parents' or child.relation!='children' or graph.level!=parent.output_level or child.output_level!=parent.input_level or child.input_level!=graph.level:
            raise ValueError('incompatible patch hierarchy levels')
        if parent.support.output_ids!=graph.support.output_ids or parent.support.required_input_ids!=child.support.output_ids:
            raise ValueError('incomplete fine/coarse dependency closure')
        # Every table describes one frozen geometry. Check cross-table masses
        # and the exact coarse-first overlap evaluation, not just matching IDs.
        if not all(a==b for a,b in zip(parent.input_areas,child.output_areas)):
            raise ValueError('inconsistent coarse cell areas across hierarchy directions')
        fine_mass=dict(zip(child.input_ranks,child.input_areas))
        if any(fine_mass.get(rank)!=area for rank,area in zip(parent.output_ranks,parent.output_areas)):
            raise ValueError('inconsistent fine cell areas across hierarchy directions')
        parent_edges={}
        for i,fine in enumerate(parent.output_ranks):
            for edge in range(parent.offsets[i],parent.offsets[i+1]):
                parent_edges[(parent.input_ranks[parent.csr_indices[edge]],fine)]=parent.overlap_areas[edge]
        selected_fine=set(parent.output_ranks)
        child_edges={}
        for i,coarse in enumerate(child.output_ranks):
            for edge in range(child.offsets[i],child.offsets[i+1]):
                fine=child.input_ranks[child.csr_indices[edge]]
                if fine in selected_fine:child_edges[(coarse,fine)]=child.overlap_areas[edge]
        if parent_edges!=child_edges:raise ValueError('inconsistent reciprocal geometric overlaps')
        stride=document['snapshot']['family'].get('steps',1)
        for topology in (graph,parent,child):
            il=topology.level if isinstance(topology,Stencil) else topology.input_level
            ol=topology.level if isinstance(topology,Stencil) else topology.output_level
            def population(level):
                if level*stride>30:raise ValueError('level exceeds native composite index domain')
                faces=(2*n0-4)*ratio**level
                if faces>2**64-1:raise ValueError('level exceeds native u64 face domain')
                return faces//2+2
            ni,no=population(il),population(ol)
            if topology.input_ranks[-1]>=ni or topology.output_ranks[-1]>=no:
                raise ValueError('patch rank outside the frozen configuration')
            if topology.support.input_domain_complete!=(len(topology.input_ranks)==ni) or topology.support.output_domain_complete!=(len(topology.output_ranks)==no):
                raise ValueError('false whole-level coverage flag')
            expected=lambda level,ranks:tuple(f'mbd1.{config}.{tag}.{level}.{r}' for r in ranks)
            if topology.support.required_input_ids!=expected(il,topology.input_ranks) or topology.support.output_ids!=expected(ol,topology.output_ranks):
                raise ValueError('snapshot family or native ID mismatch')
        if parent.parent_inputs is None:raise ValueError('stable native parent order is required')
        result=cls.__new__(cls)
        result._document=_canonical(document)
        result.configuration=config;result.fine_level=graph.level;result.coarse_level=child.output_level
        result.neighbors=graph
        result.children=OrderedGeometry.from_geometric(child)
        result.parents=OrderedGeometry.from_geometric(parent,parent_order='rank')
        result.fine_output_ids=graph.support.output_ids;result.coarse_ids=parent.support.required_input_ids
        domain=tuple(sorted(set(graph.input_ranks)|set(child.input_ranks)))
        if len(domain)>max_input_cells:raise ValueError('combined fine halo exceeds budget')
        result.fine_input_ranks=domain
        result.fine_input_ids=tuple(f'mbd1.{config}.{tag}.{graph.level}.{r}' for r in domain)
        outputs=set(result.fine_output_ids)
        result.fine_halo_ids=tuple(i for i in result.fine_input_ids if i not in outputs)
        for name,ranks in (('select_children',child.input_ranks),('select_neighbors',graph.input_ranks),('select_outputs',graph.output_ranks)):
            setattr(result,name,SparseTopology.from_selection(config,graph.level,domain,ranks,**csr_limits))
        return result

    @classmethod
    def from_native(cls,executable,snapshot,fine_level,*,zones=None,grid_args=(),**limits):
        _integer(fine_level,1,30,'fine level')
        if isinstance(snapshot,dict):snapshot_doc=snapshot
        else:
            with Path(snapshot).open('rb') as source:payload=source.read(64*1024*1024+1)
            if len(payload)>64*1024*1024:raise ValueError('snapshot file exceeds byte budget')
            snapshot_doc=json.loads(payload)
        snapshot_identity(snapshot_doc,max_vertices=limits.get('max_vertices',200_000),max_faces=limits.get('max_faces',100_000))
        binary=str(Path(executable).resolve(strict=True))
        with tempfile.TemporaryDirectory(prefix='catalan-provider-') as directory:
            frozen=Path(directory)/'configuration.json';frozen.write_text(_canonical(snapshot_doc),encoding='utf-8')
            prefix=[binary,'--snapshot',str(frozen),*grid_args]
            def export(command,level,selected,relation=None):
                args=prefix+[command,str(level)]
                if relation is not None:args+=['--relation',relation]
                if selected is not None:
                    path=Path(directory)/f'{command}-{relation}-{level}.json'
                    path.write_text(json.dumps(list(selected)),encoding='utf-8');args+=['--zones',str(path)]
                run=subprocess.run(args,capture_output=True,timeout=120)
                if run.returncode:raise ValueError('native provider export failed: '+run.stderr.decode('utf-8',errors='replace').strip())
                return json.loads(run.stdout)
            graph=export('stencil',fine_level,zones)
            parent=export('geometric-stencil',fine_level,graph['support']['outputIds'],'parents')
            child=export('geometric-stencil',fine_level-1,parent['support']['requiredInputIds'],'children')
        return cls.from_document(dict(schema=SCHEMA,snapshot=snapshot_doc,neighbors=graph,parents=parent,children=child),**limits)

    def to_document(self):return json.loads(self._document)

    def save(self,path):
        envelope=dict(document=self.to_document(),sha256=hashlib.sha256(self._document.encode()).hexdigest())
        Path(path).write_text(_canonical(envelope)+'\n',encoding='utf-8')

    @classmethod
    def load(cls,path,*,max_bytes=128*1024*1024,**limits):
        _integer(max_bytes,1,2**31-1,'cache byte budget')
        with Path(path).open('rb') as source:payload=source.read(max_bytes+1)
        if len(payload)>max_bytes:raise ValueError('provider cache exceeds byte budget')
        envelope=json.loads(payload)
        if not isinstance(envelope,dict) or set(envelope)!={'document','sha256'} or hashlib.sha256(_canonical(envelope['document']).encode()).hexdigest()!=envelope['sha256']:
            raise ValueError('provider cache digest mismatch')
        return cls.from_document(envelope['document'],**limits)
