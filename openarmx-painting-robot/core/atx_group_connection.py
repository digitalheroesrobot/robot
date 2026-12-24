"""Bounded, CAD-checked spray-on recovery between ATX exterior strokes.

This produces geometry proposals, not an IK or moving-scene certificate.
All original anchors survive; AT2 and AT4 must validate the entire route.
"""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation, Slerp


def arc(points):
    return float(np.linalg.norm(np.diff([p["nozzle_mm"] for p in points], axis=0), axis=1).sum())


class ConnectionSearch:
    def __init__(self, vertices, faces, labels, allowed, patches, profile, spacing, tilt, stop,
                 *, surface=None, clearance=None):
        from core.fast_paint_coverage import VTKSurface
        from core.standard_clearance import AdjacentStandoff
        from core.standard_adaptive_standoff import exterior_repair_limit
        self.v, self.f = np.asarray(vertices,float), np.asarray(faces,int)
        self.labels = np.asarray(labels,int)
        self.tri = self.v[self.f]
        cross = np.cross(self.tri[:,1]-self.tri[:,0],self.tri[:,2]-self.tri[:,0])
        norm = np.linalg.norm(cross,axis=1)
        self.ok = np.asarray(allowed,bool)&np.isin(self.labels,list(patches))&(norm>1e-12)
        self.normal = cross/np.maximum(norm[:,None],1e-20)
        self.centers = self.tri.mean(axis=1)
        self.surface = surface if surface is not None else VTKSurface(self.v,self.f,profile,1.,solid_gun=True)
        self.clearance = clearance if clearance is not None else AdjacentStandoff(self.v,self.f,self.labels)
        self.minimum = float(profile["standoff_mm"])
        self.maximum = exterior_repair_limit(profile)
        self.cos = math.cos(math.radians(tilt))
        self.spacing = min(float(spacing),5.)
        self.stop = stop
        self.graph = None
        self.edge_mid = {}

    def witness(self, nozzle, quat):
        self.stop()
        nozzle = np.asarray(nozzle,float)
        axis = Rotation.from_quat(quat).as_matrix()[:,2]
        hit = self.surface.first_hit(nozzle,nozzle+axis*(self.maximum+1e-4))
        if hit is None: return None
        target,face = hit
        gap = np.linalg.norm(target-nozzle)
        if (not 0<=face<len(self.ok) or not self.ok[face] or
                not self.minimum-1e-6<=gap<=self.maximum+1e-6 or
                -axis@self.normal[face]<self.cos-1e-9 or
                self.surface.closest_point(nozzle)[2]<self.minimum-1e-6 or
                self.clearance.too_close(nozzle,self.labels[face],self.minimum) or
                self.surface.collides(nozzle,axis)):
            return None
        return dict(nozzle_mm=np.asarray(nozzle).tolist(),surface_mm=target.tolist(),
                    quat_xyzw=np.asarray(quat).tolist(),face=int(face),
                    surface_normal=self.normal[face].tolist(),surface_id=int(self.labels[face]))

    def gap_witness(self,nozzle,quat):
        """Side-only spray-on connector: a virtual aim, NOT a CAD impact.

        All geometry is checked against the COMPLETE product mesh. The
        center ray need not hit selected material, but gun collision and
        minimum physical clearance remain mandatory.
        """
        self.stop()
        nozzle=np.asarray(nozzle,float)
        quat=np.asarray(quat,float)
        if not np.isfinite(nozzle).all() or not np.isfinite(quat).all():return None
        axis=Rotation.from_quat(quat).as_matrix()[:,2]
        if (self.surface.closest_point(nozzle)[2]<self.minimum-1e-6
                or self.surface.collides(nozzle,axis)):return None
        return dict(nozzle_mm=nozzle.tolist(),quat_xyzw=quat.tolist(),
                    surface_mm=(nozzle+self.minimum*axis).tolist(),
                    surface_normal=(-axis).tolist(),face=-1,surface_id=-1,
                    connector_only=True,side_gap_connector=True,atx_pose_ids=[])

    def gap_segment(self,a,b):
        """Sample a spray-on connector at the existing collision resolution."""
        p,q=np.asarray(a["nozzle_mm"]),np.asarray(b["nozzle_mm"])
        rotations=Rotation.from_quat([a["quat_xyzw"],b["quat_xyzw"]])
        angle=(rotations[0].inv()*rotations[1]).magnitude()
        distance=np.linalg.norm(q-p)
        if distance<1e-8:return None
        controls=max(2,math.ceil(distance/self.spacing),math.ceil(math.degrees(angle)/5.))
        subdivisions=max(1,math.ceil(distance/controls/min(1.,self.spacing)),
                         math.ceil(math.degrees(angle)/controls))
        n=controls*subdivisions
        if n>30000:return None
        qs=Slerp([0.,1.],rotations)(np.linspace(0.,1.,n+1)).as_quat()
        out=[]
        for i in range(n+1):
            value=self.gap_witness(p+(q-p)*i/n,qs[i])
            if value is None:return None
            if 0<i<n and i%subdivisions==0:out.append(value)
        return out

    def gap_bridge(self,left,right):
        """Prefer a tangent-matched curve, with a checked direct alternative."""
        from core.atx_side_baseline import endpoint_turn
        a,b=left[-1],right[0]
        proposal=endpoint_turn(left,right,self.spacing)
        if proposal:
            curve=[a]
            for p in proposal:
                w=self.gap_witness(p["nozzle_mm"],p["quat_xyzw"])
                if w is None:break
                curve.append(w)
            else:
                curve.append(b)
                if all(self.gap_segment(p,q) is not None for p,q in zip(curve,curve[1:])):
                    return curve[1:-1]
        return self.gap_segment(a,b)

    def segment(self,a,b):
        """Validate intermediate TCP and SLERP samples, at <=1 mm and <=1 deg."""
        if a.get("side_gap_connector") or b.get("side_gap_connector"):
            return self.gap_segment(a,b)
        p,q=np.asarray(a["nozzle_mm"]),np.asarray(b["nozzle_mm"])
        rotations=Rotation.from_quat([a["quat_xyzw"],b["quat_xyzw"]])
        angle=(rotations[0].inv()*rotations[1]).magnitude()
        if np.linalg.norm(q-p)<1e-8 and angle>1e-6:return None
        distance=np.linalg.norm(q-p)
        controls=max(1,math.ceil(distance/self.spacing),math.ceil(math.degrees(angle)/5.))
        subdivisions=max(1,math.ceil(distance/controls/min(1.,self.spacing)),
                         math.ceil(math.degrees(angle)/controls))
        n=controls*subdivisions
        if n>30000:return None
        qs=Slerp([0.,1.],rotations)(np.linspace(0.,1.,n+1)).as_quat()
        out=[]
        for i in range(1,n):
            value=self.witness(p+(q-p)*i/n,qs[i])
            if value is None:return None
            if i%subdivisions==0:out.append(value)
        return out

    def build_graph(self):
        """Use shared CAD edges only; no jumping across gaps or unselected faces."""
        edges={}
        for face in np.flatnonzero(self.ok):
            self.stop()
            t=self.f[face]
            for a,b in zip(t,np.roll(t,-1)):
                edges.setdefault(tuple(sorted((int(a),int(b)))),[]).append(int(face))
        rows=[];cols=[];weights=[]
        for edge,fs in edges.items():
            if len(fs)!=2:continue
            a,b=fs
            mid=self.v[list(edge)].mean(axis=0)
            self.edge_mid[a,b]=self.edge_mid[b,a]=mid
            w=max(1e-8,np.linalg.norm(self.centers[a]-mid)+np.linalg.norm(self.centers[b]-mid))
            rows.extend([a,b]);cols.extend([b,a]);weights.extend([w,w])
        self.graph=csr_matrix((weights,(rows,cols)),shape=(len(self.f),len(self.f)))

    def guide(self,a,b,curvature=False):
        if self.graph is None:self.build_graph()
        start,end=int(a["face"]),int(b["face"])
        if not self.ok[start] or not self.ok[end]:return None
        graph=self.graph
        if curvature:
            graph=graph.tocoo()
            w=graph.data*(1+3*(1-np.einsum("ij,ij->i",self.normal[graph.row],self.normal[graph.col])))
            graph=csr_matrix((w,(graph.row,graph.col)),shape=graph.shape)
        distances,parents=dijkstra(graph,indices=start,return_predecessors=True)
        if not np.isfinite(distances[end]):return None
        chain=[end]
        while chain[-1]!=start:
            chain.append(int(parents[chain[-1]]))
        chain.reverse()
        # Route via shared edges and face centers (all line segments remain on
        # their triangle). Use endpoint and bisector normals at transitions.
        points=[np.asarray(a["surface_mm"])]
        normals=[-Rotation.from_quat(a["quat_xyzw"]).as_matrix()[:,2]]
        for i,face in enumerate(chain):
            if i:
                p=chain[i-1]
                points.append(self.edge_mid[p,face])
                normals.append(self.normal[p]+self.normal[face])
            if len(chain)>1:
                points.append(self.centers[face]);normals.append(self.normal[face])
        points.append(np.asarray(b["surface_mm"]))
        normals.append(-Rotation.from_quat(b["quat_xyzw"]).as_matrix()[:,2])
        if any(np.linalg.norm(n)<1e-9 for n in normals):return None
        return points,[n/np.linalg.norm(n) for n in normals]

    def detour(self,a,b,guide,distance):
        from core.standard_waypoints import _axis
        targets,normals=guide
        controls=[a]
        prior=Rotation.from_quat(a["quat_xyzw"]).as_matrix()[:,0]
        for i in range(len(targets)-1):
            self.stop()
            n=max(1,math.ceil(np.linalg.norm(targets[i+1]-targets[i])/self.spacing))
            for j in range(1,n+1):
                if i==len(targets)-2 and j==n:break
                t=j/n
                point=(1-t)*targets[i]+t*targets[i+1]
                normal=(1-t)*normals[i]+t*normals[i+1]
                if np.linalg.norm(normal)<1e-9:return None
                normal/=np.linalg.norm(normal)
                rot=_axis(normal,prior);prior=rot[:,0]
                quat=Rotation.from_matrix(rot).as_quat()
                value=self.witness(point+distance*normal,quat)
                if value is None:return None
                controls.append(value)
                if len(controls)>30000:return None
        controls.append(b)
        out=[]
        for i,(p,q) in enumerate(zip(controls,controls[1:])):
            segment=self.segment(p,q)
            if segment is None:return None
            if i:out.append(p)
            out.extend(segment)
            if len(out)>30000:return None
        return out

    def connect(self,a,b):
        # Direct interpolation first; a geometric detour may avoid a hole,
        # sharp corner or interference. Never accept a spray ray in free air.
        candidate=self.segment(a,b)
        if candidate is not None:return candidate
        options=[]
        for curvature in (False,True):
            guide=self.guide(a,b,curvature)
            if guide is None:continue
            for distance in sorted({self.minimum,min(self.maximum,self.minimum+10.),
                                    min(self.maximum,self.minimum+25.),self.maximum}):
                candidate=self.detour(a,b,guide,distance)
                if candidate is not None:options.append(candidate)
        return min(options,key=lambda p:arc([a,*p,b])) if options else None


def join_strokes(strokes,search,stop,progress=lambda _:None,*,allow_partial=False):
    """Beam-search route order/directions; minimize valid added spray length."""
    if len(strokes)<=1:return strokes
    if any(s.get("internal") for s in strokes):
        # Bore insertion constraints differ from exterior; never reverse or
        # fabricate an entry/exit. Keep the original strokes for remediation.
        return []
    points=[]
    for s in strokes:
        points.append([dict(p,surface_id=p.get("surface_id",s["surface"])) for p in s["points"]])
    n=len(points)
    def route(i,reverse):return points[i][::-1] if reverse else points[i]
    starts=sorted(set(np.linspace(0,n-1,min(n,8)).round().astype(int)))
    beam=[(0.,(i,),route(i,r)) for i in starts for r in (False,True)]
    cache={};attempts=0
    for depth in range(1,n):
        stop()
        next_beam=[]
        for cost,used,path in beam:
            start=path[-1]
            candidates=[]
            for i in range(n):
                if i in used:continue
                for r in (False,True):
                    end=route(i,r)[0]
                    candidates.append((np.linalg.norm(np.asarray(start["nozzle_mm"])-end["nozzle_mm"]),i,r))
            # Explore farther candidates when nearer connections fail.
            found=0
            for _,i,r in sorted(candidates):
                stop()
                end=route(i,r)[0]
                key=(id(start),id(end))
                if key not in cache:
                    if attempts>=max(256,16*n):break
                    attempts+=1
                    cache[key]=search.connect(start,end)
                bridge=cache[key]
                if bridge is None:continue
                tail=route(i,r)
                # A shared exactly-identical endpoint must not create a zero
                # length knot. Retain any original anchor IDs on that point.
                if (not bridge and np.linalg.norm(np.asarray(start["nozzle_mm"])-end["nozzle_mm"])<1e-8
                    and abs(np.dot(start["quat_xyzw"],end["quat_xyzw"]))>1-1e-9):
                    shared=dict(start,atx_pose_ids=sorted(set(start.get("atx_pose_ids",[])+end.get("atx_pose_ids",[]))))
                    combined=path[:-1]+[shared]+tail[1:]
                else:combined=path+bridge+tail
                if len(combined)>30000:continue
                next_beam.append((cost+arc([start,*bridge,end]),used+(i,),combined))
                found+=1
                if found>=3:break
        if not next_beam:
            if not allow_partial or depth==1:return []
            break
        # Prefer retaining original ATX anchors before minimizing length.
        def key(state):
            return (-len({i for p in state[2] for i in p.get("atx_pose_ids",[])}),state[0])
        beam=sorted(next_beam,key=key)[:8]
        progress(f"[ATX CONNECT] {depth+1}/{n} strokes connected; {attempts} geometric alternatives tried")
    _,used,best=min(beam,key=lambda state:(
        -len({i for p in state[2] for i in p.get("atx_pose_ids",[])}),state[0]))
    return [dict(strokes[0],points=best,length_mm=arc(best),internal=False,connected_stroke_count=len(used))]
