"""Compare ATX engines with an archived robot model, controlled collision fixture.

No live ROS or controller is used. Accepts the local kinematic_model.json or
AT4 diagnostic zip; never prints or exports the robot description.
"""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation
from ATX_Pose_Feasibility import scan
from Axial_IK import AxialIK
from Compute_Backend import ComputeBackend


class FixtureScene:
    def __init__(self, arm):
        self.arm=np.asarray(arm,float)
        self.calls=0

    def place(self, matrix):
        self.placement=np.asarray(matrix).copy()

    def valid(self, q):
        self.calls+=1
        return bool(q[4]<1.45 and q[6]<1.38)

    def valid_many(self, joints):
        return [self.valid(q) for q in joints]

    def verify(self):
        pass


def load_model(path):
    if path.suffix==".zip":
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read("kinematic_model.json"))
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--backend",choices=("auto","cpu","gpu"),default="auto")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--poses",type=int,default=24)
    args=parser.parse_args()
    data=load_model(args.model)
    model=AxialIK(data["robot_description"],data["frame"],data["tcp_link"],data["joint_names"])
    rng=np.random.default_rng(42)
    poses=[]
    for _ in range(args.poses):
        q=model.lower+(.25+.5*rng.random(7))*model.span
        p,r,*_=model.fk(q)
        poses.append(dict(nozzle_mm=(p*1000).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist()))
    results=[]
    for engine in ("v1","v2"):
        scene=FixtureScene(data["initial_joints"])
        backend=ComputeBackend(args.backend)
        result=scan(model,poses,np.eye(4),np.eye(4),-.015,.015,.015,scene,
                    workers=args.workers,backend=backend,envelope=False,budget_s=900.,engine=engine)
        print(f"{engine}: {result['elapsed_s']:.3f}s; {result['backend']}; "
              f"{sum(len(s['solutions']) for s in result['stations'])} passed; "
              f"{scene.calls} collision requests; complete={result['complete']}")
        results.append(result)
    old,new=results
    equivalent=(old["complete"] and new["complete"] and
                old["sampled_intervals"]==new["sampled_intervals"] and
                [(s["index"],s["checked_ids"],s["unresolved_ids"]) for s in old["stations"]]==
                [(s["index"],s["checked_ids"],s["unresolved_ids"]) for s in new["stations"]])
    print(f"Speedup: {old['elapsed_s']/new['elapsed_s']:.2f}x")
    print(f"Same sampled availability: {equivalent}; exact station records: {old['stations']==new['stations']}")
    return 0 if equivalent else 1


if __name__=="__main__":
    raise SystemExit(main())
