"""Numerically stable quintic Hermite representation for dense AT4 witnesses.

Compute derivative Bernstein hulls directly from joint differences and shared
knot velocities/accelerations. Differentiating rounded absolute position
control points amplifies floating-point error by 1/h**2 on short intervals;
no dynamic or continuity tolerance is increased here.

The mathematical spline is exactly the exported QUINTIC_HERMITE_Q_V_A
contract. Each physical derivative is represented by its own Bernstein
polynomial for both evaluation and conservative limit validation.
"""
import numpy as np
from scipy.interpolate import BPoly, CubicSpline


class PaintHermite:
    def __init__(self, times, joints, velocity, acceleration):
        self.x=np.asarray(times,float).copy()
        self.q=np.asarray(joints,float).copy()
        self.v=np.asarray(velocity,float).copy()
        self.a=np.asarray(acceleration,float).copy()
        if (self.x.ndim!=1 or len(self.x)<2 or self.q.shape!=self.v.shape
                or self.q.shape!=self.a.shape or self.q.shape[0]!=len(self.x)
                or any(not np.isfinite(y).all() for y in (self.x,self.q,self.v,self.a))
                or np.any(np.diff(self.x)<=0)):
            raise ValueError("Invalid Hermite painting witnesses")
        # Differences of the original double precision witness data are
        # evaluated in extended precision; no absolute q subtraction after
        # rounding intermediate Bernstein control points.
        t=self.x.astype(np.longdouble)
        q=self.q.astype(np.longdouble)
        v=self.v.astype(np.longdouble)
        a=self.a.astype(np.longdouble)
        h=np.diff(t)[:,None]
        dq=q[1:]-q[:-1]
        q0,q1=q[:-1],q[1:]
        v0,v1=v[:-1],v[1:]
        a0,a1=a[:-1],a[1:]
        pos=np.stack((q0,q0+h*v0/5,q0+2*h*v0/5+h*h*a0/20,
                      q1-2*h*v1/5+h*h*a1/20,q1-h*v1/5,q1))
        # Exact derivatives of the same quintic in local coordinates.
        middle=5*dq/h-2*(v0+v1)+h*(a1-a0)/4
        vel=np.stack((v0,v0+h*a0/4,middle,v1-h*a1/4,v1))
        acc=np.stack((a0,4*(middle-vel[1])/h,4*(vel[3]-middle)/h,a1))
        jerk=3*np.diff(acc,axis=0)/h
        self._polys=[BPoly(np.asarray(c,float),self.x,extrapolate=False)
                     for c in (pos,vel,acc,jerk)]
        self.c=self._polys[0].c

    @classmethod
    def from_samples(cls,t,q):
        # Power-basis cubic derivatives do not subtract large control point
        # coordinates; infer the shared knot states from the stable fit.
        fit=CubicSpline(t,q,axis=0)
        return cls(t,q,fit(t,1),fit(t,2))

    def derivative(self,order=1):
        if order not in (0,1,2,3):
            raise ValueError("Unsupported painting derivative order")
        return self._polys[order]

    def __call__(self,t,order=0):
        return self.derivative(order)(t)

    def with_patch(self,left,right,derivatives):
        d=np.asarray(derivatives,float)
        if not np.array_equal(d[:,0],self.q[left:right+1]):
            raise ValueError("Boundary patch changed joint witnesses")
        v=self.v.copy();a=self.a.copy()
        v[left:right+1]=d[:,1];a[left:right+1]=d[:,2]
        return PaintHermite(self.x,self.q,v,a)
