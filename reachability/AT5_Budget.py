"""Bounded, progress-based wall-clock budget for complete AT5 jobs only."""
import math
import time

from AT4_Scene import AnalysisBudget, BudgetExceeded


class AT5Budget(AnalysisBudget):
    # AT5 can contain many AT4 groups plus multiple transfer candidates.
    # A hard overall ceiling still bounds computational resources; a slow
    # or unavailable ROS service retains its original per-call timeout.
    HARD_LIMIT_S=4*60*60
    HEADROOM_S=120.
    INITIAL_RATE_S=.65

    def __init__(self, source_samples=0, *, clock=time.monotonic, log=lambda _:None):
        if type(source_samples) is not int or source_samples<0:
            raise ValueError("Invalid AT5 source sample count")
        super().__init__(min(self.HARD_LIMIT_S,max(270.,self.HEADROOM_S+self.INITIAL_RATE_S*source_samples)),clock)
        self.hard_end=self.started+self.HARD_LIMIT_S
        self.log=log
        self.pending=0
        self.completed=0
        self.mean_sample_s=None
        self.rate_s=self.INITIAL_RATE_S

    def remaining(self):
        if self.cleanup:return float("inf")
        available=self.end-self.clock()
        if available<=0:
            raise BudgetExceeded("AT5 analysis time budget reached; no partial export. Restoring the original scene.")
        return available

    def _extend(self):
        # Only a new concrete grid reservation or a fully checked sample
        # may extend the deadline, never a timed-out or stalled operation.
        self.end=max(self.end,min(self.hard_end,self.clock()+self.HEADROOM_S+self.rate_s*self.pending))

    def reserve_collision_samples(self,count):
        if self.cleanup or type(count) is not int or count<0:
            raise ValueError("Invalid AT5 collision sample reservation")
        before=self.remaining()
        # A previous candidate may have been rejected early; replace its
        # remaining work, rather than double-counting unvisited samples.
        self.pending=count
        self._extend()
        after=self.remaining()
        self.log(f"[AT5 BUDGET] reserved {count} checks; {self.completed} completed overall; "
                 f"estimated {self.rate_s:.2f}s/check; {after:.1f}s available; "
                 f"hard ceiling in {self.hard_end-self.clock():.1f}s")
        return before,after

    def record_collision_sample(self,elapsed_s):
        if self.cleanup or self.pending<=0 or not math.isfinite(elapsed_s) or elapsed_s<0:
            raise ValueError("Invalid completed AT5 collision sample")
        self.check() # expiry is terminal, never resurrect a failed budget
        self.completed+=1
        self.pending-=1
        self.mean_sample_s=(elapsed_s if self.mean_sample_s is None
                            else .9*self.mean_sample_s+.1*elapsed_s)
        self.rate_s=max(self.INITIAL_RATE_S,1.5*self.mean_sample_s,1.5*elapsed_s)
        self._extend()

