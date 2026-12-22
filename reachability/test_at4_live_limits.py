"""AT4 final configuration snapshots: no ROS or live motion required."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from AT4_Simulation import (limit_snapshot, verify_live_limits,
    effective_limit_snapshot, verify_final_configuration)
from AT4_Planner import PlanRejected


class PT:
    PARAMETER_NOT_SET=0
    PARAMETER_BOOL=1
    PARAMETER_INTEGER=2
    PARAMETER_DOUBLE=3


def value(kind, *, bool_value=False, integer_value=0, double_value=0.):
    return SimpleNamespace(type=kind,bool_value=bool_value,
                           integer_value=integer_value,double_value=double_value)


class LiveLimitTests(unittest.TestCase):
    def setUp(self):
        self.names=["joint1.has_velocity_limits","joint1.max_velocity","joint1.max_jerk"]
        self.initial=[value(1,bool_value=True,double_value=float("nan")),
                      value(3,double_value=2.5),value(0,double_value=float("nan"))]
        self.snapshot=limit_snapshot(self.names,self.initial,PT)

    def test_independent_nan_messages_and_inactive_field_changes(self):
        final=[value(1,bool_value=True,double_value=float("nan"),integer_value=17),
               value(3,double_value=2.5,bool_value=True),value(0,double_value=42.)]
        self.assertNotEqual(self.initial,final)
        verify_live_limits(self.names,self.snapshot,final,PT)

    def test_enabled_value_or_type_changes_rejected_by_name(self):
        for index,new in ((0,value(1,bool_value=False)),(1,value(3,double_value=2.6)),
                          (1,value(2,integer_value=2)),(2,value(3,double_value=5.))):
            final=copy.deepcopy(self.initial); final[index]=new
            with self.assertRaisesRegex(PlanRejected,self.names[index]):
                verify_live_limits(self.names,self.snapshot,final,PT)

    def test_disabled_nan_stable_and_explicit_change_rejected(self):
        initial=[value(3,double_value=float("nan"))]
        snap=limit_snapshot(["max_jerk"],initial,PT)
        verify_live_limits(["max_jerk"],snap,[value(3,double_value=float("nan"))],PT)
        with self.assertRaisesRegex(PlanRejected,"max_jerk"):
            verify_live_limits(["max_jerk"],snap,[value(3,double_value=float("inf"))],PT)

    def test_exact_finite_change_and_incomplete_response(self):
        final=copy.deepcopy(self.initial)
        final[1].double_value=np.nextafter(2.5,3.)
        with self.assertRaisesRegex(PlanRejected,"max_velocity"):
            verify_live_limits(self.names,self.snapshot,final,PT)
        with self.assertRaisesRegex(PlanRejected,"Incomplete"):
            verify_live_limits(self.names,self.snapshot,final[:-1],PT)

    def test_final_revalidates_chain_and_effective_limits(self):
        final=[value(1,bool_value=True),value(3,double_value=2.5),value(0)]
        session=Mock(); session.call.return_value=SimpleNamespace(values=final)
        session.runtime_mode="hardware_free"
        model=SimpleNamespace(lower=np.full(7,-2.),upper=np.full(7,2.))
        dyn=(np.full(7,2.5),np.full(7,25.),np.full(7,np.inf))
        live=np.full(7,10.)
        snap=effective_limit_snapshot(model,dyn,live)
        req=SimpleNamespace(names=self.names)
        with patch("AT4_Simulation.AxialIK",return_value=model), \
             patch("AT4_Simulation.model_signature",return_value="same"), \
             patch("AT4_Simulation.simulation_limits",return_value=(dyn,live)) as resolve:
            verify_final_configuration(session,None,req,self.snapshot,"same",snap,PT,"tcp")
            resolve.assert_called_once_with(model,final,PT,"hardware_free")
            live[0]=11.  # original snapshot remains immutable
            with self.assertRaisesRegex(PlanRejected,"live joint acceleration"):
                verify_final_configuration(session,None,req,self.snapshot,"same",snap,PT,"tcp")
        with patch("AT4_Simulation.AxialIK",return_value=model), \
             patch("AT4_Simulation.model_signature",return_value="different"):
            with self.assertRaisesRegex(PlanRejected,"TCP-chain model changed"):
                verify_final_configuration(session,None,req,self.snapshot,"same",snap,PT,"tcp")


if __name__=="__main__":
    unittest.main()
