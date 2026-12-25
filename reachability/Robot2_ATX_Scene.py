"""Robot 2 scoped scene; shares Robot 3's hardware-free safety checks."""
from Robot3_ATX_Scene import Robot3Scene
from Robot2_Analysis import BASE,NAMESPACE,JOINTS,PUBLISHERS,verify_model

class Robot2Scene(Robot3Scene):
    frame=BASE
    namespace=NAMESPACE
    robot_name="robot2"
    joints=JOINTS
    publishers=PUBLISHERS
    model_check=staticmethod(verify_model)
