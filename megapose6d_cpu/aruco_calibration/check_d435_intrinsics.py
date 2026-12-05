import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.color,
    1280,
    720,
    rs.format.bgr8,
    30
)

profile = pipeline.start(config)

try:
    color_profile = (
        profile.get_stream(rs.stream.color)
        .as_video_stream_profile()
    )

    intr = color_profile.get_intrinsics()

    print("\n========== D435 RGB INTRINSICS ==========")

    print("Resolution:", intr.width, "x", intr.height)

    print("fx:", intr.fx)
    print("fy:", intr.fy)
    print("ppx:", intr.ppx)
    print("ppy:", intr.ppy)

    print("Distortion model:", intr.model)
    print("Distortion coefficients:", intr.coeffs)

    print("\n=========================================")

finally:
    pipeline.stop()