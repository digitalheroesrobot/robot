#!/usr/bin/env python3
"""Update visual mesh diffuse colors for the OpenArmX description."""

import os
import re


# Active science-fiction minimalist palette (RGBA).
color_palette = {
    "body_link0": "0.30 0.32 0.35 1.0",  # Matte dark gray base.
    "link0": "0.92 0.92 0.95 1.0",  # Ceramic-white shoulder cover.
    "link1": "0.92 0.92 0.95 1.0",  # Ceramic-white upper arm cover.
    "link2": "0.15 0.65 0.70 1.0",  # Teal elbow accent.
    "link3": "0.92 0.92 0.95 1.0",  # Ceramic-white forearm cover.
    "link4": "0.15 0.65 0.70 1.0",  # Teal wrist accent.
    "link5": "0.92 0.92 0.95 1.0",  # Ceramic-white wrist cover.
    "link6": "0.80 0.80 0.82 1.0",  # Polished aluminum joint.
    "link7": "0.30 0.70 1.00 1.0",  # Blue tool flange.
    "hand": "0.92 0.92 0.95 1.0",  # Ceramic-white hand cover.
    "finger": "0.25 0.25 0.25 1.0",  # Gray gripper contact surface.
}
joint_color = "0.50 0.50 0.55 1.0"  # Titanium-silver internal joints.

file_paths = {
    "body_link0": "meshes/body/v10/visual/body_link0.dae",
    "link0": "meshes/arm/v10/visual/link0.dae",
    "link1": "meshes/arm/v10/visual/link1.dae",
    "link2": "meshes/arm/v10/visual/link2.dae",
    "link3": "meshes/arm/v10/visual/link3.dae",
    "link4": "meshes/arm/v10/visual/link4.dae",
    "link5": "meshes/arm/v10/visual/link5.dae",
    "link6": "meshes/arm/v10/visual/link6.dae",
    "link7": "meshes/arm/v10/visual/link7.dae",
    "hand": "meshes/ee/openarmx_hand/visual/hand.dae",
    "finger": "meshes/ee/openarmx_hand/visual/finger.dae",
}


def update_dae_color(filepath, shell_color_str, joint_color_str):
    """Replace diffuse colors in a mesh, preserving its XML structure."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    with open(filepath, "r", encoding="utf-8") as file:
        content = file.read()

    pattern = r'<color sid="diffuse">(.*?)</color>'
    matches = list(re.finditer(pattern, content))

    if not matches:
        print(f"No diffuse color element found in {filepath}")
        return

    if len(matches) == 1:
        content = (
            content[:matches[0].start(1)]
            + shell_color_str
            + content[matches[0].end(1):]
        )
    else:
        content = (
            content[:matches[0].start(1)]
            + joint_color_str
            + content[matches[0].end(1):]
        )
        matches = list(re.finditer(pattern, content))
        content = (
            content[:matches[1].start(1)]
            + shell_color_str
            + content[matches[1].end(1):]
        )

    with open(filepath, "w", encoding="utf-8") as file:
        file.write(content)
    print(f"Updated mesh colors: {filepath}")


if __name__ == "__main__":
    print("Starting the OpenArmX mesh color update.")
    for link_name, rgba in color_palette.items():
        update_dae_color(file_paths[link_name], rgba, joint_color)
    print("Mesh color update complete. Restart RViz to view the changes.")
