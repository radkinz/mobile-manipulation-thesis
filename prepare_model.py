"""Resolve mesh paths in the locally obtained Menagerie model."""
from pathlib import Path

folder = Path("external/mujoco_menagerie/boston_dynamics_spot")
xml = (folder / "spot_arm.xml").read_text()
if xml.count('meshdir="assets"') != 1 or not (folder / "assets").is_dir():
    raise ValueError("Check the Menagerie revision and assets directory")
Path("spot_arm_local.xml").write_text(xml.replace('meshdir="assets"', f'meshdir="{folder}/assets"'))
