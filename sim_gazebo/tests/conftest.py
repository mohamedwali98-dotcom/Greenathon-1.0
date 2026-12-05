import os
import sys

# make `fc` (sim_gazebo/fc) and `tools` importable when pytest runs from the repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
