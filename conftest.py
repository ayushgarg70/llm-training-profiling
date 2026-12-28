"""Test setup: let TorchTitan import on machines without triton (macOS). See launch/compat.py."""
from launch import compat

compat.install()
