"""Compatibility imports for controllers written before the module rename."""

from src.control.exoskeleton import DeviceController, open_device

__all__ = ["DeviceController", "open_device"]
