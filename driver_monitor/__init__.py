"""Real-time driver fatigue and distraction monitoring."""
from .config import MonitorConfig
from .detector import DriverMonitor

__version__ = "1.0.0"
__all__ = ["DriverMonitor", "MonitorConfig", "__version__"]
