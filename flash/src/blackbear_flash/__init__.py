"""BlackBear-Flash-ASR: the CTC-only small speech recognizer cut from BlackBear-ASR."""
from .api import BlackBearFlash, load_audio  # noqa: F401
from .model import FlashConfig, FlashModel  # noqa: F401

__version__ = '1.0.0'
