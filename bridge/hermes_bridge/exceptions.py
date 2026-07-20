"""Stage-specific exception types for the voice pipeline.

Used by server.py to dispatch correct error codes back to the device.
"""
from __future__ import annotations


class STTError(Exception):
    """Speech-to-text transcription failed."""
    def __init__(self, message: str, *, cause: BaseException | None = None):
        super().__init__(message)
        self.__cause__ = cause


class TTSError(Exception):
    """Text-to-speech synthesis failed."""
    def __init__(self, message: str, *, cause: BaseException | None = None):
        super().__init__(message)
        self.__cause__ = cause


class GatewayError(Exception):
    """Gateway / LLM inference failed."""
    def __init__(self, message: str, *, cause: BaseException | None = None):
        super().__init__(message)
        self.__cause__ = cause
