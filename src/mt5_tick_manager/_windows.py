"""Windows file sharing for readers of atomically replaced Parquet months."""

import ctypes
import msvcrt
from _winapi import GENERIC_READ, OPEN_EXISTING, CloseHandle, CreateFile
from ctypes import wintypes
from pathlib import Path

_SHARE_ALL = 0x01 | 0x02 | 0x04  # FILE_SHARE_READ | WRITE | DELETE
_DELETE = 0x00010000
_FILE_RENAME_INFO_EX = 22
_REPLACE_EXISTING = 0x01
_POSIX_SEMANTICS = 0x02

_set_info = ctypes.WinDLL("kernel32", use_last_error=True).SetFileInformationByHandle
_set_info.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
_set_info.restype = wintypes.BOOL


def open_shared(path: str, flags: int) -> int:
    """Opener for open(..., 'rb') that also permits replacing the directory entry."""
    handle = CreateFile(path, GENERIC_READ, _SHARE_ALL, 0, OPEN_EXISTING, 0, 0)
    try:
        return msvcrt.open_osfhandle(handle, flags)
    except BaseException:
        CloseHandle(handle)
        raise


def replace_open_file(source: Path, destination: Path) -> None:
    """Keep existing handles on the old version while publishing the new file."""
    name = str(destination.absolute())
    byte_count = len(name.encode("utf-16-le"))

    class RenameInfo(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("RootDirectory", wintypes.HANDLE),
            ("FileNameLength", wintypes.DWORD),
            ("FileName", wintypes.WCHAR * (byte_count // 2 + 1)),
        ]

    info = RenameInfo(_REPLACE_EXISTING | _POSIX_SEMANTICS, None, byte_count, name)
    handle = CreateFile(str(source), _DELETE, _SHARE_ALL, 0, OPEN_EXISTING, 0, 0)
    try:
        if not _set_info(
            handle, _FILE_RENAME_INFO_EX, ctypes.byref(info), ctypes.sizeof(info)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        CloseHandle(handle)
