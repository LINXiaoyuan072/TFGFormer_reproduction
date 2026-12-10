"""Auditable access helpers for the official Hardanger MidFreq archives.

Several NVA objects are themselves missing bytes at the end.  The raw downloads
are never modified.  For archives with an intact ZIP64 directory and only a
truncated classic EOCD, this module presents the inferable bytes virtually.
"""
from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path


EOCD = b"PK\x05\x06"
ZIP64_EOCD = b"PK\x06\x06"


class VirtualSuffixReader(io.RawIOBase):
    def __init__(self, path: Path, suffix: bytes):
        self.path = Path(path)
        self.source = self.path.open("rb")
        self.source_size = self.path.stat().st_size
        self.suffix = suffix
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        total = self.source_size + len(self.suffix)
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = total + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if position < 0:
            raise ValueError("negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        total = self.source_size + len(self.suffix)
        if size is None or size < 0:
            size = total - self.position
        size = min(size, max(0, total - self.position))
        if not size:
            return b""
        pieces = []
        if self.position < self.source_size:
            count = min(size, self.source_size - self.position)
            self.source.seek(self.position)
            pieces.append(self.source.read(count))
            self.position += count
            size -= count
        if size:
            suffix_offset = self.position - self.source_size
            pieces.append(self.suffix[suffix_offset:suffix_offset + size])
            self.position += size
        return b"".join(pieces)

    def close(self):
        if not self.closed:
            self.source.close()
        super().close()


def infer_eocd_suffix(path: Path) -> bytes:
    """Return only bytes unambiguously recoverable from an intact ZIP64 EOCD."""
    path = Path(path)
    read_size = min(path.stat().st_size, 1024 * 1024)
    with path.open("rb") as source:
        source.seek(-read_size, io.SEEK_END)
        tail = source.read()
    zip64_at = tail.rfind(ZIP64_EOCD)
    classic_at = tail.rfind(EOCD)
    if zip64_at < 0 or classic_at < zip64_at:
        raise zipfile.BadZipFile("no intact ZIP64 EOCD and truncated classic EOCD")
    available = tail[classic_at:]
    if len(available) >= 22:
        return b""
    record = tail[zip64_at:zip64_at + 56]
    if len(record) != 56:
        raise zipfile.BadZipFile("incomplete ZIP64 EOCD")
    fields = struct.unpack("<4sQ2H2L4Q", record)
    _, _, _, _, disk_number, cd_disk, entries_disk, entries_total, cd_size, cd_offset = fields
    if disk_number != 0 or cd_disk != 0:
        raise zipfile.BadZipFile("multi-disk ZIP is not supported")
    expected = struct.pack(
        "<4s4H2LH", EOCD, 0, 0,
        min(entries_disk, 0xFFFF), min(entries_total, 0xFFFF),
        min(cd_size, 0xFFFFFFFF), min(cd_offset, 0xFFFFFFFF), 0,
    )
    if not expected.startswith(available):
        raise zipfile.BadZipFile("truncated EOCD conflicts with ZIP64 metadata")
    return expected[len(available):]


def open_audited_zip(path: Path):
    """Return (ZipFile, repair metadata); caller must close the ZipFile."""
    path = Path(path)
    try:
        archive = zipfile.ZipFile(path)
        archive.infolist()
        return archive, {"mode": "original", "virtual_suffix_bytes": 0}
    except zipfile.BadZipFile:
        suffix = infer_eocd_suffix(path)
        if not suffix:
            raise
        reader = VirtualSuffixReader(path, suffix)
        try:
            archive = zipfile.ZipFile(reader)
            archive.infolist()
        except Exception:
            reader.close()
            raise
        return archive, {
            "mode": "virtual_eocd_repair",
            "virtual_suffix_bytes": len(suffix),
            "raw_file_unchanged": True,
        }

