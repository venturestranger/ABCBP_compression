#!/usr/bin/env python3
"""ABCBP: standalone, lossless integer-matrix codec.

Requirements: Python >= 3.10 and NumPy (pip install numpy).
No GUI, Pillow, filesystem operations, or tests run on import.

QUICK START
    import numpy as np
    from abcbp import encode, decode, encode_file, decode_file, inspect_header

    matrix = np.zeros((256, 256), dtype=np.uint8)
    matrix[30:120, 20:35] = 1
    data = encode(matrix)                  # vertical XOR + zlib level 9
    restored = decode(data)                 # uint16, pixel values preserved
    assert np.array_equal(matrix, restored)

    matrix[90:120, 20:35] = 3
    data = encode(matrix, depth=2)          # 4 possible pixel codes
    info = inspect_header(data)
    encode_file(matrix, "mask.abcp", depth=2)
    restored = decode_file("mask.abcp")

    # Optional: compression="plain", "zlib", "xor-zlib", or "auto".
    # auto compares actual sizes of all three ABCBP modes, including metadata.

CLI
    python abcbp.py --manifest
    python abcbp.py --example
    python abcbp.py --self-test
    python abcbp.py encode input.npy output.abcp
    python abcbp.py decode output.abcp restored.npy
    python abcbp.py inspect output.abcp

FORMAT
    See MANIFEST below for the complete wire-format contract.
    This module matches the latest XOR-default ABCBP v2 prototype exactly.
    Earlier files with omitted compression directives may decode incorrectly:
    the older zlib-only default is not distinguishable in the wire format.
"""
from __future__ import annotations

import argparse
import json
import operator
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Config", "Block", "MANIFEST", "manifest", "encode", "decode",
    "encode_file", "decode_file", "inspect_header", "encode_variants",
    "compression_stats", "optimal_blocks", "example", "self_test",
    "MAGIC", "N", "ZLIB_LEVEL",
]

N = 256
MAGIC = b"ABCP"
DEFAULTS = {1: 2, 2: 1, 3: 1}
VALID = {1: range(3), 2: range(1, 16), 3: range(1, 9)}
MODES = {"plain": 0, "zlib": 1, "xor-zlib": 2}
LABELS = ("ABCBP plain", "ABCBP + zlib", "ABCBP + XOR + zlib")


ZLIB_LEVEL = 9
CompressionMode = Literal["plain", "zlib", "xor-zlib", "auto"]
MANIFEST = {
    "name": "ABCBP",
    "profile": "v2-xor-default",
    "magic_ascii": "ABCP",
    "magic_hex": "41424350",
    "extension": ".abcp",
    "matrix_shape": [256, 256],
    "pixel_type": "unsigned integer, 0..32767",
    "decoded_dtype": "uint16",
    "dimension_policy": "Fixed 256x256; spatial field width does not change shape",
    "header": {
        "magic_bytes": 4,
        "metadata_length_bytes": 1,
        "metadata_length_scope": "Only following directive bytes",
        "directive_encoding": "High nibble = identifier; low nibble = value",
        "order": "Arbitrary; encoder emits increasing identifiers",
        "duplicates": "Last occurrence wins",
        "unknown_type": "Ignore",
        "unsupported_value": "Reset corresponding directive to default",
        "missing_directive": "Use default",
        "canonical_encoder": "Omit default-valued directives",
        "default_header_hex": "4142435000",
        "directives": {
            "0x1": {
                "name": "compression",
                "default": 2,
                "values": {"0": "plain", "1": "zlib", "2": "xor-zlib"},
            },
            "0x2": {
                "name": "color bit depth",
                "default": 1, "range": [1, 15], "unit": "bits",
                "note": "Python encoder infers smallest fitting depth if depth=None",
            },
            "0x3": {
                "name": "spatial field size",
                "default": 1, "range": [1, 8], "unit": "bytes",
            },
        },
    },
    "block_stream": {
        "partition": "Consecutive horizontal bands, covering all 256 rows; "
                     "crop each band horizontally to contain all nonzero pixels",
        "optimization": "Exact DP minimizing uncompressed serialized block bytes "
                        "over horizontal partitions with tight nonzero bounds; "
                        "ties prefer fewer blocks",
        "geometry": ["offset", "width_minus_one", "height_minus_one"],
        "geometry_encoding": "Unsigned big-endian, s bytes per field",
        "geometry_header_bytes": "3*s",
        "vertical_offset": "Implicit cumulative height of preceding blocks",
        "background": 0,
        "empty_block": "offset and width code both 2**(8*s)-1; no payload",
        "binary_payload": "Row-major 1-bit pixels, no suffix",
        "multivalued_payload": "Row-major toggle sequence followed by one run-value suffix",
        "delineation": "Starts at 0, toggles when pixel value changes, including row boundaries",
        "suffix": "One unsigned k-bit pixel value per run, in traversal order",
        "run_count": "1 + number of transitions in the W*H delineation bits",
        "bit_order": "MSB first; each k-bit value encoded most significant bit first",
        "padding": "Delineation and suffix independently byte-aligned with zero padding",
        "cost_binary": "3*s + ceil(W*H/8)",
        "cost_multivalued": "3*s + ceil(W*H/8) + ceil(k*R/8)",
        "cost_empty": "3*s",
        "termination": "Exactly 256 decoded rows and EOF; trailing bytes rejected",
    },
    "compression": {
        "zlib_level": 9,
        "scope": "Entire serialized block stream; global header remains uncompressed",
        "xor_prediction": "R[0]=M[0]; R[y]=M[y] XOR M[y-1], using original rows",
        "xor_order": "Before DP and block serialization; invert after decoding all rows",
        "xor_values": "Bitwise XOR of unsigned integer pixel codes",
        "auto_mode": "Choose shortest complete serialized ABCBP file; no on-wire auto code",
    },
    "compatibility": "Prior profiles using an omitted zlib-only or plain compression "
                     "directive are ambiguous; no automatic legacy detection.",
}


def manifest() -> dict:
    """Return an independent JSON-serializable copy of the wire-format manifest."""
    return json.loads(json.dumps(MANIFEST))


@dataclass(frozen=True)
class Config:
    """Validated on-wire settings. Compression: 0 plain, 1 zlib, 2 XOR + zlib."""
    compression: int = 2
    depth: int = 1
    spatial: int = 1

    def __post_init__(self):
        for t, field in enumerate(("compression", "depth", "spatial"), 1):
            v = getattr(self, field)
            try:
                v = operator.index(v)
            except TypeError as exc:
                raise ValueError(f"Directive {field} must be an integer") from exc
            if v not in VALID[t]:
                raise ValueError(f"Invalid directive {t}: {v}")
            object.__setattr__(self, field, v)


def header(config: Config) -> bytes:
    values = (config.compression, config.depth, config.spatial)
    meta = bytes((t << 4) | v for t, v in enumerate(values, 1) if v != DEFAULTS[t])
    return MAGIC + bytes([len(meta)]) + meta


def parse_header(data: bytes | bytearray | memoryview) -> tuple[Config, int]:
    if len(data) < 5 or bytes(data[:4]) != MAGIC:
        raise ValueError("Missing ABCP magic or metadata length")
    end = 5 + data[4]
    if end > len(data):
        raise ValueError("Truncated metadata")
    settings = DEFAULTS.copy()
    for byte in data[5:end]:
        t, v = byte >> 4, byte & 15
        if t in DEFAULTS:
            settings[t] = v if v in VALID[t] else DEFAULTS[t]
    return Config(*[settings[t] for t in (1, 2, 3)]), end


def validate(matrix, depth=None):
    a = np.asarray(matrix)
    if a.shape != (N, N) or a.dtype.kind not in "bui":
        raise ValueError("Expected a 256x256 unsigned/integer matrix")
    minimum, maximum = int(a.min()), int(a.max())
    if minimum < 0 or maximum > 32767:
        raise ValueError("Pixel values must be in 0..32767")
    try:
        k = max(1, maximum.bit_length()) if depth is None else operator.index(depth)
    except TypeError as exc:
        raise ValueError("Color depth must be an integer") from exc
    if k not in VALID[2] or maximum >= 1 << k:
        raise ValueError(f"Pixel values do not fit in {k} bits")
    return a.astype(np.uint16, copy=False), k


def pack(values, k):
    flat = np.asarray(values, dtype=np.uint16).ravel()
    if k == 1:
        return np.packbits(flat, bitorder="big").tobytes()
    bits = ((flat[:, None] >> np.arange(k-1, -1, -1, dtype=np.uint16)) & 1).astype(np.uint8)
    return np.packbits(bits.ravel(), bitorder="big").tobytes()


def unpack(data, count, k):
    total = count * k
    if len(data) != (total+7)//8:
        raise ValueError("Invalid packed length")
    if total % 8 and data[-1] & ((1 << (8-total%8))-1):
        raise ValueError("Nonzero padding")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=total, bitorder="big")
    if k == 1:
        return bits.astype(np.uint16)
    weights = np.left_shift(np.uint16(1), np.arange(k-1, -1, -1, dtype=np.uint16))
    return (bits.reshape(-1, k) @ weights).astype(np.uint16)


def xor_rows(a):
    r = a.copy()
    r[1:] = a[1:] ^ a[:-1]
    return r


def undo_xor(a):
    return np.bitwise_xor.accumulate(a, axis=0)


@dataclass(frozen=True)
class Block:
    """One band in a DP partition; coordinates and size are in pixels and bytes."""
    y: int
    height: int
    offset: int
    width: int
    runs: int
    size: int


def optimal_blocks(a, k, spatial=1):
    """Exact DP for byte-aligned uncompressed blocks; all horizontal partitions.

    Per-row prefix transition counts give exact runs for each candidate rectangle,
    including transitions from the right edge of one row to the left of the next.
    Grouping starts with the same bounding rectangle amortizes repeated counting.
    """
    H, W = a.shape
    occupied = a.any(axis=1)
    left = np.where(occupied, a.argmax(axis=1) if k == 1 else (a != 0).argmax(axis=1), W)
    right = np.where(occupied, W-1-(a[:, ::-1] != 0).argmax(axis=1), -1)
    prefix = np.zeros((H, W), dtype=np.int32)
    if k > 1:
        prefix[:, 1:] = np.cumsum(a[:, 1:] != a[:, :-1], axis=1)
    dp = [0] + [10**30]*H
    count = [0]*(H+1)
    prev = [None]*(H+1)
    overhead = 3*spatial
    for end in range(1, H+1):
        lo, hi = W, -1
        old_bounds = None
        transition_suffix = None
        for start in range(end-1, -1, -1):
            lo, hi = min(lo, int(left[start])), max(hi, int(right[start]))
            w, h = max(0, hi-lo+1), end-start
            r = 0
            if w and k > 1:
                bounds = lo, hi
                if bounds != old_bounds:
                    # Count all horizontal changes plus outgoing cross-row changes.
                    v = (prefix[:end, hi] - prefix[:end, lo]).copy()
                    v[:-1] += a[:end-1, hi] != a[1:end, lo]
                    transition_suffix = np.cumsum(v[::-1], dtype=np.int32)
                    old_bounds = bounds
                r = 1 + int(transition_suffix[h-1])
            size = overhead + (w*h+7)//8 + (r*k+7)//8
            cost = dp[start] + size
            c = count[start]+1
            if cost < dp[end] or (cost == dp[end] and c < count[end]):
                dp[end], count[end] = cost, c
                prev[end] = Block(start, h, lo if w else 0, w, r, size)
    blocks = []
    end = H
    while end:
        b = prev[end]
        blocks.append(b)
        end = b.y
    return blocks[::-1]


def block_stream(a, depth, spatial):
    blocks = optimal_blocks(a, depth, spatial)
    result = bytearray()
    sentinel = (1 << (8*spatial))-1
    for b in blocks:
        fields = (b.offset, b.width-1, b.height-1) if b.width else (sentinel, sentinel, b.height-1)
        for v in fields:
            result.extend(int(v).to_bytes(spatial, "big"))
        if not b.width:
            continue
        flat = a[b.y:b.y+b.height, b.offset:b.offset+b.width].ravel()
        if depth == 1:
            result.extend(pack(flat, 1))
        else:
            changes = np.empty(len(flat), dtype=bool)
            changes[0] = True
            changes[1:] = flat[1:] != flat[:-1]
            delineation = np.cumsum(changes, dtype=np.int32) % 2 ^ 1
            suffix = flat[changes]
            assert len(suffix) == b.runs
            result.extend(pack(delineation, 1))
            result.extend(pack(suffix, depth))
    assert len(result) == sum(b.size for b in blocks)
    return bytes(result), blocks


def encode_variants(matrix: ArrayLike, depth: int | None = None, spatial: int = 1) -> dict[int, tuple[bytes, list[Block]]]:
    """Construct all three modes; each value is (complete file bytes, DP blocks)."""
    a, k = validate(matrix, depth)
    spatial = Config(DEFAULTS[1], k, spatial).spatial
    normal, blocks = block_stream(a, k, spatial)
    residual, xor_blocks = block_stream(xor_rows(a), k, spatial)
    result = {}
    for mode, stream, bs in [(0, normal, blocks), (1, normal, blocks), (2, residual, xor_blocks)]:
        cfg = Config(mode, k, spatial)
        body = zlib.compress(stream, ZLIB_LEVEL) if mode else stream
        result[mode] = (header(cfg)+body, bs)
    return result


def encode(
    matrix: ArrayLike,
    depth: int | None = None,
    compression: CompressionMode | int = "xor-zlib",
    spatial: int = 1,
) -> bytes:
    """Encode a 256x256 integer mask into a complete ABCBP byte string.

    Values must be within 0..32767, with zero as implicit background.
    depth=None infers the minimum fitting depth (1 for binary masks).
    Spatial widths 1..8 are available; actual dimensions remain 256x256.
    Does not mutate the input. No filesystem access is performed.
    """
    a, k = validate(matrix, depth)
    if compression == "auto":
        variants = encode_variants(a, k, spatial)
        return min(variants.values(), key=lambda item: len(item[0]))[0]
    if isinstance(compression, str) and compression not in MODES:
        raise ValueError(f"Unknown compression mode: {compression!r}")
    mode = MODES[compression] if isinstance(compression, str) else compression
    cfg = Config(mode, k, spatial)
    body, _ = block_stream(xor_rows(a) if cfg.compression == 2 else a, k, cfg.spatial)
    return header(cfg) + (zlib.compress(body, ZLIB_LEVEL) if cfg.compression else body)


def decode(data: bytes | bytearray | memoryview) -> NDArray[np.uint16]:
    """Decode complete ABCBP bytes to a newly allocated uint16 (256, 256) array.

    Raises ValueError for malformed headers, bounds, payloads or zlib streams.
    Does not auto-detect older implicit compression defaults.
    """
    data = memoryview(data).cast("B")
    cfg, p = parse_header(data)
    data = data[p:]
    k, s = cfg.depth, cfg.spatial
    # Bound decompression using maximum possible valid stream (one block per row).
    bound = N*(3*s + (N+7)//8 + ((N*k+7)//8 if k > 1 else 0))
    if cfg.compression:
        try:
            dz = zlib.decompressobj()
            body = dz.decompress(data, bound+1)
            if len(body) > bound or not dz.eof or dz.unused_data or dz.unconsumed_tail:
                raise ValueError("Invalid, oversized or truncated zlib stream")
            data = memoryview(body)
        except zlib.error as exc:
            raise ValueError("Malformed zlib stream") from exc
    if len(data) > bound:
        raise ValueError("Oversized block stream")
    a = np.zeros((N, N), dtype=np.uint16)
    pos = y = 0
    sentinel = (1 << (8*s))-1

    def read(n):
        nonlocal pos
        if pos+n > len(data):
            raise ValueError("Truncated block stream")
        v = data[pos:pos+n]
        pos += n
        return v

    while y < N:
        x, wc, hc = (int.from_bytes(read(s), "big") for _ in range(3))
        h = hc+1
        if y+h > N:
            raise ValueError("Block exceeds height")
        if (x, wc) != (sentinel, sentinel):
            w = wc+1
            if x+w > N:
                raise ValueError("Block exceeds width")
            n = h*w
            d = unpack(read((n+7)//8), n, 1)
            if k == 1:
                flat = d
            else:
                if d[0] != 0:
                    raise ValueError("Noncanonical delineation start")
                transitions = d[1:] != d[:-1]
                r = 1+int(np.count_nonzero(transitions))
                colors = unpack(read((r*k+7)//8), r, k)
                if np.any(colors[1:] == colors[:-1]):
                    raise ValueError("Noncanonical adjacent equal runs")
                indexes = np.r_[0, np.cumsum(transitions, dtype=np.int32)]
                flat = colors[indexes]
            a[y:y+h, x:x+w] = flat.reshape(h, w)
        y += h
    if pos != len(data):
        raise ValueError("Trailing block data")
    return undo_xor(a) if cfg.compression == 2 else a


def inspect_header(data: bytes | bytearray | memoryview) -> dict:
    """Inspect metadata without decompressing the body (not full validation)."""
    config, offset = parse_header(memoryview(data).cast("B"))
    return {
        **asdict(config),
        "compression_name": next(name for name, value in MODES.items() if value == config.compression),
        "shape": [N, N],
        "metadata_bytes": offset - 5,
        "header_bytes": offset,
        "payload_bytes": len(data) - offset,
        "total_bytes": len(data),
    }


def encode_file(
    matrix: ArrayLike,
    path: str | Path,
    depth: int | None = None,
    compression: CompressionMode | int = "xor-zlib",
    spatial: int = 1,
) -> int:
    """Encode to a file, returning the number of bytes written."""
    data = encode(matrix, depth, compression, spatial)
    return Path(path).write_bytes(data)


def decode_file(path: str | Path) -> NDArray[np.uint16]:
    """Read and decode an ABCBP file to an independent NumPy array."""
    return decode(Path(path).read_bytes())


def compression_stats(
    matrix: ArrayLike, data: bytes | bytearray | memoryview
) -> dict:
    """Calculate gain against original in-memory array and theoretical bit packing.

    The bit-packed baseline excludes metadata; ABCBP size includes the header.
    This function checks the metadata and input dimensions/depth, not payload
    identity. Use array_equal(decode(data), matrix) for round-trip verification.
    """
    original = np.asarray(matrix)
    info = inspect_header(data)
    a, k = validate(original, info["depth"])
    n = info["total_bytes"]
    packed = (a.size * k + 7) // 8
    return {
        **info,
        "raw_array_bytes": int(original.nbytes),
        "packed_baseline_bytes": int(packed),
        "raw_ratio": original.nbytes / n,
        "packed_ratio": packed / n,
        "raw_gain_percent": 100 * (1 - n / original.nbytes),
        "packed_gain_percent": 100 * (1 - n / packed),
    }


def example(kind, depth):
    a = np.zeros((N,N),np.uint16)
    hi = (1<<depth)-1
    rng = np.random.default_rng(42)
    if kind == "random":
        return rng.integers(0,hi+1,size=a.shape,dtype=np.uint16)
    if kind == "full":
        a[:] = hi
    elif kind == "joint":
        for y in range(10,246):
            x = int(104+36*np.sin(y/45)+4*np.sin(y/5))
            w = 9+int(5*(1+np.sin(y/23)))
            a[y,x:x+w] = 1
            a[y,x+2:x+w-2] = min(hi,2)
            if hi>=3:
                a[y,x+w//2:x+w//2+2] = 3
    elif kind == "regions":
        a[20:100,30:130]=1
        a[55:182,82:176]=min(hi,2)
        a[150:230,25:220]=min(hi,3)
    elif kind != "empty":
        raise ValueError("Unknown example")
    return a


def self_test():
    rng=np.random.default_rng(123)
    assert header(Config())==b"ABCP\x00"
    assert header(Config(1))==b"ABCP\x01\x11"
    assert header(Config(0))==b"ABCP\x01\x10"
    assert parse_header(b"ABCP\x00")[0]==Config(2,1,1)
    assert parse_header(b"ABCP\x01\x11")[0]==Config(1,1,1)
    default_sample=example("joint",1)
    assert encode(default_sample)==encode(default_sample,compression="xor-zlib")
    assert encode(default_sample)[:5]==b"ABCP\x00"
    assert np.array_equal(decode(encode(default_sample)),default_sample)
    assert parse_header(b"ABCP\x05\x24\x10\xf9\x22\x1f")[0]==Config(2,2,1)
    assert parse_header(b"ABCP\x02\x38\x30")[0]==Config()
    assert parse_header(b"ABCP\x03\x32\x12\x23")[0]==Config(2,3,2)
    # DP run count and optimality versus exhaustive partitions of small matrices.
    for k in (1,2,4):
        for _ in range(12):
            a=rng.integers(0,1<<k,size=(6,7),dtype=np.uint16)
            a[rng.random(a.shape)<0.65]=0
            best=10**9
            for cut in range(1<<(len(a)-1)):
                starts=[0]+[i for i in range(1,len(a)) if cut & (1<<(i-1))]+[len(a)]
                cost=0
                for lo,hi in zip(starts,starts[1:]):
                    rows=a[lo:hi]; _,xs=np.nonzero(rows)
                    if not len(xs):
                        cost+=3; continue
                    f=rows[:,xs.min():xs.max()+1].ravel()
                    runs=1+np.count_nonzero(f[1:]!=f[:-1])
                    cost+=3+(len(f)+7)//8+((runs*k+7)//8 if k>1 else 0)
                best=min(best,cost)
            assert sum(b.size for b in optimal_blocks(a,k))==best
    cases=[]
    for k in (1,2,4,8,15):
        for kind in ("empty","full","joint","regions","random"):
            cases.append((kind,k,example(kind,k)))
    edge=np.zeros((N,N),np.uint16);edge[-1,-1]=7;edge[0,0]=3
    cases.append(("edges",3,edge))
    print("Case           depth     plain      zlib  xor-zlib")
    for kind,k,a in cases:
        variants=encode_variants(a,k)
        sizes=[]
        for mode,(data,blocks) in variants.items():
            assert np.array_equal(decode(data),a), (kind,k,mode)
            assert sum(b.height for b in blocks)==N
            sizes.append(len(data))
            for bad in (data[:-1],data+b"\x00",b"XXXX"+data[4:]):
                try: decode(bad)
                except ValueError: pass
                else: raise AssertionError("Accepted corrupted test stream")
        print(f"{kind:15} {k:4} "+ " ".join(f"{s:9,d}" for s in sizes))
    for s in (2,8):
        a=example("joint",4)
        assert np.array_equal(decode(encode(a,4,"xor-zlib",s)),a)
    # Specific continuous-run example and last valid column, plus full empty marker.
    a=np.zeros((N,N),np.uint16);a[0,:7]=[1,0,3,2,2,2,2]
    body, _=block_stream(a,2,1)
    assert body[:5]==bytes([0,6,0,0b01011110,0b01001110])
    assert len(encode(example("empty",1),1,"plain"))==9
    print("PASS: 78 round trips, 234 malformed inputs, 36 exhaustive DP cases, metadata and spatial tests.")



def usage_example() -> None:
    """Runnable usage examples with binary and multivalued matrices."""
    for depth in (1, 3):
        matrix = example("joint", depth)
        encoded = encode(matrix, depth=depth)
        restored = decode(encoded)
        assert np.array_equal(matrix, restored)
        print(f"{depth}-bit mask: {len(encoded)} bytes")
        print(json.dumps(compression_stats(matrix, encoded), indent=2))
    print("All example round trips passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="ABCBP standalone codec")
    parser.add_argument("--manifest", action="store_true", help="Print format manifest as JSON")
    parser.add_argument("--example", action="store_true", help="Run in-memory usage examples")
    parser.add_argument("--self-test", action="store_true", help="Run codec tests")
    subs = parser.add_subparsers(dest="command")
    enc = subs.add_parser("encode", help="Encode a NumPy .npy matrix")
    enc.add_argument("input")
    enc.add_argument("output")
    enc.add_argument("--depth", type=int, choices=range(1, 16))
    enc.add_argument("--mode", choices=("auto", *MODES), default="xor-zlib")
    enc.add_argument("--spatial", type=int, choices=range(1, 9), default=1)
    dec = subs.add_parser("decode", help="Decode to a NumPy .npy matrix")
    dec.add_argument("input")
    dec.add_argument("output")
    inspect = subs.add_parser("inspect", help="Read global metadata")
    inspect.add_argument("input")
    args = parser.parse_args()
    if args.manifest:
        print(json.dumps(manifest(), indent=2))
    elif args.example:
        usage_example()
    elif args.self_test:
        self_test()
    elif args.command == "encode":
        matrix = np.load(args.input, allow_pickle=False)
        data = encode(matrix, args.depth, args.mode, args.spatial)
        Path(args.output).write_bytes(data)
        print(json.dumps(compression_stats(matrix, data), indent=2))
    elif args.command == "decode":
        # Use a file handle so NumPy doesn't silently append an extension.
        matrix = decode_file(args.input)
        with open(args.output, "wb") as out:
            np.save(out, matrix, allow_pickle=False)
    elif args.command == "inspect":
        print(json.dumps(inspect_header(Path(args.input).read_bytes()), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
