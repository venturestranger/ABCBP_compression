# ABCBP

**A lossless, adaptive block-based codec for sparse and spatially structured integer matrices.**

ABCBP targets data that contains large regions of implicit background, repeated values, or coherent structures across neighboring rows. Rather than storing every matrix element uniformly, it partitions a matrix into horizontal bands, crops each band to its nonzero extent, and encodes only the remaining data.

The codec combines adaptive spatial cropping, dynamic programming, bit packing, run-value encoding, vertical XOR prediction, and optional zlib compression. It is intended as a lightweight, experimentally evaluated alternative for structured masks and low-cardinality raster data—not as a universal replacement for general-purpose compressors.

## Features

- Lossless encoding and decoding of binary and multivalued 256 × 256 matrices.
- Pixel values from 0 to 32,767 (1–15 bits per value).
- Exact dynamic programming (DP) for the smallest uncompressed stream over horizontal partitions with tightly cropped bounds.
- Explicit support for ordinary binary bit packing and multivalued run-based payloads.
- Default vertical XOR prediction followed by zlib level 9.
- Plain, zlib-only and automatic compression-mode selection.
- Compact, optional metadata directives and a minimum five-byte global header.
- Standalone Python reference implementation requiring only NumPy.

## Potential applications

ABCBP is particularly relevant to **discrete spatial fields**, where integer values represent classes, flags, occupancy states, or quantized quantities. Possible applications include:

| Domain | Example data | Why it may fit |
|---|---|---|
| Computer vision | Semantic, instance and panoptic segmentation maps; object silhouettes | Background and spatially coherent class regions |
| Robotics and mobile mapping | 2D occupancy grids, obstacle masks, navigability maps, explored/unknown regions | Large uniform areas and structured spatial boundaries |
| CAD and manufacturing | Toolpath footprints, layer masks, PCB copper/soldermask rasters, rasterized parts | Repeated geometries and sparse backgrounds |
| Industrial inspection | Scratch, corrosion, crack, defect, and contamination maps | Localized or elongated features on uniform backgrounds |
| Remote sensing and GIS | Land-cover class tiles, road/water masks, agricultural field boundaries | Large connected regions and repeated class IDs |
| Medical and scientific imaging | Region-of-interest masks, organ/tissue labels, microscopy annotations | Discrete labels and coherent boundaries; no loss of label information |
| Document processing | Binarized pages, glyph masks, layout/region segmentation | Sparse foreground and repeated shapes |
| Games and simulations | Tile maps, collision masks, terrain types, fog-of-war states | Low-cardinality, structured grids |
| 2D slices of 3D data | Voxel occupancy slices, discrete material or phase maps | Repeated regions in individual slices |
| Encoded feature maps | Thresholded activation masks, quantized categorical maps | Low effective bit depth or clustered values |

These are **candidate applications**, not validated claims of superior compression on real datasets. Arbitrary floating-point arrays, RGB photos, and 3D volumes are not supported natively. Quantization or mapping values to unsigned codes, if appropriate, is an upstream operation and may itself be lossy. If the application uses a palette or class dictionary, store its semantics separately.

### What types of distributions are suitable?

| Distribution | Expected suitability | Reason |
|---|---|---|
| All-zero / nearly empty tiles | High | Empty row bands require no payload. |
| Sparse, spatially clustered foreground | High | Tight crops discard large areas of background. |
| Thin vertical or gently varying ribbons | High when vertically coherent | Cropping and XOR can exploit narrow horizontal extent and repeated adjacent rows. |
| Large constant-valued regions | High potential | Long runs and repeated rows can reduce payload entropy. |
| Repeated or slowly evolving rows | High potential | XOR yields sparse or constant residuals. |
| Few labels in long contiguous runs | High potential | A multivalued run needs just one value per run. |
| Multiple distant objects on the same rows | Mixed | One crop per band must include the empty space between objects. |
| Isolated points spread across the entire raster | Mixed to low | Low occupancy alone does not guarantee narrow cropped bounds. |
| Dense checkerboards or random class assignments | Low | Frequent transitions expand the run suffix; XOR may not help. |
| Dense high-entropy scalar grids or photographs | Low | Limited spatial redundancy and large suffixes. |

An important distinction is **spatial concentration versus sparsity**: a mask with very few nonzero pixels spread throughout the matrix may be harder to encode than a much denser but compact region.

## How it works

### 1. Optional vertical XOR prediction

For the default compression mode, ABCBP operates on a reversible residual matrix:

```text
R[0] = M[0]
R[y] = M[y] XOR M[y-1]    for y > 0
```

Here both input rows are original rows. Identical consecutive rows produce zero residuals. In multivalued matrices, XOR operates bitwise on the integer pixel codes, not on label meanings.

The following stages operate on the residual when XOR is enabled, or the original matrix otherwise.

### 2. Adaptive horizontal blocks

The encoder partitions all rows into consecutive variable-height bands. Each band is cropped to the minimum horizontal interval covering its nonzero pixels. Zero pixels outside the interval are implicit.

An illustrative 12 × 8 matrix (smaller than the implemented 256 × 256 dimensions):

```text
Original matrix   Cropped payload    Block geometry

000000000000      (none)             Empty: h=1
001100000000      [110]              A: x=2, w=3, h=2
001110000000      [111]
000001100000         [11]            B: x=5, w=2, h=2
000001100000         [11]
000000111000          [111]          C: x=6, w=3, h=2
000000011000          [011]
000000000000      (none)             Empty: h=1
```

The bracketed rectangles include zeros *inside* their crop. Rows covered by empty blocks remain zero. This diagram illustrates one legal partition, not necessarily the DP-optimal one.

For every candidate interval of rows, the encoder evaluates the serialized cost. DP chooses the partition minimizing total uncompressed bytes; ties prefer fewer blocks.

### 3. Binary or multivalued payload

Binary data (k = 1) is directly packed at one bit per pixel, in row-major order.

For multivalued data (k ≥ 2), ABCBP separates the geometry of consecutive equal-value runs from the actual values. The delineation sequence starts at 0 and toggles on each value transition.

```text
Pixel values (decimal):   1 0 3 2 2 2 2
Pixel values (2 bits):   01 00 11 10 10 10 10

Delineation stream:       0 1 0 1 1 1 1
Run-value suffix:        01 00 11 10
```

The decoder consumes the next suffix value at every transition. Runs continue across row boundaries within a block, and each block has one independent suffix. No run count or suffix length needs to be stored: the decoder infers it by counting transitions.

The delineation sequence and suffix are packed MSB-first and independently padded to byte boundaries with zeros.

### 4. Block wire format

```text
+-----------+-----------+------------+-------------------+----------------+
| Offset    | Width - 1 | Height - 1 | Packed bits       | Color suffix   |
| s bytes   | s bytes   | s bytes    | ceil(W*H/8) bytes | optional       |
+-----------+-----------+------------+-------------------+----------------+
```

- s: bytes per spatial field (default 1), unsigned big-endian.
- W, H: cropped block dimensions.
- k: bits per pixel value.
- R: number of continuous runs in the flattened block (one plus the transition count).

Uncompressed serialized costs:

```text
Binary block:       3s + ceil(W*H/8)
Multivalued block:  3s + ceil(W*H/8) + ceil(k*R/8)
Empty block:        3s
```

Empty blocks are represented by the maximum unsigned value in **both** offset and width fields, e.g. `FF FF [height-1]` when s = 1. The vertical position is implicit, derived from the preceding block heights.

For multivalued data, ignoring padding and equal geometry headers, the run representation is smaller than direct k-bit packing if `R/(W*H) < (k-1)/k`. It may expand highly heterogeneous data.

### 5. Global metadata and compression

```text
+----------------+-----------------+---------------------+--------------------+
| ABCP           | Metadata length | Optional directives | Block stream       |
| 4 bytes        | 1 byte          | 0..255 bytes        | Raw or zlib        |
+----------------+-----------------+---------------------+--------------------+
```

Each directive is one byte: the high nibble specifies the directive type, the low nibble specifies the value.

| Type | Name | Values | Default |
|---|---|---|---|
| `0x1` | Compression | 0 = plain, 1 = zlib, 2 = XOR + zlib | 2 |
| `0x2` | Color bit depth | 1–15 bits | 1 |
| `0x3` | Spatial field width | 1–8 bytes | 1 |

Directives are optional, may occur in any order, and the last occurrence takes precedence. Unknown types are ignored; unsupported values of known types reset the corresponding parameter to its default. The canonical encoder omits directives equal to defaults.

The minimum header is `41 42 43 50 00` (5 bytes). The entire serialized block stream is compressed together using zlib level 9 when applicable. The global header remains uncompressed.

The decoder reverses these stages, validates block boundaries and fills a zero-initialized matrix. If XOR is enabled, cumulative XOR reconstructs the original matrix.

## Quick start

Requirements: Python 3.10+ and NumPy.

```bash
pip install numpy
```

Place [`abcbp.py`](abcbp.py) in your project.

```python
import numpy as np
from abcbp import encode, decode, inspect_header, compression_stats

matrix = np.zeros((256, 256), dtype=np.uint8)
matrix[20:180, 50:100] = 1
matrix[80:130, 65:120] = 3

encoded = encode(matrix)  # depth inferred; default XOR + zlib level 9
restored = decode(encoded)

assert np.array_equal(matrix, restored)
print(inspect_header(encoded))
print(compression_stats(matrix, encoded))
```

The decoded matrix is a NumPy `uint16` array. Pixel values are preserved; the original Python/NumPy dtype is not stored.

```python
from abcbp import encode_file, decode_file

encode_file(matrix, "mask.abcp", depth=2)
restored = decode_file("mask.abcp")

# Other compression choices:
plain = encode(matrix, compression="plain")
zlib_only = encode(matrix, compression="zlib")
smallest = encode(matrix, compression="auto")
```

```bash
python abcbp.py encode mask.npy mask.abcp --mode auto
python abcbp.py decode mask.abcp restored.npy
python abcbp.py inspect mask.abcp
python abcbp.py --manifest
python abcbp.py --example
python abcbp.py --self-test
```

## Compression benchmarks

### Metrics

The comparison uses actual serialized byte counts, matching the compression laboratory. For a baseline of B bytes and an ABCBP file of A bytes:

- **Gain (%):** 100 × (1 − A/B). Positive means ABCBP is smaller; negative means the baseline is smaller.
- **Compression ratio (×):** B/A. Above 1× indicates an improvement over that baseline.
- **Round-trip fidelity:** exact equality of every decoded pixel to its original value.

ABCBP sizes include the complete global header and block stream. PNG includes its normal file container. Generic raw, packed and compressed baselines assume that the matrix dimensions and bit depth are known externally; they do not include an extra custom header. The RLE baseline stores a fixed-width pixel code and a ULEB128-encoded run length for each run. These are synthetic examples from the implementation, not real-world corpus averages.

### Two representative 2-bit matrices

**Curved ribbon:** a narrow, variable-width, curved multiclass structure. **Class regions:** three overlapping rectangular class regions. In both cases the reference selected method is the default ABCBP + XOR + zlib 9.

| Method | Curved ribbon (B) | Gain | Ratio | Class regions (B) | Gain | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| Raw int32 | 262,144 | +99.75% | 399.61× | 262,144 | +99.97% | 3971.88× |
| Raw uint8/16 | 65,536 | +99.00% | 99.90× | 65,536 | +99.90% | 992.97× |
| Bit packing | 16,384 | +96.00% | 24.98× | 16,384 | +99.60% | 248.24× |
| Global crop + packing | 5,491 | +88.05% | 8.37× | 10,242 | +99.36% | 155.18× |
| RLE (value + varint count) | 3,071 | +78.64% | 4.68× | 1,099 | +93.99% | 16.65× |
| Raw + zlib 9 | 398 | -64.82% | 0.61× | 256 | +74.22% | 3.88× |
| Bit packing + zlib 9 | 390 | -68.21% | 0.59× | 93 | +29.03% | 1.41× |
| XOR + bit packing + zlib 9 | 526 | -24.71% | 0.80× | 91 | +27.47% | 1.38× |
| Global crop + zlib 9 | 375 | -74.93% | 0.57× | 141 | +53.19% | 2.14× |
| RLE + zlib 9 | 255 | -157.25% | 0.39× | 44 | -50.00% | 0.67× |
| Bit packing + bzip2 9 | 319 | -105.64% | 0.49× | 116 | +43.10% | 1.76× |
| Bit packing + LZMA 6 | 488 | -34.43% | 0.74× | 144 | +54.17% | 2.18× |
| PNG (lossless) | 877 | +25.20% | 1.34× | 213 | +69.01% | 3.23× |
| Raw + Zstd 9 | 378 | -73.54% | 0.58× | 577 | +88.56% | 8.74× |
| Bit packing + Zstd 9 | 395 | -66.08% | 0.60× | 55 | -20.00% | 0.83× |
| ABCBP plain | 952 | +31.09% | 1.45× | 3,849 | +98.29% | 58.32× |
| ABCBP + zlib | 614 | -6.84% | 0.94× | 96 | +31.25% | 1.45× |
| **ABCBP + XOR + zlib** | 656 | +0.00% | 1.00× | 66 | +0.00% | 1.00× |

The default ABCBP codec achieves 656 bytes on the curved ribbon (24.98× smaller than direct two-bit packing), but several general-purpose baselines are better on this particular pattern. On the class-region example it achieves 66 bytes, improving over direct packing + zlib by 29.03%, although RLE + zlib and packed Zstd are smaller still.

### Sensitivity to data distribution

Each entry is an actual size in bytes, including the ABCBP header. “Best ABCBP” is the smallest of the three implemented ABCBP modes; it is not the default mode unless the default wins.

| Pattern | Depth (bits) | Direct packing | Packing + zlib 9 | XOR + packing + zlib 9 | ABCBP plain | ABCBP + zlib | ABCBP default | Best ABCBP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty | 1 | 8,192 | 31 | 31 | 9 | 17 | 16 | 9 |
| Vertical strip | 1 | 8,192 | 49 | 35 | 105 | 19 | 20 | 19 |
| Curved ribbon | 2 | 16,384 | 390 | 526 | 952 | 614 | 656 | 614 |
| Class regions | 2 | 16,384 | 93 | 91 | 3,849 | 96 | 66 | 66 |
| Sparse independent points | 1 | 8,192 | 612 | 933 | 2,210 | 922 | 1,407 | 922 |
| Random values | 2 | 16,384 | 16,395 | 16,395 | 20,464 | 18,788 | 18,795 | 18,788 |

These measurements demonstrate why it is important to keep an uncompressed mode, an optional XOR transform, and automatic selection available. An empty matrix, for example, is smaller in plain mode because a zlib stream has its own overhead. Random input can expand relative to direct packing.

### Reproduce the measurements

The full comparison laboratory is optional; it uses Pillow and optionally Zstandard in addition to NumPy.

```bash
pip install numpy pillow zstandard
python abcbp_v2.py --benchmark joint --depth 2 --mode xor-zlib
python abcbp_v2.py --benchmark regions --depth 2 --mode xor-zlib
# Interactive drawing canvas and comparison table:
python abcbp_v2.py
```

The historical sample name `joint` denotes the curved ribbon. The benchmark uses zlib level 9, bzip2 level 9, LZMA preset 6, and Zstd level 9 if installed. Exact compressed bytes can vary across library versions.

To reproduce the distribution table using only the standalone module:

```python
import numpy as np
import zlib
import abcbp

empty = np.zeros((256, 256), dtype=np.uint16)
strip = empty.copy()
strip[:, 121:124] = 1
sparse = (np.random.default_rng(42).random(empty.shape) < 0.005).astype(np.uint16)

cases = [
    ("Empty", empty, 1),
    ("Vertical strip", strip, 1),
    ("Curved ribbon", abcbp.example("joint", 2), 2),
    ("Class regions", abcbp.example("regions", 2), 2),
    ("Sparse independent points", sparse, 1),
    ("Random values", abcbp.example("random", 2), 2),
]

for name, matrix, depth in cases:
    packed = abcbp.pack(matrix, depth)
    residual = abcbp.pack(abcbp.xor_rows(matrix), depth)
    variants = abcbp.encode_variants(matrix, depth)
    sizes = [len(variants[i][0]) for i in range(3)]
    print(name, depth, len(packed), len(zlib.compress(packed, 9)),
          len(zlib.compress(residual, 9)), *sizes, min(sizes))
```

## Limitations and future work

- The current implementation supports fixed 256 × 256 matrices only. The spatial field width directive reserves larger geometry integers; it does not yet define larger matrix dimensions.
- DP minimizes the **uncompressed** cost within the horizontal-band/tight-crop model, not the final zlib-compressed size or all possible 2D partitionings.
- The one-rectangle-per-band design favors horizontally concentrated objects. It does not independently crop disconnected objects within the same band.
- High run density can make the representation larger than direct multibit packing. A future format could allow an explicit direct-packing alternative per block.
- The compression default is XOR + zlib. Automatic mode selects among ABCBP variants only, not among PNG, RLE, or general-purpose codecs.
- Earlier ABCBP files with different implicit compression defaults are ambiguous without an external format/profile identifier. A formal versioning scheme should precede long-term archival use.
- Real-world benchmarks, encode/decode throughput, peak memory, and comparisons over a standardized corpus remain future evaluation tasks. No universal performance advantage is claimed.

## Repository files

| File | Purpose |
|---|---|
| `abcbp.py` | Standalone integration-ready reference codec, manifest, API examples and self-tests |
| `abcbp_v2.py` | Optional experimental GUI and compression benchmark laboratory |

The standalone module exposes the full wire-format manifest with `python abcbp.py --manifest`.

## Verification

The reference implementation includes lossless round-trip tests for empty, full, structured, sparse-boundary and random matrices; tests of malformed streams; exhaustive small-matrix checks of DP optimality; and directive parsing tests. Run them with:

```bash
python abcbp.py --self-test
```
