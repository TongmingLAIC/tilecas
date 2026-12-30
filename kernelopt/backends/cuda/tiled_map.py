"""Encode tiled, noninterleaved TMA arguments for the CUDA driver."""
import ctypes as C
from functools import lru_cache

# Same-width signed bytes and shorts are opaque bit payloads for TMA copies.
_FORMAT = {
    "uint8": 0, "int8": 0, "uint16": 1, "int16": 1, "uint32": 2,
    "int32": 3, "uint64": 4, "int64": 5, "float16": 6, "float32": 7,
    "float64": 8, "bfloat16": 9,
    # Tiled copies move each FP8 payload as one opaque byte.
    "float8_e4m3fn": 0, "float8_e5m2": 0,
    "float8_e4m3fnuz": 0, "float8_e5m2fnuz": 0,
}


@lru_cache(None)
def _encoder(driver):
    ptr, u32, u64 = C.c_void_p, C.c_uint32, C.c_uint64
    return driver.bind("cuTensorMapEncodeTiled", ptr, C.c_int, u32, ptr,
                       C.POINTER(u64), C.POINTER(u64), C.POINTER(u32), C.POINTER(u32),
                       C.c_int, C.c_int, C.c_int, C.c_int)


@lru_cache(maxsize=256, typed=True)
def _geometry(dtype, shape, stride, width, box, swizzle, promotion):
    # Only immutable layout metadata enters the cache. Pass the cached
    # arrays as const arguments to cuTensorMapEncodeTiled.
    dtype = str(dtype).removeprefix("torch.")
    if dtype not in _FORMAT:
        raise TypeError(f"Unsupported tensor map dtype {dtype}")
    shape = shape[::-1]
    tile = tuple(reversed(box))
    rank = len(shape)
    if not 1 <= rank <= 5 or len(tile) != rank:
        raise ValueError("Provide one box extent per tensor axis, rank 1..5")
    if any(not 1 <= n <= 2**32 for n in shape):
        raise ValueError("TMA requires nonempty dimensions of at most 2**32 elements")
    if any(type(n) is not int or not 1 <= n <= 256 for n in tile):
        raise ValueError("TMA box extents must be integers in [1, 256]")
    strides = tuple(s * width for s in stride[-2::-1])
    if stride[-1] != 1:
        raise ValueError("Expected unit innermost stride")
    for stride, previous, extent in zip(strides, (width, *strides), shape):
        if stride < previous * extent or stride % 16 or stride >= 2**40:
            raise ValueError(f"Invalid TMA byte strides {strides} for inner-first shape {shape}")
    if type(swizzle) is not int or swizzle not in (0, 32, 64, 128):
        raise ValueError("swizzle must be 0, 32, 64 or 128 bytes")
    if type(promotion) is not int or promotion not in (0, 64, 128, 256):
        raise ValueError("promotion must be 0, 64, 128 or 256 bytes")
    if tile[0] * width % 16 or (swizzle and tile[0] * width > swizzle):
        raise ValueError("Inner box bytes must be a multiple of 16 and fit any requested swizzle")
    u64, u32 = C.c_uint64, C.c_uint32
    return (_FORMAT[dtype], rank, (u64 * rank)(*shape),
            (u64 * (rank - 1))(*strides) if strides else None,
            (u32 * rank)(*tile), (u32 * rank)(*([1] * rank)), 0,
            (0, 32, 64, 128).index(swizzle), (0, 64, 128, 256).index(promotion), 0)


class TensorMap:
    """Own both the aligned CUtensorMap value and its backing tensor until launch."""

    __slots__ = ("tensor", "_storage", "value")

    def __init__(self, driver, tensor, box, swizzle, promotion):
        import torch
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or tensor.layout != torch.strided:
            raise TypeError("TMA requires a strided CUDA tensor")
        if tensor.device.index != torch.cuda.current_device():
            raise ValueError("Encode the tensor on its current CUDA device")
        addr = tensor.data_ptr()
        if addr % 16:
            raise ValueError("TMA requires a 16-byte aligned base")
        box = tuple(box)
        if any(type(x) is not int for x in box):
            raise TypeError("Expected integer TMA box extents")
        kind, rank, *layout = _geometry(tensor.dtype, tuple(tensor.shape), tensor.stride(),
                                        tensor.element_size(), box, swizzle, promotion)
        self.tensor = tensor
        self._storage = C.create_string_buffer(128 + 63)
        offset = -C.addressof(self._storage) % 64
        self.value = (C.c_ubyte * 128).from_buffer(self._storage, offset)
        _encoder(driver)(C.addressof(self.value), kind, rank, addr, *layout)
