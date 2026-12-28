//! FP32 GEMMs via hipBLAS (dlopen libhipblas.so.3): MoE gate fallback, indexer weights, DSpark gate/confidence head.
pub const Blas = @import("hipblas.zig").Blas;
