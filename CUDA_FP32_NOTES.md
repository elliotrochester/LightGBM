# FP32 CUDA Alignment (Consumer GPU Patch)

This branch unchains LightGBM's CUDA tree learner from rigid FP64 `double` type casts. Consumer GPUs (e.g. GeForce RTX) enforce a severe 1:64 hardware penalty for FP64 maths. By implementing dynamic `score_t` template mapping and compile-time size evaluations (`sizeof(hist_t) == 8`), this patch restores native arithmetic execution speeds. 

Crucially, this modification is fully dynamic. Full double-precision (FP64) capability remains completely intact and can be seamlessly toggled via standard compile-time flags for enterprise GPU clusters. For consumer hardware, this alignment carries a mathematically inconsequential reduction to single-precision (FP32), which empirically maintains strict predictive parity for gradient boosting tasks whilst bypassing the massive hardware throttle.

**Note on Macro-Architecture:** Whilst this resolves arithmetic and memory payload micro-bottlenecks, LightGBM's overall GPU throughput remains structurally governed by its best-first/leaf-wise growth algorithm and necessary CPU-device synchronisation boundaries.
