### Reproducible Hardware Benchmark Results

- **Host**: `Linux x86_64` | **Python**: `3.12.3`
- **Naive C++20**: `AMD Ryzen 9 8940HX with Radeon Graphics`
- **AVX2 + FMA + OpenMP**: `AMD Ryzen 9 8940HX with Radeon Graphics`
- **NVIDIA CUDA**: `NVIDIA GeForce RTX 5060 Laptop GPU`
- **Vulkan Compute**: `llvmpipe (LLVM 20.1.2, 256 bits)`
- **OpenCV Baseline**: `cv2 4.6.0`

| Resolution | Filter | Backend | Time (ms/frame) | Kernel (ms) | Bandwidth (GB/s) | Throughput (FPS) | Speedup vs Naive |
|---|---|---|---:|---:|---:|---:|---:|
| 1080p | GaussianBlur | Naive C++ | 99.383 | 99.381 | 0.19 | 10.06 | 1.00x |
| 1080p | GaussianBlur | AVX2 SIMD | 1.604 | 1.604 | 11.64 | 623.37 | 61.96x |
| 1080p | GaussianBlur | CUDA | 2.055 | 0.451 | 41.39 | 486.58 | 48.36x |
| 1080p | GaussianBlur | Vulkan | 49.765 | 34.930 | 0.53 | 20.09 | 2.00x |
| 1080p | GaussianBlur | OpenCV | 46.992 | 46.992 | 0.40 | 21.28 | 2.11x |
| 1080p | Bilateral | Naive C++ | 953.642 | 953.637 | 0.02 | 1.05 | 1.00x |
| 1080p | Bilateral | AVX2 SIMD | 7.931 | 7.928 | 2.09 | 126.08 | 120.24x |
| 1080p | Bilateral | CUDA | 1.980 | 0.765 | 21.69 | 505.06 | 481.64x |
| 1080p | Bilateral | Vulkan | 43.873 | 34.443 | 0.48 | 22.79 | 21.74x |
| 1080p | Bilateral | OpenCV | 4.692 | 4.692 | 3.54 | 213.12 | 203.25x |
| 1080p | ColorGrade | Naive C++ | 58.296 | 58.291 | 0.28 | 17.15 | 1.00x |
| 1080p | ColorGrade | AVX2 SIMD | 1.762 | 1.762 | 9.42 | 567.49 | 33.09x |
| 1080p | ColorGrade | CUDA | 1.445 | 0.214 | 77.52 | 692.26 | 40.34x |
| 1080p | ColorGrade | Vulkan | 12.086 | 3.908 | 4.24 | 82.74 | 4.82x |
| 1080p | ColorGrade | OpenCV | 136.214 | 136.214 | 0.12 | 7.34 | 0.43x |
| 4K | GaussianBlur | Naive C++ | 439.389 | 439.387 | 0.17 | 2.28 | 1.00x |
| 4K | GaussianBlur | AVX2 SIMD | 27.785 | 27.782 | 2.69 | 35.99 | 15.81x |
| 4K | GaussianBlur | CUDA | 7.100 | 1.333 | 56.01 | 140.84 | 61.89x |
| 4K | GaussianBlur | Vulkan | 105.564 | 85.401 | 0.87 | 9.47 | 4.16x |
| 4K | GaussianBlur | OpenCV | 147.041 | 147.041 | 0.51 | 6.80 | 2.99x |
| 4K | Bilateral | Naive C++ | 3435.854 | 3435.852 | 0.02 | 0.29 | 1.00x |
| 4K | Bilateral | AVX2 SIMD | 28.739 | 28.738 | 2.31 | 34.80 | 119.55x |
| 4K | Bilateral | CUDA | 9.716 | 3.347 | 19.82 | 102.93 | 353.63x |
| 4K | Bilateral | Vulkan | 150.323 | 120.633 | 0.55 | 6.65 | 22.86x |
| 4K | Bilateral | OpenCV | 20.349 | 20.349 | 3.26 | 49.14 | 168.85x |
| 4K | ColorGrade | Naive C++ | 222.226 | 222.222 | 0.30 | 4.50 | 1.00x |
| 4K | ColorGrade | AVX2 SIMD | 6.010 | 6.009 | 11.04 | 166.38 | 36.98x |
| 4K | ColorGrade | CUDA | 5.322 | 0.615 | 107.89 | 187.90 | 41.76x |
| 4K | ColorGrade | Vulkan | 28.844 | 10.799 | 6.14 | 34.67 | 7.70x |
| 4K | ColorGrade | OpenCV | 581.847 | 581.847 | 0.11 | 1.72 | 0.38x |
