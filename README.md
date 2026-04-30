# NexusInfer

> YOLOv8n inference engine на CPU. **159 KB** библиотека, **1.50× быстрее ONNX Runtime**, hand-written AVX-512 GEMM kernels. Без Python, без CUDA.

[![status](https://img.shields.io/badge/status-production-15803d?style=flat-square)](#)
[![size](https://img.shields.io/badge/library-159%20KB-1d4ed8?style=flat-square)](#)
[![speedup](https://img.shields.io/badge/vs%20ONNX%20Runtime-1.50%C3%97-15803d?style=flat-square)](#)
[![lang](https://img.shields.io/badge/lang-C-475569?style=flat-square)](#)
[![simd](https://img.shields.io/badge/SIMD-AVX--512%20%2B%20VNNI-7c3aed?style=flat-square)](#)

NexusInfer — это самописный YOLOv8n inference runtime на pure C, с handwritten AVX-512 GEMM ядрами. Не зависит от ONNX Runtime, OpenVINO, NCNN, TFLite. Цель — surveillance-CPU без GPU тянет десятки камер с object detection.

Часть стека [NexusEye](https://github.com/facex-engine).

---

## Optimization journey: 113× speedup от наивного C

![optimization journey](docs/optimization-journey.svg)

Каждый шаг — реальный коммит в репо. Финальный inference latency на YOLOv8n@320×320: **8.1 ms на одно ядро i5-11500**, что даёт 117 FPS single-thread.

## Латентность vs альтернативы

![latency vs onnx](docs/latency-vs-onnx.svg)

ONNX Runtime — самый сильный mainstream baseline на CPU. NexusInfer обходит его за счёт ручной оптимизации под YOLOv8n архитектуру (специализированный inference graph, packed weights в column-panel format, fused bias+SiLU+residual).

---

## Что внутри

| Компонент              | Реализация                                                              |
|------------------------|-------------------------------------------------------------------------|
| GEMM (FP32)            | 6×32 microkernel, AVX-512, KC blocking, packed weights                  |
| GEMM (INT8)            | AVX-512 VNNI, `vpdpbusd` u8×s8→s32, 4×8c8 tiling                        |
| im2col                 | implicit (fused в GEMM), либо parallel explicit                         |
| Activation             | fused bias + SiLU в GEMM, без промежуточного buffer                     |
| Pooling / upsample     | AVX-512 maxpool, NEON-ready (port в roadmap Q3'26)                      |
| Residual               | fused в conv (no separate add)                                          |
| Weights format         | pre-packed column-panel binary, ~5 MB для YOLOv8n@320                   |
| Threading              | pthread pool, slice-parallel + intra-op parallelism                     |
| Runtime SIMD dispatch  | CPUID на init: AVX-512+VNNI / AVX2 / SSE2 fallback                      |

---

## Smart NVR pipeline

```c
nn2_ctx* ctx = nn2_create("yolov8n_320.bin", 0);
motion_gate_t gate = {.kf_skip_threshold = 0.05f, .post_motion_frames = 30};
kalman_tracker_t* tracker = kalman_tracker_create();

for (frame = 0; frame < total_frames; frame++) {
    if (motion_gate_skip(&gate, frame_metadata)) continue;   // skip static periods
    Detection dets[100];
    int n = nn2_detect(ctx, rgb_data, w, h, dets, 100);
    kalman_update(tracker, dets, n);                          // smooth bboxes
}
```

В этой связке **амортизированная стоимость 0.56 ms/кадр** на типичном NVR-потоке = ~70 камер @ 25 fps на одной машине без GPU. Vs наивный pure inference: **14.8× быстрее**.

---

## Quick start

### Linux x86-64 (готовый бинарник)

```bash
wget https://github.com/facex-engine/nexusinfer/releases/latest/download/nexusinfer-linux-x64.tar.gz
tar xzf nexusinfer-linux-x64.tar.gz
cd nexusinfer
./nexusinfer-img weights/yolov8n_320.bin sample_frame.jpg 2

# output:
# Image: sample_frame.jpg (1101x945)
# Detections: person (xx.x%) @ (...)
# Benchmark: 2.6 ms (388 FPS) over 50 runs
```

### Сборка из исходника

```bash
git clone https://github.com/facex-engine/nexusinfer
cd nexusinfer
make CC=gcc       # → libnexusinfer.a (159 KB) + nexusinfer-img CLI
make export-320   # экспорт YOLOv8n@320 weights (требует Python + ultralytics)
```

### Сравнение с ONNX Runtime (своими глазами)

```bash
pip install onnxruntime numpy
python tools/bench_compare.py
# Запускает ORT и NexusInfer на одних и тех же входах,
# выводит латентности + delta detections.
```

---

## Использование как библиотеки

```c
#include "nn2.h"

nn2_ctx* ctx = nn2_create("yolov8n_320.bin", /* threads */ 2);
if (!ctx) { fprintf(stderr, "load failed\n"); return 1; }

uint8_t* rgb = load_image_rgb(path, &w, &h);     // ваш loader
Detection dets[100];
int n = nn2_detect(ctx, rgb, w, h, dets, 100);

for (int i = 0; i < n; i++) {
    printf("%s (%.1f%%) @ (%d,%d)-(%d,%d)\n",
           coco_classes[dets[i].class_id], dets[i].confidence * 100,
           dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2);
}

nn2_free(ctx);
```

Линковка: `gcc your_app.c libnexusinfer.a -lm -lpthread`.

---

## Поддерживаемые модели

| Модель             | Status   | Bench latency (i5-11500) |
|--------------------|----------|---------------------------|
| YOLOv8n @ 320×320  | ✓ live   | 8.5 ms (117 FPS)          |
| YOLOv8n @ 256×256  | ✓ live   | 6.5 ms (154 FPS)          |
| YOLOv8n @ 640×640  | ✓ live   | ~28 ms                    |
| NanoDet            | ✓ live   | ~7 ms (320×320)           |
| YOLOv8s/m/l/x      | планы    | —                         |
| FaceX (вынесено)   | отдельно | см. [facex](https://github.com/facex-engine/facex)                  |

---

## Лицензия

MIT — см. [LICENSE](LICENSE).

## Автор

**Baurzhan Atynov** ([@bauratynov](https://github.com/bauratynov))

## Часть стека NexusEye

| Компонент | Что делает | Размер |
|-----------|------------|--------|
| [NexusDecode](https://github.com/facex-engine/nexusdecode) | H.264 декод без FFmpeg | 497 KB |
| **NexusInfer** *(вы здесь)* | YOLO inference на CPU, замена ONNX Runtime | 159 KB |
| [NexusSense](https://github.com/facex-engine/nexussense) | Compressed-domain analytics | 56 KB |
| [FaceX](https://github.com/facex-engine/facex) | Face embedding INT8 на CPU | 180 KB |
