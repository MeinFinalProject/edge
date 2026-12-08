# FaceRuntime: Edge Face Attendance

FaceRuntime is the edge application of a walk-through student attendance system. It runs natively on a Windows laptop at the classroom door, detects and tracks multiple faces at once, rejects presentation attacks, and identifies students against a local face gallery. All inference runs on the integrated GPU, and camera frames never leave the device.

This repository is the final project *"Implementasi Multi-Face Tracking pada Sistem Presensi Mahasiswa dengan Skenario Walk-Through di Perangkat Edge"* (Politeknik Elektronika Negeri Surabaya).

## Pipeline

```
Camera (NV12, GPU texture)
  └─ SCRFD            face detection + 5 landmarks
      └─ ByteTrack    multi-face tracking (tracklets)
          └─ Liveness + SPRT    passive anti-spoofing, sequential decision
              └─ ArcFace        512-d embedding, gallery matching (cosine)
```

Each tracklet moves through the states `Pending → Live → Identified`, or ends as `Spoof`. Liveness and recognition run only until a tracklet reaches a final state, so a face that stays in front of the camera does not keep triggering inference.

### Technical highlights

- **Zero-copy frames.** Camera frames arrive as Direct3D 11 NV12 textures. They are shared with Direct3D 12 through a shared handle, so pixels are never copied to the CPU.
- **One preprocessing shader.** A single compute shader performs the warp (letterbox or similarity transform), NV12→RGB (BT.709) conversion, and normalization for all three models.
- **GPU inference.** Windows ML runs on DirectML, on the same D3D12 command queue as the shader.
- **Tracking in C++.** ByteTrack is implemented from scratch: Kalman filter, Hungarian assignment on 1 − IoU, and two-stage association.
- **SPRT liveness decision.** Per-frame logits are clipped to ±c and accumulated until they cross the bounds derived from α and β.
- **Central configuration.** All pipeline parameters live in one place: `Pipeline::Config` (`src/vision/pipeline.hpp`).

## Modes

| Mode | Frame source | What it does | Output |
|---|---|---|---|
| Enroll (`daftar`) | camera | Captures five poses per student (frontal, right, left, up, down) | `data/enroll/<nrp>/` |
| Record (`rekam`) | camera (CPU frames) | Writes uncompressed NV12 test videos with scenario metadata | `data/recordings/` |
| Gallery (`galeri`) | – | Lists enrolled students | console |
| Live (`live`) | camera | Runs the full pipeline | `data/results/` |
| Replay (`replay`) | `.nv12` file or folder | Runs the same pipeline on recordings | `data/results/` |

Results are written as one CSV row per tracklet per frame, plus a 112×112 JPEG evidence crop each time a student is identified.

## Requirements

- Windows 10/11 x64 with a DirectX 12 capable GPU (integrated is fine)
- Visual Studio 2022 with the **Desktop development with C++** workload
- Windows SDK 10.0.22621 or newer (provides `fxc.exe`, Windows ML, and C++/WinRT)
- CMake 3.21 or newer
- A webcam that supports 1280×720 at 30 fps
- Optional: [FFmpeg](https://ffmpeg.org/), to convert recordings to MP4 (`winget install --id Gyan.FFmpeg -e`)

## Models

Model weights are not tracked in Git. Place them under `models/` as follows:

```
models/
  insightface/
    buffalo_l/
      det_10g.onnx       SCRFD detector       (InsightFace buffalo_l release)
      w600k_r50.onnx     ArcFace ResNet-50    (InsightFace buffalo_l release)
    addons/
      liveness.onnx      passive anti-spoofing, 80×80 input   (InsightFace add-on)
```

The build copies `models/` next to the executable.

## Build

```bat
cmake --preset windows-x64
cmake --build --preset release
```

The executable is written to `build\windows-x64\Release\FaceRuntime.exe`. If CMake cannot find `fxc.exe`, run the commands from a *Developer Command Prompt for VS 2022*.

## Usage

```bat
FaceRuntime.exe                         :: interactive menu
FaceRuntime.exe daftar                  :: enroll students
FaceRuntime.exe rekam                   :: record test videos
FaceRuntime.exe galeri                  :: list enrolled students
FaceRuntime.exe live [seconds]          :: live pipeline (q to stop)
FaceRuntime.exe replay <file|folder>    :: replay .nv12 recordings
```

### Data directory

All data is stored in `<repo>/data`, outside `build/`, so cleaning a build never deletes the dataset. The folder is git-ignored. To use another location, set `FACE_DATA_DIR`:

```bat
set FACE_DATA_DIR=D:\face-data
```

### Recording format

A `.nv12` file is a 16-byte header (`"NV12RAW1"`, `uint32` width, `uint32` height) followed by tightly packed NV12 frames (`width × height × 1.5` bytes each, no timestamps). At 1280×720 and 30 fps this is about 41.5 MB/s, so record to an internal SSD.

To convert a recording to MP4 for viewing or annotation:

```bat
ffmpeg -f rawvideo -pix_fmt nv12 -s 1280x720 -r 30 -skip_initial_bytes 16 -i input.nv12 output.mp4
```

## Project structure

```
src/
  app/        entry point and console modes
  capture/    camera, frame mailbox, frame sources, raw NV12 writer/reader
  common/     paths, text, image types, WIC PNG/JPEG encoding
  gpu/        D3D12 context, NV12 bridge, compute kernels, tensors
  vision/
    preprocess/   warp shader and similarity transform
    models/       SCRFD, liveness + SPRT, ArcFace + gallery
    tracking/     ByteTrack
    pipeline.*    per-frame pipeline and Pipeline::Config
  storage/    gallery store interface, folder-based enrollment store
```

Dependencies point one way: `app → storage, vision, capture → gpu, common`.

## Roadmap

- **Part 1 (current):** enrollment, recording, live and replay, for data collection and offline evaluation (MOTA, IDF1, APCER/BPCER, FPIR/FNIR, latency).
- **Part 2:** local SQLite outbox and gallery, plus a background sync agent. The agent sends attendance records in batches with per-record receipts, updates the versioned gallery with ETag, and reports device status over WebSocket to the ASP.NET Core backend.
