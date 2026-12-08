#pragma once
#include <cstdint>
#include "capture/camera.hpp"
#include "capture/frame_source.hpp"
#include "gpu/nv12_bridge.hpp"

namespace FaceRuntime::Capture
{
    // Sumber frame dari kamera. Jalur data sama dengan kodemu yang lama:
    //   Camera.waitForFrame -> TextureOf -> Nv12Bridge.acquire -> Frame
    // Nv12Bridge sekarang dimiliki di sini (dulu di pipeline), karena ini urusan "mendapatkan frame".
    class CameraSource : public FrameSource
    {
    public:
        CameraSource(Gpu::GpuContext &gpu, CameraConfig config);
        ~CameraSource() override;

        bool next(Frame &out) override;
        [[nodiscard]] Preprocess::FrameSize size() const override;
        [[nodiscard]] std::uint64_t droppedCount() const
        {
            return camera.droppedCount();
        }

    private:
        Gpu::GpuContext &gpu;
        CameraConfig config;
        Camera camera;
        Gpu::Nv12Bridge bridge;
    };
}
