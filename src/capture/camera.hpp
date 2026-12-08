#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <chrono>
#include <d3d11.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Media.Capture.Frames.h>

namespace FaceRuntime
{

    struct CameraConfig
    {
        std::uint32_t cameraIndex = 0;
        std::uint32_t width = 1280;
        std::uint32_t height = 720;
        std::uint32_t fps = 30;

        // false = frame tetap di GPU sebagai tekstur Direct3D (pipeline, zero-copy).
        // true  = frame dikirim ke memori CPU sebagai SoftwareBitmap (mode rekam: ditulis ke disk).
        bool cpuFrames = false;
    };

    [[nodiscard]] winrt::com_ptr<ID3D11Texture2D>
    TextureOf(
        winrt::Windows::Media::Capture::Frames::MediaFrameReference const &frame);

    class Camera
    {
    public:
        explicit Camera(CameraConfig const &config = {});
        ~Camera();

        Camera(Camera const &) = delete;
        Camera &operator=(Camera const &) = delete;

        void start();
        void stop() noexcept;
        uint64_t publishedCount() const noexcept;
        uint64_t droppedCount() const noexcept;

        [[nodiscard]] winrt::Windows::Media::Capture::Frames::MediaFrameReference
        waitForFrame(
            std::chrono::milliseconds timeout);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}