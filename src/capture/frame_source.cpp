#include "frame_source.hpp"
#include <utility>

namespace FaceRuntime::Capture
{
    Frame::Frame(Gpu::GpuContext &gpu,
                 Gpu::Nv12Frame nv12,
                 std::function<void()> release)
        : gpu(&gpu),
          frame(nv12),
          release(std::move(release))
    {
    }

    Frame::~Frame()
    {
        releaseNow();
    }

    Frame::Frame(Frame &&other) noexcept
        : gpu(std::exchange(other.gpu, nullptr)),
          frame(other.frame),
          release(std::move(other.release))
    {
        other.release = nullptr; // hasil pindah std::function tidak dijamin kosong
    }

    Frame &Frame::operator=(Frame &&other) noexcept
    {
        if (this != &other)
        {
            releaseNow(); // lepaskan frame lama dulu sebelum mengambil alih yang baru
            gpu = std::exchange(other.gpu, nullptr);
            frame = other.frame;
            release = std::move(other.release);
            other.release = nullptr;
        }
        return *this;
    }

    void Frame::releaseNow() noexcept
    {
        if (gpu == nullptr)
        {
            return;
        }
        try
        {
            gpu->waitIdle(); // GPU harus selesai membaca sebelum frame dikembalikan
        }
        catch (...)
        {
        }
        try
        {
            if (release)
            {
                release();
            }
        }
        catch (...)
        {
        }
        gpu = nullptr;
        release = nullptr;
    }
}
