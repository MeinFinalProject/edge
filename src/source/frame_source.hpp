#pragma once

#include "../gpu/gpu_context.hpp"
#include "../gpu/nv12_bridge.hpp"
#include "../preprocess/warp.hpp"

#include <functional>
#include <utility>

namespace FaceRuntime
{
    class Frame
    {
    public:
        Frame() = default;
        Frame(
            Gpu::GpuContext &gpu,
            Gpu::Nv12Frame nv12,
            std::function<void()> release);
        ~Frame();
        Frame(Frame &&) noexcept;
        Frame &operator=(Frame &&) noexcept;
        Gpu::Nv12Frame const &nv12() const;
    }

    class FrameSource
    {
    public:
        virtual ~FrameSource() = default;
        virtual bool next(Frame &out) = 0;
        virtual Preprocess::FrameSize size() const = 0;
    }
}