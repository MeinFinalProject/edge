#pragma once

#include <mutex>
#include <condition_variable>
#include <chrono>
#include <utility>
#include <winrt/Windows.Media.Capture.Frames.h>

namespace FaceRuntime
{
    class FrameMailbox
    {
    public:
        void publish(winrt::Windows::Media::Capture::Frames::MediaFrameReference texture)
        {
            {
                std::scoped_lock lock(mutex);
                published.fetch_add(1, std::memory_order_relaxed);
                if (latestTexture)
                {
                    dropped.fetch_add(1, std::memory_order_relaxed);
                    latestTexture.Close();
                }
                latestTexture = std::move(texture);
            }
            readyCv.notify_one();
        }

        void reopen()
        {
            std::scoped_lock lock(mutex);
            closed = false;
            latestTexture = nullptr;
            published.store(0, std::memory_order_relaxed);
            dropped.store(0, std::memory_order_relaxed);
        }

        void close() noexcept
        {
            {
                std::scoped_lock lock(mutex);
                closed = true;
            }
            readyCv.notify_all();
        }

        [[nodiscard]] winrt::Windows::Media::Capture::Frames::MediaFrameReference
        waitForFrame(
            std::chrono::milliseconds timeout)
        {
            std::unique_lock lock(mutex);
            if (!readyCv.wait_for(lock, timeout, [this]
                                  { return static_cast<bool>(latestTexture) || closed; }))
            {
                return nullptr;
            }

            if (closed || !latestTexture)
            {
                return nullptr;
            }

            return std::exchange(latestTexture, nullptr);
        }

        [[nodiscard]] std::uint64_t publishedCount() const noexcept
        {
            return published.load(std::memory_order_relaxed);
        }

        [[nodiscard]] std::uint64_t droppedCount() const noexcept
        {
            return dropped.load(std::memory_order_relaxed);
        }

    private:
        winrt::Windows::Media::Capture::Frames::MediaFrameReference latestTexture{nullptr};
        std::mutex mutex;
        std::condition_variable readyCv;
        bool closed = false;

        std::atomic<std::uint64_t> published = 0;
        std::atomic<std::uint64_t> dropped = 0;
    };

}