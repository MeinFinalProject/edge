#pragma once
// Frame dan FrameSource: pemisah antara "dari mana frame datang" dan "apa yang dilakukan pada frame".
// Pipeline hanya mengenal Frame; ia tidak tahu frame itu dari kamera (live) atau dari file (replay).

#include <functional>
#include "gpu/gpu_context.hpp"
#include "gpu/nv12_bridge.hpp"
#include "vision/preprocess/warp.hpp" // Preprocess::FrameSize

namespace FaceRuntime::Capture
{
    // Satu frame NV12 yang sudah ada di GPU dan siap dibaca pipeline.
    // Pengganti FrameLease: hidup selama objek ini hidup. Saat dihancurkan: tunggu GPU selesai
    // membacanya, lalu panggil `release` supaya sumbernya boleh memakai ulang frame itu
    // (kamera: Close() tiket frame; file: tidak melakukan apa-apa).
    class Frame
    {
    public:
        Frame() = default;
        Frame(Gpu::GpuContext &gpu,
              Gpu::Nv12Frame nv12,
              std::function<void()> release);
        ~Frame();

        // Hanya bisa dipindah, tidak bisa disalin: satu frame hanya punya satu pemilik.
        Frame(Frame &&other) noexcept;
        Frame &operator=(Frame &&other) noexcept;
        Frame(Frame const &) = delete;
        Frame &operator=(Frame const &) = delete;

        [[nodiscard]] Gpu::Nv12Frame const &nv12() const { return frame; }
        [[nodiscard]] bool empty() const { return gpu == nullptr; }

    private:
        void releaseNow() noexcept;

        Gpu::GpuContext *gpu = nullptr; // nullptr = Frame kosong (tidak ada yang perlu dilepas)
        Gpu::Nv12Frame frame{};
        std::function<void()> release;
    };

    // Penyedia frame: kamera (CameraSource) atau file rekaman (RawVideoSource).
    class FrameSource
    {
    public:
        virtual ~FrameSource() = default;

        // Isi `out` dengan frame berikutnya. false = sumber habis, atau kamera tidak mengirim frame.
        virtual bool next(Frame &out) = 0;

        [[nodiscard]] virtual Preprocess::FrameSize size() const = 0;
    };
}
