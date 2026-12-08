#pragma once
// Kotak surat satu slot antara thread kamera (penulis) dan thread utama (pembaca).
// Aturannya "latest-wins": kalau frame baru datang sebelum frame lama diambil, frame lama dibuang.
// Pipeline selalu memproses frame paling baru, tidak pernah menumpuk antrean yang makin terlambat.
//
// Perubahan dari versi lama:
//   1. Frame yang dibuang sekarang DITUTUP (Close). Dokumentasi MediaFrameReader: frame yang tidak
//      ditutup tetap memegang buffer kamera; kalau terlalu banyak, kamera berhenti mengirim frame.
//   2. Penghitung publishedCount/droppedCount (versimu) dipertahankan, dikunci mutex yang sama.
//   3. Frame sisa saat reopen()/close() juga ditutup.
//   4. Meng-include Windows.Foundation.h (tempat Close() didefinisikan) dan pindah ke capture/.

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <utility>
// Windows.Foundation.h WAJIB: di sanalah Close() (IClosable) didefinisikan. Tanpa ini MSVC menolak
// dengan error C3779 ("fungsi yang mengembalikan auto dipakai sebelum didefinisikan").
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Media.Capture.Frames.h>

namespace FaceRuntime
{
    class FrameMailbox
    {
    public:
        using FrameRef = winrt::Windows::Media::Capture::Frames::MediaFrameReference;

        // Dipanggil thread kamera setiap ada frame baru.
        void publish(FrameRef frame)
        {
            FrameRef overwritten{nullptr};
            {
                std::scoped_lock lock(mutex);
                if (closed)
                {
                    overwritten = std::move(frame); // mailbox sudah ditutup: frame ini langsung dibuang
                }
                else
                {
                    overwritten = std::exchange(latest, std::move(frame));
                    ++published;
                    if (overwritten)
                    {
                        ++dropped; // frame lama tertimpa sebelum sempat diambil pembaca
                    }
                }
            }
            readyCv.notify_one();
            // Close() di luar lock supaya thread pembaca tidak ikut menunggu.
            CloseQuietly(overwritten);
        }

        // Dipanggil Camera::start(): buka lagi untuk sesi baru.
        void reopen()
        {
            FrameRef leftover{nullptr};
            {
                std::scoped_lock lock(mutex);
                closed = false;
                leftover = std::exchange(latest, nullptr);
                published = 0;
                dropped = 0;
            }
            CloseQuietly(leftover);
        }

        // Dipanggil Camera::stop(): bangunkan pembaca yang sedang menunggu dan buang frame tersisa.
        void close() noexcept
        {
            FrameRef leftover{nullptr};
            {
                std::scoped_lock lock(mutex);
                closed = true;
                leftover = std::exchange(latest, nullptr);
            }
            readyCv.notify_all();
            CloseQuietly(leftover);
        }

        // Tunggu frame baru paling lama `timeout`. nullptr = timeout atau mailbox ditutup.
        // Frame yang dikembalikan menjadi milik pemanggil: pemanggil WAJIB Close() setelah selesai.
        [[nodiscard]] FrameRef waitForFrame(std::chrono::milliseconds timeout)
        {
            std::unique_lock lock(mutex);
            readyCv.wait_for(lock, timeout, [this]
                             { return static_cast<bool>(latest) || closed; });
            if (closed)
            {
                return nullptr;
            }
            return std::exchange(latest, nullptr); // nullptr kalau timeout
        }

        // Jumlah frame yang dikirim kamera sejak start().
        [[nodiscard]] std::uint64_t publishedCount() const
        {
            std::scoped_lock lock(mutex);
            return published;
        }

        // Jumlah frame yang tertimpa sebelum sempat diambil (terbuang).
        [[nodiscard]] std::uint64_t droppedCount() const
        {
            std::scoped_lock lock(mutex);
            return dropped;
        }

    private:
        static void CloseQuietly(FrameRef &frame) noexcept
        {
            if (!frame)
            {
                return;
            }
            try
            {
                frame.Close();
            }
            catch (...)
            {
            }
            frame = nullptr;
        }

        FrameRef latest{nullptr};
        mutable std::mutex mutex; // mutable: fungsi hitung yang const tetap boleh mengunci
        std::condition_variable readyCv;
        bool closed = false;
        std::uint64_t published = 0; // dijaga `mutex`, jadi tidak perlu std::atomic
        std::uint64_t dropped = 0;
    };
}
