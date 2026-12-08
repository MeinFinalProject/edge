#pragma once
#include <memory>
#include <vector>
#include "common/types.hpp"

namespace FaceRuntime::Tracking
{
    struct ByteTrackerConfig
    {
        float highThreshold = 0.5F;     // deteksi >= ini = high score(asosiasi tahap 1)
        float lowThreshold = 0.1F;      // deteksi di (low, high) = low score(asosiasi tahap 2)
        float newTrackThreshold = 0.6F; // minimal skor untuk membuat track baru
        // Tiga ambang di bawah adalah BIAYA maksimum, dengan biaya = 1 - IoU (lihat byte_tracker.cpp),
        // jadi 0.8 berarti IoU minimal 0.2.
        float matchThreshold = 0.8F;            // tahap 1 (deteksi skor tinggi): IoU minimal 0.2
        float lowMatchThreshold = 0.5F;         // tahap 2 (deteksi skor rendah): IoU minimal 0.5
        float unconfirmedMatchThreshold = 0.7F; // tracklet yang belum dikonfirmasi: IoU minimal 0.3
        int maxFrameAge = 30;                   // jumlah frame tanpa deteksi sebelum track dihapus
    };

    struct Tracklet
    {
        int id = 0;
        Common::BoxXyxy box; // posisi setelah dihaluskan Kalman (piksel frame kamera)
        float score = 0.0F;
        int detectionIndex = -1; // index di vector deteksi frame ini (untuk ambil landmark)
    };

    struct TrackerResult
    {
        std::vector<Tracklet> tracklets; // Track yang masih hidup (Tracked) di frame ini
        std::vector<int> removedIds;     // id tracklet yang berakhir karena terlalu lama tanpa deteksi
    };

    class ByteTracker
    {
    public:
        explicit ByteTracker(ByteTrackerConfig config = {});
        ~ByteTracker();
        ByteTracker(ByteTracker const &) = delete;
        ByteTracker &operator=(ByteTracker const &) = delete;

        // Panggil sekali per frame untuk tracking.
        [[nodiscard]] TrackerResult update(
            std::vector<Common::FaceDetection> const &detections);
        void reset(); // hapus semua track, mulai dari awal

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };
}
