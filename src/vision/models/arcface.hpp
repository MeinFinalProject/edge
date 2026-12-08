#pragma once
// SEMUA yang dibutuhkan pengenalan wajah (ArcFace) ada di file ini dan arcface.cpp:
//   1. kSpec, kTemplate, kEmbeddingSize   resep tensor input (crop 112x112), template landmark, panjang vektor
//   2. L2Normalize, Dot                   matematika embedding (dot dua vektor satuan = cosine similarity)
//   3. Embedder                           crop wajah -> [WinML] -> vektor 512 angka yang sudah dinormalisasi
//   4. Gallery                            daftar orang dikenal (NRP + embedding) dan pencocokan
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "common/image.hpp"
#include "common/types.hpp"
#include "gpu/gpu_context.hpp"
#include "gpu/nv12_bridge.hpp"
#include "vision/models/onnx_model.hpp"
#include "vision/preprocess/similarity_transform.hpp"
#include "vision/preprocess/warp.hpp"

namespace FaceRuntime::ArcFace
{
    // Spesifikasi
    // ======================================================================
    // nilai = (rgb - 127,5) / 127,5. Piksel di luar frame = replikasi tepi.
    inline constexpr Preprocess::TensorSpec kSpec{
        "arcface",
        112,
        112,
        1.0F / 127.5F,
        -1.0F,
        Preprocess::OobMode::Clamp};

    inline constexpr std::size_t kEmbeddingSize = 512; // output w600k_r50: [N, 512]

    inline constexpr std::array<Common::Point2f, 5> kTemplate{
        {{38.2946F, 51.6963F},
         {73.5318F, 51.5014F},
         {56.0252F, 71.7366F},
         {41.5493F, 92.3655F},
         {70.7299F, 92.2041F}}};

    // EMbed: Proses memetakan data kompleks mentah (gambar, teks, audio) menjadi bentuk koordinat
    class Embedder
    {
    public:
        Embedder(Gpu::GpuContext &gpu,
                 Preprocess::WarpContext &warp,
                 std::filesystem::path const &modelPath,
                 Preprocess::FrameSize source);

        // Crop 112x112 memakai `transform` (landmark -> kTemplate), jalankan ArcFace, lalu kembalikan
        // vektor 512 angka yang SUDAH L2-normalized.
        [[nodiscard]] std::vector<float> embed(Gpu::Nv12Frame const &frame,
                                               Preprocess::SimilarityTransform2D const &transform);

        // Crop 112x112 yang TERAKHIR dipakai embed(), sebagai gambar RGB (foto pose / bukti foto).
        [[nodiscard]] Common::ImageRgb8 inputImage(Gpu::GpuContext &gpu) const;

    private:
        Preprocess::WarpPreprocessor preprocessor;
        Inference::OnnxModel model;
    };

    // Gallery: daftar orang dikenal (NRP + embedding) dan pencocokan
    struct Match
    {
        std::string nrp = "Unknown";
        float similarity = -1.0F; // cosine terbaik; -1 kalau galeri kosong
    };

    // Daftar orang dikenal: NRP + embedding (SUDAH L2-normalized). Satu orang punya beberapa entri
    // (satu per pose). Tidak ada threshold di sini: threshold ada di Pipeline::Config (vision/pipeline.hpp).
    // Membaca dan menyimpan galeri adalah tugas storage/, bukan kelas ini.
    class Gallery
    {
    public:
        void add(
            std::string nrp,
            std::vector<float> embedding);
        // Pemenang tertinggi di seluruh galeri. `excludeNrp` (opsional) dilewati: dipakai mode daftar
        // untuk mengecek "mirip orang LAIN" tanpa tertukar dengan data lama orang yang sama.
        [[nodiscard]] Match match(
            std::vector<float> const &embedding,
            std::string_view excludeNrp = {}) const;
        [[nodiscard]] std::size_t size() const
        {
            return entries.size();
        }

    private:
        struct Entry
        {
            std::string nrp;
            std::vector<float> embedding;
        };
        std::vector<Entry> entries;
    };
}