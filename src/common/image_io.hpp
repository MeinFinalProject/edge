#pragma once
// Simpan ImageRgb8 ke PNG/JPEG memakai WIC (Windows Imaging Component, bawaan Windows, tanpa library luar).
// Syarat: COM sudah diinisialisasi di thread pemanggil (main memanggil winrt::init_apartment).
#include <cstdint>
#include <filesystem>
#include <vector>
#include "common/image.hpp"

namespace FaceRuntime::Common
{
    // PNG = lossless. Dipakai untuk crop 112x112 hasil daftar (data acuan, jangan sampai rusak kompresi).
    void SavePng(std::filesystem::path const &path,
                 ImageRgb8 const &image);

    // JPEG ke file. quality 0..1 (0.92 = nyaris tak terlihat bedanya, ukuran jauh lebih kecil dari PNG).
    void SaveJpeg(std::filesystem::path const &path,
                  ImageRgb8 const &image,
                  float quality = 0.92F);

    // JPEG ke memori (byte). Dipakai untuk bukti foto ikut dikirim ke backend.
    [[nodiscard]] std::vector<std::uint8_t> EncodeJpeg(ImageRgb8 const &image,
                                                       float quality = 0.92F);
}
