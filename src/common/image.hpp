#pragma once
// Gambar RGB 8-bit di memori CPU. Dipakai untuk foto pose saat daftar dan bukti foto presensi.
// Sengaja polos (tanpa library gambar) supaya bisa dipakai di mana saja: vision/ mengisinya,
// common/image_io menyimpannya ke PNG/JPEG.
#include <cstdint>
#include <vector>

namespace FaceRuntime::Common
{
    struct ImageRgb8
    {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        // Baris demi baris dari atas, tiap piksel 3 byte berurutan R, G, B. Ukuran = width * height * 3.
        std::vector<std::uint8_t> pixels;

        [[nodiscard]] bool empty() const
        {
            return width == 0 ||
                   height == 0 ||
                   pixels.size() != static_cast<std::size_t>(width) *
                                        height *
                                        3;
        }
    };
}
