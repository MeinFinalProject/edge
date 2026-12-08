#pragma once
// Bantuan input konsol yang dipakai semua mode.
#include <string>
#include <string_view>

namespace FaceRuntime::App
{
    // Tampilkan `prompt`, baca satu baris, buang spasi di ujung. Melempar error kalau input ditutup.
    std::string ReadLine(std::string_view prompt);

    // Pertanyaan ya/tidak. Hanya "y" atau "ya" yang dianggap ya; selain itu (termasuk Enter) = tidak.
    bool AskYesNo(std::string_view question);

    // Tanpa menunggu: true kalau ada tombol yang ditekan, dan tombolnya ditaruh di `key`.
    // Enter dilaporkan sebagai '\r'. Dipakai untuk menghentikan rekam/live tanpa memblokir loop.
    bool KeyPressed(char &key);
}
