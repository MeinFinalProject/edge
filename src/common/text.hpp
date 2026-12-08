#pragma once
// Bantuan teks kecil yang dipakai banyak modul (app/, storage/, nanti sync/).
#include <cctype>
#include <cstdio>
#include <ctime>
#include <string>
#include <string_view>

namespace FaceRuntime::Common
{
    // Waktu lokal saat ini sebagai teks, format strftime. Contoh: NowLocalText("%Y-%m-%d %H:%M:%S").
    inline std::string NowLocalText(char const *format)
    {
        const std::time_t now = std::time(nullptr);
        std::tm local{};
#ifdef _WIN32
        localtime_s(&local, &now); // versi aman thread milik MSVC
#else
        localtime_r(&now, &local);
#endif
        char buffer[64]{};
        const std::size_t length = std::strftime(buffer, sizeof(buffer), format, &local);
        return std::string(buffer, length);
    }

    // Cap waktu untuk nama file: 20261209-083015 (urut abjad = urut waktu, tanpa titik dua).
    inline std::string FileStamp()
    {
        return NowLocalText("%Y%m%d-%H%M%S");
    }

    // Cap waktu ISO 8601 dengan zona waktu lokal: 2026-12-09T08:30:15+0700 (untuk isi JSON).
    inline std::string IsoLocalTime()
    {
        return NowLocalText("%Y-%m-%dT%H:%M:%S%z");
    }

    // Escape teks supaya aman ditaruh di dalam tanda kutip JSON.
    inline std::string JsonEscape(std::string_view text)
    {
        std::string out;
        out.reserve(text.size() + 2);
        for (const char ch : text)
        {
            switch (ch)
            {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (static_cast<unsigned char>(ch) < 0x20)
                {
                    char code[8]{};
                    std::snprintf(code, sizeof(code), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(ch)));
                    out += code;
                }
                else
                {
                    out += ch; // UTF-8 dibiarkan apa adanya (valid di JSON)
                }
            }
        }
        return out;
    }

    // Ubah teks bebas (nama skenario, NRP) jadi aman untuk nama file/folder:
    // huruf, angka, '_' dan '-' dipertahankan, selain itu jadi '-'. Kosong -> "tanpa-nama".
    inline std::string SafeName(std::string_view text)
    {
        std::string out;
        for (const char ch : text)
        {
            const auto c = static_cast<unsigned char>(ch);
            out += (std::isalnum(c) || ch == '_' || ch == '-') ? ch : '-';
        }
        return out.empty() ? std::string("tanpa-nama") : out;
    }

    // Angka desimal dengan jumlah digit tetap, misal Fixed(0.4567, 2) = "0.46".
    // Dipakai alih-alih std::fixed/std::setprecision supaya format std::cout untuk baris lain tidak berubah.
    inline std::string Fixed(double value, int decimals)
    {
        char text[64]{};
        std::snprintf(text, sizeof(text), "%.*f", decimals, value);
        return text;
    }

    // Buang spasi di awal dan akhir.
    inline std::string Trim(std::string_view text)
    {
        std::size_t begin = 0;
        std::size_t end = text.size();
        while (begin < end && std::isspace(static_cast<unsigned char>(text[begin])))
            ++begin;
        while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])))
            --end;
        return std::string(text.substr(begin, end - begin));
    }
}
