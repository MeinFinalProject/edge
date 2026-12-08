#pragma once
#include <windows.h>
#include <filesystem>
#include <string>

// Diisi CMake: <folder proyek>/data. Nilai cadangan ini hanya dipakai kalau CMake tidak mengisinya.
#ifndef FACE_DEFAULT_DATA_DIR
#define FACE_DEFAULT_DATA_DIR "data"
#endif

namespace FaceRuntime::Common
{
    // Folder tempat FaceRuntime.exe berada (bukan "current directory" yang bisa berubah-ubah).
    inline std::filesystem::path ExecutableDirectory()
    {
        wchar_t buffer[MAX_PATH]{};
        const DWORD length = ::GetModuleFileNameW(nullptr, buffer, MAX_PATH);
        return std::filesystem::path(std::wstring(buffer, length)).parent_path();
    }

    // Folder data: pendaftaran wajah, rekaman, hasil. Urutan:
    //   1. variabel lingkungan FACE_DATA_DIR, kalau diisi;
    //   2. FACE_DEFAULT_DATA_DIR dari CMake = <folder proyek>/data.
    // Sengaja DI LUAR folder build: menghapus build/ tidak ikut menghapus dataset.
    inline std::filesystem::path DataDirectory()
    {
        wchar_t buffer[MAX_PATH]{};
        const DWORD length = ::GetEnvironmentVariableW(L"FACE_DATA_DIR", buffer, MAX_PATH);
        std::filesystem::path dir = (length > 0 && length < MAX_PATH)
                                        ? std::filesystem::path(std::wstring(buffer, length))
                                        : std::filesystem::path(FACE_DEFAULT_DATA_DIR);
        std::filesystem::create_directories(dir);
        return std::filesystem::absolute(dir);
    }
}
