#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>
#include "vision/pipeline.hpp"

namespace FaceRuntime::App
{
    // Log hasil per frame untuk bab pengujian (MOTA/IDF1, APCER/BPCER, FPIR/FNIR, latensi).
    // Satu baris per tracklet; frame tanpa tracklet tetap menulis satu baris (tracklet_id = -1)
    // supaya waktu proses frame itu tetap tercatat.
    class ResultsCsv
    {
    public:
        explicit ResultsCsv(std::filesystem::path const &path);

        void write(std::int64_t frame, double processMs, std::vector<Pipeline::FaceResult> const &results);

    private:
        std::ofstream file;
    };
}
