#pragma once

#include "../models/arcface.hpp"

namespace FaceRuntime
{
    class GalleryStore
    {
    public:
        virtual ~GalleryStore() = default;

        // baca semua entri ke Gallery
        virtual void load(ArcFace::Gallery &into) = 0;

        // simpan satu embedding
        virtual void append(std::string const &nrp,
                            std::vector<float> const &embedding) = 0;
    };

    class FileGalleryStore : public GalleryStore
    {
    public:
        explicit FileGalleryStore(std::filesystem::path filePath);

        void load(ArcFace::Gallery &into) override;
        void append(std::string const &nrp,
                    std::vector<float> const &embedding) override;

    private:
        std::filesystem::path filePath;
    }
}