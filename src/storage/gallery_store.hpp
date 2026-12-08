#pragma once
// Antarmuka "dari mana galeri wajah berasal". Pipeline tidak peduli asalnya:
//   EnrollmentStore  (folder data/enroll hasil mode daftar di laptop ini)
//   galeri yang diunduh dari backend dan disimpan di SQLite lokal
// Keduanya cukup mengisi ArcFace::Gallery, lalu diberikan ke FacePipeline::replaceGallery().
#include <cstddef>
#include "vision/models/arcface.hpp"

namespace FaceRuntime::Storage
{
    class GalleryStore
    {
    public:
        virtual ~GalleryStore() = default;

        // Tambahkan semua embedding yang tersimpan ke `into`. Kembalikan jumlah ORANG yang dimuat.
        virtual std::size_t load(ArcFace::Gallery &into) const = 0;
    };
}
