#include "store/gallery_store.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace FaceRuntime
{
    FileGalleryStore::FileGalleryStore(std::filesystem::path filePath)
        : filePath(std::move(filePath))
    {
    }

    void FileGalleryStore::load(ArcFace::Gallery &into)
    {
        std::ifstream file(filePath);
        if (!file.is_open())
        {
            return;
        }

        std::string line;
        while (std::getline(file, line))
        {
            if (line.empty())
            {
                continue;
            }

            std::istringstream iss(line);
            std::string nrp;
            if (!(iss >> nrp))
            {
                continue;
            }

            std::vector<float> embedding;
            embedding.reserve(512);

            float val = 0.0f;
            while (iss >> val)
            {
                embedding.push_back(val);
            }

            // Lewati baris jika jumlah float bukan 512 atau ada token rusak di tengah baris
            if (embedding.size() != 512 || !iss.eof())
            {
                std::cerr << "Warning: Skipping invalid line in gallery file: " << line << std::endl;
                continue;
            }

            // Sesuaikan nama fungsi insert dengan yang ada di kelas ArcFace::Gallery kamu
            // Contoh: into.add(nrp, std::move(embedding));
            into.add(nrp, std::move(embedding));
        }
    }

    void FileGalleryStore::append(std::string const &nrp,
                                  std::vector<float> const &embedding)
    {
        if (embedding.size() != 512)
        {
            throw std::invalid_argument("FileGalleryStore::append membutuhkan embedding sepanjang 512");
        }

        // Pastikan folder tujuan sudah ada sebelum membuka file
        if (filePath.has_parent_path())
        {
            std::filesystem::create_directories(filePath.parent_path());
        }

        // std::ios::app = buka mode tambah di akhir file tanpa menimpa isi lama
        std::ofstream file(filePath, std::ios::app);
        if (!file.is_open())
        {
            throw std::runtime_error("Gagal membuka file gallery untuk append: " + filePath.string());
        }

        file << nrp;
        for (float v : embedding)
        {
            file << ' ' << v;
        }
        file << '\n';
    }
}