#include "arcface.hpp"
#include <fstream>
#include <sstream>
#include <utility>

namespace FaceRuntime::ArcFace
{
    namespace
    {
        // Matematika embedding
        // ======================================================================

        // Mengubah vektor embedding (misal 512 dimensi) menjadi Vektor Satuan (Unit Vector).
        // Analogi Fisika: Mempertahankan "arah" identitas wajah, tapi menyeragamkan panjangnya menjadi tepat 1.0.
        // Caranya dengan Teorema Pythagoras (L2 Norm): mengakarkan total kuadrat lalu membagikan setiap elemennya.
        // Tujuan:
        // - Menghilangkan bias kualitas gambar atau pencahayaan (yang membuat panjang vektor acak).
        // - Syarat mutlak sebelum fungsi Dot() dijalankan agar hasilnya menjadi murni Cosine Similarity.
        inline void L2Normalize(std::vector<float> &values)
        {
            if (values.empty())
            {
                throw std::runtime_error("L2Normalize: vektor kosong.");
            }

            // pythagoras
            double sumSquares = 0.0;
            for (float v : values)
            {
                if (!std::isfinite(v))
                {
                    throw std::runtime_error("L2Normalize: ada nilai bukan angka terhingga.");
                }
                sumSquares += static_cast<double>(v) * static_cast<double>(v);
            }
            const double norm = std::sqrt(sumSquares);
            if (norm < 1e-9)
            {
                throw std::runtime_error("L2Normalize: norma nol.");
            }
            for (float &v : values)
            {
                v = static_cast<float>(v / norm);
            }
        }

        // Menghitung kemiripan dua wajah menggunakan Dot Product (Perkalian Komponen).
        // Karena vektor 'a' dan 'b' sudah dinormalisasi (panjang = 1.0), maka rumus geometrisnya:
        // Dot = |A| * |B| * cos(θ) -> 1 * 1 * cos(θ) = cos(θ).
        // Output otomatis menjadi Cosine Similarity (rentang -1.0 sampai 1.0).
        //
        // Interpretasi Output:
        //  ~ 1.0 (Sudut 0°)   : Vektor sejajar, arah sama persis (Wajah sangat identik/orang yang sama).
        //    0.0 (Sudut 90°)  : Vektor tegak lurus (Wajah tidak memiliki kemiripan sama sekali).
        //  < 0.0 (Sudut >90°) : Vektor berlawanan (Wajah bertolak belakang secara matematis).
        inline float Dot(
            std::vector<float> const &a,
            std::vector<float> const &b)
        {
            if (a.size() != b.size())
            {
                throw std::runtime_error("Dot: panjang vektor berbeda.");
            }

            double sum = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                sum += static_cast<double>(a[i]) *
                       static_cast<double>(b[i]);
            }
            return static_cast<float>(sum);
        }
    }

    // ======================================================================
    // 3. Embedder
    // ======================================================================
    Embedder::Embedder(Gpu::GpuContext &gpu,
                       Preprocess::WarpContext &warp,
                       std::filesystem::path const &modelPath,
                       Preprocess::FrameSize source)
        : preprocessor(gpu,
                       warp,
                       source,
                       kSpec),
          model(modelPath,
                gpu.learningDevice())
    {
    }

    std::vector<float> Embedder::embed(Gpu::Nv12Frame const &frame,
                                       Preprocess::SimilarityTransform2D const &transform)
    {
        auto outputs = model.run(preprocessor.run(frame,
                                                  transform.dsttoSrc));
        if (outputs.empty())
        {
            throw std::runtime_error("ArcFace: model tidak mengeluarkan output.");
        }
        std::vector<float> embedding = std::move(outputs[0].data);
        if (embedding.size() != kEmbeddingSize)
        {
            throw std::runtime_error("ArcFace: panjang embedding " + std::to_string(embedding.size()) +
                                     ", diharapkan " + std::to_string(kEmbeddingSize) +
                                     ". Periksa file ONNX di Netron.");
        }
        L2Normalize(embedding); // setelah ini dot(a, b) = cosine similarity
        return embedding;
    }

    // ======================================================================
    // 4. Gallery
    // ======================================================================
    void Gallery::add(std::string name, std::vector<float> embedding)
    {
        if (name.find(' ') != std::string::npos)
        {
            throw std::invalid_argument("NRP tidak boleh kosong atau mengandung spasi.");
        }
        entries.push_back({std::move(name),
                           std::move(embedding)});
    }

    Match Gallery::match(std::vector<float> const &embedding) const
    {
        Match result;
        for (auto const &entry : entries)
        {
            if (entry.embedding.size() != embedding.size())
            {
                continue;
            }
            float const score = Dot(entry.embedding, embedding); // keduanya satuan -> dot = cosine
            if (score > result.similarity)
            {
                result.similarity = score;
                result.nrp = entry.nrp;
            }
        }
        return result;
    }

    void Gallery::save(std::filesystem::path const &path) const
    {
        std::ofstream out(path);
        if (!out)
        {
            throw std::runtime_error("Tidak bisa menulis galeri: " + path.string());
        }
        for (auto const &entry : entries)
        {
            out << entry.name;
            for (float v : entry.embedding)
            {
                out << ' ' << v;
            }
            out << '\n';
        }
    }

    void Gallery::load(std::filesystem::path const &path)
    {
        entries.clear();
        std::ifstream in(path);
        if (!in)
        {
            return; // belum ada galeri = kosong, bukan error
        }
        std::string line;
        while (std::getline(in, line))
        {
            std::istringstream stream(line);
            Entry entry;
            stream >> entry.name;
            float v = 0.0F;
            while (stream >> v)
            {
                entry.embedding.push_back(v);
            }
            if (!entry.name.empty() && !entry.embedding.empty())
            {
                entries.push_back(std::move(entry));
            }
        }
    }
}
