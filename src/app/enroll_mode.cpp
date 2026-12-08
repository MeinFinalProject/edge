// MODE DAFTAR: NRP -> 5 pose (Enter tiap pose) -> ringkasan -> simpan ke data/enroll/<nrp>/.
// Berulang untuk banyak orang tanpa menutup program (model dan kamera cukup dibuka sekali).
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "app/console.hpp"
#include "app/enroll_session.hpp"
#include "app/modes.hpp"
#include "capture/camera_source.hpp"
#include "common/text.hpp"
#include "gpu/gpu_context.hpp"
#include "storage/enrollment_store.hpp"
#include "vision/pipeline.hpp"

namespace FaceRuntime::App
{
    namespace
    {
        // Batas peringatan. Hanya PERINGATAN untuk operator; tidak ada yang ditolak otomatis.
        constexpr float kMinFaceWidth = 80.0F;        // piksel; lebih kecil = orang terlalu jauh
        constexpr float kMinDetectionScore = 0.60F;   // lebih kecil = wajah kurang jelas (blur/gelap/terpotong)
        constexpr float kDuplicateSimilarity = 0.40F; // = ambang identitas pipeline: mirip orang lain sejauh ini = bahaya
        constexpr int kCaptureAttempts = 60;          // ~2 detik pada 30 fps untuk menemukan wajah setelah Enter

        float Cosine(std::vector<float> const &a, std::vector<float> const &b)
        {
            // Embedding sudah L2-normalized, jadi dot product = cosine similarity.
            return std::inner_product(a.begin(), a.end(), b.begin(), 0.0F);
        }

        // Ambil satu frame berisi wajah. std::nullopt kalau dalam ~2 detik tidak ada wajah.
        std::optional<Pipeline::EnrollCapture> CaptureFace(Capture::FrameSource &source,
                                                           Pipeline::FacePipeline &pipeline)
        {
            Capture::Frame frame;
            for (int attempt = 0; attempt < kCaptureAttempts; ++attempt)
            {
                if (!source.next(frame))
                {
                    throw std::runtime_error("kamera berhenti mengirim frame.");
                }
                if (auto capture = pipeline.captureForEnrollment(frame))
                {
                    return capture;
                }
            }
            return std::nullopt;
        } // `frame` dilepas di sini: kamera tidak ditahan selama menunggu Enter berikutnya

        // Cetak kualitas satu pengambilan dan kumpulkan peringatannya.
        std::vector<std::string> Review(Pipeline::EnrollCapture const &capture)
        {
            const float width = capture.face.box.width();
            std::cout << "    skor deteksi " << Common::Fixed(capture.face.score, 2)
                      << ", lebar wajah " << Common::Fixed(width, 0) << " px"
                      << ", wajah di frame " << capture.facesInFrame << "\n";

            std::vector<std::string> warnings;
            if (capture.facesInFrame > 1)
                warnings.push_back("ada " + std::to_string(capture.facesInFrame) +
                                   " wajah di frame; yang dipakai yang TERBESAR. Minta yang lain menjauh.");
            if (width < kMinFaceWidth)
                warnings.push_back("wajah kecil (terlalu jauh). Minta mendekat ke kamera.");
            if (capture.face.score < kMinDetectionScore)
                warnings.push_back("wajah kurang jelas (gelap, blur, atau terpotong).");
            for (auto const &warning : warnings)
            {
                std::cout << "    [!] " << warning << "\n";
            }
            return warnings;
        }

        // Ringkasan setelah 5 pose. true = aman; false = ada yang mencurigakan (operator tetap boleh simpan).
        bool Summarize(EnrollSession const &session, ArcFace::Gallery const &gallery)
        {
            bool ok = true;
            auto const &samples = session.samples();
            auto const &frontal = samples.front().embedding;

            std::cout << "\n  Kemiripan tiap pose dengan pose frontal (orang yang sama biasanya > 0.5):\n";
            for (auto const &sample : samples)
            {
                const float similarity = Cosine(sample.embedding, frontal);
                std::cout << "    " << std::left << std::setw(8) << sample.pose << std::right << " "
                          << Common::Fixed(similarity, 3);
                if (&sample != &samples.front() && similarity < 0.30F)
                {
                    std::cout << "   [!] sangat berbeda: orangnya berganti, atau wajah tertutup?";
                    ok = false;
                }
                std::cout << "\n";
            }

            // Cek "orang ini mirip orang LAIN yang sudah terdaftar?" -> salah ketik NRP atau orang yang sama
            // mendaftar dua kali. Data lama NRP ini sendiri dilewati (excludeNrp).
            ArcFace::Match worst;
            for (auto const &sample : samples)
            {
                const auto match = gallery.match(sample.embedding, session.nrp());
                if (match.similarity > worst.similarity)
                {
                    worst = match;
                }
            }
            if (worst.similarity >= kDuplicateSimilarity)
            {
                std::cout << "  [!] Mirip NRP " << worst.nrp << " (" << Common::Fixed(worst.similarity, 3)
                          << "). Salah ketik NRP, atau orang ini sudah terdaftar dengan NRP lain?\n";
                ok = false;
            }
            else if (worst.similarity > -1.0F)
            {
                std::cout << "  Paling mirip orang lain: NRP " << worst.nrp << " (" << Common::Fixed(worst.similarity, 3)
                          << ") -> aman.\n";
            }
            return ok;
        }

        // Daftarkan satu orang. true = tersimpan.
        bool EnrollPerson(std::string const &nrp,
                          Capture::FrameSource &source,
                          Pipeline::FacePipeline &pipeline,
                          Storage::EnrollmentStore &store,
                          ArcFace::Gallery &gallery)
        {
            EnrollSession session(nrp);
            while (true)
            {
                while (!session.done())
                {
                    std::cout << "\n  " << session.prompt() << "\n";
                    const std::string key = ReadLine("  Enter bila siap (b = batal orang ini): ");
                    if (key == "b")
                    {
                        std::cout << "  Dibatalkan. Tidak ada yang disimpan untuk NRP " << nrp << ".\n";
                        return false;
                    }

                    auto capture = CaptureFace(source, pipeline);
                    if (!capture)
                    {
                        std::cout << "    [!] Wajah tidak terlihat. Pastikan wajah di depan kamera, lalu ulangi.\n";
                        continue; // pose yang sama
                    }

                    if (!Review(*capture).empty() &&
                        ReadLine("    Enter = pakai saja, u = ulang pose ini: ") == "u")
                    {
                        continue;
                    }

                    Storage::EnrollSample sample;
                    sample.embedding = std::move(capture->embedding);
                    sample.detectionScore = capture->face.score;
                    sample.faceWidth = capture->face.box.width();
                    sample.facesInFrame = capture->facesInFrame;
                    sample.crop = std::move(capture->crop);
                    sample.frame = std::move(capture->frame);
                    session.accept(std::move(sample));
                    std::cout << "    OK\n";
                }

                const bool ok = Summarize(session, gallery);
                const std::string choice = ReadLine(ok ? "\n  Enter = SIMPAN, u = ulang dari awal, b = batal: "
                                                       : "\n  Ada peringatan. Enter = tetap simpan, u = ulang dari awal, b = batal: ");
                if (choice == "b")
                {
                    std::cout << "  Dibatalkan. Tidak ada yang disimpan untuk NRP " << nrp << ".\n";
                    return false;
                }
                if (choice == "u")
                {
                    session.restart();
                    continue;
                }
                break;
            }

            // Simpan. Kalau gagal (misal foto lama sedang dibuka di aplikasi lain sehingga folder tidak bisa
            // diganti), hasil 5 pose TIDAK hilang: tutup aplikasinya lalu coba lagi.
            Storage::SaveReport report;
            while (true)
            {
                try
                {
                    report = store.savePerson(nrp, session.samples(), Pipeline::kEmbeddingModelName);
                    break;
                }
                catch (std::exception const &error)
                {
                    std::cout << "  [!] Gagal menyimpan: " << error.what() << "\n";
                    if (ReadLine("  Enter = coba simpan lagi, b = batal: ") == "b")
                    {
                        return false;
                    }
                }
            }
            for (auto const &warning : report.warnings)
            {
                std::cout << "  [!] " << warning << "\n";
            }
            for (auto const &sample : session.samples())
            {
                gallery.add(nrp, sample.embedding); // supaya orang berikutnya dicek terhadap orang ini juga
            }
            std::cout << "  Tersimpan di " << report.folder.string() << "\n";
            return true;
        }
    }

    void RunEnroll()
    {
        Storage::EnrollmentStore store(EnrollDirectory());
        ArcFace::Gallery gallery; // dipakai hanya untuk cek kemiripan dengan orang lain
        std::cout << "Terdaftar sebelumnya: " << store.load(gallery) << " orang.\n"
                  << "Memuat model dan membuka kamera...\n";

        Gpu::GpuContext gpu;
        Capture::CameraSource camera(gpu, CameraConfig{}); // 1280x720 @30, sama dengan saat rekam dan live
        Pipeline::FacePipeline pipeline(gpu, camera.size(), ModelDirectory());

        std::cout << "\nSiap. Posisi kamera dan pencahayaan sebaiknya sama dengan saat pengujian.\n";
        int saved = 0;
        while (true)
        {
            const std::string nrp = ReadLine("\nNRP (kosong = selesai): ");
            if (nrp.empty())
            {
                break;
            }
            if (!Storage::EnrollmentStore::IsValidNrp(nrp))
            {
                std::cout << "  NRP hanya boleh huruf dan angka, tanpa spasi, maksimal 32 karakter.\n";
                continue;
            }
            if (store.exists(nrp) && !AskYesNo("  NRP " + nrp + " sudah terdaftar. Daftar ulang (data lama diganti)?"))
            {
                continue;
            }
            if (EnrollPerson(nrp, camera, pipeline, store, gallery))
            {
                ++saved;
            }
        }
        std::cout << "Sesi selesai: " << saved << " orang disimpan. Total terdaftar: " << store.list().size()
                  << " orang.\n";
    }

    void RunGalleryList()
    {
        Storage::EnrollmentStore store(EnrollDirectory());
        const auto people = store.list();
        std::cout << "Folder: " << store.root().string() << "\n";
        for (auto const &person : people)
        {
            std::cout << "  " << std::left << std::setw(16) << person.nrp << std::right << person.embeddings
                      << " pose" << (person.embeddings < kPoses.size() ? "   [!] kurang dari 5" : "") << "\n";
        }
        std::cout << people.size() << " orang terdaftar.\n";
    }
}
