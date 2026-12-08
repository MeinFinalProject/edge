#include "results_csv.hpp"
#include <stdexcept>

namespace FaceRuntime::App
{
    ResultsCsv::ResultsCsv(std::filesystem::path const &path)
        : file(path, std::ios::trunc)
    {
        if (!file.is_open())
        {
            throw std::runtime_error("ResultsCsv: gagal membuka " + path.string());
        }
        file << "frame,process_ms,tracklet_id,x1,y1,x2,y2,status,nrp,similarity,live_score,newly_identified\n";
    }

    void ResultsCsv::write(std::int64_t frame, double processMs, std::vector<Pipeline::FaceResult> const &results)
    {
        if (results.empty())
        {
            file << frame << ',' << processMs << ",-1,,,,,,,,,\n";
            return;
        }
        for (auto const &r : results)
        {
            file << frame << ',' << processMs << ',' << r.trackletId << ','
                 << r.box.topLeft.x << ',' << r.box.topLeft.y << ','
                 << r.box.bottomRight.x << ',' << r.box.bottomRight.y << ','
                 << Pipeline::ToString(r.status) << ',' << r.nrp << ','
                 << r.similarity << ',' << r.liveScore << ',' << (r.newlyIdentified ? 1 : 0) << '\n';
        }
    }
}
