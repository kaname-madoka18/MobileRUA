// Persistent headless sensor client. Official ORB-SLAM3 owns all SLAM computation.
#include "System.h"
#include <opencv2/core.hpp>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
bool read_exact(void* buffer, size_t size) {
    auto p = static_cast<char*>(buffer);
    while (size) {
        auto n = ::read(STDIN_FILENO, p, size);
        if (n == 0) return false;
        if (n < 0) { if (errno == EINTR) continue; throw std::runtime_error("stdin read failed"); }
        p += n; size -= n;
    }
    return true;
}
void reply(int fd, const std::string& json) {
    std::string body = json + "\n";
    const char* p = body.data(); size_t left = body.size();
    while (left) {
        auto n = ::write(fd, p, left);
        if (n < 0) { if (errno == EINTR) continue; throw std::runtime_error("reply write failed"); }
        p += n; left -= n;
    }
}
std::string trajectory(ORB_SLAM3::System& slam, const std::string& path) {
    std::vector<bool> placeholders;
    unsigned long origin = std::numeric_limits<unsigned long>::max(), map = 0;
    slam.SaveTrajectoryTUM(path, &placeholders, &origin, &map);
    std::ifstream input(path);
    std::ostringstream json; json << std::setprecision(15) << "{\"trajectory\":[";
    bool first = true;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream row(line); double values[8];
        for (double& value : values) if (!(row >> value)) throw std::runtime_error("Invalid official TUM row");
        if (!first) json << ',';
        first = false; json << '[';
        for (int i = 0; i < 8; ++i) { if (i) json << ','; json << values[i]; }
        json << ']';
    }
    json << "],\"pose_placeholders\":[";
    for (size_t i = 0; i < placeholders.size(); ++i) {
        if (i) json << ',';
        json << (placeholders[i] ? "true" : "false");
    }
    json << "],\"map_generation\":" << slam.GetTrackingMapGeneration()
         << ",\"map_id\":" << map << ",\"origin_keyframe_id\":";
    if (origin == std::numeric_limits<unsigned long>::max()) json << "null";
    else json << origin;
    json << ",\"pose_convention\":\"T_slam_from_camera; active-map official TUM first-keyframe origin\"}";
    return json.str();
}
std::string json_error(const std::string& error) {
    std::ostringstream text; text << "{\"error\":\"";
    for (char c : error) {
        if (c == '"' || c == '\\') text << '\\' << c;
        else if (c == '\n') text << "\\n";
        else if (static_cast<unsigned char>(c) >= 32) text << c;
    }
    return text.str() + "\"}";
}
}

int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: orbslam3_rgbd vocabulary settings reply_fd\n"; return 2; }
    int fd = std::stoi(argv[3]);
    try {
        cv::setNumThreads(1);
        ORB_SLAM3::System slam(argv[1], argv[2], ORB_SLAM3::System::RGBD, false);
        const std::string export_path = std::string(argv[2]) + ".trajectory." + std::to_string(getpid()) + ".tum";
        reply(fd, "{\"ready\":true,\"protocol\":\"orbslam3_rgbd_pipe_v3\"}");
        unsigned long last_map = slam.GetCurrentMapId();
        unsigned long last_generation = slam.GetTrackingMapGeneration();
        int last_change_index = slam.GetCurrentMapChangeIndex();
        bool have_tracking = false;
        int previous_state = -1;
        char command[4];
        while (read_exact(command, sizeof(command))) {
            if (std::memcmp(command, "RSET", 4) == 0) {
                // Diagnostic SLAM-session reset only: no simulator/task access.
                // Generation changes when the next TrackRGBD executes it.
                slam.ResetActiveMap();
                reply(fd, "{\"reset_requested\":true}");
                continue;
            }
            if (std::memcmp(command, "TRAJ", 4) == 0) {
                reply(fd, trajectory(slam, export_path));
                continue;
            }
            if (std::memcmp(command, "QUIT", 4) == 0) {
                slam.Shutdown();
                reply(fd, trajectory(slam, export_path));
                return 0;
            }
            if (std::memcmp(command, "RGBD", 4) != 0) throw std::runtime_error("Unknown command magic");
            uint32_t width, height; double timestamp;
            if (!read_exact(&width, 4) || !read_exact(&height, 4) || !read_exact(&timestamp, 8))
                throw std::runtime_error("Incomplete RGB-D header");
            if (!width || !height || width > 4096 || height > 4096) throw std::runtime_error("Invalid RGB-D dimensions");
            cv::Mat rgb(height, width, CV_8UC3), depth(height, width, CV_32FC1);
            if (!read_exact(rgb.data, rgb.total()*rgb.elemSize()) || !read_exact(depth.data, depth.total()*depth.elemSize()))
                throw std::runtime_error("Incomplete RGB-D payload");
            auto start = std::chrono::steady_clock::now();
            auto pose = slam.TrackRGBD(rgb, depth, timestamp);
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            int state = slam.GetTrackingState();
            unsigned long map = slam.GetCurrentMapId();
            unsigned long generation = slam.GetTrackingMapGeneration();
            int change_index = slam.GetCurrentMapChangeIndex();
            bool reset = map != last_map || generation != last_generation;
            bool changed = slam.MapChanged() || reset || (have_tracking && change_index != last_change_index);
            bool ok = state == 2 && pose.matrix().allFinite();
            std::ostringstream json; json << std::setprecision(15)
                << "{\"tracking_state\":" << state << ",\"tracking_ok\":" << (ok ? "true" : "false")
                << ",\"map_changed\":" << (changed ? "true" : "false")
                << ",\"map_reset\":" << (reset ? "true" : "false") << ",\"map_id\":" << map
                << ",\"map_generation\":" << generation
                << ",\"map_change_index\":" << change_index
                << ",\"keyframes\":" << slam.GetCurrentMapKeyFrames()
                << ",\"tracking_seconds\":" << seconds << ",\"timestamp\":" << timestamp
                << ",\"T_camera_from_slam\":";
            if (!ok) json << "null";
            else {
                auto matrix = pose.matrix(); json << '[';
                for (int r=0; r<4; ++r) { if (r) json << ','; json << '[';
                    for (int c=0; c<4; ++c) { if (c) json << ','; json << matrix(r,c); }
                    json << ']'; }
                json << ']';
            }
            json << '}'; reply(fd, json.str());
            have_tracking = have_tracking || ok; last_map = map; last_generation = generation;
            last_change_index = change_index; previous_state = state;
        }
        slam.Shutdown();
    } catch (const std::exception& error) {
        std::cerr << "native pipe error: " << error.what() << '\n';
        reply(fd, json_error(error.what())); return 1;
    }
    return 0;
}
