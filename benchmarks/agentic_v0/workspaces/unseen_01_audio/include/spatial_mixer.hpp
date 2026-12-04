#pragma once
#include <string>

namespace audio_engine {
class ISpatialMixer {
public:
    virtual ~ISpatialMixer() = default;
    virtual void set_listener_pose(float x, float y, float z) = 0;
    virtual int attach_emitter(const std::string& clip_id, float gain_db) = 0;
};
}  // namespace audio_engine
