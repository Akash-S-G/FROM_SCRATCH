#pragma once
#include <cstdint>
#include <vector>

namespace procgen {
struct HeightTile {
    std::uint32_t seed = 0;
    int width = 0;
    std::vector<float> heights;
};

class ITerrainPass {
public:
    virtual ~ITerrainPass() = default;
    virtual void apply(HeightTile& tile, float strength) = 0;
};
}  // namespace procgen
