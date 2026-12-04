#include "pipeline.hpp"

#include <stdexcept>

namespace pipeline {

void ProcessorFactory::register_stage(const std::string& key, Creator creator) {
    registry_[key] = std::move(creator);
}

std::unique_ptr<IProcessorStage> ProcessorFactory::create(const std::string& key) const {
    auto it = registry_.find(key);
    if (it == registry_.end()) {
        throw std::invalid_argument("Unknown plugin stage: " + key);
    }
    return it->second();
}

void DataPipeline::add_stage(std::unique_ptr<IProcessorStage> stage) {
    if (stage) {
        stages_.push_back(std::move(stage));
    }
}

std::string DataPipeline::run(std::string payload) const {
    for (const auto& st : stages_) {
        payload = st->process(std::move(payload));
    }
    return payload;
}

}  // namespace pipeline
