#pragma once

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace pipeline {

class IProcessorStage {
public:
    virtual ~IProcessorStage() = default;
    virtual std::string name() const = 0;
    virtual std::string process(std::string input) const = 0;
};

class ProcessorFactory {
public:
    using Creator = std::function<std::unique_ptr<IProcessorStage>()>;

    void register_stage(const std::string& key, Creator creator);
    std::unique_ptr<IProcessorStage> create(const std::string& key) const;

private:
    std::unordered_map<std::string, Creator> registry_;
};

class DataPipeline {
public:
    void add_stage(std::unique_ptr<IProcessorStage> stage);
    std::string run(std::string payload) const;

private:
    std::vector<std::unique_ptr<IProcessorStage>> stages_;
};

}  // namespace pipeline
