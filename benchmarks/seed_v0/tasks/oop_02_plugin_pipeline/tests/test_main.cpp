#include "pipeline.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <stdexcept>

namespace {

class TrimStage final : public pipeline::IProcessorStage {
public:
    std::string name() const override { return "trim"; }
    std::string process(std::string input) const override {
        while (!input.empty() && std::isspace(static_cast<unsigned char>(input.front()))) input.erase(input.begin());
        while (!input.empty() && std::isspace(static_cast<unsigned char>(input.back()))) input.pop_back();
        return input;
    }
};

class UpperStage final : public pipeline::IProcessorStage {
public:
    std::string name() const override { return "upper"; }
    std::string process(std::string input) const override {
        for (char& c : input) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return input;
    }
};

}  // namespace

int main() {
    pipeline::ProcessorFactory factory;
    factory.register_stage("trim", []() { return std::make_unique<TrimStage>(); });
    factory.register_stage("upper", []() { return std::make_unique<UpperStage>(); });

    pipeline::DataPipeline data_pipeline;
    data_pipeline.add_stage(factory.create("trim"));
    data_pipeline.add_stage(factory.create("upper"));
    assert(data_pipeline.run("  hello oop  ") == "HELLO OOP");

    bool threw = false;
    try {
        (void)factory.create("missing");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    return 0;
}
