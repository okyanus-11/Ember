#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ember::graph {

using NodeId = std::size_t;
using InputMap = std::unordered_map<std::string, Tensor>;

enum class Operation {
    Input,
    Constant,
    Add,
    Matmul,
    ReduceSum,
    Softmax,
    Relu,
    Silu,
    Gelu,
    RmsNorm,
    RmsNormWeighted,
};

/// Immutable-to-callers description of one node in a topologically ordered graph.
struct Node final {
    Operation operation{Operation::Input};
    std::vector<NodeId> inputs;
    std::string name;
    Shape expected_shape;
    std::optional<Tensor> constant_value;
    float epsilon{0.0F};
};

/// Builds a directed acyclic graph. Nodes may only reference nodes already added.
class Graph final {
public:
    [[nodiscard]] NodeId input(std::string name, Shape expected_shape);
    [[nodiscard]] NodeId constant(Tensor value);

    [[nodiscard]] NodeId add(NodeId left, NodeId right);
    [[nodiscard]] NodeId matmul(NodeId left, NodeId right);
    [[nodiscard]] NodeId reduce_sum(NodeId input);
    [[nodiscard]] NodeId softmax(NodeId input);
    [[nodiscard]] NodeId relu(NodeId input);
    [[nodiscard]] NodeId silu(NodeId input);
    [[nodiscard]] NodeId gelu(NodeId input);
    [[nodiscard]] NodeId rms_norm(NodeId input, float epsilon);
    [[nodiscard]] NodeId rms_norm(NodeId input, NodeId weight, float epsilon);

    void set_outputs(std::vector<NodeId> outputs);

    [[nodiscard]] const std::vector<Node>& nodes() const noexcept;
    [[nodiscard]] const std::vector<NodeId>& outputs() const noexcept;

private:
    void require_node(NodeId id) const;
    [[nodiscard]] NodeId append(Node node);

    std::vector<Node> nodes_;
    std::vector<NodeId> outputs_;
    std::unordered_set<std::string> input_names_;
};

/// Executes graphs using Ember's own CPU tensor operators.
class Executor final {
public:
    [[nodiscard]] std::vector<Tensor> run(const Graph& graph, const InputMap& inputs) const;
};

}  // namespace ember::graph
