#include "ember/graph/graph.hpp"

#include "ember/ops/activation.hpp"
#include "ember/ops/elementwise.hpp"
#include "ember/ops/matmul.hpp"
#include "ember/ops/normalization.hpp"
#include "ember/ops/reduction.hpp"
#include "ember/ops/softmax.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ember::graph {

void Graph::require_node(const NodeId id) const {
    if (id >= nodes_.size()) {
        throw std::out_of_range("graph input node does not exist");
    }
}

NodeId Graph::append(Node node) {
    const NodeId id = nodes_.size();
    nodes_.push_back(std::move(node));
    return id;
}

NodeId Graph::input(std::string name, Shape expected_shape) {
    if (name.empty()) {
        throw std::invalid_argument("graph input name must not be empty");
    }
    if (!input_names_.insert(name).second) {
        throw std::invalid_argument("graph input names must be unique");
    }
    Node node;
    node.operation = Operation::Input;
    node.name = std::move(name);
    node.expected_shape = std::move(expected_shape);
    return append(std::move(node));
}

NodeId Graph::constant(Tensor value) {
    Node node;
    node.operation = Operation::Constant;
    node.constant_value.emplace(std::move(value));
    return append(std::move(node));
}

NodeId Graph::add(const NodeId left, const NodeId right) {
    require_node(left);
    require_node(right);
    Node node;
    node.operation = Operation::Add;
    node.inputs = {left, right};
    return append(std::move(node));
}

NodeId Graph::matmul(const NodeId left, const NodeId right) {
    require_node(left);
    require_node(right);
    Node node;
    node.operation = Operation::Matmul;
    node.inputs = {left, right};
    return append(std::move(node));
}

NodeId Graph::reduce_sum(const NodeId input_id) {
    require_node(input_id);
    Node node;
    node.operation = Operation::ReduceSum;
    node.inputs = {input_id};
    return append(std::move(node));
}

NodeId Graph::softmax(const NodeId input_id) {
    require_node(input_id);
    Node node;
    node.operation = Operation::Softmax;
    node.inputs = {input_id};
    return append(std::move(node));
}

NodeId Graph::relu(const NodeId input_id) {
    require_node(input_id);
    Node node;
    node.operation = Operation::Relu;
    node.inputs = {input_id};
    return append(std::move(node));
}

NodeId Graph::silu(const NodeId input_id) {
    require_node(input_id);
    Node node;
    node.operation = Operation::Silu;
    node.inputs = {input_id};
    return append(std::move(node));
}

NodeId Graph::gelu(const NodeId input_id) {
    require_node(input_id);
    Node node;
    node.operation = Operation::Gelu;
    node.inputs = {input_id};
    return append(std::move(node));
}

NodeId Graph::rms_norm(const NodeId input_id, const float epsilon) {
    require_node(input_id);
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and greater than zero");
    }
    Node node;
    node.operation = Operation::RmsNorm;
    node.inputs = {input_id};
    node.epsilon = epsilon;
    return append(std::move(node));
}

NodeId Graph::rms_norm(const NodeId input_id, const NodeId weight, const float epsilon) {
    require_node(input_id);
    require_node(weight);
    if (!std::isfinite(epsilon) || epsilon <= 0.0F) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and greater than zero");
    }
    Node node;
    node.operation = Operation::RmsNormWeighted;
    node.inputs = {input_id, weight};
    node.epsilon = epsilon;
    return append(std::move(node));
}

void Graph::set_outputs(std::vector<NodeId> outputs) {
    if (outputs.empty()) {
        throw std::invalid_argument("graph must have at least one output");
    }
    for (const NodeId id : outputs) {
        require_node(id);
    }
    outputs_ = std::move(outputs);
}

const std::vector<Node>& Graph::nodes() const noexcept {
    return nodes_;
}

const std::vector<NodeId>& Graph::outputs() const noexcept {
    return outputs_;
}

std::vector<Tensor> Executor::run(const Graph& graph, const InputMap& inputs) const {
    if (graph.outputs().empty()) {
        throw std::logic_error("cannot execute a graph without outputs");
    }

    std::vector<Tensor> values;
    values.reserve(graph.nodes().size());
    std::unordered_set<std::string> consumed_inputs;

    for (const Node& node : graph.nodes()) {
        switch (node.operation) {
        case Operation::Input: {
            const auto found = inputs.find(node.name);
            if (found == inputs.end()) {
                throw std::invalid_argument("missing graph input: " + node.name);
            }
            if (found->second.shape() != node.expected_shape) {
                throw std::invalid_argument("graph input shape mismatch: " + node.name);
            }
            consumed_inputs.insert(node.name);
            values.push_back(found->second);
            break;
        }
        case Operation::Constant:
            if (!node.constant_value.has_value()) {
                throw std::logic_error("constant graph node has no value");
            }
            values.push_back(*node.constant_value);
            break;
        case Operation::Add:
            values.push_back(ops::add(values.at(node.inputs.at(0)), values.at(node.inputs.at(1))));
            break;
        case Operation::Matmul:
            values.push_back(ops::matmul(values.at(node.inputs.at(0)), values.at(node.inputs.at(1))));
            break;
        case Operation::ReduceSum: {
            const float total = ops::reduce_sum(values.at(node.inputs.at(0)));
            values.emplace_back(Shape{}, std::vector<float>{total});
            break;
        }
        case Operation::Softmax:
            values.push_back(ops::softmax(values.at(node.inputs.at(0))));
            break;
        case Operation::Relu:
            values.push_back(ops::relu(values.at(node.inputs.at(0))));
            break;
        case Operation::Silu:
            values.push_back(ops::silu(values.at(node.inputs.at(0))));
            break;
        case Operation::Gelu:
            values.push_back(ops::gelu(values.at(node.inputs.at(0))));
            break;
        case Operation::RmsNorm:
            values.push_back(ops::rms_norm(values.at(node.inputs.at(0)), node.epsilon));
            break;
        case Operation::RmsNormWeighted:
            values.push_back(ops::rms_norm(
                values.at(node.inputs.at(0)), values.at(node.inputs.at(1)), node.epsilon));
            break;
        }
    }

    for (const auto& [name, value] : inputs) {
        (void)value;
        if (!consumed_inputs.contains(name)) {
            throw std::invalid_argument("unexpected graph input: " + name);
        }
    }

    std::vector<Tensor> outputs;
    outputs.reserve(graph.outputs().size());
    for (const NodeId id : graph.outputs()) {
        outputs.push_back(values.at(id));
    }
    return outputs;
}

}  // namespace ember::graph
