#include "graph.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

#include "algorithm"
#include "cmath"

#ifdef ENABLE_TBB_PARALLEL
#pragma message("tbb/tbb.h is included.")
#include "tbb/tbb.h"
#else  // ENABLE_TBB_PARALLEL
#pragma message("tbb/tbb.h is not included.")
#endif  // end of ENABLE_TBB_PARALLEL

namespace slam_solver {

/* Class Graph Definition. */
template <typename Scalar>
Graph<Scalar>::Graph(uint32_t reserved_vertex_num) {
    dense_vertices_.reserve(reserved_vertex_num);
    sparse_vertices_.reserve(reserved_vertex_num);
    edges_.reserve(reserved_vertex_num);

    Clear();
}

// Clear everything of this graph.
template <typename Scalar>
void Graph<Scalar>::Clear() {
    dense_vertices_.clear();
    sparse_vertices_.clear();
    edges_.clear();
    linearization_valid_ = false;
    damping_diagonal_valid_ = false;
    damped_system_.valid = false;
    jacobian_residual_structure_valid_ = false;
    jacobian_residual_system_.valid = false;
    jacobian_residual_system_.eliminated = false;
    jacobian_residual_system_ = JacobianResidualSystem {};
    jacobian_residual_vertex_layout_.clear();
    jacobian_residual_edge_layout_.clear();
    jacobian_residual_dense_rows_ = 0;

    full_size_of_dense_vertices_ = 0;
    full_size_of_sparse_vertices_ = 0;
    full_size_of_residuals_ = 0;
    linearization_diagonal_.resize(0);
    damping_diagonal_.resize(0);
    damped_system_ = DampedSystem {};
}

// Report all vertices in this graph.
template <typename Scalar>
void Graph<Scalar>::VerticesInformation(bool show_sparse_vertices_info) {
    ReportInfo("[Graph] All vertices in this graph:");
    for (const auto &vertex: dense_vertices_) {
        const std::string fix_status = vertex->IsFixed() ? "fixed" : "unfixed";
        ReportInfo(" - [dense] [name] " << vertex->name() << ",\t[col id] " << vertex->ColIndex() << ", " << fix_status << ",\t[param] "
                                        << vertex->param().transpose());
    }

    if (show_sparse_vertices_info) {
        for (const auto &vertex: sparse_vertices_) {
            const std::string fix_status = vertex->IsFixed() ? "fixed" : "unfixed";
            ReportInfo(" - [sparse] [name] " << vertex->name() << ",\t[col id] " << vertex->ColIndex() << ", " << fix_status << ",\t[param] "
                                             << vertex->param().transpose());
        }
    }
}

// Report all edges in this graph.
template <typename Scalar>
void Graph<Scalar>::EdgesInformation() {
    ReportInfo("[Graph] All edges in this graph:");
    for (const auto &edge: edges_) {
        ReportInfo(" - [name] " << edge->name() << ", [id] " << edge->GetId() << ", relative vertices:");
        for (const auto &vertex: edge->GetVertices()) {
            const std::string fix_status = vertex->IsFixed() ? "fixed" : "unfixed";
            ReportInfo(" - [name] " << vertex->name() << ",\t[col id] " << vertex->ColIndex() << ", " << fix_status << ",\t[param] "
                                    << vertex->param().transpose());
        }
    }
}

// Add vertices and edges for this graph.
template <typename Scalar>
bool Graph<Scalar>::AddVertex(Vertex<Scalar> *vertex, bool is_dense_vertex) {
    RETURN_FALSE_IF(vertex == nullptr);

    linearization_valid_ = false;
    damping_diagonal_valid_ = false;
    damped_system_.valid = false;
    jacobian_residual_structure_valid_ = false;
    jacobian_residual_system_.valid = false;
    jacobian_residual_system_.eliminated = false;
    if (is_dense_vertex) {
        dense_vertices_.emplace_back(vertex);
    } else {
        sparse_vertices_.emplace_back(vertex);
    }
    return true;
}

template <typename Scalar>
bool Graph<Scalar>::AddVertexWithCheck(Vertex<Scalar> *vertex, bool is_dense_vertex) {
    RETURN_FALSE_IF(std::find(dense_vertices_.cbegin(), dense_vertices_.cend(), vertex) != dense_vertices_.cend());
    RETURN_FALSE_IF(std::find(sparse_vertices_.cbegin(), sparse_vertices_.cend(), vertex) != sparse_vertices_.cend());
    return AddVertex(vertex, is_dense_vertex);
}

template <typename Scalar>
bool Graph<Scalar>::AddEdge(Edge<Scalar> *edge) {
    RETURN_FALSE_IF(edge == nullptr);
    linearization_valid_ = false;
    damping_diagonal_valid_ = false;
    damped_system_.valid = false;
    jacobian_residual_structure_valid_ = false;
    jacobian_residual_system_.valid = false;
    jacobian_residual_system_.eliminated = false;
    edges_.emplace_back(edge);
    return true;
}

template <typename Scalar>
bool Graph<Scalar>::AddEdgeWithCheck(Edge<Scalar> *edge) {
    RETURN_FALSE_IF(std::find(edges_.cbegin(), edges_.cend(), edge) == edges_.cend());
    return AddEdge(edge);
}

// Sort all vertices in incremental function.
template <typename Scalar>
void Graph<Scalar>::SortVertices(bool statis_size_of_residual) {
    full_size_of_dense_vertices_ = 0;
    for (auto &item: dense_vertices_) {
        item->ColIndex() = full_size_of_dense_vertices_;
        full_size_of_dense_vertices_ += item->GetIncrementDimension();
    }

    full_size_of_sparse_vertices_ = 0;
    for (auto &item: sparse_vertices_) {
        item->ColIndex() = full_size_of_sparse_vertices_ + full_size_of_dense_vertices_;
        full_size_of_sparse_vertices_ += item->GetIncrementDimension();
    }

    // Size of residual is only used for Jacobian. If only use hessian and bias, it is not necessay.
    if (statis_size_of_residual) {
        full_size_of_residuals_ = 0;
        for (auto &item: edges_) {
            full_size_of_residuals_ += item->residual().size();
        }
    }
}

// Update all vertices.
template <typename Scalar>
void Graph<Scalar>::UpdateAllVertices(const TVec<Scalar> &delta_x) {
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, dense_vertices_.size()), [&](tbb::blocked_range<uint32_t> range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            auto &vertex = dense_vertices_[i];
            CONTINUE_IF(vertex->IsFixed());

            vertex->BackupParam();
            const int32_t index = vertex->ColIndex();
            const int32_t dim = vertex->GetIncrementDimension();
            vertex->UpdateParam(delta_x.segment(index, dim));
        }
    });

    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, sparse_vertices_.size()), [&](tbb::blocked_range<uint32_t> range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            auto &vertex = sparse_vertices_[i];
            CONTINUE_IF(vertex->IsFixed());

            vertex->BackupParam();
            const int32_t index = vertex->ColIndex();
            const int32_t dim = vertex->GetIncrementDimension();
            vertex->UpdateParam(delta_x.segment(index, dim));
        }
    });
#else   // ENABLE_TBB_PARALLEL
    for (auto &vertex: dense_vertices_) {
        CONTINUE_IF(vertex->IsFixed());

        vertex->BackupParam();
        const int32_t index = vertex->ColIndex();
        const int32_t dim = vertex->GetIncrementDimension();
        vertex->UpdateParam(delta_x.segment(index, dim));
    }

    for (auto &vertex: sparse_vertices_) {
        CONTINUE_IF(vertex->IsFixed());

        vertex->BackupParam();
        const int32_t index = vertex->ColIndex();
        const int32_t dim = vertex->GetIncrementDimension();
        vertex->UpdateParam(delta_x.segment(index, dim));
    }
#endif  // end of ENABLE_TBB_PARALLEL
}

// Roll back all vertices.
template <typename Scalar>
void Graph<Scalar>::RollBackAllVertices() {
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, dense_vertices_.size()), [&](tbb::blocked_range<uint32_t> range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            auto &vertex = dense_vertices_[i];
            CONTINUE_IF(vertex->IsFixed());
            vertex->RollbackParam();
        }
    });

    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, sparse_vertices_.size()), [&](tbb::blocked_range<uint32_t> range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            auto &vertex = sparse_vertices_[i];
            CONTINUE_IF(vertex->IsFixed());
            vertex->RollbackParam();
        }
    });
#else   // ENABLE_TBB_PARALLEL
    for (auto &vertex: dense_vertices_) {
        CONTINUE_IF(vertex->IsFixed());
        vertex->RollbackParam();
    }

    for (auto &vertex: sparse_vertices_) {
        CONTINUE_IF(vertex->IsFixed());
        vertex->RollbackParam();
    }
#endif  // end of ENABLE_TBB_PARALLEL
}

// Compute residual for all edges.
template <typename Scalar>
Scalar Graph<Scalar>::ComputeResidualForAllEdges() {
#ifdef ENABLE_TBB_PARALLEL
    Scalar sum_cost = tbb::parallel_reduce(
        tbb::blocked_range<uint32_t>(0, edges_.size()), Scalar(0),
        [&](tbb::blocked_range<uint32_t> range, Scalar sub_sum_cost) {
            for (uint32_t i = range.begin(); i < range.end(); ++i) {
                auto &edge = edges_[i];
                edge->ComputeResidual();
                const Scalar x = edge->CalculateSquaredResidual();
                edge->kernel()->Compute(x);
                sub_sum_cost += edge->kernel()->y(0);
            }
            return sub_sum_cost;
        },
        std::plus<Scalar>());
#else   // ENABLE_TBB_PARALLEL
    Scalar sum_cost = 0;
    for (auto &edge: edges_) {
        edge->ComputeResidual();
        const Scalar x = edge->CalculateSquaredResidual();
        edge->kernel()->Compute(x);
        sum_cost += edge->kernel()->y(0);
    }
#endif  // end of ENABLE_TBB_PARALLEL

    // Prior information is decomposed as sqrt(S) * r, so squredNorm means r.t * S * r.
    if (options_.kUsePrior && prior_residual_.rows() > 0) {
        sum_cost += prior_residual_.squaredNorm();
    }

    return sum_cost;
}

// Compute jacobian for all vertices and edges
template <typename Scalar>
void Graph<Scalar>::ComputeJacobiansForAllEdges() {
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, edges_.size()), [&](tbb::blocked_range<uint32_t> range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            edges_[i]->ComputeJacobians();
        }
    });
#else   // ENABLE_TBB_PARALLEL
    for (auto &edge: edges_) {
        edge->ComputeJacobians();
    }
#endif  // end of ENABLE_TBB_PARALLEL
}

template <typename Scalar>
bool Graph<Scalar>::ConstructIncrementalFunction() {
    if (options_.kLinearSystemType == LinearSystemType::kJacobianResidual) {
        return ConstructFullSizeJacobianAndResidual();
    }
    if (options_.kLinearSystemType != LinearSystemType::kHessianBias) {
        ReportError("[Graph] Unsupported linear system type.");
        return false;
    }
    jacobian_residual_system_.valid = false;
    jacobian_residual_system_.eliminated = false;
    SortVertices(false);
    ConstructFullSizeHessianAndBias();
    return linearization_valid_;
}

template <typename Scalar>
bool Graph<Scalar>::UpdateDampingDiagonal() {
    if (!linearization_valid_ || linearization_type_ != options_.kLinearSystemType ||
        !std::isfinite(options_.kMinDampingDiagonal) || !std::isfinite(options_.kMaxDampingDiagonal) ||
        options_.kMinDampingDiagonal < Scalar(0) || options_.kMaxDampingDiagonal < options_.kMinDampingDiagonal) {
        return false;
    }
    if (damping_diagonal_valid_ && cached_damping_scale_type_ == options_.kDampingScaleType &&
        cached_min_damping_diagonal_ == options_.kMinDampingDiagonal && cached_max_damping_diagonal_ == options_.kMaxDampingDiagonal) {
        return true;
    }
    if (options_.kDampingScaleType != DampingScaleType::kIdentity && options_.kDampingScaleType != DampingScaleType::kJacobianColumnNorm) {
        return false;
    }
    damping_diagonal_.resize(linearization_diagonal_.rows());
    for (int32_t i = 0; i < damping_diagonal_.rows(); ++i) {
        const Scalar value = options_.kDampingScaleType == DampingScaleType::kIdentity ? Scalar(1) : linearization_diagonal_(i);
        damping_diagonal_(i) = std::min(options_.kMaxDampingDiagonal, std::max(options_.kMinDampingDiagonal, value));
    }
    cached_damping_scale_type_ = options_.kDampingScaleType;
    cached_min_damping_diagonal_ = options_.kMinDampingDiagonal;
    cached_max_damping_diagonal_ = options_.kMaxDampingDiagonal;
    damping_diagonal_valid_ = true;
    return true;
}

template <typename Scalar>
bool Graph<Scalar>::PrepareDampedSystem(Scalar lambda) {
    damped_system_.valid = false;
    jacobian_residual_system_.eliminated = false;
    if (!std::isfinite(lambda) || lambda < Scalar(0) || !UpdateDampingDiagonal()) {
        ReportError("[Graph] Invalid damping input or linearization.");
        return false;
    }
    if (damping_diagonal_.rows() > 0 && !std::isfinite(lambda * damping_diagonal_.maxCoeff())) {
        return false;
    }
    bool valid = false;
    switch (options_.kLinearSystemType) {
        case LinearSystemType::kHessianBias:
            valid = PrepareDampedHessianBiasSystem(lambda);
            break;
        case LinearSystemType::kJacobianResidual:
            valid = MarginalizeSparseVerticesInJacobianAndResidual(damped_system_.jacobian, damped_system_.residual, lambda);
            break;
        default:
            return false;
    }
    damped_system_.lambda = lambda;
    damped_system_.type = options_.kLinearSystemType;
    damped_system_.valid = valid;
    return valid;
}

/* Specialized Template Class Declaration. */
template class Graph<float>;
template class Graph<double>;

}  // namespace slam_solver
