#include "graph.h"

#include "slam_log_reporter.h"
#include "slam_operations.h"

#include "algorithm"
#include "cmath"
#include "functional"

#ifdef ENABLE_TBB_PARALLEL
#pragma message("[SlamSolver] Slam solver will use tbb to speed up optimization.")
#include "tbb/blocked_range.h"
#include "tbb/parallel_for.h"
#include "tbb/parallel_reduce.h"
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
    // Clear graph topology.
    dense_vertices_.clear();
    sparse_vertices_.clear();
    edges_.clear();

    // Reset linear-system state.
    jacobian_residual_structure_ = JacobianResidualStructure {};
    linearized_system_ = LinearizedSystem {};
    damped_system_ = DampedSystem {};

    // Reset system dimensions.
    full_size_of_dense_vertices_ = 0;
    full_size_of_sparse_vertices_ = 0;
    full_size_of_residuals_ = 0;
}

// Invalidate the linearization and dependent systems.
template <typename Scalar>
void Graph<Scalar>::InvalidateLinearizedSystem() {
    linearized_system_.valid = false;
    damped_system_.diagonal_cache.valid = false;
    damped_system_.valid = false;
}

// Report all vertices in this graph.
template <typename Scalar>
void Graph<Scalar>::VerticesInformation(bool show_sparse_vertices_info) {
    ReportInfo("[Graph] All vertices in this graph:");
    for (const auto &vertex: dense_vertices_) {
        const auto fix_status = vertex->IsFixed() ? "fixed" : "unfixed";
        ReportInfo(" - [dense] [name] " << vertex->name() << ",\t[col id] " << vertex->ColIndex() << ", " << fix_status << ",\t[param] "
                                        << vertex->param().transpose());
    }

    if (show_sparse_vertices_info) {
        for (const auto &vertex: sparse_vertices_) {
            const auto fix_status = vertex->IsFixed() ? "fixed" : "unfixed";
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
            const auto fix_status = vertex->IsFixed() ? "fixed" : "unfixed";
            ReportInfo(" - [name] " << vertex->name() << ",\t[col id] " << vertex->ColIndex() << ", " << fix_status << ",\t[param] "
                                    << vertex->param().transpose());
        }
    }
}

// Add vertices and edges for this graph.
template <typename Scalar>
bool Graph<Scalar>::AddVertex(Vertex<Scalar> *vertex, bool is_dense_vertex) {
    RETURN_FALSE_IF(vertex == nullptr);

    InvalidateLinearizedSystem();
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
    InvalidateLinearizedSystem();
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
    // Accumulate robust edge costs.
#ifdef ENABLE_TBB_PARALLEL
    Scalar sum_cost = tbb::parallel_reduce(
        tbb::blocked_range<uint32_t>(0, edges_.size()), Scalar(0),
        [&](tbb::blocked_range<uint32_t> range, Scalar sub_sum_cost) {
            for (uint32_t i = range.begin(); i < range.end(); ++i) {
                auto &edge = edges_[i];
                edge->ComputeResidual();
                const Scalar x = options_.kLinearSystemType == LinearSystemType::kJacobianResidual ?
                                     (edge->sqrt_information() * edge->residual()).squaredNorm() :
                                     edge->CalculateSquaredResidual();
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
        const Scalar x = options_.kLinearSystemType == LinearSystemType::kJacobianResidual ? (edge->sqrt_information() * edge->residual()).squaredNorm() :
                                                                                             edge->CalculateSquaredResidual();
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

// Construct the selected linear system.
template <typename Scalar>
bool Graph<Scalar>::ConstructIncrementalFunction() {
    if (options_.kLinearSystemType == LinearSystemType::kJacobianResidual) {
        return ConstructFullSizeJacobianAndResidual();
    }
    if (options_.kLinearSystemType != LinearSystemType::kHessianBias) {
        ReportError("[Graph] Unsupported linear system type.");
        return false;
    }
    SortVertices(false);
    return ConstructFullSizeHessianAndBias();
}

// Build the clipped damping diagonal.
template <typename Scalar>
bool Graph<Scalar>::ComputeDampingDiagonal(Eigen::Ref<const TVec<Scalar>> diagonal, TVec<Scalar> &damping_diagonal) const {
    // Check damping bounds and scaling mode.
    RETURN_FALSE_IF(!diagonal.allFinite() || !std::isfinite(options_.kMinDampingDiagonal) || !std::isfinite(options_.kMaxDampingDiagonal) ||
                    options_.kMinDampingDiagonal < Scalar(0) || options_.kMaxDampingDiagonal < options_.kMinDampingDiagonal);
    RETURN_FALSE_IF(options_.kDampingScaleType != DampingScaleType::kIdentity && options_.kDampingScaleType != DampingScaleType::kJacobianColumnNorm);

    // Compute the diagonal coefficients.
    damping_diagonal.resize(diagonal.rows());
    for (int32_t i = 0; i < damping_diagonal.rows(); ++i) {
        const Scalar value = options_.kDampingScaleType == DampingScaleType::kIdentity ? Scalar(1) : diagonal(i);
        damping_diagonal(i) = std::min(options_.kMaxDampingDiagonal, std::max(options_.kMinDampingDiagonal, value));
    }
    return true;
}

// Reuse or compute the damping diagonal.
template <typename Scalar>
bool Graph<Scalar>::UpdateDampingDiagonal() {
    RETURN_FALSE_IF(!linearized_system_.valid);
    auto &cache = damped_system_.diagonal_cache;
    RETURN_TRUE_IF(cache.valid);

    cache.valid = ComputeDampingDiagonal(linearized_system_.diagonal, cache.diagonal);
    return cache.valid;
}

// Prepare the damped reduced system.
template <typename Scalar>
bool Graph<Scalar>::PrepareDampedSystem(Scalar damp_lambda) {
    // Reset and validate the damped system.
    damped_system_.valid = false;
    damped_system_.numerical_failure = false;
    if (!std::isfinite(damp_lambda) || damp_lambda < Scalar(0) || !linearized_system_.valid || (damp_lambda > Scalar(0) && !UpdateDampingDiagonal())) {
        ReportError("[Graph] Invalid damping input or linearization.");
        return false;
    }

    const auto &damping_diagonal = damped_system_.diagonal_cache.diagonal;
    RETURN_FALSE_IF(damp_lambda > Scalar(0) && damping_diagonal.rows() > 0 && !std::isfinite(damp_lambda * damping_diagonal.maxCoeff()));

    // Dampen and eliminate sparse vertices.
    bool valid = false;
    switch (options_.kLinearSystemType) {
        case LinearSystemType::kHessianBias:
            damped_system_.sparse_blocks.clear();
            damped_system_.reduced_matrix = linearized_system_.hessian;
            damped_system_.reduced_rhs = linearized_system_.bias;
            valid = MarginalizeSparseVerticesInHessianAndBias(damp_lambda, damped_system_.reduced_matrix, damped_system_.reduced_rhs);
            break;
        case LinearSystemType::kJacobianResidual:
            damped_system_.all_damped_Hmm.clear();
            damped_system_.all_damped_Hmm_inv.clear();
            damped_system_.damped_Hrm_Hmm_inv.resize(0, 0);
            valid = MarginalizeSparseVerticesInJacobianAndResidual(damp_lambda, damped_system_.reduced_matrix, damped_system_.reduced_rhs);
            damped_system_.reduced_rhs *= Scalar(-1);
            break;
        default:
            return false;
    }

    // Store the prepared system state.
    damped_system_.damp_lambda = damp_lambda;
    damped_system_.valid = valid;
    return valid;
}

// Select the sparse back-substitution matrix.
template <typename Scalar>
const TMat<Scalar> &Graph<Scalar>::SparseLinearMatrix(uint32_t index) const {
    return options_.kLinearSystemType == LinearSystemType::kHessianBias ? damped_system_.all_damped_Hmm[index] :
                                                                          damped_system_.sparse_blocks[index].working_jacobian;
}

// Compute the sparse back-substitution right-hand side.
template <typename Scalar>
bool Graph<Scalar>::ComputeSparseLinearRhs(uint32_t index, const TVec<Scalar> &dense_dx, TVec<Scalar> &rhs) const {
    // Locate the sparse block.
    RETURN_FALSE_IF(!linearized_system_.valid || !damped_system_.valid || index >= sparse_vertices_.size() || dense_dx.rows() != full_size_of_dense_vertices_ ||
                    !dense_dx.allFinite());
    const auto vertex = sparse_vertices_[index];
    const int32_t column = vertex->ColIndex();
    const int32_t dim = vertex->GetIncrementDimension();

    // Assemble the block right-hand side.
    switch (options_.kLinearSystemType) {
        case LinearSystemType::kHessianBias:
            RETURN_FALSE_IF(index >= damped_system_.all_damped_Hmm.size());
            rhs = linearized_system_.bias.segment(column, dim);
            rhs.noalias() -= linearized_system_.hessian.block(column, 0, dim, full_size_of_dense_vertices_) * dense_dx;
            break;
        case LinearSystemType::kJacobianResidual: {
            RETURN_FALSE_IF(index >= damped_system_.sparse_blocks.size());
            const auto &block = damped_system_.sparse_blocks[index];
            rhs = -block.working_rhs.rightCols(1);
            rhs.noalias() -= block.working_rhs.leftCols(full_size_of_dense_vertices_) * dense_dx;
            break;
        }
        default:
            return false;
    }
    return rhs.allFinite();
}

// Compute the full undamped bias.
template <typename Scalar>
bool Graph<Scalar>::ComputeLinearizedBias(TVec<Scalar> &bias) const {
    // Use the stored Hessian bias.
    RETURN_FALSE_IF(!linearized_system_.valid);
    if (options_.kLinearSystemType == LinearSystemType::kHessianBias) {
        bias = linearized_system_.bias;
        return true;
    }

    // Assemble dense and sparse Jacobian-system bias blocks.
    RETURN_FALSE_IF(options_.kLinearSystemType != LinearSystemType::kJacobianResidual);
    bias.setZero(full_size_of_dense_vertices_ + full_size_of_sparse_vertices_);
    bias.head(full_size_of_dense_vertices_).noalias() = -linearized_system_.jacobian.transpose() * linearized_system_.residual;
    for (uint32_t i = 0; i < linearized_system_.sparse_factors.size(); ++i) {
        const auto vertex = jacobian_residual_structure_.sparse_blocks[i].vertex;
        const int32_t dim = vertex->GetIncrementDimension();
        const auto &factor = linearized_system_.sparse_factors[i];
        bias.segment(vertex->ColIndex(), dim).noalias() = -factor.leftCols(dim).transpose() * factor.rightCols(1);
    }
    return bias.allFinite();
}

// Project the full increment through the Jacobian.
template <typename Scalar>
TVec<Scalar> Graph<Scalar>::MultiplyJacobian(const TVec<Scalar> &dx) const {
    // Project dense columns.
    TVec<Scalar> projected = linearized_system_.jacobian * dx.head(full_size_of_dense_vertices_);

    // Add sparse-column contributions.
    for (uint32_t i = 0; i < linearized_system_.sparse_factors.size(); ++i) {
        const auto &layout = jacobian_residual_structure_.sparse_blocks[i];
        const int32_t dim = layout.vertex->GetIncrementDimension();
        const TVec<Scalar> local = linearized_system_.sparse_factors[i].leftCols(dim) * dx.segment(layout.vertex->ColIndex(), dim);
        for (uint32_t row = 0; row < layout.residual_rows.size(); ++row) {
            projected(layout.residual_rows[row]) += local(row);
        }
    }
    return projected;
}

// Evaluate dx^T H dx.
template <typename Scalar>
Scalar Graph<Scalar>::ComputeLinearizedQuadraticForm(const TVec<Scalar> &dx) const {
    if (options_.kLinearSystemType == LinearSystemType::kHessianBias) {
        return dx.dot(linearized_system_.hessian * dx);
    }
    return MultiplyJacobian(dx).squaredNorm();
}

// Predict the undamped cost decrease.
template <typename Scalar>
Scalar Graph<Scalar>::ComputeLinearizedCostReduction(const TVec<Scalar> &dx) const {
    if (options_.kLinearSystemType == LinearSystemType::kHessianBias) {
        return Scalar(2) * linearized_system_.bias.dot(dx) - ComputeLinearizedQuadraticForm(dx);
    }
    const auto projected = MultiplyJacobian(dx);
    return -Scalar(2) * linearized_system_.residual.dot(projected) - projected.squaredNorm();
}

/* Specialized Template Class Declaration. */
template class Graph<float>;
template class Graph<double>;

}  // namespace slam_solver
