#include "graph.h"

#include "slam_log_reporter.h"

#include "algorithm"
#include "atomic"
#include "cmath"
#include "unordered_map"

#ifdef ENABLE_TBB_PARALLEL
#include "tbb/tbb.h"
#endif

namespace slam_solver {

template <typename Scalar>
bool Graph<Scalar>::JacobianResidualStructureMatches() const {
    if (!jacobian_residual_structure_valid_ || jacobian_residual_vertex_layout_.size() != dense_vertices_.size() + sparse_vertices_.size() ||
        jacobian_residual_edge_layout_.size() != edges_.size()) {
        return false;
    }
    uint32_t index = 0;
    for (const auto &vertices: {&dense_vertices_, &sparse_vertices_}) {
        for (const auto vertex: *vertices) {
            const auto &layout = jacobian_residual_vertex_layout_[index++];
            if (vertex != layout.vertex || vertex == nullptr || vertex->IsFixed() != layout.fixed || vertex->GetIncrementDimension() != layout.dimension ||
                vertex->ColIndex() != layout.column) {
                return false;
            }
        }
    }
    for (uint32_t i = 0; i < edges_.size(); ++i) {
        const auto &layout = jacobian_residual_edge_layout_[i];
        if (edges_[i] == nullptr || edges_[i] != layout.edge || edges_[i]->residual().rows() != layout.rows || edges_[i]->GetVertices() != layout.vertices) {
            return false;
        }
    }
    return true;
}

template <typename Scalar>
bool Graph<Scalar>::PrepareJacobianResidualStructure() {
    linearization_valid_ = false;
    damping_diagonal_valid_ = false;
    damped_system_.valid = false;
    jacobian_residual_structure_valid_ = false;
    jacobian_residual_system_.valid = false;
    jacobian_residual_system_.eliminated = false;

    std::unordered_map<Vertex<Scalar> *, int32_t> sparse_indices;
    std::unordered_map<Vertex<Scalar> *, bool> registered;
    for (const auto vertex: dense_vertices_) {
        if (vertex == nullptr || vertex->GetIncrementDimension() <= 0 || !registered.emplace(vertex, true).second) {
            ReportError("[Graph] Invalid or duplicate dense vertex in square-root layout.");
            return false;
        }
    }
    int32_t active_sparse_count = 0;
    for (const auto vertex: sparse_vertices_) {
        if (vertex == nullptr || vertex->GetIncrementDimension() <= 0 || !registered.emplace(vertex, false).second) {
            ReportError("[Graph] Invalid or duplicate sparse vertex in square-root layout.");
            return false;
        }
        if (!vertex->IsFixed()) {
            sparse_indices.emplace(vertex, active_sparse_count++);
        }
    }
    SortVertices(false);
    full_size_of_residuals_ = 0;
    jacobian_residual_vertex_layout_.clear();
    for (const auto &vertices: {&dense_vertices_, &sparse_vertices_}) {
        for (const auto vertex: *vertices) {
            jacobian_residual_vertex_layout_.push_back({vertex, vertex->GetIncrementDimension(), vertex->ColIndex(), vertex->IsFixed()});
        }
    }
    auto &blocks = jacobian_residual_system_.sparse_blocks;
    blocks.resize(active_sparse_count);
    for (const auto &entry: sparse_indices) {
        auto &block = blocks[entry.second];
        block.vertex = entry.first;
        block.dense_vertices.clear();
        block.dense_column_offsets.clear();
        block.residual_rows.clear();
    }
    std::vector<int32_t> block_rows(active_sparse_count, 0);
    jacobian_residual_dense_rows_ = 0;
    jacobian_residual_edge_layout_.resize(edges_.size());
    for (uint32_t i = 0; i < edges_.size(); ++i) {
        const auto edge = edges_[i];
        if (edge == nullptr || edge->residual().rows() <= 0) {
            ReportError("[Graph] Invalid edge in square-root layout.");
            return false;
        }
        auto &layout = jacobian_residual_edge_layout_[i];
        layout.edge = edge;
        layout.rows = edge->residual().rows();
        layout.global_row_offset = full_size_of_residuals_;
        full_size_of_residuals_ += layout.rows;
        layout.vertices = edge->GetVertices();
        layout.block_index = -1;
        for (const auto vertex: layout.vertices) {
            if (registered.find(vertex) == registered.end()) {
                ReportError("[Graph] Edge references a vertex not registered in the graph.");
                return false;
            }
            const auto sparse_it = sparse_indices.find(vertex);
            if (sparse_it != sparse_indices.end()) {
                if (layout.block_index >= 0 && layout.block_index != sparse_it->second) {
                    ReportError("[Graph] Square-root local elimination requires at most one active sparse vertex per edge.");
                    return false;
                }
                layout.block_index = sparse_it->second;
            }
        }
        if (layout.block_index < 0) {
            layout.row_offset = jacobian_residual_dense_rows_;
            jacobian_residual_dense_rows_ += layout.rows;
        } else {
            auto &block = blocks[layout.block_index];
            layout.row_offset = block_rows[layout.block_index];
            block_rows[layout.block_index] += layout.rows;
            for (int32_t row = 0; row < layout.rows; ++row) {
                block.residual_rows.push_back(layout.global_row_offset + row);
            }
            for (const auto vertex: layout.vertices) {
                if (!vertex->IsFixed() && registered.at(vertex)) {
                    block.dense_vertices.push_back(vertex);
                }
            }
        }
    }
    for (uint32_t i = 0; i < blocks.size(); ++i) {
        auto &block = blocks[i];
        auto &vertices = block.dense_vertices;
        std::sort(vertices.begin(), vertices.end(), [](const auto lhs, const auto rhs) {
            return lhs->ColIndex() < rhs->ColIndex();
        });
        vertices.erase(std::unique(vertices.begin(), vertices.end()), vertices.end());
        int32_t dense_size = 0;
        for (const auto vertex: vertices) {
            block.dense_column_offsets.push_back(dense_size);
            dense_size += vertex->GetIncrementDimension();
        }
        block.factor.resize(block_rows[i], block.vertex->GetIncrementDimension() + 1);
    }
    for (auto &layout: jacobian_residual_edge_layout_) {
        layout.columns.assign(layout.vertices.size(), -1);
        for (uint32_t i = 0; i < layout.vertices.size(); ++i) {
            const auto vertex = layout.vertices[i];
            if (vertex->IsFixed()) {
                continue;
            }
            layout.columns[i] = layout.block_index >= 0 && vertex == blocks[layout.block_index].vertex ? 0 : vertex->ColIndex();
        }
    }
    jacobian_residual_structure_valid_ = true;
    return true;
}

// Construct incremental function with full size.
template <typename Scalar>
bool Graph<Scalar>::ConstructFullSizeJacobianAndResidual() {
    linearization_valid_ = false;
    damping_diagonal_valid_ = false;
    damped_system_.valid = false;
    auto &system = jacobian_residual_system_;
    system.valid = false;
    system.eliminated = false;
    if (!JacobianResidualStructureMatches() && !PrepareJacobianResidualStructure()) {
        return false;
    }
    const int32_t prior_rows = options_.kUsePrior ? prior_jacobian_.rows() : 0;
    if (options_.kUsePrior && (prior_residual_.rows() != prior_rows || prior_jacobian_.cols() > full_size_of_dense_vertices_ || !prior_jacobian_.allFinite() ||
                               !prior_residual_.allFinite() || (prior_rows == 0 && prior_hessian_.rows() > 0))) {
        ReportError("[Graph] Square-root prior must contain a valid dense-only Jacobian and residual.");
        return false;
    }
    // J_dense: all edge rows followed by prior rows. Local factors: [A_i | r_i].
    jacobian_.setZero(full_size_of_residuals_ + prior_rows, full_size_of_dense_vertices_);
    residual_.setZero(full_size_of_residuals_ + prior_rows);
    for (auto &block: system.sparse_blocks) {
        block.factor.setZero();
        block.rank = 0;
    }
    std::atomic<bool> valid {true};
    const auto construct_edge = [&](uint32_t index) {
        const auto &layout = jacobian_residual_edge_layout_[index];
        const auto &edge = *layout.edge;
        if (edge.information().rows() != layout.rows || edge.information().cols() != layout.rows || !edge.kernel() ||
            edge.GetJacobians().size() != layout.vertices.size()) {
            valid.store(false, std::memory_order_relaxed);
            return;
        }
        for (uint32_t i = 0; i < layout.vertices.size(); ++i) {
            const auto &jacobian = edge.GetJacobians()[i];
            if (jacobian.rows() != layout.rows || jacobian.cols() != layout.vertices[i]->GetIncrementDimension() || !jacobian.allFinite()) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
        }
        const auto &information = edge.information();
        const Scalar robust_weight = edge.kernel()->y(1);
        if (!information.allFinite() || !edge.residual().allFinite() || !std::isfinite(robust_weight) || robust_weight < Scalar(0)) {
            valid.store(false, std::memory_order_relaxed);
            return;
        }
        const Scalar tolerance = Scalar(10) * Eigen::NumTraits<Scalar>::epsilon() * std::max(Scalar(1), information.norm());
        if ((information - information.transpose()).norm() > tolerance) {
            valid.store(false, std::memory_order_relaxed);
            return;
        }
        // W^T W = rho'(r^T Omega r) Omega.
        const Scalar scale = std::sqrt(robust_weight);
        const bool identity_information = information.isIdentity(Scalar(0));
        TMat<Scalar> weight;
        if (!identity_information) {
            const TMat<Scalar> symmetric_information = Scalar(0.5) * (information + information.transpose());
            Eigen::LLT<TMat<Scalar>> llt(symmetric_information);
            if (llt.info() == Eigen::Success) {
                weight = llt.matrixU();
            } else {
                Eigen::SelfAdjointEigenSolver<TMat<Scalar>> eigen_solver(symmetric_information);
                if (eigen_solver.info() != Eigen::Success || eigen_solver.eigenvalues().minCoeff() < -tolerance) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
                weight = eigen_solver.eigenvalues().cwiseMax(Scalar(0)).cwiseSqrt().asDiagonal() * eigen_solver.eigenvectors().transpose();
            }
            weight *= scale;
        }
        if (identity_information) {
            residual_.segment(layout.global_row_offset, layout.rows) = scale * edge.residual();
        } else {
            residual_.segment(layout.global_row_offset, layout.rows).noalias() = weight * edge.residual();
        }
        if (layout.block_index >= 0) {
            auto &factor = system.sparse_blocks[layout.block_index].factor;
            factor.block(layout.row_offset, factor.cols() - 1, layout.rows, 1) = residual_.segment(layout.global_row_offset, layout.rows);
        }
        for (uint32_t i = 0; i < layout.vertices.size(); ++i) {
            if (layout.columns[i] < 0) {
                continue;
            }
            TMat<Scalar> *target = &jacobian_;
            int32_t row = layout.global_row_offset;
            if (layout.block_index >= 0 && layout.vertices[i] == system.sparse_blocks[layout.block_index].vertex) {
                target = &system.sparse_blocks[layout.block_index].factor;
                row = layout.row_offset;
            }
            auto target_block = target->block(row, layout.columns[i], layout.rows, layout.vertices[i]->GetIncrementDimension());
            if (identity_information) {
                target_block.noalias() += scale * edge.GetJacobians()[i];
            } else {
                target_block.noalias() += weight * edge.GetJacobians()[i];
            }
        }
    };
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, jacobian_residual_edge_layout_.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            construct_edge(i);
        }
    });
#else
    for (uint32_t i = 0; i < jacobian_residual_edge_layout_.size(); ++i) {
        construct_edge(i);
    }
#endif
    if (!valid.load(std::memory_order_relaxed)) {
        ReportError("[Graph] Invalid residual, Jacobian, information matrix or robust weight in square-root construction.");
        return false;
    }
    if (prior_rows > 0) {
        jacobian_.bottomRows(prior_rows).leftCols(prior_jacobian_.cols()) = prior_jacobian_;
        residual_.tail(prior_rows) = prior_residual_;
        for (const auto vertex: dense_vertices_) {
            if (vertex->IsFixed()) {
                jacobian_.bottomRows(prior_rows).middleCols(vertex->ColIndex(), vertex->GetIncrementDimension()).setZero();
            }
        }
    }
    system.valid = jacobian_.allFinite() && residual_.allFinite();
    for (const auto &block: system.sparse_blocks) {
        system.valid = system.valid && block.factor.allFinite();
    }
    linearization_diagonal_.setZero(full_size_of_dense_vertices_ + full_size_of_sparse_vertices_);
    linearization_diagonal_.head(full_size_of_dense_vertices_) = jacobian_.colwise().squaredNorm().transpose();
    for (const auto &block: system.sparse_blocks) {
        const int32_t dim = block.vertex->GetIncrementDimension();
        linearization_diagonal_.segment(block.vertex->ColIndex(), dim) = block.factor.leftCols(dim).colwise().squaredNorm().transpose();
    }
    linearization_type_ = LinearSystemType::kJacobianResidual;
    linearization_valid_ = system.valid && linearization_diagonal_.allFinite();
    return linearization_valid_;
}

template <typename Scalar>
bool Graph<Scalar>::MaterializeFullSizeJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual) const {
    if (!jacobian_residual_system_.valid || !JacobianResidualStructureMatches() || &jacobian == &jacobian_ || &residual == &residual_) {
        return false;
    }
    jacobian.setZero(jacobian_.rows(), full_size_of_dense_vertices_ + full_size_of_sparse_vertices_);
    jacobian.leftCols(full_size_of_dense_vertices_) = jacobian_;
    residual = residual_;
    for (const auto &block: jacobian_residual_system_.sparse_blocks) {
        for (uint32_t row = 0; row < block.residual_rows.size(); ++row) {
            jacobian.block(block.residual_rows[row], block.vertex->ColIndex(), 1, block.vertex->GetIncrementDimension()) =
                block.factor.block(row, 0, 1, block.vertex->GetIncrementDimension());
        }
    }
    return true;
}

// Marginalize sparse vertices in incremental function.
template <typename Scalar>
bool Graph<Scalar>::MarginalizeSparseVerticesInJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual, Scalar lambda) {
    damped_system_.valid = false;
    auto &system = jacobian_residual_system_;
    system.eliminated = false;
    if (!system.valid || !JacobianResidualStructureMatches() || &jacobian == &jacobian_ || &residual == &residual_ ||
        !std::isfinite(lambda) || lambda < Scalar(0) || (lambda > Scalar(0) && !UpdateDampingDiagonal()) ||
        !std::isfinite(options_.kJacobianResidualRankTolerance) || options_.kJacobianResidualRankTolerance < Scalar(0) || options_.kJacobianResidualRankTolerance >= Scalar(1)) {
        ReportError("[Graph] Construct a valid square-root system before sparse elimination.");
        return false;
    }
    std::atomic<bool> valid {true};
    const auto eliminate_sparse = [&](uint32_t index) {
        auto &block = system.sparse_blocks[index];
        const int32_t sparse_size = block.vertex->GetIncrementDimension();
        int32_t dense_size = 0;
        for (const auto vertex: block.dense_vertices) {
            dense_size += vertex->GetIncrementDimension();
        }
        block.back_substitution.setZero(sparse_size, dense_size + 1);
        block.rank = 0;
        const int32_t original_rows = block.factor.rows();
        const int32_t rows = original_rows + (lambda > Scalar(0) ? sparse_size : 0);
        block.working_jacobian.setZero(rows, sparse_size);
        block.working_jacobian.topRows(original_rows) = block.factor.leftCols(sparse_size);
        block.working_rhs.setZero(rows, dense_size + 1);
        if (lambda > Scalar(0)) {
            for (int32_t i = 0; i < sparse_size; ++i) {
                const Scalar diagonal = lambda * damping_diagonal_(block.vertex->ColIndex() + i);
                if (!std::isfinite(diagonal)) {
                    valid.store(false, std::memory_order_relaxed);
                    return;
                }
                block.working_jacobian(original_rows + i, i) = std::sqrt(diagonal);
            }
        }
        if (rows == 0) {
            block.reduced_factor.resize(0, dense_size + 1);
            return;
        }
        auto &rhs = block.working_rhs;
        for (uint32_t i = 0; i < block.dense_vertices.size(); ++i) {
            const auto vertex = block.dense_vertices[i];
            for (uint32_t row = 0; row < block.residual_rows.size(); ++row) {
                rhs.block(row, block.dense_column_offsets[i], 1, vertex->GetIncrementDimension()) =
                    jacobian_.block(block.residual_rows[row], vertex->ColIndex(), 1, vertex->GetIncrementDimension());
            }
        }
        rhs.topRightCorner(original_rows, 1) = block.factor.rightCols(1);
        // Q^T [A_i P_i B_i r_i; sqrt(lambda*c_i) P_i 0 0] = [R_i C_i d_i; 0 E_i e_i].
        Eigen::ColPivHouseholderQR<TMat<Scalar>> qr;
        qr.setThreshold(options_.kJacobianResidualRankTolerance);
        qr.compute(block.working_jacobian);
        block.rank = qr.rank();
        const TMat<Scalar> transformed = qr.householderQ().adjoint() * rhs;
        block.reduced_factor = transformed.bottomRows(rows - block.rank);
        if (block.rank == sparse_size) {
            block.back_substitution =
                qr.colsPermutation() *
                qr.matrixR().topLeftCorner(sparse_size, sparse_size).template triangularView<Eigen::Upper>().solve(-transformed.topRows(sparse_size));
        } else if (block.rank > 0) {
            const TMat<Scalar> retained_r = TMat<Scalar>(qr.matrixR().template triangularView<Eigen::Upper>()).topRows(block.rank);
            Eigen::CompleteOrthogonalDecomposition<TMat<Scalar>> cod;
            cod.setThreshold(Scalar(0));  // Rank already selected by QR.
            cod.compute(retained_r);
            block.back_substitution = qr.colsPermutation() * cod.solve(-transformed.topRows(block.rank));
        }
        if (!block.reduced_factor.allFinite() || !block.back_substitution.allFinite()) {
            valid.store(false, std::memory_order_relaxed);
        }
    };
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, system.sparse_blocks.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            eliminate_sparse(i);
        }
    });
#else
    for (uint32_t i = 0; i < system.sparse_blocks.size(); ++i) {
        eliminate_sparse(i);
    }
#endif
    if (!valid.load(std::memory_order_relaxed)) {
        ReportError("[Graph] Non-finite result in square-root sparse elimination.");
        return false;
    }
    const int32_t prior_rows = residual_.rows() - full_size_of_residuals_;
    std::vector<int32_t> row_offsets(system.sparse_blocks.size());
    int32_t rows = jacobian_residual_dense_rows_ + prior_rows;
    for (uint32_t i = 0; i < system.sparse_blocks.size(); ++i) {
        row_offsets[i] = rows;
        rows += system.sparse_blocks[i].reduced_factor.rows();
    }
    const int32_t damping_row = rows;
    if (lambda > Scalar(0)) {
        rows += full_size_of_dense_vertices_;
    }
    jacobian.setZero(rows, full_size_of_dense_vertices_);
    residual.setZero(rows);
    if (lambda > Scalar(0)) {
        for (int32_t i = 0; i < full_size_of_dense_vertices_; ++i) {
            jacobian(damping_row + i, i) = std::sqrt(lambda * damping_diagonal_(i));
        }
    }
    for (const auto &layout: jacobian_residual_edge_layout_) {
        if (layout.block_index < 0) {
            jacobian.middleRows(layout.row_offset, layout.rows) = jacobian_.middleRows(layout.global_row_offset, layout.rows);
            residual.segment(layout.row_offset, layout.rows) = residual_.segment(layout.global_row_offset, layout.rows);
        }
    }
    if (prior_rows > 0) {
        jacobian.middleRows(jacobian_residual_dense_rows_, prior_rows) = jacobian_.bottomRows(prior_rows);
        residual.segment(jacobian_residual_dense_rows_, prior_rows) = residual_.tail(prior_rows);
    }
    const auto fill_reduced = [&](uint32_t index) {
        const auto &block = system.sparse_blocks[index];
        const int32_t row = row_offsets[index];
        const int32_t count = block.reduced_factor.rows();
        residual.segment(row, count) = block.reduced_factor.rightCols(1);
        for (uint32_t i = 0; i < block.dense_vertices.size(); ++i) {
            const auto vertex = block.dense_vertices[i];
            jacobian.block(row, vertex->ColIndex(), count, vertex->GetIncrementDimension()) =
                block.reduced_factor.middleCols(block.dense_column_offsets[i], vertex->GetIncrementDimension());
        }
    };
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, system.sparse_blocks.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            fill_reduced(i);
        }
    });
#else
    for (uint32_t i = 0; i < system.sparse_blocks.size(); ++i) {
        fill_reduced(i);
    }
#endif
    system.eliminated = jacobian.allFinite() && residual.allFinite();
    return system.eliminated;
}

template <typename Scalar>
bool Graph<Scalar>::BackSubstituteSparseVertices(const TVec<Scalar> &dense_dx, TVec<Scalar> &full_dx) const {
    const auto &system = jacobian_residual_system_;
    if (!system.valid || !system.eliminated || !JacobianResidualStructureMatches() || dense_dx.rows() != full_size_of_dense_vertices_ || !dense_dx.allFinite()) {
        return false;
    }

    // Preserve aliased input before resizing full_dx.
    TVec<Scalar> active_dense_dx = dense_dx;
    for (const auto vertex: dense_vertices_) {
        if (vertex->IsFixed()) {
            active_dense_dx.segment(vertex->ColIndex(), vertex->GetIncrementDimension()).setZero();
        }
    }
    full_dx.setZero(full_size_of_dense_vertices_ + full_size_of_sparse_vertices_);
    full_dx.head(full_size_of_dense_vertices_) = active_dense_dx;
    const auto back_substitute = [&](uint32_t index) {
        const auto &block = system.sparse_blocks[index];
        TVec<Scalar> local_dx(block.back_substitution.cols());
        for (uint32_t i = 0; i < block.dense_vertices.size(); ++i) {
            const auto vertex = block.dense_vertices[i];
            local_dx.segment(block.dense_column_offsets[i], vertex->GetIncrementDimension()) =
                active_dense_dx.segment(vertex->ColIndex(), vertex->GetIncrementDimension());
        }
        local_dx(local_dx.rows() - 1) = Scalar(1);
        full_dx.segment(block.vertex->ColIndex(), block.vertex->GetIncrementDimension()).noalias() = block.back_substitution * local_dx;
    };
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, system.sparse_blocks.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            back_substitute(i);
        }
    });
#else
    for (uint32_t i = 0; i < system.sparse_blocks.size(); ++i) {
        back_substitute(i);
    }
#endif
    return full_dx.allFinite();
}


template bool Graph<float>::JacobianResidualStructureMatches() const;
template bool Graph<double>::JacobianResidualStructureMatches() const;
template bool Graph<float>::PrepareJacobianResidualStructure();
template bool Graph<double>::PrepareJacobianResidualStructure();
template bool Graph<float>::ConstructFullSizeJacobianAndResidual();
template bool Graph<double>::ConstructFullSizeJacobianAndResidual();
template bool Graph<float>::MaterializeFullSizeJacobianAndResidual(TMat<float> &, TVec<float> &) const;
template bool Graph<double>::MaterializeFullSizeJacobianAndResidual(TMat<double> &, TVec<double> &) const;
template bool Graph<float>::MarginalizeSparseVerticesInJacobianAndResidual(TMat<float> &, TVec<float> &, float);
template bool Graph<double>::MarginalizeSparseVerticesInJacobianAndResidual(TMat<double> &, TVec<double> &, double);
template bool Graph<float>::BackSubstituteSparseVertices(const TVec<float> &, TVec<float> &) const;
template bool Graph<double>::BackSubstituteSparseVertices(const TVec<double> &, TVec<double> &) const;

}  // namespace slam_solver
