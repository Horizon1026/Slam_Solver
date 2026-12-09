#include "graph.h"

#include "slam_operations.h"

#include "cmath"
#include "unordered_map"

#ifdef ENABLE_TBB_PARALLEL
#include "tbb/blocked_range.h"
#include "tbb/parallel_for.h"
#endif

namespace slam_solver {

// Group rows by the single active sparse vertex per edge.
template <typename Scalar>
void Graph<Scalar>::BuildJacobianResidualRowLayout() {
    // Index sparse vertices.
    std::unordered_map<Vertex<Scalar> *, int32_t> sparse_indices;
    sparse_indices.reserve(sparse_vertices_.size());
    auto &structure = jacobian_residual_structure_;
    auto &blocks = structure.sparse_blocks;
    blocks.resize(sparse_vertices_.size());
    for (uint32_t i = 0; i < sparse_vertices_.size(); ++i) {
        sparse_indices.emplace(sparse_vertices_[i], i);
        blocks[i].vertex = sparse_vertices_[i];
        blocks[i].residual_rows.clear();
    }

    // Assign global and block-local row offsets.
    structure.dense_rows = 0;
    structure.edge_layout.resize(edges_.size());
    int32_t global_row_offset = 0;
    for (uint32_t i = 0; i < edges_.size(); ++i) {
        const auto edge = edges_[i];
        const int32_t rows = edge->residual().rows();
        auto &layout = structure.edge_layout[i];
        layout.global_row_offset = global_row_offset;
        global_row_offset += rows;
        layout.block_index = -1;

        // Select the active sparse block.
        for (const auto vertex: edge->GetVertices()) {
            CONTINUE_IF(vertex->IsFixed());
            const auto sparse_it = sparse_indices.find(vertex);
            if (sparse_it != sparse_indices.end()) {
                layout.block_index = sparse_it->second;
                break;
            }
        }

        // Append rows to the dense or sparse block.
        if (layout.block_index < 0) {
            layout.row_offset = structure.dense_rows;
            structure.dense_rows += rows;
        } else {
            auto &block = blocks[layout.block_index];
            layout.row_offset = block.residual_rows.size();
            for (int32_t row = 0; row < rows; ++row) {
                block.residual_rows.push_back(layout.global_row_offset + row);
            }
        }
    }
}

// Construct the full Jacobian/residual system.
template <typename Scalar>
bool Graph<Scalar>::ConstructFullSizeJacobianAndResidual() {
    // Prepare vertex columns and residual rows.
    InvalidateLinearizedSystem();
    SortVertices(true);
    BuildJacobianResidualRowLayout();

    // Reset the inactive Hessian system.
    linearized_system_.hessian.resize(0, 0);
    linearized_system_.bias.resize(0);

    // Allocate dense and sparse factors.
    auto &system = linearized_system_;
    const int32_t prior_rows = options_.kUsePrior ? prior_jacobian_.rows() : 0;
    // J_dense: all edge rows followed by prior rows. Local factors: [A_i | r_i].
    linearized_system_.jacobian.setZero(full_size_of_residuals_ + prior_rows, full_size_of_dense_vertices_);
    linearized_system_.residual.setZero(full_size_of_residuals_ + prior_rows);
    system.sparse_factors.resize(jacobian_residual_structure_.sparse_blocks.size());
    for (uint32_t i = 0; i < system.sparse_factors.size(); ++i) {
        const auto &layout = jacobian_residual_structure_.sparse_blocks[i];
        system.sparse_factors[i].setZero(layout.residual_rows.size(), layout.vertex->GetIncrementDimension() + 1);
    }

    // Assemble one whitened edge.
    const auto AssembleWhitenedEdge = [&](uint32_t index) {
        const auto &layout = jacobian_residual_structure_.edge_layout[index];
        const auto &edge = *edges_[index];
        const auto &vertices = edge.GetVertices();
        const int32_t rows = edge.residual().rows();

        // W^T W = rho'(r^T Omega r) Omega.
        const auto &sqrt_information = edge.sqrt_information();
        const Scalar scale = std::sqrt(edge.kernel()->y(1));
        const bool identity_information = sqrt_information.isIdentity(Scalar(0));
        TMat<Scalar> weight;
        if (!identity_information) {
            weight = scale * sqrt_information;
        }

        // Whiten residuals.
        if (identity_information) {
            linearized_system_.residual.segment(layout.global_row_offset, rows) = scale * edge.residual();
        } else {
            linearized_system_.residual.segment(layout.global_row_offset, rows).noalias() = weight * edge.residual();
        }
        if (layout.block_index >= 0) {
            auto &factor = system.sparse_factors[layout.block_index];
            factor.block(layout.row_offset, factor.cols() - 1, rows, 1) = linearized_system_.residual.segment(layout.global_row_offset, rows);
        }

        // Scatter vertex Jacobian blocks.
        for (uint32_t i = 0; i < vertices.size(); ++i) {
            const auto vertex = vertices[i];
            CONTINUE_IF(vertex->IsFixed());
            TMat<Scalar> *target = &linearized_system_.jacobian;
            int32_t row = layout.global_row_offset;
            int32_t column = vertex->ColIndex();
            if (layout.block_index >= 0 && vertex == jacobian_residual_structure_.sparse_blocks[layout.block_index].vertex) {
                target = &system.sparse_factors[layout.block_index];
                row = layout.row_offset;
                column = 0;
            }
            auto target_block = target->block(row, column, rows, vertex->GetIncrementDimension());
            if (identity_information) {
                target_block.noalias() += scale * edge.GetJacobians()[i];
            } else {
                target_block.noalias() += weight * edge.GetJacobians()[i];
            }
        }
    };

    // Assemble all edge factors.
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, jacobian_residual_structure_.edge_layout.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            AssembleWhitenedEdge(i);
        }
    });
#else
    for (uint32_t i = 0; i < jacobian_residual_structure_.edge_layout.size(); ++i) {
        AssembleWhitenedEdge(i);
    }
#endif

    // Append the prior and clear fixed columns.
    if (prior_rows > 0) {
        linearized_system_.jacobian.bottomRows(prior_rows).leftCols(prior_jacobian_.cols()) = prior_jacobian_;
        linearized_system_.residual.tail(prior_rows) = prior_residual_;
        for (const auto vertex: dense_vertices_) {
            if (vertex->IsFixed()) {
                linearized_system_.jacobian.bottomRows(prior_rows).middleCols(vertex->ColIndex(), vertex->GetIncrementDimension()).setZero();
            }
        }
    }

    // Compute the full column-norm diagonal.
    linearized_system_.diagonal.setZero(full_size_of_dense_vertices_ + full_size_of_sparse_vertices_);
    linearized_system_.diagonal.head(full_size_of_dense_vertices_) = linearized_system_.jacobian.colwise().squaredNorm().transpose();
    for (uint32_t i = 0; i < system.sparse_factors.size(); ++i) {
        const auto vertex = jacobian_residual_structure_.sparse_blocks[i].vertex;
        const int32_t dim = vertex->GetIncrementDimension();
        linearized_system_.diagonal.segment(vertex->ColIndex(), dim) = system.sparse_factors[i].leftCols(dim).colwise().squaredNorm().transpose();
    }
    system.valid = system.diagonal.allFinite();
    return system.valid;
}

// Materialize dense and sparse Jacobian columns.
template <typename Scalar>
bool Graph<Scalar>::MaterializeFullSizeJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual) const {
    // Copy dense columns and residuals.
    jacobian.setZero(linearized_system_.jacobian.rows(), full_size_of_dense_vertices_ + full_size_of_sparse_vertices_);
    jacobian.leftCols(full_size_of_dense_vertices_) = linearized_system_.jacobian;
    residual = linearized_system_.residual;

    // Scatter sparse factors into global rows.
    for (uint32_t i = 0; i < linearized_system_.sparse_factors.size(); ++i) {
        const auto &layout = jacobian_residual_structure_.sparse_blocks[i];
        const auto &factor = linearized_system_.sparse_factors[i];
        for (uint32_t row = 0; row < layout.residual_rows.size(); ++row) {
            jacobian.block(layout.residual_rows[row], layout.vertex->ColIndex(), 1, layout.vertex->GetIncrementDimension()) =
                factor.block(row, 0, 1, layout.vertex->GetIncrementDimension());
        }
    }
    return true;
}

// Marginalize sparse vertices in incremental function.
template <typename Scalar>
bool Graph<Scalar>::MarginalizeSparseVerticesInJacobianAndResidual(Scalar damp_lambda, TMat<Scalar> &jacobian, TVec<Scalar> &residual) {
    // Prepare damping and sparse workspace.
    damped_system_.valid = false;
    auto &work = damped_system_;
    RETURN_FALSE_IF(damp_lambda > Scalar(0) && !UpdateDampingDiagonal());
    work.sparse_blocks.resize(jacobian_residual_structure_.sparse_blocks.size());

    // Eliminate one sparse block.
    const auto eliminate_sparse = [&](uint32_t index) {
        // Build the damped sparse factor.
        const auto &layout = jacobian_residual_structure_.sparse_blocks[index];
        const auto &factor = linearized_system_.sparse_factors[index];
        auto &block = work.sparse_blocks[index];
        const int32_t sparse_size = layout.vertex->GetIncrementDimension();
        const int32_t dense_size = full_size_of_dense_vertices_;
        block.rank = 0;
        const int32_t original_rows = factor.rows();
        const int32_t rows = original_rows + (damp_lambda > Scalar(0) ? sparse_size : 0);
        block.working_jacobian.setZero(rows, sparse_size);
        block.working_jacobian.topRows(original_rows) = factor.leftCols(sparse_size);
        block.working_rhs.setZero(rows, dense_size + 1);
        if (damp_lambda > Scalar(0)) {
            for (int32_t i = 0; i < sparse_size; ++i) {
                const Scalar diagonal = damp_lambda * damped_system_.diagonal_cache.diagonal(layout.vertex->ColIndex() + i);
                block.working_jacobian(original_rows + i, i) = std::sqrt(diagonal);
            }
        }

        // Handle empty sparse factors.
        if (rows == 0) {
            block.reduced_factor.resize(0, dense_size + 1);
            return;
        }

        // Gather the block right-hand side.
        auto &rhs = block.working_rhs;
        for (uint32_t row = 0; row < layout.residual_rows.size(); ++row) {
            rhs.block(row, 0, 1, dense_size) = linearized_system_.jacobian.row(layout.residual_rows[row]);
        }
        rhs.topRightCorner(original_rows, 1) = factor.rightCols(1);

        // Apply QR and retain uneliminated rows.
        Eigen::ColPivHouseholderQR<TMat<Scalar>> qr;
        qr.setThreshold(options_.kJacobianResidualRankTolerance);
        qr.compute(block.working_jacobian);
        block.rank = qr.rank();
        const TMat<Scalar> transformed = qr.householderQ().adjoint() * rhs;
        block.reduced_factor = transformed.bottomRows(rows - block.rank);

        // Reuse the selected QR subspace for back substitution.
        const auto retained_r = qr.matrixR().topRows(block.rank).template triangularView<Eigen::Upper>();
        block.working_jacobian = retained_r.toDenseMatrix() * qr.colsPermutation().transpose();
        block.working_rhs = transformed.topRows(block.rank);
    };

    // Eliminate all sparse blocks.
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, work.sparse_blocks.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            eliminate_sparse(i);
        }
    });
#else
    for (uint32_t i = 0; i < work.sparse_blocks.size(); ++i) {
        eliminate_sparse(i);
    }
#endif

    // Count reduced-system rows.
    const int32_t prior_rows = linearized_system_.residual.rows() - full_size_of_residuals_;
    std::vector<int32_t> row_offsets(work.sparse_blocks.size());
    int32_t rows = jacobian_residual_structure_.dense_rows + prior_rows;
    for (uint32_t i = 0; i < work.sparse_blocks.size(); ++i) {
        row_offsets[i] = rows;
        rows += work.sparse_blocks[i].reduced_factor.rows();
    }
    const int32_t damping_row = rows;
    if (damp_lambda > Scalar(0)) {
        rows += full_size_of_dense_vertices_;
    }

    // Allocate the reduced system and append dense damping.
    jacobian.setZero(rows, full_size_of_dense_vertices_);
    residual.setZero(rows);
    if (damp_lambda > Scalar(0)) {
        for (int32_t i = 0; i < full_size_of_dense_vertices_; ++i) {
            jacobian(damping_row + i, i) = std::sqrt(damp_lambda * damped_system_.diagonal_cache.diagonal(i));
        }
    }

    // Copy dense-only rows and the prior.
    for (uint32_t i = 0; i < edges_.size(); ++i) {
        const auto &layout = jacobian_residual_structure_.edge_layout[i];
        if (layout.block_index < 0) {
            const int32_t count = edges_[i]->residual().rows();
            jacobian.middleRows(layout.row_offset, count) = linearized_system_.jacobian.middleRows(layout.global_row_offset, count);
            residual.segment(layout.row_offset, count) = linearized_system_.residual.segment(layout.global_row_offset, count);
        }
    }
    if (prior_rows > 0) {
        jacobian.middleRows(jacobian_residual_structure_.dense_rows, prior_rows) = linearized_system_.jacobian.bottomRows(prior_rows);
        residual.segment(jacobian_residual_structure_.dense_rows, prior_rows) = linearized_system_.residual.tail(prior_rows);
    }

    // Append reduced sparse factors.
    const auto fill_reduced = [&](uint32_t index) {
        const auto &block = work.sparse_blocks[index];
        const int32_t row = row_offsets[index];
        const int32_t count = block.reduced_factor.rows();
        residual.segment(row, count) = block.reduced_factor.rightCols(1);
        jacobian.middleRows(row, count) = block.reduced_factor.leftCols(full_size_of_dense_vertices_);
    };
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, work.sparse_blocks.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            fill_reduced(i);
        }
    });
#else
    for (uint32_t i = 0; i < work.sparse_blocks.size(); ++i) {
        fill_reduced(i);
    }
#endif

    // Store damping and validate the reduced system.
    work.damp_lambda = damp_lambda;
    return jacobian.allFinite() && residual.allFinite();
}

// Instantiate float and double implementations.
template void Graph<float>::BuildJacobianResidualRowLayout();
template void Graph<double>::BuildJacobianResidualRowLayout();
template bool Graph<float>::ConstructFullSizeJacobianAndResidual();
template bool Graph<double>::ConstructFullSizeJacobianAndResidual();
template bool Graph<float>::MaterializeFullSizeJacobianAndResidual(TMat<float> &, TVec<float> &) const;
template bool Graph<double>::MaterializeFullSizeJacobianAndResidual(TMat<double> &, TVec<double> &) const;
template bool Graph<float>::MarginalizeSparseVerticesInJacobianAndResidual(float, TMat<float> &, TVec<float> &);
template bool Graph<double>::MarginalizeSparseVerticesInJacobianAndResidual(double, TMat<double> &, TVec<double> &);

}  // namespace slam_solver
