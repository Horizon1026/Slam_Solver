#include "graph.h"

#include "slam_operations.h"

#include "algorithm"
#include "cmath"
#include "unordered_map"

#ifdef ENABLE_TBB_PARALLEL
#include "tbb/blocked_range.h"
#include "tbb/parallel_for.h"
#include "tbb/parallel_reduce.h"
#include "tbb/spin_rw_mutex.h"
#endif

namespace slam_solver {

// Construct incremental function with full size.
template <typename Scalar>
bool Graph<Scalar>::ConstructFullSizeHessianAndBias() {
    // Reset the linearized system.
    InvalidateLinearizedSystem();
    linearized_system_.jacobian.resize(0, 0);
    linearized_system_.residual.resize(0);
    linearized_system_.sparse_factors.clear();

    // H = sum J_i^T W_i J_i, b = -sum J_i^T W_i r_i; W_i = rho'(s_i) Omega_i.
    const int32_t size = full_size_of_dense_vertices_ + full_size_of_sparse_vertices_;
    linearized_system_.hessian.setZero(size, size);
    linearized_system_.bias.setZero(size);

#ifdef ENABLE_TBB_PARALLEL
    using MutexType = tbb::spin_rw_mutex;
    using HessianLockerType = std::unordered_map<uint32_t, std::unique_ptr<MutexType>>;
    HessianLockerType lockers_for_hessian;

    for (const auto &item: dense_vertices_) {
        lockers_for_hessian.insert(std::make_pair(item->ColIndex(), std::make_unique<MutexType>()));
    }
    for (const auto &item: sparse_vertices_) {
        lockers_for_hessian.insert(std::make_pair(item->ColIndex(), std::make_unique<MutexType>()));
    }

    /* Construct Paraller Reduce Struct. */
    struct Reductor {

        /* Member Variables. */
        std::vector<Edge<Scalar> *> *edges;
        TMat<Scalar> &hessian;
        TVec<Scalar> &bias;
        HessianLockerType *lockers;

        /* Struct Methods. */
        Reductor(std::vector<Edge<Scalar> *> *set_edges, TMat<Scalar> &set_hessian, TVec<Scalar> &set_bias, HessianLockerType *set_lockers):
            edges(set_edges), hessian(set_hessian), bias(set_bias), lockers(set_lockers) {}
        Reductor(Reductor &r, tbb::split): edges(r.edges), hessian(r.hessian), bias(r.bias), lockers(r.lockers) {}
        inline void join(const Reductor &r) {}

        // Define operation for this reduce task.
        void operator()(const tbb::blocked_range<uint32_t> &range) {

            // Preallocate memory for temp variables.
            TMat<Scalar> Jt_S_w;
            TMat<Scalar> sub_hessian;
            TVec<Scalar> sub_bias;

            // Traverse all edges, use residual and jacobians to construct full size hessian and bias.
            for (uint32_t k = range.begin(); k < range.end(); ++k) {
                const auto &edge = (*edges)[k];
                const uint32_t vertex_num = edge->GetVertexNum();
                const auto &vertices_in_edge = edge->GetVertices();
                const auto &jacobians_in_edge = edge->GetJacobians();

                for (uint32_t i = 0; i < vertex_num; ++i) {
                    CONTINUE_IF(vertices_in_edge[i]->IsFixed());
                    const int32_t col_index_i = vertices_in_edge[i]->ColIndex();
                    const int32_t dim_i = vertices_in_edge[i]->GetIncrementDimension();

                    // Precompute J.t * S, which is useful to calculate J.t * S * S and J.t * S * r
                    // Weight of sub_hessian and sub_bias is w = rho'(r.t * S * r)
                    Jt_S_w = jacobians_in_edge[i].transpose() * edge->information() * edge->kernel()->y(1);

                    // Fill bias with J.t * S * w * r.
                    // Fill hessian diagnal with J.t * S * w * J.
                    sub_hessian = Jt_S_w * jacobians_in_edge[i];
                    sub_bias = Jt_S_w * edge->residual();
                    (*lockers)[col_index_i]->lock();
                    bias.segment(col_index_i, dim_i).noalias() -= sub_bias;
                    hessian.block(col_index_i, col_index_i, dim_i, dim_i).noalias() += sub_hessian;
                    (*lockers)[col_index_i]->unlock();

                    for (uint32_t j = i + 1; j < vertex_num; ++j) {
                        CONTINUE_IF(vertices_in_edge[j]->IsFixed());
                        const int32_t col_index_j = vertices_in_edge[j]->ColIndex();
                        const int32_t dim_j = vertices_in_edge[j]->GetIncrementDimension();

                        // Fill hessian diagnal with J.t * S * w * J.
                        sub_hessian = Jt_S_w * jacobians_in_edge[j];
                        // Lock vertex pairs in a fixed column order.
                        const uint32_t locker_index = std::max(col_index_i, col_index_j);
                        (*lockers)[locker_index]->lock();
                        hessian.block(col_index_i, col_index_j, dim_i, dim_j).noalias() += sub_hessian;
                        hessian.block(col_index_j, col_index_i, dim_j, dim_i).noalias() += sub_hessian.transpose();
                        (*lockers)[locker_index]->unlock();
                    }
                }
            }
        }
    };

    // Parallel do construction.
    Reductor r(&edges_, linearized_system_.hessian, linearized_system_.bias, &lockers_for_hessian);
    tbb::parallel_reduce(tbb::blocked_range<uint32_t>(0, edges_.size()), r);
#else   // ENABLE_TBB_PARALLEL

    // Preallocate memory for temp variables.
    TMat<Scalar> Jt_S_w;
    TMat<Scalar> sub_hessian;

    // Traverse all edges, use residual and jacobians to construct full size hessian and bias.
    for (const auto &edge: edges_) {
        const uint32_t vertex_num = edge->GetVertexNum();
        const auto &vertices_in_edge = edge->GetVertices();
        const auto &jacobians_in_edge = edge->GetJacobians();

        for (uint32_t i = 0; i < vertex_num; ++i) {
            CONTINUE_IF(vertices_in_edge[i]->IsFixed());
            const int32_t col_index_i = vertices_in_edge[i]->ColIndex();
            const int32_t dim_i = vertices_in_edge[i]->GetIncrementDimension();

            // Precompute J.t * S, which is useful to calculate J.t * S * S and J.t * S * r
            // Weight of sub_hessian and sub_bias is w = rho'(r.t * S * r)
            Jt_S_w = jacobians_in_edge[i].transpose() * edge->information() * edge->kernel()->y(1);

            // Fill bias with J.t * S * w * r.
            linearized_system_.bias.segment(col_index_i, dim_i).noalias() -= Jt_S_w * edge->residual();

            // Fill hessian diagnal with J.t * S * w * J.
            sub_hessian = Jt_S_w * jacobians_in_edge[i];
            linearized_system_.hessian.block(col_index_i, col_index_i, dim_i, dim_i).noalias() += sub_hessian;

            for (uint32_t j = i + 1; j < vertex_num; ++j) {
                CONTINUE_IF(vertices_in_edge[j]->IsFixed());
                const int32_t col_index_j = vertices_in_edge[j]->ColIndex();
                const int32_t dim_j = vertices_in_edge[j]->GetIncrementDimension();

                // Fill hessian diagnal with J.t * S * w * J.
                sub_hessian = Jt_S_w * jacobians_in_edge[j];
                linearized_system_.hessian.block(col_index_i, col_index_j, dim_i, dim_j).noalias() += sub_hessian;
                linearized_system_.hessian.block(col_index_j, col_index_i, dim_j, dim_i).noalias() += sub_hessian.transpose();
            }
        }
    }
#endif  // end of ENABLE_TBB_PARALLEL

    // Add prior information on incremental function, if configed to use prior.
    if (options_.kUsePrior && prior_hessian_.rows() > 0) {
        TMat<Scalar> tmp_prior_hessian = prior_hessian_;
        TVec<Scalar> tmp_prior_bias = prior_bias_;

        // Adjust prior information.
        for (const auto &vertex: dense_vertices_) {
            if (vertex->IsFixed()) {
                const int32_t index = vertex->ColIndex();
                const int32_t dim = vertex->GetIncrementDimension();
                CONTINUE_IF(index + dim > tmp_prior_hessian.cols());

                // If vertex is fixed, its prior information should be cleaned.
                tmp_prior_hessian.block(index, 0, dim, tmp_prior_hessian.cols()).setZero();
                tmp_prior_hessian.block(0, index, tmp_prior_hessian.rows(), dim).setZero();
                tmp_prior_bias.segment(index, dim).setZero();
            }
        }

        // Add prior information on incremantal function.
        linearized_system_.hessian.topLeftCorner(tmp_prior_hessian.rows(), tmp_prior_hessian.cols()).noalias() += tmp_prior_hessian;
        linearized_system_.bias.head(tmp_prior_bias.rows()).noalias() += tmp_prior_bias;
    }

    // Store the linearization diagonal.
    linearized_system_.diagonal = linearized_system_.hessian.diagonal();
    linearized_system_.valid = linearized_system_.diagonal.allFinite();
    return linearized_system_.valid;
}

// Dampen and reduce the supplied Hessian system.
template <typename Scalar>
bool Graph<Scalar>::MarginalizeSparseVerticesInHessianAndBias(Scalar damp_lambda, TMat<Scalar> &hessian, TVec<Scalar> &bias) {
    // Reset workspace and read system dimensions.
    auto &work = damped_system_;
    work.valid = false;
    work.numerical_failure = false;
    const int32_t dense_size = full_size_of_dense_vertices_;
    const int32_t sparse_size = full_size_of_sparse_vertices_;
    const int32_t full_size = dense_size + sparse_size;

    // Check the input system and sparse ordering.
    if (!std::isfinite(damp_lambda) || damp_lambda < Scalar(0) || hessian.rows() != full_size || hessian.cols() != full_size || bias.rows() != full_size ||
        !hessian.allFinite() || !bias.allFinite()) {
        ReportError("[Graph] Invalid full-size Hessian/bias system or damping coefficient.");
        return false;
    }
    int32_t sparse_column = dense_size;
    for (const auto vertex: sparse_vertices_) {
        if (vertex == nullptr || vertex->GetIncrementDimension() <= 0 || vertex->ColIndex() != sparse_column ||
            vertex->GetIncrementDimension() > full_size - sparse_column) {
            ReportError("[Graph] Sort vertices before Hessian/bias sparse elimination.");
            return false;
        }
        sparse_column += vertex->GetIncrementDimension();
    }
    RETURN_FALSE_IF(sparse_column != full_size);

    // Compute damping from the supplied Hessian diagonal.
    TVec<Scalar> damping_diagonal;
    if (damp_lambda > Scalar(0)) {
        RETURN_FALSE_IF(!ComputeDampingDiagonal(hessian.diagonal(), damping_diagonal) ||
                        (full_size > 0 && !std::isfinite(damp_lambda * damping_diagonal.maxCoeff())));
    }

    // Invalidate linearization data consumed in place.
    if (&hessian == &linearized_system_.hessian || &bias == &linearized_system_.bias) {
        InvalidateLinearizedSystem();
    }

    // Apply diagonal damping.
    if (damp_lambda > Scalar(0)) {
        hessian.diagonal().array() += damp_lambda * damping_diagonal.array();
    }
    RETURN_FALSE_IF(!hessian.allFinite());

    // Prepare sparse elimination blocks.
    work.all_damped_Hmm.resize(sparse_vertices_.size());
    work.all_damped_Hmm_inv.resize(sparse_vertices_.size());
    std::vector<uint8_t> block_valid(sparse_vertices_.size(), 1);
    work.damped_Hrm_Hmm_inv.setZero(dense_size, sparse_size);
    const auto PrepareSparseHrmHmminv = [&](uint32_t i) {
        const auto vertex = sparse_vertices_[i];
        const int32_t index = vertex->ColIndex();
        const int32_t dim = vertex->GetIncrementDimension();
        const auto local_hessian = hessian.block(index, index, dim, dim);
        work.all_damped_Hmm[i] = local_hessian;
        auto &inverse = work.all_damped_Hmm_inv[i];

        // Retain accurate full-rank solves, including small diagonal blocks.
        const auto ldlt = local_hessian.ldlt();
        bool invertible = ldlt.info() == Eigen::Success && ldlt.isPositive();
        if (invertible) {
            inverse = ldlt.solve(TMat<Scalar>::Identity(dim, dim));
            invertible = inverse.allFinite() &&
                         (local_hessian * inverse).isApprox(TMat<Scalar>::Identity(dim, dim), Scalar(100) * dim * Eigen::NumTraits<Scalar>::epsilon());
        }

        // Use one retained eigenspace for singular-block elimination and recovery.
        if (!invertible) {
            Eigen::SelfAdjointEigenSolver<TMat<Scalar>> eigen_solver(local_hessian);
            if (eigen_solver.info() != Eigen::Success) {
                block_valid[i] = 0;
                return;
            }
            const auto &values = eigen_solver.eigenvalues();
            const Scalar tolerance = Scalar(10) * dim * Eigen::NumTraits<Scalar>::epsilon() * values.cwiseAbs().maxCoeff();
            if (values(0) < -tolerance) {
                block_valid[i] = 0;
                return;
            }
            TVec<Scalar> inverse_values(dim);
            for (int32_t j = 0; j < dim; ++j) {
                inverse_values(j) = values(j) > tolerance ? Scalar(1) / values(j) : Scalar(0);
            }
            inverse.noalias() = eigen_solver.eigenvectors() * inverse_values.asDiagonal() * eigen_solver.eigenvectors().transpose();
        }
        block_valid[i] = inverse.allFinite();
        work.damped_Hrm_Hmm_inv.middleCols(index - dense_size, dim).noalias() = hessian.block(0, index, dense_size, dim) * inverse;
    };

    // Build sparse Hessian blocks and elimination products.
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, sparse_vertices_.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            PrepareSparseHrmHmminv(i);
        }
    });
#else
    for (uint32_t i = 0; i < sparse_vertices_.size(); ++i) {
        PrepareSparseHrmHmminv(i);
    }
#endif

    // Report recoverable factorization failures before forming the Schur system.
    work.numerical_failure = std::find(block_valid.begin(), block_valid.end(), 0) != block_valid.end();
    RETURN_FALSE_IF(work.numerical_failure);

    // Form the Schur complement before resizing.
    if (sparse_size > 0) {
        hessian.topLeftCorner(dense_size, dense_size).noalias() -= work.damped_Hrm_Hmm_inv * hessian.bottomLeftCorner(sparse_size, dense_size);
        bias.head(dense_size).noalias() -= work.damped_Hrm_Hmm_inv * bias.tail(sparse_size);
        hessian.conservativeResize(dense_size, dense_size);
        bias.conservativeResize(dense_size);
    }

    work.damp_lambda = damp_lambda;
    work.numerical_failure = !hessian.allFinite() || !bias.allFinite();
    return !work.numerical_failure;
}

template bool Graph<float>::ConstructFullSizeHessianAndBias();
template bool Graph<double>::ConstructFullSizeHessianAndBias();
template bool Graph<float>::MarginalizeSparseVerticesInHessianAndBias(float, TMat<float> &, TVec<float> &);
template bool Graph<double>::MarginalizeSparseVerticesInHessianAndBias(double, TMat<double> &, TVec<double> &);

}  // namespace slam_solver
