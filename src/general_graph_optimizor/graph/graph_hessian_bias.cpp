#include "graph.h"

#include "slam_operations.h"

#include "cmath"
#include "unordered_map"

#ifdef ENABLE_TBB_PARALLEL
#include "tbb/tbb.h"
#endif

namespace slam_solver {

// Construct incremental function with full size.
template <typename Scalar>
void Graph<Scalar>::ConstructFullSizeHessianAndBias() {
    linearization_valid_ = false;
    damping_diagonal_valid_ = false;
    damped_system_.valid = false;
    // H = sum J_i^T W_i J_i, b = -sum J_i^T W_i r_i; W_i = rho'(s_i) Omega_i.
    const int32_t size = full_size_of_dense_vertices_ + full_size_of_sparse_vertices_;
    hessian_.setZero(size, size);
    bias_.setZero(size);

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
                        (*lockers)[col_index_j]->lock();
                        hessian.block(col_index_i, col_index_j, dim_i, dim_j).noalias() += sub_hessian;
                        hessian.block(col_index_j, col_index_i, dim_j, dim_i).noalias() += sub_hessian.transpose();
                        (*lockers)[col_index_j]->unlock();
                    }
                }
            }
        }
    };

    // Parallel do construction.
    Reductor r(&edges_, hessian_, bias_, &lockers_for_hessian);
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
            bias_.segment(col_index_i, dim_i).noalias() -= Jt_S_w * edge->residual();

            // Fill hessian diagnal with J.t * S * w * J.
            sub_hessian = Jt_S_w * jacobians_in_edge[i];
            hessian_.block(col_index_i, col_index_i, dim_i, dim_i).noalias() += sub_hessian;

            for (uint32_t j = i + 1; j < vertex_num; ++j) {
                CONTINUE_IF(vertices_in_edge[j]->IsFixed());
                const int32_t col_index_j = vertices_in_edge[j]->ColIndex();
                const int32_t dim_j = vertices_in_edge[j]->GetIncrementDimension();

                // Fill hessian diagnal with J.t * S * w * J.
                sub_hessian = Jt_S_w * jacobians_in_edge[j];
                hessian_.block(col_index_i, col_index_j, dim_i, dim_j).noalias() += sub_hessian;
                hessian_.block(col_index_j, col_index_i, dim_j, dim_i).noalias() += sub_hessian.transpose();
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
        hessian_.topLeftCorner(tmp_prior_hessian.rows(), tmp_prior_hessian.cols()).noalias() += tmp_prior_hessian;
        bias_.head(tmp_prior_bias.rows()).noalias() += tmp_prior_bias;
    }
    linearization_diagonal_ = hessian_.diagonal();
    linearization_type_ = LinearSystemType::kHessianBias;
    linearization_valid_ = linearization_diagonal_.allFinite();
}

// Marginalize sparse vertices in incremental function.
template <typename Scalar>
void Graph<Scalar>::MarginalizeSparseVerticesInHessianAndBias(TMat<Scalar> &hessian, TVec<Scalar> &bias) {
    damped_system_.valid = false;

    // [Hdd Hds; Hsd Hss], [bd; bs]; Hss is block diagonal.
    // Dense vertices should be kept, and sparse vertices should be marginalized.
    const uint32_t reverse = full_size_of_dense_vertices_;
    const uint32_t marg = full_size_of_sparse_vertices_;

    // Calculate inverse of Hmm to get Hrm * Hmm_inv.
    TMat<Scalar> Hrm_Hmm_inv = TMat<Scalar>::Zero(reverse, marg);
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, sparse_vertices_.size()), [&](tbb::blocked_range<uint32_t> range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            auto &vertex = sparse_vertices_[i];
            const int32_t index = vertex->ColIndex();
            const int32_t dim = vertex->GetIncrementDimension();

            const TMat<Scalar> &&sub_hessian = hessian_.block(index, index, dim, dim);
            const TMat<Scalar> sub_hessian_inverse = sub_hessian.inverse();
            if (std::fabs((sub_hessian * sub_hessian_inverse)(0, 0) - 1.0) < 0.1) {
                Hrm_Hmm_inv.block(0, index - reverse, reverse, dim) = hessian_.block(0, index, reverse, dim) * sub_hessian_inverse;
            } else {
                Hrm_Hmm_inv.block(0, index - reverse, reverse, dim).setZero();
            }
        }
    });
#else   // ENABLE_TBB_PARALLEL
    for (const auto &vertex: sparse_vertices_) {
        const int32_t index = vertex->ColIndex();
        const int32_t dim = vertex->GetIncrementDimension();

        const TMat<Scalar> &&sub_hessian = hessian_.block(index, index, dim, dim);
        const TMat<Scalar> sub_hessian_inverse = sub_hessian.inverse();
        if (std::fabs((sub_hessian * sub_hessian_inverse)(0, 0) - 1.0) < 0.1) {
            Hrm_Hmm_inv.block(0, index - reverse, reverse, dim) = hessian_.block(0, index, reverse, dim) * sub_hessian_inverse;
        } else {
            Hrm_Hmm_inv.block(0, index - reverse, reverse, dim).setZero();
        }
    }
#endif  // end of ENABLE_TBB_PARALLEL

    // H_red = Hdd - Hds Hss^-1 Hsd; b_red = bd - Hds Hss^-1 bs.
    // Calculate schur complement.
    // subH = Hrr - Hrm_Hmm_inv * Hmr.
    // subb = br - Hrm_Hmm_inv * bm.
    hessian = hessian_.block(0, 0, reverse, reverse) - Hrm_Hmm_inv * hessian_.block(reverse, 0, marg, reverse);
    bias = bias_.segment(0, reverse) - Hrm_Hmm_inv * bias_.segment(reverse, marg);
}

template <typename Scalar>
bool Graph<Scalar>::PrepareDampedHessianBiasSystem(Scalar lambda) {
    const int32_t dense_size = full_size_of_dense_vertices_;
    const int32_t sparse_size = full_size_of_sparse_vertices_;
    auto &work = damped_system_;
    work.hessian = hessian_.topLeftCorner(dense_size, dense_size);
    work.bias = bias_.head(dense_size);
    for (int32_t i = 0; i < dense_size; ++i) {
        work.hessian(i, i) += lambda * damping_diagonal_(i);
    }
    work.sparse_hessians.resize(sparse_vertices_.size());
    work.sparse_elimination.setZero(dense_size, sparse_size);
    const auto prepare_sparse = [&](uint32_t i) {
        const auto vertex = sparse_vertices_[i];
        const int32_t index = vertex->ColIndex();
        const int32_t dim = vertex->GetIncrementDimension();
        auto &local_hessian = work.sparse_hessians[i];
        local_hessian = hessian_.block(index, index, dim, dim);
        for (int32_t j = 0; j < dim; ++j) {
            local_hessian(j, j) += lambda * damping_diagonal_(index + j);
        }
        const TMat<Scalar> inverse = local_hessian.inverse();
        if (std::fabs((local_hessian * inverse)(0, 0) - Scalar(1)) < Scalar(0.1)) {
            work.sparse_elimination.middleCols(index - dense_size, dim).noalias() = hessian_.block(0, index, dense_size, dim) * inverse;
        }
    };
#ifdef ENABLE_TBB_PARALLEL
    tbb::parallel_for(tbb::blocked_range<uint32_t>(0, sparse_vertices_.size()), [&](const tbb::blocked_range<uint32_t> &range) {
        for (uint32_t i = range.begin(); i < range.end(); ++i) {
            prepare_sparse(i);
        }
    });
#else
    for (uint32_t i = 0; i < sparse_vertices_.size(); ++i) {
        prepare_sparse(i);
    }
#endif
    // H_red = Hdd(lambda) - Hds Hmm(lambda)^-1 Hsd.
    if (sparse_size > 0) {
        work.hessian.noalias() -= work.sparse_elimination * hessian_.bottomLeftCorner(sparse_size, dense_size);
        work.bias.noalias() -= work.sparse_elimination * bias_.tail(sparse_size);
    }
    return work.hessian.allFinite() && work.bias.allFinite();
}

template bool Graph<float>::PrepareDampedHessianBiasSystem(float);
template bool Graph<double>::PrepareDampedHessianBiasSystem(double);
template void Graph<float>::ConstructFullSizeHessianAndBias();
template void Graph<double>::ConstructFullSizeHessianAndBias();
template void Graph<float>::MarginalizeSparseVerticesInHessianAndBias(TMat<float> &, TVec<float> &);
template void Graph<double>::MarginalizeSparseVerticesInHessianAndBias(TMat<double> &, TVec<double> &);

}  // namespace slam_solver
