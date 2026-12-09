#ifndef _GENERAL_GRAPH_OPTIMIZOR_GRAPH_H_
#define _GENERAL_GRAPH_OPTIMIZOR_GRAPH_H_

#include "edge.h"
#include "vertex.h"

#include "basic_type.h"

#include "memory"
#include "vector"

namespace slam_solver {

/* Class Graph Declaration. */
template <typename Scalar>
class Graph {

public:
    enum class LinearSystemType {
        kHessianBias = 0,
        kJacobianResidual = 1,
    };

    enum class DampingScaleType {
        kIdentity = 0,
        kJacobianColumnNorm = 1,
    };

    struct Options {
        LinearSystemType kLinearSystemType = LinearSystemType::kHessianBias;
        bool kUsePrior = false;
        Scalar kJacobianResidualRankTolerance = Eigen::NumTraits<Scalar>::dummy_precision();
        DampingScaleType kDampingScaleType = DampingScaleType::kJacobianColumnNorm;
        // c = clip(diag(J^T J), min, max); damping is lambda * diag(c).
        Scalar kMinDampingDiagonal = 1e-10;
        Scalar kMaxDampingDiagonal = 1e32;
    };

    struct JacobianResidualEdgeLayout {
        // Global and block-local residual row offsets.
        int32_t block_index = -1;
        int32_t row_offset = 0;
        int32_t global_row_offset = 0;
    };

    struct SparseJacobianLayout {
        // Residual rows for one sparse vertex.
        Vertex<Scalar> *vertex = nullptr;
        std::vector<int32_t> residual_rows;
    };

    struct JacobianResidualStructure {
        // Residual row layout for the current linearization.
        std::vector<JacobianResidualEdgeLayout> edge_layout;
        std::vector<SparseJacobianLayout> sparse_blocks;
        int32_t dense_rows = 0;
    };

    struct SparseJacobianElimination {
        // [E_i | e_i], including residual-only rows.
        TMat<Scalar> reduced_factor;

        // QR-retained factors for sparse back substitution.
        TMat<Scalar> working_jacobian;
        TMat<Scalar> working_rhs;
        int32_t rank = 0;
    };

    struct LinearizedSystem {
        // Undamped Hessian and bias.
        TMat<Scalar> hessian;
        TVec<Scalar> bias;

        // Dense Jacobian columns and residuals.
        TMat<Scalar> jacobian;
        TVec<Scalar> residual;

        // Local sparse factors [A_i | r_i].
        std::vector<TMat<Scalar>> sparse_factors;

        // Full-system diagonal.
        TVec<Scalar> diagonal;
        bool valid = false;
    };

    struct DampingDiagonalCache {
        // Damping diagonal reused across lambda retries.
        TVec<Scalar> diagonal;
        bool valid = false;
    };

    struct DampedSystem {
        DampingDiagonalCache diagonal_cache;
        Scalar damp_lambda = 0;

        // Reduced system: H dx = b or J dx = -r.
        TMat<Scalar> reduced_matrix;
        TVec<Scalar> reduced_rhs;

        // Damped sparse Hessian blocks.
        std::vector<TMat<Scalar>> all_damped_Hmm;

        // Shared inverse or pseudoinverse for elimination and back substitution.
        std::vector<TMat<Scalar>> all_damped_Hmm_inv;

        // Schur elimination product Hrm * Hmm(lambda)^-1.
        TMat<Scalar> damped_Hrm_Hmm_inv;

        // QR elimination workspace.
        std::vector<SparseJacobianElimination> sparse_blocks;
        bool valid = false;
        // Factorization failure that may recover with stronger damping.
        bool numerical_failure = false;
    };

    Graph(): Graph(50) {}
    explicit Graph(uint32_t reserved_vertex_num);
    virtual ~Graph() = default;

    void Clear();
    void VerticesInformation(bool show_sparse_vertices_info = false);
    void EdgesInformation();

    // Add vertices and edges for this graph.
    bool AddVertex(Vertex<Scalar> *vertex, bool is_dense_vertex = true);
    bool AddVertexWithCheck(Vertex<Scalar> *vertex, bool is_dense_vertex = true);
    bool AddEdge(Edge<Scalar> *edge);
    bool AddEdgeWithCheck(Edge<Scalar> *edge);

    // Get size of vertices and edges.
    int32_t VertexNum() const { return dense_vertices_.size() + sparse_vertices_.size(); }
    int32_t EdgeNum() const { return edges_.size(); }

    // Sort all vertices in incremental function.
    void SortVertices(bool statis_size_of_residual = false);

    // Update and roll back all vertices.
    void UpdateAllVertices(const TVec<Scalar> &delta_x);
    void RollBackAllVertices();

    // Compute residual for all edges and jacobian for all vertices and edges.
    Scalar ComputeResidualForAllEdges();
    void ComputeJacobiansForAllEdges();

    // Uses precomputed edge residuals and Jacobians.
    bool ConstructIncrementalFunction();
    bool PrepareDampedSystem(Scalar damp_lambda);

    // Sparse back-substitution equations.
    bool ComputeSparseLinearRhs(uint32_t index, const TVec<Scalar> &dense_dx, TVec<Scalar> &rhs) const;
    const TMat<Scalar> &SparseLinearMatrix(uint32_t index) const;

    // Undamped model operations.
    bool ComputeLinearizedBias(TVec<Scalar> &bias) const;
    Scalar ComputeLinearizedQuadraticForm(const TVec<Scalar> &dx) const;
    Scalar ComputeLinearizedCostReduction(const TVec<Scalar> &dx) const;

    // Construct incremental function with full size.
    // Dense J/r in edge order, then prior; sparse A_i/r_i are stored locally.
    bool ConstructFullSizeJacobianAndResidual();
    bool MaterializeFullSizeJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual) const;
    bool ConstructFullSizeHessianAndBias();

    // Dampen and reduce the supplied full H/b system.
    bool MarginalizeSparseVerticesInHessianAndBias(Scalar damp_lambda, TMat<Scalar> &hessian, TVec<Scalar> &bias);

    // QR sparse elimination; zero damping is used for marginalization.
    bool MarginalizeSparseVerticesInJacobianAndResidual(Scalar damp_lambda, TMat<Scalar> &jacobian, TVec<Scalar> &residual);

    // Reference of member variables.
    Options &options() { return options_; }
    std::vector<Vertex<Scalar> *> &dense_vertices() { return dense_vertices_; }
    std::vector<Vertex<Scalar> *> &sparse_vertices() { return sparse_vertices_; }
    std::vector<Edge<Scalar> *> &edges() { return edges_; }
    TMat<Scalar> &hessian() { return linearized_system_.hessian; }
    TVec<Scalar> &bias() { return linearized_system_.bias; }
    TMat<Scalar> &jacobian() { return linearized_system_.jacobian; }
    TVec<Scalar> &residual() { return linearized_system_.residual; }
    TMat<Scalar> &prior_hessian() { return prior_hessian_; }
    TVec<Scalar> &prior_bias() { return prior_bias_; }
    TMat<Scalar> &prior_jacobian() { return prior_jacobian_; }
    TMat<Scalar> &prior_jacobian_t_inv() { return prior_jacobian_t_inv_; }
    TVec<Scalar> &prior_residual() { return prior_residual_; }
    // Const reference of member variables.
    const Options &options() const { return options_; }
    const LinearizedSystem &linearized_system() const { return linearized_system_; }
    const JacobianResidualStructure &jacobian_residual_structure() const { return jacobian_residual_structure_; }
    const DampedSystem &damped_system() const { return damped_system_; }
    const TVec<Scalar> &linearization_diagonal() const { return linearized_system_.diagonal; }
    const TVec<Scalar> &damping_diagonal() const { return damped_system_.diagonal_cache.diagonal; }
    const std::vector<Vertex<Scalar> *> &dense_vertices() const { return dense_vertices_; }
    const std::vector<Vertex<Scalar> *> &sparse_vertices() const { return sparse_vertices_; }
    const std::vector<Edge<Scalar> *> &edges() const { return edges_; }
    const int32_t &full_size_of_dense_vertices() const { return full_size_of_dense_vertices_; }
    const int32_t &full_size_of_sparse_vertices() const { return full_size_of_sparse_vertices_; }
    const int32_t &full_size_of_residuals() const { return full_size_of_residuals_; }
    const TMat<Scalar> &hessian() const { return linearized_system_.hessian; }
    const TVec<Scalar> &bias() const { return linearized_system_.bias; }
    const TMat<Scalar> &jacobian() const { return linearized_system_.jacobian; }
    const TVec<Scalar> &residual() const { return linearized_system_.residual; }
    const TMat<Scalar> &prior_hessian() const { return prior_hessian_; }
    const TVec<Scalar> &prior_bias() const { return prior_bias_; }
    const TMat<Scalar> &prior_jacobian() const { return prior_jacobian_; }
    const TMat<Scalar> &prior_jacobian_t_inv() const { return prior_jacobian_t_inv_; }
    const TVec<Scalar> &prior_residual() const { return prior_residual_; }

private:
    // Linearization state and row layout.
    void InvalidateLinearizedSystem();
    void BuildJacobianResidualRowLayout();

    // Damping diagonal construction.
    bool ComputeDampingDiagonal(Eigen::Ref<const TVec<Scalar>> diagonal, TVec<Scalar> &damping_diagonal) const;
    bool UpdateDampingDiagonal();

    // Full Jacobian projection.
    TVec<Scalar> MultiplyJacobian(const TVec<Scalar> &dx) const;

    // Options and linear-system state.
    Options options_;
    JacobianResidualStructure jacobian_residual_structure_;
    LinearizedSystem linearized_system_;
    DampedSystem damped_system_;

    // Manage vertices and edges in this graph.
    // When construct incremental function, sparse vertices will be marginalized.
    std::vector<Vertex<Scalar> *> dense_vertices_ = {};
    std::vector<Vertex<Scalar> *> sparse_vertices_ = {};
    std::vector<Edge<Scalar> *> edges_ = {};

    // Statis size of vertices with two different types.
    int32_t full_size_of_dense_vertices_ = 0;
    int32_t full_size_of_sparse_vertices_ = 0;
    int32_t full_size_of_residuals_ = 0;

    // H_p = J_p^T J_p, b_p = -J_p^T r_p.
    // Prior information.
    TMat<Scalar> prior_hessian_;
    TVec<Scalar> prior_bias_;
    TMat<Scalar> prior_jacobian_;
    TMat<Scalar> prior_jacobian_t_inv_;
    TVec<Scalar> prior_residual_;
};

}  // namespace slam_solver

#endif
