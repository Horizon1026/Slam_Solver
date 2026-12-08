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

    struct SparseJacobianBlock {
        Vertex<Scalar> *vertex = nullptr;
        // Dense columns used when eliminating A_i.
        std::vector<Vertex<Scalar> *> dense_vertices;
        std::vector<int32_t> dense_column_offsets;
        std::vector<int32_t> residual_rows;
        // [A_i | r_i]; B_i is gathered from jacobian_ by residual_rows.
        TMat<Scalar> factor;
        // [E_i | e_i], including residual-only rows.
        TMat<Scalar> reduced_factor;
        // Minimum-norm dx_sparse = back_substitution * [dx_dense_local; 1].
        TMat<Scalar> back_substitution;
        TMat<Scalar> working_jacobian;
        TMat<Scalar> working_rhs;
        int32_t rank = 0;
    };

    struct JacobianResidualSystem {
        std::vector<SparseJacobianBlock> sparse_blocks;
        bool valid = false;
        bool eliminated = false;
    };

    struct DampedSystem {
        LinearSystemType type = LinearSystemType::kHessianBias;
        Scalar lambda = 0;
        // Dense system after sparse elimination.
        TMat<Scalar> hessian;
        TVec<Scalar> bias;
        TMat<Scalar> jacobian;
        TVec<Scalar> residual;
        std::vector<TMat<Scalar>> sparse_hessians;
        TMat<Scalar> sparse_elimination;
        bool valid = false;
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
    bool PrepareDampedSystem(Scalar lambda);
    bool PrepareJacobianResidualStructure();

    // Construct incremental function with full size.
    // Dense J/r in edge order, then prior; sparse A_i/r_i are stored locally.
    bool ConstructFullSizeJacobianAndResidual();
    bool MaterializeFullSizeJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual) const;
    void ConstructFullSizeHessianAndBias();

    // Marginalize sparse vertices in incremental function.
    void MarginalizeSparseVerticesInHessianAndBias(TMat<Scalar> &hessian, TVec<Scalar> &bias);

    // QR elimination; lambda=0 is used for permanent marginalization.
    bool MarginalizeSparseVerticesInJacobianAndResidual(TMat<Scalar> &jacobian, TVec<Scalar> &residual, Scalar lambda = 0);
    bool BackSubstituteSparseVertices(const TVec<Scalar> &dense_dx, TVec<Scalar> &full_dx) const;

    Options &options() { return options_; }
    // Reference of member variables.
    std::vector<Vertex<Scalar> *> &dense_vertices() { return dense_vertices_; }
    std::vector<Vertex<Scalar> *> &sparse_vertices() { return sparse_vertices_; }
    std::vector<Edge<Scalar> *> &edges() { return edges_; }
    TMat<Scalar> &hessian() { return hessian_; }
    TVec<Scalar> &bias() { return bias_; }
    TMat<Scalar> &jacobian() { return jacobian_; }
    TVec<Scalar> &residual() { return residual_; }
    TMat<Scalar> &prior_hessian() { return prior_hessian_; }
    TVec<Scalar> &prior_bias() { return prior_bias_; }
    TMat<Scalar> &prior_jacobian() { return prior_jacobian_; }
    TMat<Scalar> &prior_jacobian_t_inv() { return prior_jacobian_t_inv_; }
    TVec<Scalar> &prior_residual() { return prior_residual_; }

    const Options &options() const { return options_; }
    const JacobianResidualSystem &jacobian_residual_system() const { return jacobian_residual_system_; }
    const DampedSystem &damped_system() const { return damped_system_; }
    const TVec<Scalar> &linearization_diagonal() const { return linearization_diagonal_; }
    const TVec<Scalar> &damping_diagonal() const { return damping_diagonal_; }
    // Const reference of member variables.
    const std::vector<Vertex<Scalar> *> &dense_vertices() const { return dense_vertices_; }
    const std::vector<Vertex<Scalar> *> &sparse_vertices() const { return sparse_vertices_; }
    const std::vector<Edge<Scalar> *> &edges() const { return edges_; }
    const int32_t &full_size_of_dense_vertices() const { return full_size_of_dense_vertices_; }
    const int32_t &full_size_of_sparse_vertices() const { return full_size_of_sparse_vertices_; }
    const int32_t &full_size_of_residuals() const { return full_size_of_residuals_; }
    const TMat<Scalar> &hessian() const { return hessian_; }
    const TVec<Scalar> &bias() const { return bias_; }
    const TMat<Scalar> &jacobian() const { return jacobian_; }
    const TVec<Scalar> &residual() const { return residual_; }
    const TMat<Scalar> &prior_hessian() const { return prior_hessian_; }
    const TVec<Scalar> &prior_bias() const { return prior_bias_; }
    const TMat<Scalar> &prior_jacobian() const { return prior_jacobian_; }
    const TMat<Scalar> &prior_jacobian_t_inv() const { return prior_jacobian_t_inv_; }
    const TVec<Scalar> &prior_residual() const { return prior_residual_; }

private:
    struct JacobianResidualVertexLayout {
        Vertex<Scalar> *vertex;
        int32_t dimension;
        int32_t column;
        bool fixed;
    };
    struct JacobianResidualEdgeLayout {
        Edge<Scalar> *edge;
        int32_t rows;
        int32_t block_index;
        int32_t row_offset;
        int32_t global_row_offset;
        std::vector<Vertex<Scalar> *> vertices;

        // -1: fixed; otherwise a dense column or local sparse column.
        std::vector<int32_t> columns;
    };
    bool JacobianResidualStructureMatches() const;
    bool UpdateDampingDiagonal();
    bool PrepareDampedHessianBiasSystem(Scalar lambda);

    Options options_;
    DampedSystem damped_system_;
    TVec<Scalar> linearization_diagonal_;
    TVec<Scalar> damping_diagonal_;
    LinearSystemType linearization_type_ = LinearSystemType::kHessianBias;
    bool linearization_valid_ = false;
    bool damping_diagonal_valid_ = false;
    DampingScaleType cached_damping_scale_type_ = DampingScaleType::kJacobianColumnNorm;
    Scalar cached_min_damping_diagonal_ = 0;
    Scalar cached_max_damping_diagonal_ = 0;
    JacobianResidualSystem jacobian_residual_system_;
    std::vector<JacobianResidualVertexLayout> jacobian_residual_vertex_layout_;
    std::vector<JacobianResidualEdgeLayout> jacobian_residual_edge_layout_;
    int32_t jacobian_residual_dense_rows_ = 0;
    bool jacobian_residual_structure_valid_ = false;

    // Manage vertices and edges in this graph.
    // When construct incremental function, sparse vertices will be marginalized.
    std::vector<Vertex<Scalar> *> dense_vertices_ = {};
    std::vector<Vertex<Scalar> *> sparse_vertices_ = {};
    std::vector<Edge<Scalar> *> edges_ = {};

    // Statis size of vertices with two different types.
    int32_t full_size_of_dense_vertices_ = 0;
    int32_t full_size_of_sparse_vertices_ = 0;
    int32_t full_size_of_residuals_ = 0;

    // H dx = b; H = J^T J, b = -J^T r.
    // Hessian matrix and bias vector in incremantal function.
    TMat<Scalar> hessian_ = TMat3<Scalar>::Zero();
    TVec<Scalar> bias_ = TVec3<Scalar>::Zero();

    // J_dense dx_dense + J_sparse dx_sparse = -r; only J_dense is stored here.
    // Jacobian matrix and residual vector in incremental function.
    TMat<Scalar> jacobian_ = TMat3<Scalar>::Identity();
    TVec<Scalar> residual_ = TVec3<Scalar>::Zero();

    // H_p = J_p^T J_p, b_p = -J_p^T r_p.
    // Prior information and useful backup.
    TMat<Scalar> prior_hessian_;
    TVec<Scalar> prior_bias_;
    TMat<Scalar> prior_jacobian_;
    TMat<Scalar> prior_jacobian_t_inv_;
    TVec<Scalar> prior_residual_;
    TVec<Scalar> backup_prior_bias_;
    TVec<Scalar> backup_prior_residual_;
};

}  // namespace slam_solver

#endif
