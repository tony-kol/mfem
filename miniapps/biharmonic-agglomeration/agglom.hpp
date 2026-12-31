// Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

#ifndef MFEM_MG_AGGLOM_HPP
#define MFEM_MG_AGGLOM_HPP

#include "mfem.hpp"

#include <memory>
#include <vector>

namespace mfem
{

/** All agglomerates, on every level, are contiguous, i.e. connected through edges
    of the mesh; see PartitionMesh().

    If @a paraview_vis is true, the agglomerates are saved in
    paraview/agglomerates: the field "agglomerate" is, on each fine element, the
    index of the agglomerate it belongs to. With more than two levels, the fields
    "agglomerate_2", "agglomerate_3", ... show the agglomerates of agglomerates,
    from finer to coarser. */
std::vector<std::vector<std::vector<int>>> Agglomerate(Mesh &mesh, int ncoarse, int num_levels,
                                                       bool paraview_vis = false);

/** @brief A level of the agglomeration multigrid: its elements, faces, and dofs.

    The elements of the finest level are those of the mesh. The elements of the
    other levels are agglomerates of elements of the next finer level.

    The dofs are

    - the value and the gradient at each vertex of the level. On all but the finest
      level, these are the vertices where three or more elements meet, counting
      the exterior of the domain as one, with a few additional ones;
    - on each face that is not straight, the moment int_L eta du/deta ds, where L
      is the face, i.e. a polyline of mesh edges between two adjacent vertices of
      the level, and eta is the coordinate orthogonal to its chord. The faces of
      the finest level are the mesh edges, so there are no moments there. */
class AgglomerationLevel
{
public:
   struct Face
   {
      std::vector<int> line;       ///< Mesh vertices, from one end to the other.
      int elements[2] = {-1, -1};  ///< Second one is < 0 on the domain boundary.
      int moment_dof = -1;         ///< The moment, or -1 if it is not a dof.
   };

private:
   const Mesh *mesh = nullptr;
   int num_elements = 0, num_dofs = 0, num_moment_dofs = 0;
   std::vector<Face> faces;

   /** For each mesh vertex v, the entries 3*v (value), 3*v+1, 3*v+2 (gradient)
       are the dofs at v, or -1 if v is not a vertex of this level, or if they are
       essential. */
   Array<int> vertex_dofs;

public:
   /// Empty level, to be set by Coarsen()
   AgglomerationLevel() = default;

   /** @brief The finest level.

       @param[in] fes            Reduced HCT space, on a single MPI rank.
       @param[in] ess_tdof_list  Essential dofs: prolongations are zero there. */
   AgglomerationLevel(const FiniteElementSpace &fes,
                      const Array<int> &ess_tdof_list);

   int GetNumDofs() const { return num_dofs; }

   /// Number of dofs that are moments. They are numbered after the others.
   int GetNumMomentDofs() const { return num_moment_dofs; }

   /** @brief Set @a coarse to the level whose elements are @a agglomerates, and
       return the prolongation from it to this level.

       On the coarse faces, the prolongation interpolates z(xi) + eta w(xi,eta),
       i.e. its values and gradients at the vertices, and its moments on the
       faces, of this level. It minimizes the energy in the interior of the
       agglomerates. Its range contains all quadratic polynomials, up to the
       essential boundary conditions.

       @param[in]  A             The matrix on this level. On the finest one, it
                                 can be with or without elimination of the
                                 essential dofs.
       @param[in]  agglomerates  Lists of the elements of each agglomerate.
       @param[out] coarse        The coarse level. */
   std::unique_ptr<SparseMatrix> Coarsen(
      const SparseMatrix &A, const std::vector<std::vector<int>> &agglomerates,
      AgglomerationLevel &coarse) const;
};

/** @brief Multigrid based on element agglomeration, for the biharmonic
    problem discretized with reduced HCT elements.

    Level 0 is the coarsest level, where a direct solver is used. The type of the
    cycle and the number of smoothing steps on the other levels can be set with
    SetCycleType(); the preconditioner is symmetric if there are as many pre- as
    post-smoothing steps.

    All prolongations and smoothers, and all operators except for the finest one,
    are owned. */
class AgglomerationMultigrid : public Multigrid
{
private:
   Array<int> num_moment_dofs; // on each level

public:
   /// Smoothers on all levels but the coarsest one
   enum SmootherType { GAUSS_SEIDEL = 0 };

   /** @param[in] fes              The fine space, on a single MPI rank.
       @param[in] Af               The fine matrix, after elimination of the
                                   essential dofs. Not owned.
       @param[in] ess_tdof_list    Essential dofs of the fine space.
       @param[in] ncoarse          Number of elements, of the next finer
                                   level, per agglomerate.
       @param[in] num_levels       Number of levels, at least 2.
       @param[in] smoother_choice  See SmootherType.
       @param[in] paraview_vis     Save the agglomerates, see Agglomerate(). */
   AgglomerationMultigrid(FiniteElementSpace &fes, SparseMatrix &Af,
                          const Array<int> &ess_tdof_list, int ncoarse,
                          int num_levels, int smoother_choice, bool paraview_vis);

   /// Number of dofs of a coarse level at its vertices (values and gradients)
   int GetNumCoarseVertexDofs(int level = 0) const
   { return operators[level]->Height() - num_moment_dofs[level]; }

   /// Number of dofs of a coarse level that are moments on its faces
   int GetNumCoarseMomentDofs(int level = 0) const
   { return num_moment_dofs[level]; }
};
} // namespace mfem

#endif // MFEM_MG_AGGLOM_HPP
