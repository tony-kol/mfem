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

#include <vector>

namespace mfem
{

/** If @a paraview_vis is true, the agglomerates of the finest level are saved in
    paraview/agglomerates: the field "agglomerate" is, on each fine element, the
    index of the agglomerate it belongs to. */
std::vector<std::vector<std::vector<int>>> Agglomerate(Mesh &mesh, int ncoarse, int num_levels,
                                                       bool paraview_vis = false);

/** @brief Prolongation from the coarse space defined by @a agglomerates to the
    reduced HCT space @a fes.

    The coarse dofs are

    - the value and the gradient at each coarse vertex, i.e. at the vertices where
      three or more agglomerates meet, counting the exterior of the domain as one;
    - on each coarse face (the polyline L between two adjacent coarse vertices)
      that is not straight, the moment int_L eta du/deta ds, where eta is the
      coordinate orthogonal to the chord.

    The prolongation is z(xi) + eta w(xi,eta) on the coarse faces, and minimizes
    the energy in the interior of the agglomerates. Its range contains all
    quadratic polynomials, up to the essential boundary conditions.

    @param[in] fes            The fine space, on a single MPI rank.
    @param[in] Af             The fine matrix, with or without elimination of the
                              essential dofs.
    @param[in] ess_tdof_list  Essential dofs of the fine space: the prolongation
                              is zero there.
    @param[in] agglomerates   Lists of the elements of each agglomerate.
    @param[out] num_moment_dofs  If not null, the number of coarse dofs that are
                                 moments. They are numbered after the others.
    @return The prolongation, owned by the caller. */
SparseMatrix *AgglomerationProlongation(
   FiniteElementSpace &fes, const SparseMatrix &Af,
   const Array<int> &ess_tdof_list,
   const std::vector<std::vector<int>> &agglomerates,
   int *num_moment_dofs = nullptr);

/** @brief Two-level multigrid based on element agglomeration, for the biharmonic
    problem discretized with reduced HCT elements.

    The coarse problem is solved with a direct solver. The number of smoothing
    steps on the fine level can be set with SetCycleType(); the preconditioner is
    symmetric if there are as many pre- as post-smoothing steps. */
class AgglomerationMultigrid : public Multigrid
{
private:
   int num_moment_dofs = 0;

public:
   /// Smoothers on the fine level
   enum SmootherType { GAUSS_SEIDEL = 0 };

   /** @param[in] fes              The fine space, on a single MPI rank.
       @param[in] Af               The fine matrix, after elimination of the
                                   essential dofs. Not owned.
       @param[in] ess_tdof_list    Essential dofs of the fine space.
       @param[in] ncoarse          Number of fine elements per agglomerate.
       @param[in] num_levels       Number of levels: must be 2.
       @param[in] smoother_choice  See SmootherType.
       @param[in] paraview_vis     Save the agglomerates, see Agglomerate(). */
   AgglomerationMultigrid(FiniteElementSpace &fes, SparseMatrix &Af,
                          const Array<int> &ess_tdof_list, int ncoarse,
                          int num_levels, int smoother_choice, bool paraview_vis);

   /// Number of coarse dofs at the coarse vertices (values and gradients)
   int GetNumCoarseVertexDofs() const
   { return prolongations[0]->Width() - num_moment_dofs; }

   /// Number of coarse dofs that are moments on the coarse faces
   int GetNumCoarseMomentDofs() const { return num_moment_dofs; }
};
} // namespace mfem

#endif // MFEM_MG_AGGLOM_HPP
