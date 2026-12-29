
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


#include "agglom.hpp"
#include "partition.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>

using namespace std;

namespace mfem
{

namespace
{

/// Save the piecewise constant function "agglomerate", whose value on each
/// element is the index of the macro-element, in @a macros, it belongs to.
void SaveAgglomerates(Mesh &mesh, const std::vector<std::vector<int>> &macros)
{
   L2_FECollection fec(0, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);
   GridFunction agglomerate(&fes);
   for (size_t m = 0; m < macros.size(); m++)
   {
      for (int el : macros[m]) { agglomerate(el) = m; }
   }

   ParaViewDataCollection dc("agglomerates", &mesh);
   dc.SetPrefixPath("paraview");
   dc.RegisterField("agglomerate", &agglomerate);
   dc.Save();
}

} // namespace

std::vector<std::vector<std::vector<int>>> Agglomerate(Mesh &mesh, int ncoarse, int num_levels,
                                                       bool paraview_vis)
{
   const int ne = mesh.GetNE();

   const int ne_coarsest = ne / pow(ncoarse, num_levels-1);

   // const int num_partitions = std::ceil(std::log(ne)/std::log(ncoarse));

   std::cout << "number of fine elements: " << ne << std::endl;
   std::cout << "number of elements per macro elements: " << ncoarse << std::endl;
   std::cout << "number of coarsest level elements: " << ne_coarsest << std::endl;

   // E is a 3-dimensional data structure which describes how the mesh is partitioned at each level.
   // The first axis of E refers to each level. So E[i] is the partition information for level i. Note that the 
   // indexing goes from coarsest to finest. 
   // Let j be the index of a macro-element on level i. E[i][j] lists the indices of elements on level i+1 belonging to macro-element j.
   // 'E' data is formed using METIS partitioning. 

   std::vector<std::vector<std::vector<int>>> E(num_levels);


   DG_FECollection fec(0, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);

   // Partition the coarsest mesh.
   GridFunction p(&fes);
   p = 0;
   Array<int> partitioning = PartitionMesh(mesh, ne_coarsest, 4);
   for (int i = 0; i < p.Size(); ++i)
   {
      p[i] = partitioning[i];
   }

   // Store partitioning into E
   std::vector<int> coarse_vec;
   for (int i = 0; i < ne_coarsest; ++i)
   {
      coarse_vec.push_back(0);
   }
   E[0].push_back(coarse_vec);
   int total_new_macros = ne_coarsest;

   // Iterate through each level, and populate E. 
   int j = 1;
   int ej = ne_coarsest;
   std::vector<std::vector<int>> macro_el_last;
   while (j < num_levels)
   {
      // If j is >= num_partitions, but we still have not fully refined the mesh, resize E
      if(j >= num_levels+1){E.resize(E.size()+1);}

      // macro_elements is a data structure which, for each macro element idx i,
      // lists the indices of all the fine mesh elements which belong to it
      std::vector<std::vector<int>> macro_elements(total_new_macros);
      for (int i = 0; i < p.Size(); ++i)
      {
         int k = p[i];
         macro_elements[k].push_back(i);
      }

      // for each macro_element, partition it
      total_new_macros = 0;
      for (int e = 0; e < ej; ++e)
      {
         int num_fine_in_macro = macro_elements[e].size(); // number of fine elements in this macro element
         Array<int> subset(num_fine_in_macro);
         for (int i=0; i<num_fine_in_macro; i++) {subset[i] = macro_elements[e][i];}

         Array<int> partitioning = PartitionMesh(mesh, ncoarse, 3, subset); // partition this macro element

         // number elements this macro element was partitioned into
         int new_macros_in_subset = (j+1 != num_levels) ? partitioning.Max() + 1 : macro_elements[e].size(); 

         // fill in data structure E.
         for (int ip = 0; ip < partitioning.Size(); ++ip)
         {
            int i = partitioning[ip];
            p[subset[ip]] = i + total_new_macros;
         }
         std::vector<int> macro_vec;
         for (int k = 0; k < new_macros_in_subset; ++k) 
         {
            macro_vec.push_back(k + total_new_macros);
         }
         E[j].push_back(macro_vec);

         total_new_macros += new_macros_in_subset; // record number of elements in next level
      }
      j = j+1;
      ej = total_new_macros;

      // If at the finest level, form macro-elements data structure.
      if (j == num_levels)
      {
         int macro_elements_size = macro_elements.size();
         for (int ee = 0; ee < macro_elements_size; ee++)
         {
            macro_el_last.push_back(macro_elements[ee]);
         }
      }
   }

   // At finest level, fill in E using correct element indices.
   int num_macro_last_level = E[j-1].size();
   for(int i = 0; i < num_macro_last_level; i++)
   {
      int num_el_in_macro = E[j-1][i].size();
      for(int k = 0; k < num_el_in_macro; k++)
      {
         int bb = macro_el_last[i][k];
         E[j-1][i][k] = bb;
      }
      
   }

   if (paraview_vis) { SaveAgglomerates(mesh, E[j-1]); }

   return E;
}


namespace
{

/// Sparse row of the prolongation: pairs (coarse dof, coefficient).
using SparseRow = std::vector<std::pair<int, real_t>>;

/** @brief Split the polyline @a line at its vertex farthest from the chord [a,b]
    between its end points, until this distance is at most |b-a|.

    The interpolation on a coarse face uses coordinates scaled by the length of
    the chord, so it is undefined on closed polylines (a = b), and unstable if
    the chord is short compared to the polyline. The vertices where the polyline
    is split become additional coarse vertices. */
void SplitPolyline(const Mesh &mesh, const std::vector<int> &line,
                   std::vector<std::vector<int>> &faces)
{
   const real_t *a = mesh.GetVertex(line.front());
   const real_t *b = mesh.GetVertex(line.back());
   const real_t t[2] = {b[0] - a[0], b[1] - a[1]};
   const real_t tt = t[0]*t[0] + t[1]*t[1];

   int split = -1;
   real_t max_dist2 = tt;
   for (int i = 1; i + 1 < (int) line.size(); i++)
   {
      const real_t *c = mesh.GetVertex(line[i]);
      const real_t d[2] = {c[0] - a[0], c[1] - a[1]};
      real_t s = (tt > 0.0) ? (d[0]*t[0] + d[1]*t[1])/tt : 0.0;
      s = std::min(std::max(s, real_t(0.0)), real_t(1.0));
      const real_t r[2] = {d[0] - s*t[0], d[1] - s*t[1]};
      const real_t dist2 = r[0]*r[0] + r[1]*r[1];
      if (dist2 > max_dist2) { max_dist2 = dist2; split = i; }
   }

   if (split < 0) { faces.push_back(line); return; }
   SplitPolyline(mesh, {line.begin(), line.begin() + split + 1}, faces);
   SplitPolyline(mesh, {line.begin() + split, line.end()}, faces);
}

/** @brief Find the coarse faces of the agglomerates.

    The skeleton consists of the fine edges between different agglomerates, and
    of those on the domain boundary. The coarse vertices are the vertices where
    more than two skeleton edges meet, i.e. where three or more agglomerates meet
    (counting the exterior of the domain as one). They cut the skeleton into
    polylines, the coarse faces, see also SplitPolyline().

    Each face is shared by the agglomerates on its two sides, and is listed once.

    @param[in]  mesh         The fine mesh.
    @param[in]  part         Index of the agglomerate of each element.
    @param[out] faces        Vertices of each face, from one end to the other.
    @param[out] on_skeleton  Whether each vertex is on the skeleton. */
void FindCoarseFaces(const Mesh &mesh, const Array<int> &part,
                     std::vector<std::vector<int>> &faces,
                     Array<bool> &on_skeleton)
{
   // In 2D, edges and faces have the same numbers
   const int nv = mesh.GetNV(), nedges = mesh.GetNumFaces();
   std::vector<std::vector<int>> vertex_edges(nv); // skeleton edges only
   Array<int> ev;
   for (int e = 0; e < nedges; e++)
   {
      int el1, el2;
      mesh.GetFaceElements(e, &el1, &el2);
      if (el2 >= 0 && part[el1] == part[el2]) { continue; }
      mesh.GetEdgeVertices(e, ev);
      vertex_edges[ev[0]].push_back(e);
      vertex_edges[ev[1]].push_back(e);
   }

   on_skeleton.SetSize(nv);
   for (int v = 0; v < nv; v++) { on_skeleton[v] = !vertex_edges[v].empty(); }

   Array<bool> visited(nedges);
   visited = false;
   faces.clear();

   // Follow the skeleton from v, along edge e, to the next coarse vertex, or
   // back to v
   auto Trace = [&](const int v, int e)
   {
      std::vector<int> line(1, v);
      while (true)
      {
         visited[e] = true;
         mesh.GetEdgeVertices(e, ev);
         const int w = (ev[0] == line.back()) ? ev[1] : ev[0];
         line.push_back(w);
         const std::vector<int> &we = vertex_edges[w];
         if (w == v || we.size() != 2) { break; }
         e = (we[0] == e) ? we[1] : we[0];
      }
      SplitPolyline(mesh, line, faces);
   };

   // First the polylines between coarse vertices, then the remaining edges,
   // which form closed polylines without coarse vertices
   for (int pass = 0; pass < 2; pass++)
   {
      for (int v = 0; v < nv; v++)
      {
         if (pass == 0 && vertex_edges[v].size() <= 2) { continue; }
         for (int e : vertex_edges[v]) { if (!visited[e]) { Trace(v, e); } }
      }
   }
}

/** @brief Interpolation, uhat = z(xi) + eta w(xi,eta), on a coarse face.

    With a and b the end points of the face, the coordinates (xi,eta) are given
    by x = a + xi t + eta n, where t = b - a, and n is t rotated by 90 degrees.
    Hence a = (0,0), b = (1,0), and

       d/dxi = t.grad,  d/deta = n.grad,  grad = (t d/dxi + n d/deta)/|t|^2.

    The function uhat is determined by the values and gradients at a and b, and,
    unless the face is straight, by the moment, over the polyline L,

       M = int_L eta du/deta ds    (in (xi,eta) coordinates).

    All quadratic polynomials are reproduced. */
class FaceInterpolation
{
private:
   real_t a[2], t[2], n[2], tt;
   real_t m0 = 0.0; ///< int_L eta (1-xi) ds
   real_t m1 = 0.0; ///< int_L eta xi ds
   real_t m2 = 0.0; ///< int_L eta^2 ds
   bool straight;

   void ToLocal(const real_t *x, real_t &xi, real_t &eta) const
   {
      const real_t d[2] = {x[0] - a[0], x[1] - a[1]};
      xi = (d[0]*t[0] + d[1]*t[1])/tt;
      eta = (d[0]*n[0] + d[1]*n[1])/tt;
   }

public:
   FaceInterpolation(const Mesh &mesh, const std::vector<int> &face)
   {
      const real_t *va = mesh.GetVertex(face.front());
      const real_t *vb = mesh.GetVertex(face.back());
      for (int d = 0; d < 2; d++) { a[d] = va[d]; t[d] = vb[d] - va[d]; }
      n[0] = -t[1];
      n[1] = t[0];
      tt = t[0]*t[0] + t[1]*t[1];

      real_t max_eta = 0.0, xi0 = 0.0, eta0 = 0.0;
      for (size_t i = 1; i < face.size(); i++)
      {
         real_t xi1, eta1;
         ToLocal(mesh.GetVertex(face[i]), xi1, eta1);
         max_eta = std::max(max_eta, std::abs(eta1));

         // Simpson's rule is exact, the integrands are quadratic on each edge
         const real_t ds = std::hypot(xi1 - xi0, eta1 - eta0);
         const real_t x[3] = {xi0, 0.5*(xi0 + xi1), xi1};
         const real_t y[3] = {eta0, 0.5*(eta0 + eta1), eta1};
         const real_t w[3] = {ds/6.0, 4.0*ds/6.0, ds/6.0};
         for (int q = 0; q < 3; q++)
         {
            m0 += w[q]*y[q]*(1.0 - x[q]);
            m1 += w[q]*y[q]*x[q];
            m2 += w[q]*y[q]*y[q];
         }
         xi0 = xi1;
         eta0 = eta1;
      }
      straight = (max_eta < 1e-8);
   }

   /// If true, L is the chord: the moment is always zero, and is not used.
   bool IsStraight() const { return straight; }

   /** @brief Compute the matrix, @a I, that maps

          (u, u_x, u_y)(a), (u, u_x, u_y)(b), M

       to (uhat, uhat_x, uhat_y)(x). */
   void Eval(const real_t *x, DenseMatrix &I) const
   {
      real_t xi, eta;
      ToLocal(x, xi, eta);

      // Coefficients of z and w as functions of
      // (u, u_xi, u_eta)(a), (u, u_xi, u_eta)(b), M
      const real_t z[4][7] =
      {
         { 1.0,  0.0, 0.0,  0.0,  0.0, 0.0, 0.0},
         { 0.0,  1.0, 0.0,  0.0,  0.0, 0.0, 0.0},
         {-3.0, -2.0, 0.0,  3.0, -1.0, 0.0, 0.0},
         { 2.0,  1.0, 0.0, -2.0,  1.0, 0.0, 0.0}
      };
      // w3 follows from d(eta w)/deta = w1 + w2 xi + 2 w3 eta:
      //    M = m0 u_eta(a) + m1 u_eta(b) + 2 m2 w3
      const real_t s = straight ? 0.0 : 0.5/m2;
      const real_t w[3][7] =
      {
         {0.0, 0.0,   1.0, 0.0, 0.0,   0.0, 0.0},
         {0.0, 0.0,  -1.0, 0.0, 0.0,   1.0, 0.0},
         {0.0, 0.0, -s*m0, 0.0, 0.0, -s*m1,   s}
      };

      I.SetSize(3, 7);
      for (int j = 0; j < 7; j++)
      {
         const real_t u = z[0][j] + xi*(z[1][j] + xi*(z[2][j] + xi*z[3][j]))
                          + eta*(w[0][j] + xi*w[1][j] + eta*w[2][j]);
         const real_t u_xi = z[1][j] + xi*(2.0*z[2][j] + xi*3.0*z[3][j])
                             + eta*w[1][j];
         const real_t u_eta = w[0][j] + xi*w[1][j] + 2.0*eta*w[2][j];
         I(0,j) = u;
         I(1,j) = (t[0]*u_xi + n[0]*u_eta)/tt;
         I(2,j) = (t[1]*u_xi + n[1]*u_eta)/tt;
      }

      // Change the input from (u_xi, u_eta) to (u_x, u_y)
      for (int i = 0; i < 3; i++)
      {
         for (int j = 1; j < 7; j += 3)
         {
            const real_t c_xi = I(i,j), c_eta = I(i,j+1);
            I(i,j) = c_xi*t[0] + c_eta*n[0];
            I(i,j+1) = c_xi*t[1] + c_eta*n[1];
         }
      }
   }
};

/** @brief Extend the prolongation to the interior of an agglomerate, by energy
    minimization: P_i = -A_ii^{-1} A_ib P_b.

    The basis functions of the interior dofs vanish outside of the agglomerate.
    Therefore, A_ii and A_ib are blocks of the global matrix. A_ii is SPD, since
    these functions are in H^2_0 of the agglomerate.

    @param[in]     A     The fine matrix.
    @param[in]     idofs The interior dofs of the agglomerate.
    @param[in,out] rows  Rows of P: those of the dofs on the boundary of the
                         agglomerate are used, those of @a idofs are set. */
void ExtendToInterior(const SparseMatrix &A, const std::vector<int> &idofs,
                      std::vector<SparseRow> &rows)
{
   const int ni = idofs.size();
   if (ni == 0) { return; }

   std::map<int, int> interior; // fine dof -> local index
   for (int i = 0; i < ni; i++) { interior[idofs[i]] = i; }

   // The coarse dofs of the agglomerate
   std::map<int, int> coarse; // coarse dof -> local index
   std::vector<int> cdofs;
   for (int i : idofs)
   {
      const int *cols = A.GetRowColumns(i);
      for (int k = 0; k < A.RowSize(i); k++)
      {
         if (interior.count(cols[k])) { continue; }
         for (const auto &entry : rows[cols[k]])
         {
            if (coarse.emplace(entry.first, cdofs.size()).second)
            {
               cdofs.push_back(entry.first);
            }
         }
      }
   }
   const int nc = cdofs.size();
   if (nc == 0) { return; }

   DenseMatrix A_ii(ni), P_i(ni, nc);
   A_ii = 0.0;
   P_i = 0.0;
   for (int i = 0; i < ni; i++)
   {
      const int *cols = A.GetRowColumns(idofs[i]);
      const real_t *vals = A.GetRowEntries(idofs[i]);
      for (int k = 0; k < A.RowSize(idofs[i]); k++)
      {
         const auto it = interior.find(cols[k]);
         if (it != interior.end()) { A_ii(i, it->second) += vals[k]; continue; }
         for (const auto &entry : rows[cols[k]])
         {
            P_i(i, coarse[entry.first]) -= vals[k]*entry.second;
         }
      }
   }
   DenseMatrixInverse A_ii_inv(A_ii, true);
   A_ii_inv.Mult(P_i);

   for (int i = 0; i < ni; i++)
   {
      for (int j = 0; j < nc; j++)
      {
         rows[idofs[i]].emplace_back(cdofs[j], P_i(i,j));
      }
   }
}

} // namespace

SparseMatrix *AgglomerationProlongation(
   FiniteElementSpace &fes, const SparseMatrix &Af,
   const Array<int> &ess_tdof_list,
   const std::vector<std::vector<int>> &agglomerates, int *num_moment_dofs)
{
   const Mesh &mesh = *fes.GetMesh();
   const int nv = mesh.GetNV(), ndofs = fes.GetVSize();

   MFEM_VERIFY(mesh.Dimension() == 2 && mesh.SpaceDimension() == 2,
               "a 2D mesh is required");
   MFEM_VERIFY(std::string(fes.FEColl()->Name()) == "ReducedHCT_2D" &&
               ndofs == 3*nv, "a scalar reduced HCT space is required");
   MFEM_VERIFY(Af.Height() == ndofs && Af.Width() == ndofs && Af.Finalized(),
               "invalid fine matrix");
#ifdef MFEM_USE_MPI
   const auto *pfes = dynamic_cast<const ParFiniteElementSpace *>(&fes);
   MFEM_VERIFY(!pfes || pfes->GetNRanks() == 1,
               "the agglomeration multigrid does not support multiple ranks");
#endif

   Array<bool> ess(ndofs);
   ess = false;
   for (int i : ess_tdof_list) { ess[i] = true; }

   Array<int> part(mesh.GetNE());
   part = -1;
   for (size_t m = 0; m < agglomerates.size(); m++)
   {
      for (int el : agglomerates[m]) { part[el] = m; }
   }
   MFEM_VERIFY(part.Size() == 0 || part.Min() >= 0,
               "some elements are not in any agglomerate");

   std::vector<std::vector<int>> faces;
   Array<bool> on_skeleton;
   FindCoarseFaces(mesh, part, faces, on_skeleton);

   // Coarse dofs at the coarse vertices, except for the essential ones. The dofs
   // of vertex v of the fine mesh are 3*v (value), 3*v+1, 3*v+2 (gradient).
   std::vector<SparseRow> rows(ndofs);
   Array<int> coarse_dof(ndofs);
   coarse_dof = -1;
   int nc = 0;
   for (const auto &face : faces)
   {
      for (int v : {face.front(), face.back()})
      {
         for (int i = 3*v; i < 3*v + 3; i++)
         {
            if (ess[i] || coarse_dof[i] >= 0) { continue; }
            rows[i].emplace_back(nc, 1.0);
            coarse_dof[i] = nc++;
         }
      }
   }

   const int num_vertex_dofs = nc;

   // Interpolation on the faces, with the moment as an additional coarse dof on
   // each face that is not straight
   DenseMatrix I;
   for (const auto &face : faces)
   {
      const int a = face.front(), b = face.back();
      bool all_ess = true;
      for (size_t k = 1; k + 1 < face.size(); k++)
      {
         for (int c = 0; c < 3; c++) { all_ess = all_ess && ess[3*face[k]+c]; }
      }
      if (all_ess) { continue; } // also if there are no interior vertices

      const FaceInterpolation interp(mesh, face);
      int cdofs[7];
      for (int c = 0; c < 3; c++)
      {
         cdofs[c] = coarse_dof[3*a+c];
         cdofs[3+c] = coarse_dof[3*b+c];
      }
      cdofs[6] = interp.IsStraight() ? -1 : nc++;

      for (size_t k = 1; k + 1 < face.size(); k++)
      {
         interp.Eval(mesh.GetVertex(face[k]), I);
         for (int c = 0; c < 3; c++)
         {
            const int i = 3*face[k] + c;
            if (ess[i]) { continue; }
            for (int j = 0; j < 7; j++)
            {
               if (cdofs[j] >= 0) { rows[i].emplace_back(cdofs[j], I(c,j)); }
            }
         }
      }
   }
   if (num_moment_dofs) { *num_moment_dofs = nc - num_vertex_dofs; }
   MFEM_VERIFY(nc > 0, "the coarse space is empty: use smaller agglomerates");

   // Extension to the interior of the agglomerates
   Array<int> ev;
   Array<bool> visited(nv);
   visited = false;
   for (const auto &agglomerate : agglomerates)
   {
      std::vector<int> idofs;
      for (int el : agglomerate)
      {
         mesh.GetElementVertices(el, ev);
         for (int v : ev)
         {
            if (on_skeleton[v] || visited[v]) { continue; }
            visited[v] = true;
            for (int c = 0; c < 3; c++) { idofs.push_back(3*v + c); }
         }
      }
      ExtendToInterior(Af, idofs, rows);
   }

   SparseMatrix *P = new SparseMatrix(ndofs, nc);
   for (int i = 0; i < ndofs; i++)
   {
      for (const auto &entry : rows[i]) { P->Add(i, entry.first, entry.second); }
   }
   P->Finalize();
   return P;
}


namespace
{

#ifndef MFEM_USE_SUITESPARSE
/// Dense direct solver for the coarse problem, if UMFPACK is not available.
class DenseCoarseSolver : public Solver
{
private:
   std::unique_ptr<DenseMatrix> A;
   DenseMatrixInverse inv;

public:
   DenseCoarseSolver(const SparseMatrix &A_)
      : Solver(A_.Height()), A(A_.ToDenseMatrix()), inv(*A, true) { }
   void Mult(const Vector &x, Vector &y) const override { inv.Mult(x, y); }
   void SetOperator(const Operator &) override { MFEM_ABORT("not supported"); }
};
#endif

} // namespace

AgglomerationMultigrid::AgglomerationMultigrid(
   FiniteElementSpace &fes, SparseMatrix &Af, const Array<int> &ess_tdof_list,
   int ncoarse, int num_levels, int smoother_choice, bool paraview_vis)
{
   MFEM_VERIFY(num_levels == 2, "only two levels are supported");
   MFEM_VERIFY(smoother_choice == GAUSS_SEIDEL, "unknown smoother");
   MFEM_VERIFY(ncoarse >= 1 && ncoarse <= fes.GetNE(),
               "invalid number of elements per agglomerate");

   const auto E = Agglomerate(*fes.GetMesh(), ncoarse, num_levels, paraview_vis);

   SparseMatrix *P = AgglomerationProlongation(fes, Af, ess_tdof_list, E.back(),
                                               &num_moment_dofs);
   prolongations.Append(P);
   ownedProlongations.Append(true);

   // Coarse level: A_c = P^T A_f P. The "smoother" of level 0 is the coarse
   // solver, which has to be accurate for a two-level method.
   SparseMatrix *Ac = RAP(*P, Af, *P);
#ifdef MFEM_USE_SUITESPARSE
   Solver *coarse_solver = new UMFPackSolver(*Ac);
#else
   Solver *coarse_solver = new DenseCoarseSolver(*Ac);
#endif
   AddLevel(Ac, coarse_solver, true, true);

   // Fine level. Post-smoothing uses the transpose, i.e. backward Gauss-Seidel,
   // so the cycle is symmetric if the numbers of pre- and post-smoothing steps
   // are equal.
   AddLevel(&Af, new GSSmoother(Af, GSSmoother::FORWARD), false, true);
}
} // namespace mfem
