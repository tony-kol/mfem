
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

/// Save the agglomerates in @a E, see Agglomerate(), as piecewise constant
/// functions on the fine mesh: one for each time the elements are agglomerated.
void SaveAgglomerates(Mesh &mesh,
                      const std::vector<std::vector<std::vector<int>>> &E)
{
   L2_FECollection fec(0, mesh.Dimension());
   FiniteElementSpace fes(&mesh, &fec);
   ParaViewDataCollection dc("agglomerates", &mesh);
   dc.SetPrefixPath("paraview");

   // Index of the current agglomerate of each fine element
   Array<int> index(mesh.GetNE());
   for (int i = 0; i < index.Size(); i++) { index[i] = i; }

   const int num_levels = E.size();
   std::vector<std::unique_ptr<GridFunction>> fields;
   for (int l = num_levels - 1; l > 0; l--)
   {
      std::map<int, int> parent;
      for (size_t m = 0; m < E[l].size(); m++)
      {
         for (int child : E[l][m]) { parent[child] = m; }
      }
      fields.emplace_back(new GridFunction(&fes));
      for (int i = 0; i < index.Size(); i++)
      {
         index[i] = parent.at(index[i]);
         (*fields.back())(i) = index[i];
      }
      const int times = num_levels - l;
      dc.RegisterField("agglomerate" +
                       (times == 1 ? "" : "_" + std::to_string(times)),
                       fields.back().get());
   }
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

   // The number of parts can differ from ne_coarsest, see PartitionMesh()
   const int num_coarsest = partitioning.Max() + 1;

   // Store partitioning into E
   std::vector<int> coarse_vec;
   for (int i = 0; i < num_coarsest; ++i)
   {
      coarse_vec.push_back(0);
   }
   E[0].push_back(coarse_vec);
   int total_new_macros = num_coarsest;

   // Iterate through each level, and populate E. 
   int j = 1;
   int ej = num_coarsest;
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

         Array<int> partitioning = PartitionMesh(mesh, ncoarse, 4, subset); // partition this macro element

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

   if (paraview_vis) { SaveAgglomerates(mesh, E); }

   return E;
}


namespace
{

/// Sparse row of the prolongation: pairs (coarse dof, coefficient).
using SparseRow = std::vector<std::pair<int, real_t>>;

/// Consecutive faces of a level: face i connects the vertices i and i+1.
struct FaceChain
{
   std::vector<int> faces, vertices;
};

/** @brief Split @a chain at its vertex farthest from the chord [a,b] between its
    end points, until this distance is at most |b-a|.

    The interpolation on a coarse face uses coordinates scaled by the length of
    the chord, so it is undefined on closed chains (a = b), and unstable if the
    chord is short compared to the chain. The vertices where the chain is split
    become additional coarse vertices. */
void SplitChain(const Mesh &mesh, const FaceChain &chain,
                std::vector<FaceChain> &chains)
{
   const std::vector<int> &f = chain.faces, &v = chain.vertices;
   const real_t *a = mesh.GetVertex(v.front());
   const real_t *b = mesh.GetVertex(v.back());
   const real_t t[2] = {b[0] - a[0], b[1] - a[1]};
   const real_t tt = t[0]*t[0] + t[1]*t[1];

   int split = -1;
   real_t max_dist2 = tt;
   for (int i = 1; i + 1 < (int) v.size(); i++)
   {
      const real_t *c = mesh.GetVertex(v[i]);
      const real_t d[2] = {c[0] - a[0], c[1] - a[1]};
      real_t s = (tt > 0.0) ? (d[0]*t[0] + d[1]*t[1])/tt : 0.0;
      s = std::min(std::max(s, real_t(0.0)), real_t(1.0));
      const real_t r[2] = {d[0] - s*t[0], d[1] - s*t[1]};
      const real_t dist2 = r[0]*r[0] + r[1]*r[1];
      if (dist2 > max_dist2) { max_dist2 = dist2; split = i; }
   }

   if (split < 0) { chains.push_back(chain); return; }
   SplitChain(mesh, {{f.begin(), f.begin() + split},
      {v.begin(), v.begin() + split + 1}
   }, chains);
   SplitChain(mesh, {{f.begin() + split, f.end()},
      {v.begin() + split, v.end()}
   }, chains);
}

/** @brief Find the coarse faces of the agglomerates.

    The skeleton consists of the faces between different agglomerates, and of
    those on the domain boundary. The coarse vertices are the vertices where more
    than two skeleton faces meet, i.e. where three or more agglomerates meet
    (counting the exterior of the domain as one). They cut the skeleton into
    chains, the coarse faces, see also SplitChain().

    Each coarse face is shared by the agglomerates on its two sides, and is listed
    once.

    @param[in]  mesh         The fine mesh.
    @param[in]  faces        The faces of the level that is agglomerated.
    @param[in]  part         Index of the agglomerate of each element.
    @param[out] chains       The coarse faces.
    @param[out] on_skeleton  Whether each vertex is on the skeleton. */
void FindCoarseFaces(const Mesh &mesh,
                     const std::vector<AgglomerationLevel::Face> &faces,
                     const Array<int> &part, std::vector<FaceChain> &chains,
                     Array<bool> &on_skeleton)
{
   const int nv = mesh.GetNV(), nf = faces.size();
   std::vector<std::vector<int>> vertex_faces(nv); // skeleton faces only
   for (int f = 0; f < nf; f++)
   {
      const int *el = faces[f].elements;
      if (el[1] >= 0 && part[el[0]] == part[el[1]]) { continue; }
      vertex_faces[faces[f].line.front()].push_back(f);
      vertex_faces[faces[f].line.back()].push_back(f);
   }

   on_skeleton.SetSize(nv);
   for (int v = 0; v < nv; v++) { on_skeleton[v] = !vertex_faces[v].empty(); }

   Array<bool> visited(nf);
   visited = false;
   chains.clear();

   // Follow the skeleton from v, along face f, to the next coarse vertex, or
   // back to v
   auto Trace = [&](const int v, int f)
   {
      FaceChain chain;
      chain.vertices.push_back(v);
      while (true)
      {
         visited[f] = true;
         const std::vector<int> &line = faces[f].line;
         const int w = (line.front() == chain.vertices.back()) ? line.back()
                       : line.front();
         chain.faces.push_back(f);
         chain.vertices.push_back(w);
         const std::vector<int> &wf = vertex_faces[w];
         if (w == v || wf.size() != 2) { break; }
         f = (wf[0] == f) ? wf[1] : wf[0];
      }
      SplitChain(mesh, chain, chains);
   };

   // First the chains between coarse vertices, then the remaining faces, which
   // form closed chains without coarse vertices
   for (int pass = 0; pass < 2; pass++)
   {
      for (int v = 0; v < nv; v++)
      {
         if (pass == 0 && vertex_faces[v].size() <= 2) { continue; }
         for (int f : vertex_faces[v]) { if (!visited[f]) { Trace(v, f); } }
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
   /// @a face lists the vertices of the polyline, from one end to the other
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

   /** @brief Compute the matrix, @a I, that maps the same input as in Eval() to
       the moment of uhat on another face, @a sub, with the vertices @a line,

          int_line eta' duhat/deta' ds,

       where (xi',eta') are the coordinates of @a sub. */
   void EvalMoment(const Mesh &mesh, const FaceInterpolation &sub,
                   const std::vector<int> &line, real_t (&I)[7]) const
   {
      for (real_t &c : I) { c = 0.0; }
      DenseMatrix Iq;
      for (size_t i = 0; i + 1 < line.size(); i++)
      {
         const real_t *p = mesh.GetVertex(line[i]);
         const real_t *q = mesh.GetVertex(line[i+1]);
         const real_t ds = std::hypot(q[0] - p[0], q[1] - p[1])/std::sqrt(sub.tt);

         // Simpson's rule is exact: eta' is linear and grad(uhat) quadratic
         for (int k = 0; k < 3; k++)
         {
            const real_t s = 0.5*k, w = (k == 1 ? 4.0 : 1.0)*ds/6.0;
            const real_t x[2] = {(1.0 - s)*p[0] + s*q[0], (1.0 - s)*p[1] + s*q[1]};
            real_t xi, eta;
            sub.ToLocal(x, xi, eta);
            Eval(x, Iq);
            for (int j = 0; j < 7; j++)
            {
               I[j] += w*eta*(sub.n[0]*Iq(1,j) + sub.n[1]*Iq(2,j));
            }
         }
      }
   }
};

/** @brief Extend the prolongation to the interior of an agglomerate, by energy
    minimization: P_i = -A_ii^{-1} A_ib P_b.

    The basis functions of the interior dofs vanish outside of the agglomerate.
    Therefore, A_ii and A_ib are blocks of the global matrix. A_ii is SPD, since
    these functions are in H^2_0 of the agglomerate. This holds on all levels,
    since the spaces are nested.

    @param[in]     A     The matrix of the level that is agglomerated.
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

AgglomerationLevel::AgglomerationLevel(const FiniteElementSpace &fes,
                                       const Array<int> &ess_tdof_list)
   : mesh(fes.GetMesh())
{
   MFEM_VERIFY(mesh->Dimension() == 2 && mesh->SpaceDimension() == 2,
               "a 2D mesh is required");
   MFEM_VERIFY(std::string(fes.FEColl()->Name()) == "ReducedHCT_2D" &&
               fes.GetVSize() == 3*mesh->GetNV(),
               "a scalar reduced HCT space is required");
#ifdef MFEM_USE_MPI
   const auto *pfes = dynamic_cast<const ParFiniteElementSpace *>(&fes);
   MFEM_VERIFY(!pfes || pfes->GetNRanks() == 1,
               "the agglomeration multigrid does not support multiple ranks");
#endif

   num_elements = mesh->GetNE();
   num_dofs = fes.GetVSize();

   // In 2D, edges and faces have the same numbers
   faces.resize(mesh->GetNumFaces());
   Array<int> ev;
   for (size_t f = 0; f < faces.size(); f++)
   {
      mesh->GetEdgeVertices(f, ev);
      faces[f].line = {ev[0], ev[1]};
      mesh->GetFaceElements(f, &faces[f].elements[0], &faces[f].elements[1]);
   }

   // The dofs of vertex v are 3*v (value), 3*v+1, 3*v+2 (gradient)
   vertex_dofs.SetSize(num_dofs);
   for (int i = 0; i < num_dofs; i++) { vertex_dofs[i] = i; }
   for (int i : ess_tdof_list) { vertex_dofs[i] = -1; }
}

std::unique_ptr<SparseMatrix> AgglomerationLevel::Coarsen(
   const SparseMatrix &A, const std::vector<std::vector<int>> &agglomerates,
   AgglomerationLevel &coarse) const
{
   MFEM_VERIFY(A.Height() == num_dofs && A.Width() == num_dofs && A.Finalized(),
               "invalid matrix");

   Array<int> part(num_elements);
   part = -1;
   for (size_t m = 0; m < agglomerates.size(); m++)
   {
      for (int el : agglomerates[m]) { part[el] = m; }
   }
   MFEM_VERIFY(num_elements == 0 || part.Min() >= 0,
               "some elements are not in any agglomerate");

   std::vector<FaceChain> chains;
   Array<bool> on_skeleton;
   FindCoarseFaces(*mesh, faces, part, chains, on_skeleton);

   coarse.mesh = mesh;
   coarse.num_elements = agglomerates.size();
   coarse.vertex_dofs.SetSize(vertex_dofs.Size());
   coarse.vertex_dofs = -1;
   coarse.faces.clear();
   coarse.faces.resize(chains.size());

   std::vector<SparseRow> rows(num_dofs);
   int nc = 0;

   // Coarse dofs at the coarse vertices, except for the essential ones
   for (const FaceChain &chain : chains)
   {
      for (int v : {chain.vertices.front(), chain.vertices.back()})
      {
         for (int i = 3*v; i < 3*v + 3; i++)
         {
            if (vertex_dofs[i] < 0 || coarse.vertex_dofs[i] >= 0) { continue; }
            rows[vertex_dofs[i]].emplace_back(nc, 1.0);
            coarse.vertex_dofs[i] = nc++;
         }
      }
   }
   const int num_vertex_dofs = nc;

   // Interpolation on the coarse faces, with the moment as an additional coarse
   // dof on each face that is not straight
   DenseMatrix I;
   for (size_t f = 0; f < chains.size(); f++)
   {
      const std::vector<int> &sub = chains[f].faces, &v = chains[f].vertices;
      const int ns = sub.size();
      Face &face = coarse.faces[f];

      // Join the polylines of the faces in the chain
      face.line.push_back(v[0]);
      for (int k = 0; k < ns; k++)
      {
         const std::vector<int> &line = faces[sub[k]].line;
         if (line.front() == v[k])
         {
            face.line.insert(face.line.end(), line.begin() + 1, line.end());
         }
         else
         {
            face.line.insert(face.line.end(), line.rbegin() + 1, line.rend());
         }
      }
      for (int s = 0; s < 2; s++)
      {
         const int el = faces[sub[0]].elements[s];
         face.elements[s] = (el >= 0) ? part[el] : -1;
      }

      // Dofs of this level inside of the coarse face
      bool have_dofs = false;
      for (int k = 0; k < ns; k++)
      {
         have_dofs = have_dofs || faces[sub[k]].moment_dof >= 0;
         for (int c = 0; c < 3 && k > 0; c++)
         {
            have_dofs = have_dofs || vertex_dofs[3*v[k]+c] >= 0;
         }
      }
      if (!have_dofs) { continue; }

      const FaceInterpolation interp(*mesh, face.line);
      if (!interp.IsStraight()) { face.moment_dof = nc++; }
      if (ns == 1)
      {
         // The face is not changed by the agglomeration
         rows[faces[sub[0]].moment_dof].emplace_back(face.moment_dof, 1.0);
         continue;
      }

      int cdofs[7];
      for (int c = 0; c < 3; c++)
      {
         cdofs[c] = coarse.vertex_dofs[3*v.front()+c];
         cdofs[3+c] = coarse.vertex_dofs[3*v.back()+c];
      }
      cdofs[6] = face.moment_dof;

      for (int k = 0; k < ns; k++)
      {
         if (k > 0)
         {
            interp.Eval(mesh->GetVertex(v[k]), I);
            for (int c = 0; c < 3; c++)
            {
               const int i = vertex_dofs[3*v[k]+c];
               for (int j = 0; j < 7 && i >= 0; j++)
               {
                  if (cdofs[j] >= 0) { rows[i].emplace_back(cdofs[j], I(c,j)); }
               }
            }
         }
         const Face &sub_face = faces[sub[k]];
         if (sub_face.moment_dof >= 0)
         {
            real_t Im[7];
            interp.EvalMoment(*mesh, FaceInterpolation(*mesh, sub_face.line),
                              sub_face.line, Im);
            for (int j = 0; j < 7; j++)
            {
               if (cdofs[j] < 0) { continue; }
               rows[sub_face.moment_dof].emplace_back(cdofs[j], Im[j]);
            }
         }
      }
   }
   coarse.num_dofs = nc;
   coarse.num_moment_dofs = nc - num_vertex_dofs;
   MFEM_VERIFY(nc > 0, "the coarse space is empty: use smaller agglomerates, or "
               "fewer levels");

   // Extension to the interior of the agglomerates. The interior dofs are the
   // moments on the faces, and the dofs at the vertices, that are not on the
   // skeleton.
   std::vector<std::vector<int>> interior_dofs(agglomerates.size());
   Array<bool> visited(mesh->GetNV());
   visited = false;
   for (const Face &face : faces)
   {
      const int m = part[face.elements[0]];
      for (int v : {face.line.front(), face.line.back()})
      {
         if (on_skeleton[v] || visited[v]) { continue; }
         visited[v] = true;
         for (int i = 3*v; i < 3*v + 3; i++)
         {
            if (vertex_dofs[i] >= 0) { interior_dofs[m].push_back(vertex_dofs[i]); }
         }
      }
      if (face.moment_dof >= 0 && face.elements[1] >= 0 &&
          part[face.elements[1]] == m)
      {
         interior_dofs[m].push_back(face.moment_dof);
      }
   }
   for (const auto &idofs : interior_dofs) { ExtendToInterior(A, idofs, rows); }

   std::unique_ptr<SparseMatrix> P(new SparseMatrix(num_dofs, nc));
   for (int i = 0; i < num_dofs; i++)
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
   MFEM_VERIFY(num_levels >= 2, "at least two levels are required");
   MFEM_VERIFY(smoother_choice == GAUSS_SEIDEL, "unknown smoother");
   MFEM_VERIFY(ncoarse >= 1, "invalid number of elements per agglomerate");
   MFEM_VERIFY(std::pow(ncoarse, num_levels - 1) <= fes.GetNE(),
               "the mesh is too coarse for " << num_levels << " levels with "
               << ncoarse << " elements per agglomerate");

   // E[l+1] lists the elements of level l+1 in each element of level l
   const auto E = Agglomerate(*fes.GetMesh(), ncoarse, num_levels, paraview_vis);

   operators.SetSize(num_levels);
   smoothers.SetSize(num_levels);
   prolongations.SetSize(num_levels - 1);
   ownedOperators.SetSize(num_levels);
   ownedSmoothers.SetSize(num_levels);
   ownedProlongations.SetSize(num_levels - 1);
   ownedOperators = true;
   ownedOperators[num_levels - 1] = false; // Af
   ownedSmoothers = true;
   ownedProlongations = true;
   num_moment_dofs.SetSize(num_levels);

   height = width = Af.Height();

   // From the finest to the coarsest level. The matrices are A_l = P^T A_{l+1} P,
   // where P is the prolongation from level l to level l+1.
   SparseMatrix *A = &Af;
   operators[num_levels - 1] = A;
   num_moment_dofs[num_levels - 1] = 0;
   AgglomerationLevel level(fes, ess_tdof_list);
   for (int l = num_levels - 2; l >= 0; l--)
   {
      AgglomerationLevel coarse;
      SparseMatrix *P = level.Coarsen(*A, E[l + 1], coarse).release();
      prolongations[l] = P;
      A = RAP(*P, *A, *P);
      operators[l] = A;
      num_moment_dofs[l] = coarse.GetNumMomentDofs();
      level = std::move(coarse);
   }

   // Post-smoothing uses the transpose, i.e. backward Gauss-Seidel, so the cycle
   // is symmetric if the numbers of pre- and post-smoothing steps are equal.
   for (int l = 1; l < num_levels; l++)
   {
      smoothers[l] = new GSSmoother(static_cast<SparseMatrix &>(*operators[l]),
                                    GSSmoother::FORWARD);
   }

   // The "smoother" of level 0 is the coarse solver
#ifdef MFEM_USE_SUITESPARSE
   smoothers[0] = new UMFPackSolver(*A);
#else
   smoothers[0] = new DenseCoarseSolver(*A);
#endif
}
} // namespace mfem
