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

#include "reduced_hct.hpp"

#include <map>

namespace mfem
{

namespace
{

/* Numbering of the 19 Bezier ordinates. On the sub-triangle K_k = (a_i,a_j,b),
   i = k+1, j = k+2 (mod 3), the domain points are

      Vert(i) = a_i,                  Edge(i,j) = (2 a_i + a_j)/3,
      Spoke1(i) = (2 a_i + b)/3,      Spoke2(i) = (a_i + 2 b)/3,
      Mid(k) = (a_i + a_j + b)/3,     Center = b. */
constexpr int Next(int i) { return (i + 1) % 3; }
constexpr int Vert(int i) { return i; }
constexpr int Edge(int i, int j) { return 3 + 2*i + (j == Next(i) ? 0 : 1); }
constexpr int Spoke1(int i) { return 9 + i; }
constexpr int Mid(int k) { return 12 + k; }
constexpr int Spoke2(int i) { return 15 + i; }
constexpr int Center = 18;

/// Bernstein polynomial n!/(e0! e1! e2!) m^e, n = |e| <= 3; 0 if some e_i < 0.
real_t Bernstein(const int (&e)[3], const real_t (&m)[3])
{
   constexpr int factorial[4] = {1, 1, 2, 6};
   if (e[0] < 0 || e[1] < 0 || e[2] < 0) { return 0.0; }
   real_t b = factorial[e[0] + e[1] + e[2]];
   for (int a = 0; a < 3; a++)
   {
      b /= factorial[e[a]];
      for (int p = 0; p < e[a]; p++) { b *= m[a]; }
   }
   return b;
}

} // namespace

ReducedHCTTriangle::ReducedHCTTriangle()
   : ScalarFiniteElement(2, Geometry::TRIANGLE, 9, 3)
{
   for (int c = 0; c < 3; c++)
   {
      Nodes.IntPoint(0 + c).Set2(0.0, 0.0);
      Nodes.IntPoint(3 + c).Set2(1.0, 0.0);
      Nodes.IntPoint(6 + c).Set2(0.0, 1.0);
   }
}

void ReducedHCTTriangle::SetJacobian(const DenseMatrix &J)
{
   MFEM_VERIFY(J.Height() == 2 && J.Width() == 2, "a 2D triangle is required");
   for (int d = 0; d < 2; d++)
   {
      edge[0][d] = J(d,1) - J(d,0); // a_2 - a_1
      edge[1][d] = -J(d,1);         // a_0 - a_2
      edge[2][d] = J(d,0);          // a_1 - a_0
   }
   for (int k = 0; k < 3; k++)
   {
      // b - a_i = ((a_j - a_i) + (a_k - a_i))/3, where a_k - a_i = -edge[j]
      const real_t *e = edge[k], *ej = edge[Next(Next(k))];
      const real_t ee = e[0]*e[0] + e[1]*e[1];
      foot[k] = (ee - (ej[0]*e[0] + ej[1]*e[1])) / (3.0*ee);
   }
   has_geometry = true;
}

void ReducedHCTTriangle::CalcOrdinates(real_t (&C)[num_ord][9]) const
{
   for (auto &row : C) { for (real_t &c : row) { c = 0.0; } }

   // Ordinates determined by the value and the gradient at each vertex:
   // c(a_i + w/3) = p(a_i) + w.grad p(a_i)/3
   for (int i = 0; i < 3; i++)
   {
      const int j = Next(i), k = Next(j);
      const real_t *e_ij = edge[k], *e_ki = edge[j];

      C[Vert(i)][3*i] = 1.0;
      C[Edge(i,j)][3*i] = 1.0;
      C[Edge(i,k)][3*i] = 1.0;
      C[Spoke1(i)][3*i] = 1.0;
      for (int d = 0; d < 2; d++)
      {
         C[Edge(i,j)][3*i+1+d] = e_ij[d]/3.0;
         C[Edge(i,k)][3*i+1+d] = -e_ki[d]/3.0;
         C[Spoke1(i)][3*i+1+d] = (e_ij[d] - e_ki[d])/9.0;
      }
   }

   // The derivative in the direction from the foot, (1-t) a_i + t a_j, to b is
   // normal to edge k. On the edge, it is a quadratic with the ordinates
   //    q0 = 3 (Spoke1(i) - (1-t) Vert(i)   - t Edge(i,j)),
   //    q1 = 3 (Mid(k)    - (1-t) Edge(i,j) - t Edge(j,i)),
   //    q2 = 3 (Spoke1(j) - (1-t) Edge(j,i) - t Vert(j)).
   // It is linear iff q1 = (q0 + q2)/2, which determines Mid(k).
   for (int k = 0; k < 3; k++)
   {
      const int i = Next(k), j = Next(i);
      const real_t t = foot[k], s = 1.0 - t;
      for (int n = 0; n < 9; n++)
      {
         const real_t e_ij = C[Edge(i,j)][n], e_ji = C[Edge(j,i)][n];
         C[Mid(k)][n] = s*e_ij + t*e_ji
                        + 0.5*(C[Spoke1(i)][n] + C[Spoke1(j)][n]
                               - s*(C[Vert(i)][n] + e_ji)
                               - t*(e_ij + C[Vert(j)][n]));
      }
   }

   // C^1 continuity across the interior edges [a_i,b], and at b
   for (int n = 0; n < 9; n++)
   {
      for (int i = 0; i < 3; i++)
      {
         const int j = Next(i), k = Next(j);
         C[Spoke2(i)][n] = (C[Spoke1(i)][n] + C[Mid(j)][n] + C[Mid(k)][n])/3.0;
      }
      C[Center][n] = (C[Spoke2(0)][n] + C[Spoke2(1)][n] + C[Spoke2(2)][n])/3.0;
   }
}

void ReducedHCTTriangle::Eval(const IntegrationPoint &ip, int deriv,
                              real_t *out) const
{
   MFEM_VERIFY(has_geometry, "The reduced HCT basis depends on the physical "
               "element: use ReducedHCTFESpace, and get the element from its "
               "GetFE() method.");

   real_t C[num_ord][9];
   CalcOrdinates(C);

   // Barycentric coordinates in K and their reference gradients
   const real_t lambda[3] = {1.0 - ip.x - ip.y, ip.x, ip.y};
   constexpr real_t dlambda[3][2] = {{-1.0, -1.0}, {1.0, 0.0}, {0.0, 1.0}};

   // The point is in K_k, where k is the index of the smallest coordinate
   int k = 0;
   if (lambda[1] < lambda[k]) { k = 1; }
   if (lambda[2] < lambda[k]) { k = 2; }
   const int i = Next(k), j = Next(i);

   // Barycentric coordinates in K_k = (a_i,a_j,b) and their reference gradients
   const real_t mu[3] =
   { lambda[i] - lambda[k], lambda[j] - lambda[k], 3.0*lambda[k] };
   real_t dmu[3][2];
   for (int d = 0; d < 2; d++)
   {
      dmu[0][d] = dlambda[i][d] - dlambda[k][d];
      dmu[1][d] = dlambda[j][d] - dlambda[k][d];
      dmu[2][d] = 3.0*dlambda[k][d];
   }

   const struct { int e[3], ord; } terms[10] =
   {
      {{3,0,0}, Vert(i)},   {{0,3,0}, Vert(j)},   {{0,0,3}, Center},
      {{2,1,0}, Edge(i,j)}, {{1,2,0}, Edge(j,i)}, {{1,1,1}, Mid(k)},
      {{2,0,1}, Spoke1(i)}, {{0,2,1}, Spoke1(j)},
      {{1,0,2}, Spoke2(i)}, {{0,1,2}, Spoke2(j)}
   };

   const int ncol = deriv + 1;
   for (int n = 0; n < 9*ncol; n++) { out[n] = 0.0; }

   for (const auto &term : terms)
   {
      real_t val[3] = {0.0, 0.0, 0.0};
      if (deriv == 0) { val[0] = Bernstein(term.e, mu); }
      for (int a = 0; a < 3 && deriv > 0; a++)
      {
         int e[3] = {term.e[0], term.e[1], term.e[2]};
         e[a]--;
         if (deriv == 1)
         {
            const real_t db = 3.0*Bernstein(e, mu);
            for (int d = 0; d < 2; d++) { val[d] += db*dmu[a][d]; }
            continue;
         }
         for (int b = 0; b < 3; b++)
         {
            e[b]--;
            const real_t d2b = 6.0*Bernstein(e, mu);
            e[b]++;
            val[0] += d2b*dmu[a][0]*dmu[b][0]; // xx
            val[1] += d2b*dmu[a][0]*dmu[b][1]; // xy
            val[2] += d2b*dmu[a][1]*dmu[b][1]; // yy
         }
      }
      for (int c = 0; c < ncol; c++)
      {
         for (int n = 0; n < 9; n++) { out[n + 9*c] += C[term.ord][n]*val[c]; }
      }
   }
}

void ReducedHCTTriangle::CalcShape(const IntegrationPoint &ip,
                                   Vector &shape) const
{
   shape.SetSize(9);
   Eval(ip, 0, shape.HostWrite());
}

void ReducedHCTTriangle::CalcDShape(const IntegrationPoint &ip,
                                    DenseMatrix &dshape) const
{
   dshape.SetSize(9, 2);
   Eval(ip, 1, dshape.HostWrite());
}

void ReducedHCTTriangle::CalcHessian(const IntegrationPoint &ip,
                                     DenseMatrix &hess) const
{
   hess.SetSize(9, 3);
   Eval(ip, 2, hess.HostWrite());
}

const IntegrationRule &ReducedHCTTriangle::GetCompositeRule(int order)
{
   static std::map<int, IntegrationRule> rules;
   auto it = rules.find(order);
   if (it != rules.end()) { return it->second; }

   const IntegrationRule &base = IntRules.Get(Geometry::TRIANGLE, order);
   const int nq = base.GetNPoints();
   constexpr real_t a[3][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};

   IntegrationRule &rule = rules[order];
   rule.SetSize(3*nq);
   rule.SetOrder(order);
   for (int k = 0; k < 3; k++)
   {
      const real_t *ai = a[Next(k)], *aj = a[Next(Next(k))];
      for (int q = 0; q < nq; q++)
      {
         const IntegrationPoint &p = base.IntPoint(q);
         const real_t l = 1.0 - p.x - p.y;
         IntegrationPoint &ip = rule.IntPoint(k*nq + q);
         ip.Set2w(l*ai[0] + p.x*aj[0] + p.y/3.0,
                  l*ai[1] + p.x*aj[1] + p.y/3.0, p.weight/3.0);
         ip.index = k*nq + q;
      }
   }
   return rule;
}


const FiniteElement *
ReducedHCT_FECollection::FiniteElementForGeometry(Geometry::Type geom) const
{
   if (geom == Geometry::TRIANGLE) { return &triangle; }
   if (error_mode == RAISE_MFEM_ERROR)
   {
      MFEM_ABORT("the reduced HCT element is only defined on triangles, not on "
                 << Geometry::Name[geom]);
   }
   return nullptr;
}


ReducedHCTFESpace::ReducedHCTFESpace(ParMesh *pmesh_,
                                     const ReducedHCT_FECollection *fec_)
   : ParFiniteElementSpace(pmesh_, fec_)
{
   BuildElements();
}

void ReducedHCTFESpace::BuildElements()
{
   Mesh &m = *GetMesh();
   MFEM_VERIFY(m.Dimension() == 2 && m.SpaceDimension() == 2,
               "the reduced HCT space requires a 2D mesh");
   MFEM_VERIFY(m.Conforming(),
               "the reduced HCT space requires a conforming mesh");

   elements.resize(m.GetNE());
   for (int i = 0; i < m.GetNE(); i++)
   {
      MFEM_VERIFY(m.GetElementGeometry(i) == Geometry::TRIANGLE,
                  "the reduced HCT space requires a triangular mesh; see "
                  "Mesh::MakeSimplicial()");
      ElementTransformation &T = *m.GetElementTransformation(i);
      MFEM_VERIFY(T.OrderJ() == 0,
                  "the reduced HCT space requires straight-sided triangles");
      T.SetIntPoint(&Geometries.GetCenter(Geometry::TRIANGLE));
      if (!elements[i]) { elements[i].reset(new ReducedHCTTriangle); }
      elements[i]->SetJacobian(T.Jacobian());
   }
}

const FiniteElement *ReducedHCTFESpace::GetFE(int i) const
{
   MFEM_VERIFY(i >= 0 && i < (int) elements.size(),
               "invalid element index: " << i << " (face-neighbor elements are "
               "not supported)");
   return elements[i].get();
}

void ReducedHCTFESpace::Update(bool want_transform)
{
   // GridFunction::Update() calls this with want_transform = true, after the
   // space was updated. This is fine, since there is nothing to transfer then.
   MFEM_VERIFY(!want_transform || GetMesh()->GetSequence() == mesh_sequence,
               "no transfer operator is available for the reduced HCT space; "
               "call Update(false) after changing the mesh");
   ParFiniteElementSpace::Update(false);
   BuildElements();
}

void ReducedHCTFESpace::Interpolate(Coefficient &u, VectorCoefficient &grad_u,
                                    ParGridFunction &x) const
{
   MFEM_VERIFY(x.ParFESpace() == this, "x is not defined on this space");
   MFEM_VERIFY(grad_u.GetVDim() == 2, "invalid gradient dimension");

   const IntegrationRule &vertices = *Geometries.GetVertices(Geometry::TRIANGLE);
   Array<int> dofs;
   Vector grad, loc(9);
   for (int i = 0; i < GetNE(); i++)
   {
      ElementTransformation &T = *GetElementTransformation(i);
      for (int v = 0; v < 3; v++)
      {
         const IntegrationPoint &ip = vertices.IntPoint(v);
         T.SetIntPoint(&ip);
         grad_u.Eval(grad, T, ip);
         loc(3*v) = u.Eval(T, ip);
         loc(3*v+1) = grad(0);
         loc(3*v+2) = grad(1);
      }
      GetElementDofs(i, dofs);
      x.SetSubVector(dofs, loc);
   }
}


const IntegrationRule *LaplaceLaplaceIntegrator::GetDefaultIntegrationRule(
   const FiniteElement &trial_fe, const FiniteElement &test_fe,
   const ElementTransformation &trans) const
{
   if (dynamic_cast<const ReducedHCTTriangle *>(&trial_fe))
   {
      // The Laplacians are linear on each sub-triangle
      return &ReducedHCTTriangle::GetCompositeRule(2);
   }
   return &IntRules.Get(trial_fe.GetGeomType(),
                        trial_fe.GetOrder() + test_fe.GetOrder()
                        + trans.OrderW());
}

void LaplaceLaplaceIntegrator::AssembleElementMatrix(
   const FiniteElement &el, ElementTransformation &Trans, DenseMatrix &elmat)
{
   const int ndof = el.GetDof();
   laplacian.SetSize(ndof);
   elmat.SetSize(ndof);
   elmat = 0.0;

   const IntegrationRule *ir = GetIntegrationRule(el, Trans);
   for (int q = 0; q < ir->GetNPoints(); q++)
   {
      const IntegrationPoint &ip = ir->IntPoint(q);
      Trans.SetIntPoint(&ip);
      el.CalcPhysLaplacian(Trans, laplacian);

      real_t w = ip.weight*Trans.Weight();
      if (Q) { w *= Q->Eval(Trans, ip); }
      AddMult_a_VVt(w, laplacian, elmat);
   }
}

} // namespace mfem
