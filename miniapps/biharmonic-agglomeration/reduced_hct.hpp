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

#ifndef MFEM_REDUCED_HCT_HPP
#define MFEM_REDUCED_HCT_HPP

#include "mfem.hpp"

#include <memory>
#include <vector>

namespace mfem
{

/** @brief Reduced Hsieh-Clough-Tocher (HCT) triangle.

    The triangle K = (a_0,a_1,a_2) is split at its barycenter b into three
    sub-triangles, K_k being the one opposite to a_k. The local space is

       P_K = { p in C^1(K) : p|K_k in P_3(K_k), dp/dn_k in P_1(F_k) },

    which has dimension 9, contains P_2(K), and is unisolvent for the DOFs

       { p(a_i), dp/dx(a_i), dp/dy(a_i) },  i = 0,1,2,

    numbered vertex by vertex: DOF 3*i+c is the value (c = 0), the x-derivative
    (c = 1) or the y-derivative (c = 2) at vertex i.

    This element is NOT affine-equivalent: the DOFs are derivatives in physical
    coordinates, and the condition on dp/dn_k involves the physical normal.
    Hence, the basis depends on the shape of the physical triangle, which must be
    given with SetJacobian() before anything can be evaluated. This is done by
    ReducedHCTFESpace::GetFE().

    CalcShape(), CalcDShape() and CalcHessian() follow the usual MFEM convention:
    they return the pull-back of the physical basis functions and its derivatives
    in reference coordinates. Therefore the CalcPhys*() methods, and all code
    based on them, can be used as is. */
class ReducedHCTTriangle : public ScalarFiniteElement
{
private:
   /// Number of distinct Bezier ordinates of a C^1 piecewise cubic on the split.
   static constexpr int num_ord = 19;

   bool has_geometry = false;
   real_t edge[3][2]; ///< edge[k] = a_j - a_i, with i = k+1, j = k+2 (mod 3)
   real_t foot[3];    /**< Position in [a_i,a_j] of the orthogonal projection of
                           b on edge k: a_i + foot[k] (a_j - a_i) */

   /// Bezier ordinates (rows) of the 9 basis functions (columns).
   void CalcOrdinates(real_t (&C)[num_ord][9]) const;

   /** @brief Evaluate the reference derivatives of the given order (0, 1 or 2),
       writing 1, 2 or 3 columns with 9 rows each to @a out. */
   void Eval(const IntegrationPoint &ip, int deriv, real_t *out) const;

public:
   ReducedHCTTriangle();

   /// Set the (constant) Jacobian, [a_1 - a_0, a_2 - a_0], of the triangle.
   void SetJacobian(const DenseMatrix &J);

   void CalcShape(const IntegrationPoint &ip, Vector &shape) const override;

   void CalcDShape(const IntegrationPoint &ip,
                   DenseMatrix &dshape) const override;

   /** @note The basis is only C^1, so the Hessian is discontinuous across the
       interior edges [a_i,b]. There, the value from one side is returned. */
   void CalcHessian(const IntegrationPoint &ip,
                    DenseMatrix &hess) const override;

   /** @brief Quadrature rule on the reference triangle which is exact for
       functions that are polynomials of degree @a order on each K_k.

       Since the basis is only piecewise polynomial, the standard rules in
       IntRules are not exact for this element, whatever their order. */
   static const IntegrationRule &GetCompositeRule(int order);
};


/** @brief Collection for the reduced HCT element: three DOFs per vertex, none on
    the edges or in the interior.

    It has to be used with ReducedHCTFESpace. With a plain FiniteElementSpace,
    evaluating the basis functions results in an error, because the element does
    not know its physical geometry. */
class ReducedHCT_FECollection : public FiniteElementCollection
{
private:
   ReducedHCTTriangle triangle; // prototype, without geometry

public:
   ReducedHCT_FECollection() : FiniteElementCollection(3) { }

   const FiniteElement *
   FiniteElementForGeometry(Geometry::Type geom) const override;

   int DofForGeometry(Geometry::Type geom) const override
   { return (geom == Geometry::POINT) ? 3 : 0; }

   const int *DofOrderForOrientation(Geometry::Type, int) const override
   { return nullptr; }

   const char *Name() const override { return "ReducedHCT_2D"; }

   int GetContType() const override { return CONTINUOUS; }
};


/** @brief H^2-conforming parallel finite element space of reduced HCT triangles.

    Requires a conforming 2D mesh of straight-sided triangles. The DOFs of vertex
    v are 3*v (value), 3*v+1 (x-derivative) and 3*v+2 (y-derivative). */
class ReducedHCTFESpace : public ParFiniteElementSpace
{
private:
   /* One element object per mesh element, instead of a single one modified by
      GetFE(), so that pointers returned by different calls of GetFE() can be
      used at the same time (e.g. in face integrators). */
   std::vector<std::unique_ptr<ReducedHCTTriangle>> elements;

   void BuildElements();

public:
   ReducedHCTFESpace(ParMesh *pmesh, const ReducedHCT_FECollection *fec);

   const FiniteElement *GetFE(int i) const override;

   /** @brief Update the space after the mesh was refined or its vertices moved.

       If the mesh was refined, @a want_transform must be false: the spaces on
       successive refinements are not nested, and no transfer operator is
       implemented. A subsequent GridFunction::Update() only resizes the grid
       function; its values have to be set again. */
   void Update(bool want_transform = true) override;

   /** @brief Set @a x to the interpolant of @a u, whose gradient is @a grad_u.

       Replaces GridFunction::ProjectCoefficient(), which cannot be used since
       the DOFs require derivatives. */
   void Interpolate(Coefficient &u, VectorCoefficient &grad_u,
                    ParGridFunction &x) const;
};


/** @brief Integrator for a(u,v) = (Q Laplace(u), Laplace(v)), with an optional
    scalar coefficient Q (default: 1).

    For ReducedHCTTriangle, the default quadrature is exact if Q is constant. */
class LaplaceLaplaceIntegrator : public BilinearFormIntegrator
{
private:
   Coefficient *Q;
   Vector laplacian;

protected:
   const IntegrationRule *GetDefaultIntegrationRule(
      const FiniteElement &trial_fe, const FiniteElement &test_fe,
      const ElementTransformation &trans) const override;

public:
   LaplaceLaplaceIntegrator(const IntegrationRule *ir = nullptr)
      : BilinearFormIntegrator(ir), Q(nullptr) { }

   LaplaceLaplaceIntegrator(Coefficient &q, const IntegrationRule *ir = nullptr)
      : BilinearFormIntegrator(ir), Q(&q) { }

   void AssembleElementMatrix(const FiniteElement &el,
                              ElementTransformation &Trans,
                              DenseMatrix &elmat) override;
};

} // namespace mfem

#endif // MFEM_REDUCED_HCT_HPP
