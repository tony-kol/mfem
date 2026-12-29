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

//             Verification of the reduced HCT element and space
//
// Compile with: make hct_test
//
// Sample runs:  mpirun -np 4 hct_test
//               mpirun -np 4 hct_test -r 6
//               mpirun -np 4 hct_test -m ../../data/star.mesh
//
// Description:  1. Checks the defining properties of the element on a few
//                  triangles: unisolvence, derivatives, C^1 continuity inside K,
//                  linear normal derivatives on the edges.
//               2. Checks that random functions are C^1 across mesh edges.
//               3. Patch test: solves Delta^2 u = 0 with a quadratic solution,
//                  which must be reproduced up to the solver tolerance.
//               4. Convergence for the clamped problem Delta^2 u = f on the unit
//                  square: expected rates are 1 in H^2, and 2 in H^1 and L^2.
//
//               The exit code is nonzero if any of these checks fails.

#include "reduced_hct.hpp"

#include <cmath>
#include <iostream>

using namespace std;
using namespace mfem;

static bool Report(const char *name, real_t err, real_t tol)
{
   const bool ok = (err <= tol); // false for NaN
   if (Mpi::Root())
   {
      cout << (ok ? "  [ ok ]  " : "  [FAIL]  ") << name << ": " << err << endl;
   }
   return ok;
}

static real_t GlobalMax(real_t x)
{
   MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                 MPI_COMM_WORLD);
   return x;
}

static real_t MaxDiff(const DenseMatrix &A, const DenseMatrix &B)
{
   DenseMatrix D(A);
   D -= B;
   return D.MaxMaxNorm();
}

/// Checks on single triangles, given by their Jacobians.
static bool TestElement()
{
   // Columns: a_1 - a_0, a_2 - a_0. The last triangle has negative orientation.
   const real_t jac[4][4] = { {1.0, 0.0, 0.0, 1.0}, {2.0, 0.3, -0.4, 0.7},
      {0.1, -0.5, 0.9, 0.2}, {0.2, 1.1, 1.3, 0.4}
   };
   real_t e_dof = 0.0, e_der = 0.0, e_c1 = 0.0, e_nor = 0.0, e_sum = 0.0;

   for (auto &j : jac)
   {
      DenseMatrix J(2), Jinv(2);
      for (int i = 0; i < 4; i++) { J.Data()[i] = j[i]; }
      CalcInverse(J, Jinv);
      ReducedHCTTriangle fe;
      fe.SetJacobian(J);

      Vector shape(9), sp(9), sm(9);
      DenseMatrix ds(9,2), dsp(9,2), dsm(9,2), hess(9,3), grad(9,2);

      // Unisolvence: DOF m of basis function n is delta_mn
      for (int v = 0; v < 3; v++)
      {
         const IntegrationPoint &ip = fe.GetNodes().IntPoint(3*v);
         fe.CalcShape(ip, shape);
         fe.CalcDShape(ip, ds);
         Mult(ds, Jinv, grad);
         for (int n = 0; n < 9; n++)
         {
            e_dof = max(e_dof, abs(shape(n) - (n == 3*v)));
            e_dof = max(e_dof, abs(grad(n,0) - (n == 3*v+1)));
            e_dof = max(e_dof, abs(grad(n,1) - (n == 3*v+2)));
         }
      }

      // Partition of unity, and derivatives against central differences
      const real_t h = 1e-5;
      const real_t pts[3][2] = {{0.5, 0.35}, {0.12, 0.44}, {0.4, 0.11}};
      for (auto &p : pts)
      {
         IntegrationPoint ip, ipp, ipm;
         ip.Set2(p[0], p[1]);
         fe.CalcShape(ip, shape);
         fe.CalcDShape(ip, ds);
         fe.CalcHessian(ip, hess);
         e_sum = max(e_sum, abs(shape(0) + shape(3) + shape(6) - 1.0));
         for (int d = 0; d < 2; d++)
         {
            ipp.Set2(p[0] + (d == 0)*h, p[1] + (d == 1)*h);
            ipm.Set2(p[0] - (d == 0)*h, p[1] - (d == 1)*h);
            fe.CalcShape(ipp, sp);
            fe.CalcShape(ipm, sm);
            fe.CalcDShape(ipp, dsp);
            fe.CalcDShape(ipm, dsm);
            for (int n = 0; n < 9; n++)
            {
               e_der = max(e_der, abs((sp(n) - sm(n))/(2*h) - ds(n,d)));
               for (int c = 0; c < 2; c++)
               {
                  e_der = max(e_der, abs((dsp(n,c) - dsm(n,c))/(2*h)
                                         - hess(n,c+d)));
               }
            }
         }
      }

      // C^1 across the interior edges [a_v,b]: compare points at a distance
      // of 2*eps on the two sides; the difference must be O(eps)
      const real_t a[3][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}};
      const real_t eps = 1e-10;
      for (int v = 0; v < 3; v++)
      {
         for (real_t s : {0.2, 0.5, 0.9})
         {
            const real_t dx = 1.0/3.0 - a[v][0], dy = 1.0/3.0 - a[v][1];
            const real_t x = a[v][0] + s*dx, y = a[v][1] + s*dy;
            IntegrationPoint ipp, ipm;
            ipp.Set2(x - eps*dy, y + eps*dx);
            ipm.Set2(x + eps*dy, y - eps*dx);
            fe.CalcShape(ipp, sp);
            fe.CalcShape(ipm, sm);
            fe.CalcDShape(ipp, dsp);
            fe.CalcDShape(ipm, dsm);
            sp -= sm;
            e_c1 = max(e_c1, max(sp.Normlinf(), MaxDiff(dsp, dsm)));
         }
      }

      // The normal derivatives are linear on the edges
      for (int k = 0; k < 3; k++)
      {
         const real_t *ai = a[(k+1)%3], *aj = a[(k+2)%3];
         Vector t_ref(2), t(2), nor(2), dn[3];
         t_ref(0) = aj[0] - ai[0];
         t_ref(1) = aj[1] - ai[1];
         J.Mult(t_ref, t);
         nor(0) = t(1);
         nor(1) = -t(0);
         nor /= nor.Norml2();
         const real_t s[3] = {0.0, 0.3, 1.0};
         for (int q = 0; q < 3; q++)
         {
            IntegrationPoint ip;
            ip.Set2(ai[0] + s[q]*t_ref(0), ai[1] + s[q]*t_ref(1));
            fe.CalcDShape(ip, ds);
            Mult(ds, Jinv, grad);
            dn[q].SetSize(9);
            grad.Mult(nor, dn[q]);
         }
         for (int n = 0; n < 9; n++)
         {
            e_nor = max(e_nor, abs(dn[1](n) - 0.7*dn[0](n) - 0.3*dn[2](n)));
         }
      }
   }

   bool ok = Report("DOF_m(phi_n) = delta_mn", e_dof, 1e-12);
   ok = Report("partition of unity", e_sum, 1e-12) && ok;
   ok = Report("gradients, Hessians vs. differences", e_der, 1e-6) && ok;
   ok = Report("jumps of p, grad p inside K", e_c1, 1e-7) && ok;
   ok = Report("nonlinear part of dp/dn on edges", e_nor, 1e-12) && ok;
   return ok;
}

/** Check C^1 continuity across all mesh edges, including those shared by two
    ranks, for a random function. */
static bool TestContinuity(ReducedHCTFESpace &fes)
{
   ParMesh &pmesh = *fes.GetParMesh();
   ParGridFunction x(&fes);
   Vector X(fes.GetTrueVSize());
   X.Randomize(1 + fes.GetMyRank());
   x.SetFromTrueDofs(X);

   // Value and gradient at the current point of an element
   auto Eval = [&](ElementTransformation &T, Vector &w)
   {
      Vector g;
      w.SetSize(3);
      w(0) = x.GetValue(T);
      x.GetGradient(T, g);
      w(1) = g(0);
      w(2) = g(1);
   };

   real_t err = 0.0;
   Vector w1, w2;
   for (int f = 0; f < pmesh.GetNumFaces(); f++)
   {
      FaceElementTransformations *T = pmesh.GetInteriorFaceTransformations(f);
      if (!T) { continue; }
      for (real_t s : {0.15, 0.5, 0.7})
      {
         IntegrationPoint ip;
         ip.Set1w(s, 0.0);
         T->SetAllIntPoints(&ip);
         Eval(*T->Elem1, w1);
         Eval(*T->Elem2, w2);
         w1 -= w2;
         err = max(err, w1.Normlinf());
      }
   }
   bool ok = Report("jumps on edges inside a rank", GlobalMax(err), 1e-10);

   // Shared edges: use an auxiliary space with one DOF per edge (its midpoint).
   // Reducing with max and min over the ranks gives the largest difference.
   H1_FECollection p2(2, 2);
   ParFiniteElementSpace mid(&pmesh, &p2);
   GroupCommunicator &gc = mid.GroupComm();
   Array<real_t> lo(mid.GetVSize()), hi(mid.GetVSize());
   err = 0.0;
   for (int c = 0; c < 3; c++)
   {
      lo = 0.0;
      hi = 0.0;
      for (int sf = 0; sf < pmesh.GetNSharedFaces(); sf++)
      {
         const int f = pmesh.GetSharedFace(sf);
         FaceElementTransformations *T =
            pmesh.GetFaceElementTransformations(f, 1 | 4 | 16);
         IntegrationPoint ip;
         ip.Set1w(0.5, 0.0);
         T->SetAllIntPoints(&ip);
         Eval(*T->Elem1, w1);
         Array<int> dofs;
         mid.GetEdgeInteriorDofs(f, dofs);
         lo[dofs[0]] = hi[dofs[0]] = w1(c);
      }
      gc.Reduce<real_t>(lo, GroupCommunicator::Min<real_t>);
      gc.Bcast(lo);
      gc.Reduce<real_t>(hi, GroupCommunicator::Max<real_t>);
      gc.Bcast(hi);
      for (int i = 0; i < lo.Size(); i++) { err = max(err, hi[i] - lo[i]); }
   }
   return Report("jumps on edges shared by ranks", GlobalMax(err), 1e-10) && ok;
}

/** Solve a(x,v) = (f,v) for all v that vanish, with their gradients, on the
    boundary. The boundary DOFs of @a x prescribe u and grad(u). Returns the
    number of iterations, or -1 if the solver did not converge. */
static int Solve(ReducedHCTFESpace &fes, Coefficient &f, ParGridFunction &x)
{
   // All three DOFs of the boundary vertices are essential
   Array<int> ess_bdr(fes.GetParMesh()->bdr_attributes.Max()), ess_tdof_list;
   ess_bdr = 1;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

   ParLinearForm b(&fes);
   b.AddDomainIntegrator(
      new DomainLFIntegrator(f, &ReducedHCTTriangle::GetCompositeRule(8)));
   b.Assemble();

   ParBilinearForm a(&fes);
   a.AddDomainIntegrator(new LaplaceLaplaceIntegrator);
   a.Assemble();

   HypreParMatrix A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);

   //HypreBoomerAMG amg(A);
   OperatorJacobiSmoother M(a, ess_tdof_list);
   //amg.SetPrintLevel(0);
   CGSolver cg(fes.GetComm());
   cg.SetRelTol(1e-11);
   cg.SetMaxIter(200000);
   cg.SetPreconditioner(M);
   //cg.SetPreconditioner(amg);
   cg.SetOperator(A);
   cg.Mult(B, X);
   a.RecoverFEMSolution(X, b, x);
   return cg.GetConverged() ? cg.GetNumIterations() : -1;
}

/// L^2 norm of Laplace(u_h) - Laplace(u); on H^2_0 this is the H^2 seminorm.
static real_t LaplacianError(const ParGridFunction &x, Coefficient &lap_u)
{
   const IntegrationRule &ir = ReducedHCTTriangle::GetCompositeRule(8);
   const ParFiniteElementSpace &fes = *x.ParFESpace();
   Vector lap;
   real_t err = 0.0;
   for (int i = 0; i < fes.GetNE(); i++)
   {
      x.GetLaplacians(i, ir, lap);
      ElementTransformation &T = *fes.GetElementTransformation(i);
      for (int q = 0; q < ir.GetNPoints(); q++)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         T.SetIntPoint(&ip);
         const real_t d = lap(q) - lap_u.Eval(T, ip);
         err += ip.weight*T.Weight()*d*d;
      }
   }
   MPI_Allreduce(MPI_IN_PLACE, &err, 1, MPITypeMap<real_t>::mpi_type, MPI_SUM,
                 fes.GetComm());
   return sqrt(err);
}

/// Split into triangles, refine to at least @a min_ne elements, and partition.
static ParMesh Distribute(Mesh &serial, int min_ne)
{
   Mesh mesh = Mesh::MakeSimplicial(serial);
   while (mesh.GetNE() < min_ne) { mesh.UniformRefinement(); }
   MFEM_VERIFY(mesh.GetNE() >= Mpi::WorldSize(), "too many MPI ranks");
   return ParMesh(MPI_COMM_WORLD, mesh);
}

static bool TestPatch(ReducedHCTFESpace &fes)
{
   FunctionCoefficient u([](const Vector &p)
   { return 1 - p(0) + 2*p(1) + p(0)*p(0) + 3*p(0)*p(1) - p(1)*p(1); });
   VectorFunctionCoefficient grad_u(2, [](const Vector &p, Vector &g)
   { g(0) = -1 + 2*p(0) + 3*p(1); g(1) = 2 + 3*p(0) - 2*p(1); });
   ConstantCoefficient zero(0.0);

   ParGridFunction x(&fes);
   fes.Interpolate(u, grad_u, x);
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::TRIANGLE] = &ReducedHCTTriangle::GetCompositeRule(8);
   bool ok = Report("L2 error of the interpolant", x.ComputeL2Error(u, irs),
                    1e-10);

   // Keep the boundary values only, and solve for the rest
   Array<int> ess_bdr(fes.GetParMesh()->bdr_attributes.Max()), ess;
   ess_bdr = 1;
   fes.GetEssentialVDofs(ess_bdr, ess);
   for (int i = 0; i < x.Size(); i++) { if (!ess[i]) { x(i) = 0.0; } }
   const int it = Solve(fes, zero, x);
   ok = Report("L2 error of the solution",
               it < 0 ? infinity() : x.ComputeL2Error(u, irs), 1e-7) && ok;
   return ok;
}

/// Clamped problem on the unit square, u = s(x) s(y) with s(t) = sin(pi t)^2.
static bool TestConvergence(int levels, bool paraview)
{
   auto s = [](real_t t) { return 0.5*(1 - cos(2*M_PI*t)); };
   auto ds = [](real_t t) { return M_PI*sin(2*M_PI*t); };
   auto d2s = [](real_t t) { return 2*pow(M_PI, 2)*cos(2*M_PI*t); };
   auto d4s = [](real_t t) { return -8*pow(M_PI, 4)*cos(2*M_PI*t); };

   FunctionCoefficient u([=](const Vector &p) { return s(p(0))*s(p(1)); });
   VectorFunctionCoefficient grad_u(2, [=](const Vector &p, Vector &g)
   { g(0) = ds(p(0))*s(p(1)); g(1) = s(p(0))*ds(p(1)); });
   FunctionCoefficient lap_u([=](const Vector &p)
   { return d2s(p(0))*s(p(1)) + s(p(0))*d2s(p(1)); });
   FunctionCoefficient f([=](const Vector &p)
   {
      return d4s(p(0))*s(p(1)) + 2*d2s(p(0))*d2s(p(1)) + s(p(0))*d4s(p(1));
   });

   // Distort the mesh, to have triangles of different shapes
   Mesh square = Mesh::MakeCartesian2D(4, 4, Element::TRIANGLE);
   square.Transform([](const Vector &p, Vector &q)
   {
      const real_t b = 0.08*sin(2*M_PI*p(0))*sin(2*M_PI*p(1));
      q = p;
      q(0) += b + 0.05*sin(M_PI*p(0))*sin(M_PI*p(1));
      q(1) -= b;
   });
   ParMesh pmesh = Distribute(square, 128);

   ReducedHCT_FECollection fec;
   ReducedHCTFESpace fes(&pmesh, &fec);
   ParGridFunction x(&fes);
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::TRIANGLE] = &ReducedHCTTriangle::GetCompositeRule(8);

   if (Mpi::Root())
   {
      cout << "      DOFs    CG it    L2 error  rate    H1 error  rate"
           "    H2 error  rate" << endl;
   }
   real_t last[3] = {0.0, 0.0, 0.0}, rate[3] = {0.0, 0.0, 0.0};
   bool ok = true;
   for (int l = 0; l < levels; l++)
   {
      if (l > 0)
      {
         pmesh.UniformRefinement();
         fes.Update(false);
         x.Update();
      }
      x = 0.0;
      const int it = Solve(fes, f, x);
      ok = ok && (it >= 0);
      const real_t err[3] = { x.ComputeL2Error(u, irs),
                              x.ComputeGradError(&grad_u, irs),
                              LaplacianError(x, lap_u)
                            };
      const HYPRE_BigInt ndofs = fes.GlobalTrueVSize();
      if (Mpi::Root()) { printf("%10lld %8d", (long long) ndofs, it); }
      for (int i = 0; i < 3; i++)
      {
         rate[i] = l ? log2(last[i]/err[i]) : 0.0;
         last[i] = err[i];
         if (Mpi::Root()) { printf("  %10.4e  %4.2f", err[i], rate[i]); }
      }
      if (Mpi::Root()) { printf("\n"); fflush(stdout); }
   }
   if (levels >= 4)
   {
      ok = Report("2 - L2 rate", 2 - rate[0], 0.15) && ok;
      ok = Report("2 - H1 rate", 2 - rate[1], 0.15) && ok;
      ok = Report("1 - H2 rate", 1 - rate[2], 0.1) && ok;
   }

   if (paraview)
   {
      ParaViewDataCollection dc("paraview/hct_test", &pmesh);
      dc.SetLevelsOfDetail(3);
      dc.SetHighOrderOutput(true);
      dc.RegisterField("u", &x);
      dc.Save();
   }
   return ok;
}

int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   Hypre::Init();

   const char *mesh_file = "../../data/inline-tri.mesh";
   int levels = 4;
   bool paraview = false;

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh",
                  "Mesh for the continuity and patch tests (2D, straight-sided; "
                  "split into triangles if necessary).");
   args.AddOption(&levels, "-r", "--refine",
                  "Number of meshes in the convergence test.");
   args.AddOption(&paraview, "-pv", "--paraview", "-no-pv", "--no-paraview",
                  "Save the last solution for ParaView.");
   args.ParseCheck();

   bool ok = true;
   if (Mpi::Root()) { cout << "\nElement:" << endl; }
   ok = TestElement() && ok;
   {
      Mesh mesh(mesh_file);
      ParMesh pmesh = Distribute(mesh, 500);
      ReducedHCT_FECollection fec;
      ReducedHCTFESpace fes(&pmesh, &fec);
      if (Mpi::Root()) { cout << "\nContinuity:" << endl; }
      ok = TestContinuity(fes) && ok;
      if (Mpi::Root()) { cout << "\nPatch test:" << endl; }
      ok = TestPatch(fes) && ok;
   }
   if (Mpi::Root()) { cout << "\nConvergence:" << endl; }
   ok = TestConvergence(levels, paraview) && ok;

   if (Mpi::Root()) { cout << (ok ? "\nPASSED" : "\nFAILED") << endl; }
   return ok ? 0 : 1;
}
