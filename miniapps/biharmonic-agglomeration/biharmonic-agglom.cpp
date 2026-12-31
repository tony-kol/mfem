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

//          Biharmonic problem with agglomeration multigrid
//
// Compile with: make biharmonic-agglom
//
// Sample runs:  biharmonic-agglom
//               biharmonic-agglom -r 6 -nc 32 -pre 2 -post 2
//               biharmonic-agglom -r 6 -nc 8 -l 4 -w
//               biharmonic-agglom -m ../../data/star.mesh -r 3
//
// Description:  Solves Delta^2 u = f with the clamped boundary conditions
//               u = du/dn = 0, discretized with reduced HCT elements. The linear
//               system is solved with CG, preconditioned by a multigrid
//               based on element agglomeration, with two or more levels.
//
//               By default, the domain is the unit square, and f is such that
//               u = sin(pi x)^2 sin(pi y)^2. If a mesh is given, f = 1.
//
//               The solution, and the agglomerates, are saved for ParaView in
//               the directory "paraview".
//
//               This program only runs on one MPI rank.

#include "agglom.hpp"
#include "reduced_hct.hpp"

#include <cmath>
#include <iostream>

using namespace std;
using namespace mfem;

int main(int argc, char *argv[])
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   MFEM_VERIFY(Mpi::WorldSize() == 1, "this program only runs on one MPI rank");

   const char *mesh_file = "";
   int refinements = 4;
   int ncoarse = 15;
   int levels = 2;
   bool w_cycle = false;
   int pre_smoothing = 1; 
   int post_smoothing = 1;
   real_t rel_tol = 1e-10;
   int max_iter = 1000;
   bool paraview = true;

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh",
                  "Mesh file (2D, straight-sided; split into triangles if "
                  "necessary). Default: 4x4 mesh of the unit square.");
   args.AddOption(&refinements, "-r", "--refine",
                  "Number of uniform refinements.");
   args.AddOption(&ncoarse, "-nc", "--ncoarse",
                  "Number of elements, of the next finer level, per "
                  "agglomerate.");
   args.AddOption(&levels, "-l", "--levels",
                  "Number of multigrid levels, including the finest one.");
   args.AddOption(&w_cycle, "-w", "--w-cycle", "-v", "--v-cycle",
                  "Type of the multigrid cycle.");
   args.AddOption(&pre_smoothing, "-pre", "--pre-smoothing",
                  "Number of pre-smoothing steps.");
   args.AddOption(&post_smoothing, "-post", "--post-smoothing",
                  "Number of post-smoothing steps.");
   args.AddOption(&rel_tol, "-tol", "--rel-tol",
                  "Relative tolerance of the linear solver.");
   args.AddOption(&max_iter, "-mi", "--max-iter",
                  "Maximum number of iterations of the linear solver.");
   args.AddOption(&paraview, "-pv", "--paraview", "-no-pv", "--no-paraview",
                  "Save the solution and the agglomerates for ParaView.");
   args.ParseCheck();
   MFEM_VERIFY(pre_smoothing >= 0 && post_smoothing >= 0 &&
               pre_smoothing + post_smoothing > 0,
               "at least one smoothing step is required");

   // 1. Mesh and finite element space
   const bool unit_square = (mesh_file[0] == '\0');
   Mesh input = unit_square ? Mesh::MakeCartesian2D(4, 4, Element::TRIANGLE)
                : Mesh(mesh_file);
   Mesh mesh = Mesh::MakeSimplicial(input);
   for (int l = 0; l < refinements; l++) { mesh.UniformRefinement(); }
   ParMesh pmesh(MPI_COMM_WORLD, mesh);

   ReducedHCT_FECollection fec;
   ReducedHCTFESpace fes(&pmesh, &fec);

   // Clamped boundary: all the dofs of the boundary vertices are zero
   Array<int> ess_tdof_list;
   fes.GetBoundaryTrueDofs(ess_tdof_list);

   // 2. Linear system. On one rank, it can be assembled as a SparseMatrix.
   auto s = [](real_t t) { return 0.5*(1 - cos(2*M_PI*t)); };
   auto d2s = [](real_t t) { return 2*pow(M_PI, 2)*cos(2*M_PI*t); };
   auto d4s = [](real_t t) { return -8*pow(M_PI, 4)*cos(2*M_PI*t); };
   FunctionCoefficient u_exact([=](const Vector &p)
   { return s(p(0))*s(p(1)); });
   FunctionCoefficient f([=](const Vector &p)
   {
      if (!unit_square) { return real_t(1.0); }
      return d4s(p(0))*s(p(1)) + 2*d2s(p(0))*d2s(p(1)) + s(p(0))*d4s(p(1));
   });

   const IntegrationRule &ir = ReducedHCTTriangle::GetCompositeRule(8);
   LinearForm b(&fes);
   b.AddDomainIntegrator(new DomainLFIntegrator(f, &ir));
   b.Assemble();

   BilinearForm a(&fes);
   a.AddDomainIntegrator(new LaplaceLaplaceIntegrator);
   a.Assemble();

   ParGridFunction x(&fes);
   x = 0.0;
   SparseMatrix A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);

   // 3. Preconditioner
   StopWatch timer;
   timer.Start();
   AgglomerationMultigrid M(fes, A, ess_tdof_list, ncoarse, levels,
                            AgglomerationMultigrid::GAUSS_SEIDEL, paraview);
   M.SetCycleType(w_cycle ? Multigrid::CycleType::WCYCLE
                  : Multigrid::CycleType::VCYCLE, pre_smoothing, post_smoothing);
   timer.Stop();
   for (int l = levels - 1; l >= 0; l--)
   {
      cout << "level " << l << ": " << M.GetOperatorAtLevel(l)->Height()
           << " dofs";
      if (l < levels - 1)
      {
         cout << " (" << M.GetNumCoarseVertexDofs(l) << " vertex + "
              << M.GetNumCoarseMomentDofs(l) << " moment)";
      }
      cout << endl;
   }
   cout << "preconditioner setup: " << timer.RealTime() << " s" << endl;

   // 4. Solve. CG requires a symmetric preconditioner, i.e. the same number of
   //    pre- and post-smoothing steps.
   CGSolver cg(MPI_COMM_WORLD);
   GMRESSolver gmres(MPI_COMM_WORLD);
   gmres.SetKDim(100);
   const bool symmetric = (pre_smoothing == post_smoothing);
   IterativeSolver &solver = symmetric ? static_cast<IterativeSolver &>(cg)
                             : static_cast<IterativeSolver &>(gmres);
   cout << "solver: " << (symmetric ? "CG" : "GMRES (nonsymmetric cycle)")
        << endl;
   solver.SetRelTol(rel_tol);
   solver.SetMaxIter(max_iter);
   solver.SetPrintLevel(IterativeSolver::PrintLevel().Errors().Warnings()
                        .Summary());
   solver.SetOperator(A); // before SetPreconditioner(), see Multigrid
   solver.SetPreconditioner(M);
   timer.Clear();
   timer.Start();
   solver.Mult(B, X);
   timer.Stop();
   cout << "solve: " << timer.RealTime() << " s" << endl;
   a.RecoverFEMSolution(X, b, x);

   if (unit_square)
   {
      const IntegrationRule *irs[Geometry::NumGeom] = {};
      irs[Geometry::TRIANGLE] = &ir;
      cout << "L2 error: " << x.ComputeL2Error(u_exact, irs) << endl;
   }

   // 5. Output
   if (paraview)
   {
      ParaViewDataCollection dc("biharmonic-agglom", &pmesh);
      dc.SetPrefixPath("paraview");
      dc.SetLevelsOfDetail(3);
      dc.SetHighOrderOutput(true);
      dc.RegisterField("u", &x);
      dc.Save();
   }
   return solver.GetConverged() ? 0 : 1;
}
