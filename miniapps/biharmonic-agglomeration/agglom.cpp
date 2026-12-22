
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

using namespace std;

namespace mfem
{
std::vector<std::vector<std::vector<int>>> Agglomerate(Mesh &mesh, int ncoarse, int num_levels)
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

   return E;
}


AgglomerationMultigrid::AgglomerationMultigrid(
   FiniteElementSpace &fes, SparseMatrix &Af, int ncoarse, int num_levels, int smoother_choice, bool paraview_vis)
{
    cout<< "AgglomerationMultigrid constructor -- not yet implemented" << endl;
}
} // namespace mfem