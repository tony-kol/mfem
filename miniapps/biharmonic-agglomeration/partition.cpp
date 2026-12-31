#include "partition.hpp"

#include <algorithm>
#include <map>
#include <vector>

#ifdef MFEM_USE_METIS_5
#include "metis.h"
#else
#error "METIS is required"
#endif

namespace mfem
{

/** @brief Modify the partitioning @a p of the graph (I,J) such that all parts are
    connected and nonempty.

    METIS does not guarantee this: METIS_PartGraphRecursive ignores
    METIS_OPTION_CONTIG. Each part keeps its largest connected component. Any other
    component is moved to the adjacent part it shares the most edges with (the
    smallest one, in case of a tie).

    If the graph is connected, the number of parts does not increase. Otherwise,
    additional parts are created where a component of the graph has none. */
static void MakePartsContiguous(const Array<idx_t> &I, const Array<idx_t> &J,
                                Array<idx_t> &p)
{
   const int n = p.Size();
   if (n == 0) { return; }

   // Connected components of all the parts
   std::vector<std::vector<int>> components;
   std::vector<bool> visited(n, false);
   for (int i = 0; i < n; i++)
   {
      if (visited[i]) { continue; }
      visited[i] = true;
      std::vector<int> comp(1, i);
      for (size_t k = 0; k < comp.size(); k++)
      {
         for (int l = I[comp[k]]; l < I[comp[k]+1]; l++)
         {
            const int j = J[l];
            if (visited[j] || p[j] != p[i]) { continue; }
            visited[j] = true;
            comp.push_back(j);
         }
      }
      components.push_back(std::move(comp));
   }
   std::stable_sort(components.begin(), components.end(),
                    [](const std::vector<int> &a, const std::vector<int> &b)
   { return a.size() > b.size(); });

   // Keep the largest component of each part, unassign the others
   int npart = p.Max() + 1;
   std::vector<int> size(npart, 0);
   std::vector<std::vector<int>> fragments; // from largest to smallest
   for (auto &comp : components)
   {
      const int part = p[comp[0]];
      if (size[part] == 0) { size[part] = comp.size(); continue; }
      for (int i : comp) { p[i] = -1; }
      fragments.push_back(std::move(comp));
   }

   // Assign the fragments to adjacent parts, which remain connected
   while (!fragments.empty())
   {
      std::vector<std::vector<int>> remaining;
      for (auto &fragment : fragments)
      {
         std::map<int, int> num_edges; // adjacent part -> number of edges
         for (int i : fragment)
         {
            for (int l = I[i]; l < I[i+1]; l++)
            {
               if (p[J[l]] >= 0) { num_edges[p[J[l]]]++; }
            }
         }
         int best = -1;
         for (const auto &q : num_edges)
         {
            if (best < 0 || q.second > num_edges[best] ||
                (q.second == num_edges[best] && size[q.first] < size[best]))
            {
               best = q.first;
            }
         }
         if (best < 0) { remaining.push_back(std::move(fragment)); continue; }
         for (int i : fragment) { p[i] = best; }
         size[best] += fragment.size();
      }
      if (remaining.size() == fragments.size())
      {
         // No fragment is adjacent to a part: they are in components of the graph
         // without any part. Make the largest one a new part.
         for (int i : remaining[0]) { p[i] = npart; }
         size.push_back(remaining[0].size());
         npart++;
         remaining.erase(remaining.begin());
      }
      fragments = std::move(remaining);
   }

   // Remove empty parts from the numbering
   std::vector<int> number(npart, -1);
   int num = 0;
   for (int q = 0; q < npart; q++) { if (size[q] > 0) { number[q] = num++; } }
   for (int i = 0; i < n; i++) { p[i] = number[p[i]]; }
}

Array<idx_t> PartitionMesh(Mesh &mesh, const int npart, const int part_method,
                           OptRef<Array<int>> subset)
{
   // const int part_method = 3;

   const int ne = subset ? subset->Size() : mesh.GetNE();

   // if (subset){
   //    for (int l = 0; l < 5; l++){
   //       std::cout << "sub[l]: " << (*subset)[l] << std::endl;
   //    }
   // }

   idx_t mpart = npart;
   Array<idx_t> p(ne);

   // Early return if more partitions than elements are requested.
   if (ne <= npart)
   {
      for (int i = 0; i < ne; i++)
      {
         p[i] = i;
      }
      return p;
   }

   const Table &e2e = mesh.ElementToElementTable();
   Array<idx_t> I, J;
   {
      const int *iI = e2e.HostReadI();
      const int *iJ = e2e.HostReadJ();
      const int m = iI[ne];
      I.SetSize(ne+1);
      if (subset){
         I[0] = 0;
         for (int r=0; r<ne; r++){
            I[r+1] = I[r];
            for (int c=0; c<ne; c++){
               bool non_zero = false; 
               for (int i=iI[(*subset)[r]]; i < iI[(*subset)[r]+1]; i++){
                  non_zero = (iJ[i] == (*subset)[c] ? true : non_zero);
               }
               if (non_zero){I[r+1] += 1; J.Append(c);}
            }
         }
      //for (int k = 0; k < ne+1; k++){std::cout << "k: " << k << std::endl; std::cout << "I[k]: " << I[k] << std::endl;}
      //for (int k = 0; k < J.Size(); k++){std::cout << "k: " << k << std::endl; std::cout << "J[k]: " << J[k] << std::endl;}
      }
      else{
         J.SetSize(m);
         for (int k = 0; k < ne + 1; k++) { I[k] = iI[k];}
         for (int k = 0; k < m; k++) { J[k] = iJ[k];}
      }
   }

   // Special case for one partition requested. There can be more in the result,
   // if the mesh, or the subset, is not connected.
   if (npart == 1)
   {
      p = 0;
      MakePartsContiguous(I, J, p);
      return p;
   }

   idx_t options[40];
   METIS_SetDefaultOptions(options);
   // Only used by METIS_PartGraphKway; see also MakePartsContiguous().
   options[METIS_OPTION_CONTIG] = 1;

   // If the mesh is disconnected, disable METIS_OPTION_CONTIG.
   // {
   //    Array<int> part(partitioning, ne);
   //    part = 0; // single part for the whole mesh
   //    Array<int> component; // size will be set to num. elem.
   //    Array<int> num_comp;  // size will be set to num. parts (1)
   //    mesh.FindPartitioningComponents(*el_to_el, part, component, num_comp);
   //    if (num_comp[0] > 1) { options[METIS_OPTION_CONTIG] = 0; }
   // }

   // Sort the neighbor lists
   if (part_method >= 0 && part_method <= 2)
   {
      for (int i = 0; i < ne; i++)
      {
         // Sort in increasing order.
         // std::sort(J+I[i], J+I[i+1]);

         // Sort in decreasing order, as in previous versions of MFEM.
         std::sort(J+I[i], J+I[i+1], std::greater<idx_t>());
      }
   }
   // This function should be used to partition a graph into a small
   // number of partitions (less than 8).
   if (part_method == 0 || part_method == 3)
   {
      idx_t n = ne;
      idx_t ncon = 1;
      idx_t edgecut;
      const idx_t err = METIS_PartGraphRecursive(
                           &n, &ncon, I, J, NULL, NULL, NULL, &mpart, NULL,
                           NULL, options, &edgecut, p.HostWrite());
      MFEM_VERIFY(err == 1, "Error in METIS_PartGraphRecursive");
   }

   // This function should be used to partition a graph into a large
   // number of partitions (greater than 8).
   if (part_method == 1 || part_method == 4)
   {
      idx_t n = ne;
      idx_t ncon = 1;
      idx_t edgecut;
      const idx_t err = METIS_PartGraphKway(
                           &n, &ncon, I, J, NULL, NULL, NULL, &mpart, NULL,
                           NULL, options, &edgecut, p.HostWrite());
      MFEM_VERIFY(err == 1, "Error in METIS_PartGraphKway");
   }

   // Check for empty partitionings (a "feature" in METIS)
   // if (npart > 1 && ne > npart)
   // {
   //    Array< Pair<int,int> > psize(npart);
   //    int empty_parts;

   //    // Count how many elements are in each partition, and store the result in
   //    // psize, where psize[i].one is the number of elements, and psize[i].two
   //    // is partition index. Keep track of the number of empty parts.
   //    auto count_partition_elements = [&]()
   //    {
   //       for (int i = 0; i < npart; i++)
   //       {
   //          psize[i].one = 0;
   //          psize[i].two = i;
   //       }

   //       for (int i = 0; i < ne; i++)
   //       {
   //          psize[partitioning[i]].one++;
   //       }

   //       empty_parts = 0;
   //       for (int i = 0; i < npart; i++)
   //       {
   //          if (psize[i].one == 0) { empty_parts++; }
   //       }
   //    };

   //    count_partition_elements();

   //    // This code just split the largest partitionings in two.
   //    // Do we need to replace it with something better?
   //    while (empty_parts)
   //    {
   //       if (print_messages)
   //       {
   //          mfem::err << "Mesh::GeneratePartitioning(...): METIS returned "
   //                    << empty_parts << " empty parts!"
   //                    << " Applying a simple fix ..." << endl;
   //       }

   //       SortPairs<int,int>(psize, npart);

   //       for (int i = npart-1; i > npart-1-empty_parts; i--)
   //       {
   //          psize[i].one /= 2;
   //       }

   //       for (int j = 0; j < ne; j++)
   //       {
   //          for (int i = npart-1; i > npart-1-empty_parts; i--)
   //          {
   //             if (psize[i].one == 0 || partitioning[j] != psize[i].two)
   //             {
   //                continue;
   //             }
   //             else
   //             {
   //                partitioning[j] = psize[npart-1-i].two;
   //                psize[i].one--;
   //             }
   //          }
   //       }

   //       // Check for empty partitionings again
   //       count_partition_elements();
   //    }
   // }

   MakePartsContiguous(I, J, p);

   return p;
}

}