# Copyright (c) 2010-2026, Lawrence Livermore National Security, LLC. Produced
# at the Lawrence Livermore National Laboratory. All Rights reserved. See files
# LICENSE and NOTICE for details. LLNL-CODE-806117.
#
# This file is part of the MFEM library. For more information and source code
# availability visit https://mfem.org.
#
# MFEM is free software; you can redistribute it and/or modify it under the
# terms of the BSD-3 license. We welcome feedback and contributions, see file
# CONTRIBUTING.md for details.

# Use the MFEM build directory
MFEM_DIR ?= ../..
CONFIG_MK = $(MFEM_DIR)/config/config.mk
MFEM_LIB_FILE = mfem_is_not_built
-include $(CONFIG_MK)

# Objects needed by all programs that use the reduced HCT space
HCT_OBJ = reduced_hct.o
# Objects needed by programs that use the agglomeration multigrid
AGGLOM_OBJ = agglom.o partition.o

.SUFFIXES:
.PHONY: all agglom test clean

all: hct_test biharmonic-agglom

# Compile the agglomeration sources
agglom: $(AGGLOM_OBJ)

# Remove built-in rules
%: %.cpp
%.o: %.cpp

# Compile the reduced HCT test program
hct_test: hct_test.o $(HCT_OBJ) $(AGGLOM_OBJ)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $^ -o $@ $(MFEM_LIBS)

# Compile the biharmonic solver with agglomeration multigrid
biharmonic-agglom: biharmonic-agglom.o $(HCT_OBJ) $(AGGLOM_OBJ)
	$(MFEM_CXX) $(MFEM_LINK_FLAGS) $^ -o $@ $(MFEM_LIBS)

%.o: %.cpp $(MFEM_LIB_FILE) $(CONFIG_MK)
	$(MFEM_CXX) $(MFEM_FLAGS) -c $< -o $@

# Header dependencies
hct_test.o reduced_hct.o biharmonic-agglom.o: reduced_hct.hpp
agglom.o biharmonic-agglom.o: agglom.hpp
agglom.o partition.o: partition.hpp optref.hpp

test: hct_test
	$(MFEM_MPIEXEC) $(MFEM_MPIEXEC_NP) $(MFEM_MPI_NP) ./hct_test

# Generate an error message if the MFEM library is not built and exit
$(MFEM_LIB_FILE):
	$(error The MFEM library is not built)

clean:
	rm -rf *.o *~ hct_test biharmonic-agglom ParaView
