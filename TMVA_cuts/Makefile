# Setting ROOT variables
ROOTCFLAGS := $(shell root-config --cflags)
ROOTLIBS := $(shell root-config --libs) -lTMVA

# Setting compiler flags
CXX = g++ -Wall -c
CXXFLAGS = -I$(ROOTCFLAGS)

# Linking flags
LD = g++
LDFLAGS = $(ROOTLIBS) -L$(ROOTCFLAGS)

# Default target
default: rectangular_cuts

# Rule for main object
rectangular_cuts.o: rectangular_cuts.cxx
        ${CXX} ${CXXFLAGS} -c $< -o $@

# Rule for main program
rectangular_cuts: rectangular_cuts.o
        $(LD) $(LDFLAGS) $^ -o $@

clean:
        rm -rf rectangular_cuts rectangular_cuts.o