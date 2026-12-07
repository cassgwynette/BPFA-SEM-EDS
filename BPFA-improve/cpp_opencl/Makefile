CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Iinclude -Wall

bpfa_opencl: src/main.cpp
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp -lOpenCL

.PHONY: clean
clean:
	rm -f bpfa_opencl
