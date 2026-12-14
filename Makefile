NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= sm_75
NVCCFLAGS = -O3 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

all: ergm_gpu

ergm_gpu: ergm_gpu.cu
	$(NVCC) $(NVCCFLAGS) ergm_gpu.cu -o ergm_gpu

clean:
	rm -f ergm_gpu *.bin
