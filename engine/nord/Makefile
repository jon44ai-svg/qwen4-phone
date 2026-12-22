SRC = main.c model.c forward.c kernels.c quant.c gguf.c pool.c draft.c gpuglue.c dspglue.c
NDK ?= $(HOME)/Android/Sdk/ndk/30.0.16248370
ACC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
all: nord-host nord-android
nord-host: $(SRC) nord.h tables.h draft.h
	gcc -O3 -march=native -g -Wall -Wno-unused-function -o $@.tmp $(SRC) -lm -lpthread && mv -f $@.tmp $@   # rename: never overwrite a running binary in place
nord-android: $(SRC) nord.h tables.h draft.h
	$(ACC) -O3 -march=armv8.2-a+dotprod+fp16 -mtune=cortex-a55 -Wall -Wno-unused-function -DNORD_GPU -I../gpu/third_party/OpenCL-Headers -Wno-deprecated-declarations -o $@.tmp $(SRC) ../gpuoff/gpuoff.c -ldl -lm && mv -f $@.tmp $@   # rename, as nord-host

requant: tools/requant.c gguf.c quant.c nord.h
	gcc -O3 -march=native -fopenmp -Wall -o $@ tools/requant.c gguf.c quant.c -lm

# Termux on-device build (no root, no NDK, CPU-only: no NORD_GPU, so gpuglue/dspglue compile to no-ops).
# Run inside Termux:  make nord-termux     (MTUNE=cortex-a78 to try big-core scheduling)
MTUNE ?= cortex-a55
nord-termux: $(SRC) nord.h tables.h draft.h
	clang -O3 -march=armv8.2-a+dotprod+fp16 -mtune=$(MTUNE) -Wall -Wno-unused-function -o $@.tmp $(SRC) -lm && mv -f $@.tmp $@
