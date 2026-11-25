# KUDA driver-API /bin commands, installed into rootfs/bin (console utilities,
# not GUI apps).  Each links libkuda.a staged by libs/kuda.
#   deviceQuery - GA10B device properties via the driver API
#   cubininfo   - cubin ELF/.nv.info inspector (works without a GPU)
#   vectorAdd   - c = a + b smoke test against an offline-compiled sm_87 cubin
#   mini_model  - small MLP block through the full API; CPU-sim operator and
#                 end-to-end checks against a double-precision reference
#   mini_llm    - minimal transformer decode runtime (KV cache, weight file,
#                 autoregressive loop) with double-reference self-checks
#   kudabench   - benchmark demo: transfers, launch overhead and every
#                 operator, with a CPU baseline, speedup and result checks
DIRS := deviceQuery cubininfo vectorAdd mini_model mini_llm kudabench qwen_llm

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done