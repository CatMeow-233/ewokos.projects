ifeq ($(HW),8gen3)
DIRS = libs
else
DIRS = libs bin
endif

all: $(DIRS)

# bin commands link libkuda.a and include <kuda.h>, both staged into the
# shared build_$(ARCH)/$(HW) tree by libs; order bin after libs (same idiom
# as projects/opencl/Makefile).
bin: libs

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done