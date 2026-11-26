DIRS = libs bin

all: $(DIRS)

# bin commands link the libs staged into the shared build_$(ARCH)/$(HW) tree;
# order bin after libs (same idiom as projects/qwen/Makefile).
bin: libs

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done