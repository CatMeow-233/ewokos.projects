DIRS = libs bin

all: $(DIRS)

# bin commands link libgguf.a staged into the shared build_$(ARCH)/$(HW) tree
# by libs; order bin after libs (same idiom as projects/kuda/Makefile).
bin: libs

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done