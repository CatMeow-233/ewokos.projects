
DIRS := 3ddemo Fireworks matrix teapot imgui_demo ocean grass rainwin colorglass pixar tuner macgl bricks cnn cube

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
