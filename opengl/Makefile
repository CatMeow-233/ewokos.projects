
# The demo apps live in projects/3dapps/opengl: this project is libs only and
# carries no Dear ImGui dependency.
DIRS = libs

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:	
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
