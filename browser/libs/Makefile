DIRS = ewebview widget++

all: $(DIRS)

# widget++ (the WidgetWebview front-end) compiles against the ewebview
# headers staged into the shared build include dir, so it must come after.
widget++: ewebview

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done