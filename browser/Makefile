ifeq ($(OS_TYPE),)
export OS_TYPE = ewokos
endif

DIRS = libs apps

all: $(DIRS)

# apps link against the libs (ewebview + WidgetWebview front-end)
apps: libs

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done