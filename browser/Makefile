# ewebview's make.inc switches between the EwokOS cross SDK and a local
# host build on OS_TYPE; this tree always targets the OS (sw.extra used
# to export this before the browser libs moved here).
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