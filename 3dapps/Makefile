
# 3D demo apps, split out of projects/opengl and projects/vulkan so those two
# stay pure library projects with no Dear ImGui dependency:
#   opengl - GLES2 apps (link libEGL/libGLESv2 staged by projects/opengl,
#            most also libimgui_gles.a staged by projects/imgui)
#   vulkan - Vulkan apps (link libvulkan staged by projects/vulkan, most also
#            libimgui_vk.a staged by projects/imgui)
# projects/Makefile orders this project after opengl, vulkan and imgui.
DIRS = opengl vulkan

all: $(DIRS)

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
