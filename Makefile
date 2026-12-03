
DIRS = sdl2 \
	macemu \
	nesemu \
	opengl \
	opencl \
	vulkan \
	imgui \
	games \
	ereader \
	video \
	cube \
	oled_saver \
	camera \
	browser
#	saver minivmac nx11 re3 blender

# qt needs the Qt tree that projects/qt/build.sh produces; if it is missing for
# the current ARCH/HW, qt's Makefile now runs build.sh automatically and then
# carries on, so no manual build.sh step is required.

all: $(DIRS)

# blender consumes the GLES/EGL headers and libEGL/libGLESv2 that opengl stages,
# plus libimgui_gles.a and the imgui headers that the imgui project stages, into
# the shared build_$(ARCH)/$(HW) include+lib dirs.  The DIRS below are independent
# .PHONY targets, so under the machine build's default parallel make (-jN,
# jobserver shared with sub-makes) blender would otherwise start compiling before
# opengl/imgui finish staging and die with "EGL/egl.h: No such file" /
# "imgui/imgui.h: No such file".  Order it after opengl, which is itself ordered
# after imgui below (same idiom as opengl/Makefile's "apps: libs").
blender: opengl

# opencl's Phase-2 GPU front-end compiles kernels through the pglcompiler that
# opengl stages into build_$(ARCH)/$(HW); the CPU-only Phase-1 build does not
# need it, but order opencl after opengl anyway so the parallel machine build
# always finds pglcompiler staged before opencl links (same idiom as blender).
opencl: opengl

# vulkan's GPU front-end compiles SPIR-V->GLSL through the pglcompiler that
# opengl stages into build_$(ARCH)/$(HW); the software-device build does not need
# it, but order vulkan after opengl anyway so the parallel machine build always
# finds pglcompiler staged before vulkan links (same idiom as opencl).
vulkan: opengl

# imgui (moved here from opengl/libs/imgui) builds TWO archives -- libimgui_gles.a
# (GLES2 backend) and libimgui_vk.a (Vulkan backend) -- and stages its headers into
# build_$(ARCH)/$(HW)/include/imgui.  It compiles straight from the sibling Khronos
# SOURCE headers (opengl/libs/gles/include, vulkan/include), so it needs no upstream
# project to be BUILT and carries NO prerequisites of its own.  Instead everything
# that LINKS libimgui_gles.a must come AFTER it: opengl's apps (3ddemo, imgui_demo,
# teapot, ...) and blender.  Ordering opengl after imgui -- with blender/opencl/vulkan
# already ordered after opengl above -- keeps the parallel machine build cycle-free
# and guarantees the archive exists before any consumer links it.
opengl: imgui

# sdl2 (moved here from system/xwin/libs/SDL2) stages libSDL2 + the
# image/mixer/gfx/ttf companions into build_$(ARCH)/$(HW).  It compiles against
# the libx headers the system build staged before projs runs, so it carries no
# prerequisites of its own; everything that LINKS its archives must come after
# it: opengl's demos (still link the SDL2 stack) and video's mp4player.
opengl: sdl2
video: sdl2

# re3 (see projects/re3/Makefile) compiles its librw gl3 backend against the
# EGL/GLES2 headers and links libglcommon/libEGL/libGLESv2 that opengl stages
# into build_$(ARCH)/$(HW).  Without this edge the parallel machine build starts
# re3 before opengl has staged those, and it dies with "EGL/egl.h: No such file".
# opengl is itself ordered after imgui above, so re3: opengl keeps the graph
# cycle-free (same idiom as blender/opencl/vulkan).
re3: opengl

# cube is a self-contained GLES2 demo (projects/cube) that links libEGL/
# libGLESv2/libimgui_gles and includes <EGL/egl.h> + <GLES2/gl2.h> from the
# shared build_$(ARCH)/$(HW) include dir, so it must come after opengl (which
# is itself ordered after imgui above) for the parallel machine build
# (same idiom as re3).
cube: opengl

$(DIRS):
	@$(MAKE) -C $@

.PHONY: all clean $(DIRS)

clean:	
	@for dir in $(DIRS); do \
		$(MAKE) -C $$dir clean; \
	done
