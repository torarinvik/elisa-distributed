# Builds for other systems on this one. `make cross` builds the transport for every system in CROSS, and for Windows
# and Linux every library, program and C test. `make windows-folder` gathers what a Windows machine needs to test them.
# Zig links them: it carries every system's C library.

# Each system: the compiler's name for it, then zig's.
CROSS := x86_64-unknown-linux-gnu=x86_64-linux-gnu aarch64-unknown-linux-gnu=aarch64-linux-gnu \
	x86_64-apple-darwin=x86_64-macos arm64-apple-darwin=aarch64-macos \
	x86_64-unknown-freebsd=x86_64-freebsd aarch64-unknown-freebsd=aarch64-freebsd \
	x86_64-w64-windows-gnu=x86_64-windows-gnu aarch64-w64-windows-gnu=aarch64-windows-gnu
CROSS_TRIPLES := $(foreach pair,$(CROSS),$(firstword $(subst =, ,$(pair))))
WHOLE_TRIPLES := $(filter %-windows-gnu %-linux-gnu,$(CROSS_TRIPLES))
zig_target = $(lastword $(subst =, ,$(filter $(1)=%,$(CROSS))))
cross_library = build/cross/$(1)/$(2)$(if $(findstring windows,$(1)),.dll,$(if $(findstring apple,$(1)),.dylib,.so))
cross_program = build/cross/$(1)/$(2)$(if $(findstring windows,$(1)),.exe)
cross_libraries = $(if $(findstring windows,$(1)),-lws2_32) -lm -lpthread

CROSS_LIBRARIES := _ridge_fit _population_fit _blocks
CROSS_PROGRAMS := _launch ridge_train
CROSS_TESTS := group_consumer ridge_consumer population_consumer blocks_consumer process_checks
cross_whole = $(foreach name,$(CROSS_LIBRARIES),$(call cross_library,$(1),$(name))) \
	$(foreach name,$(CROSS_PROGRAMS) $(CROSS_TESTS),$(call cross_program,$(1),$(name)))

.PHONY: cross
cross: $(foreach triple,$(CROSS_TRIPLES),$(call cross_library,$(triple),_transport)) \
	$(foreach triple,$(WHOLE_TRIPLES),$(call cross_whole,$(triple))) build/cross/big-endian.log

CROSS_COMPILE = ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -O2 -target-triple $* -emit obj
# Sums must come out alike on every machine where these add up, so they do not fuse a product and a sum.
STRICT := -fstrict-fp

build/cross/%/transport.o: $(NATIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) -o "$@" src/native/group.elisa

build/cross/%/ridge_fit.o: $(FITTING_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) $(STRICT) -o "$@" src/native/fitting/ridge_interface.elisa

build/cross/%/population.o: $(POPULATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) -o "$@" src/native/fitting/population.elisa

build/cross/%/blocks.o: $(BLOCK_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) $(STRICT) -o "$@" src/native/blocks/blocks.elisa

build/cross/%/launch.o: src/native/launch.elisa $(NATIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) -o "$@" src/native/launch.elisa

build/cross/%/ridge_train.o: $(FITTING_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) $(STRICT) -o "$@" src/native/ridge_train.elisa

# Elisa Learn's library, which the C tests take their learners and networks from.
LEARN_SOURCES := $(wildcard $(CORE)/src/*.elisa $(CORE)/src/*/*.elisa $(CORE)/src/*/*/*.elisa)

build/cross/%/learn.o: $(LEARN_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) $(STRICT) -o "$@" "$(CORE)/src/interface/elisa_learn.elisa"

build/cross/%/learn_networks.o: $(LEARN_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(CROSS_COMPILE) -o "$@" "$(CORE)/src/interface/elisa_learn_networks.elisa"

build/cross/elisa_learn.h: $(LEARN_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	"$(ELISAC)" -emit header -o "$@" "$(CORE)/src/interface/elisa_learn.elisa"

build/cross/elisa_learn_networks.h: $(LEARN_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	"$(ELISAC)" -emit header -o "$@" "$(CORE)/src/interface/elisa_learn_networks.elisa"

CROSS_HEADERS := build/elisa_group.h build/elisa_ridge.h build/elisa_population.h build/elisa_blocks.h \
	build/cross/elisa_learn.h build/cross/elisa_learn_networks.h

# The files each library, program and test is linked from, for the system $(1).
define cross_links
$(call cross_library,$(1),_transport): build/cross/$(1)/transport.o
$(call cross_library,$(1),_ridge_fit): build/cross/$(1)/ridge_fit.o
$(call cross_library,$(1),_population_fit): build/cross/$(1)/population.o
$(call cross_library,$(1),_blocks): build/cross/$(1)/blocks.o
$(foreach name,_transport $(CROSS_LIBRARIES),$(call cross_library,$(1),$(name))):
	$(ZIG) cc -target $(call zig_target,$(1)) -shared -o "$$@" $$^ $(call cross_libraries,$(1))

$(call cross_program,$(1),_launch): build/cross/$(1)/launch.o
$(call cross_program,$(1),ridge_train): build/cross/$(1)/ridge_train.o
$(foreach name,$(CROSS_PROGRAMS),$(call cross_program,$(1),$(name))):
	$(ZIG) cc -target $(call zig_target,$(1)) -o "$$@" $$^ $(call cross_libraries,$(1))

$(call cross_program,$(1),group_consumer): build/cross/$(1)/transport.o
$(call cross_program,$(1),ridge_consumer): build/cross/$(1)/ridge_fit.o build/cross/$(1)/learn.o
$(call cross_program,$(1),population_consumer): build/cross/$(1)/population.o build/cross/$(1)/learn_networks.o build/cross/$(1)/learn.o
$(call cross_program,$(1),blocks_consumer): build/cross/$(1)/blocks.o build/cross/$(1)/learn_networks.o build/cross/$(1)/learn.o
$(foreach name,$(CROSS_TESTS),$(call cross_program,$(1),$(name))): build/cross/$(1)/%$(if $(findstring windows,$(1)),.exe): \
		tests/native/%.c tests/native/members.h $(CROSS_HEADERS)
	$(ZIG) cc -target $(call zig_target,$(1)) -Wall -Wextra -Werror -O2 -Ibuild -Ibuild/cross -o "$$@" $$(filter %.c %.o,$$^) \
		$(call cross_libraries,$(1))
endef
$(foreach triple,$(CROSS_TRIPLES),$(eval $(call cross_links,$(triple))))

# The transport refuses a processor that keeps the most significant byte first.
build/cross/big-endian.log: $(NATIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	! "$(ELISAC)" -target-triple aarch64_be-unknown-linux-gnu -emit obj -o build/cross/big-endian.o src/native/group.elisa > "$@.part" 2>&1
	grep -q "least significant byte first" "$@.part"
	mv "$@.part" "$@"

# A folder to copy to a Windows machine, which needs nothing installed: `run-tests.cmd` in it runs every test and
# writes `results.txt`.
WINDOWS_FOLDER := build/windows-tests
WINDOWS_TRIPLES := aarch64-w64-windows-gnu x86_64-w64-windows-gnu
.PHONY: windows-folder
windows-folder: $(foreach triple,$(WINDOWS_TRIPLES),$(call cross_library,$(triple),_transport) $(call cross_whole,$(triple)))
	mkdir -p "$(WINDOWS_FOLDER)/aarch64" "$(WINDOWS_FOLDER)/x86_64"
	cp build/cross/aarch64-w64-windows-gnu/*.exe build/cross/aarch64-w64-windows-gnu/*.dll "$(WINDOWS_FOLDER)/aarch64"
	cp build/cross/x86_64-w64-windows-gnu/*.exe build/cross/x86_64-w64-windows-gnu/*.dll "$(WINDOWS_FOLDER)/x86_64"
	awk '{ sub(/\r$$/, ""); printf "%s\r\n", $$0 }' tests/windows/run-tests.cmd > "$(WINDOWS_FOLDER)/run-tests.cmd"
