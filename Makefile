.DELETE_ON_ERROR:

ELISAC ?= elisac-stage1
PYTHON ?= python3
# The core library this one trains with: a checkout beside this one by default.
CORE ?= ../elisa-learn
# Links the transports `make cross` builds for other systems: zig carries every system's C library.
ZIG ?= zig

NATIVE_SOURCES := $(filter-out src/native/ridge.elisa,$(wildcard src/native/*.elisa))
# Python loads the transport with ctypes: a .dylib on macOS, a .dll on Windows and a .so elsewhere.
ifeq ($(OS),Windows_NT)
  EXTENSION := .dll
  SYSTEM_LIBRARIES := -lws2_32
else ifeq ($(shell uname -s),Darwin)
  EXTENSION := .dylib
else
  EXTENSION := .so
endif
TRANSPORT := src/elisa_le_distributed/_transport$(EXTENSION)

$(TRANSPORT): build/transport.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES)

# The transport's entry file includes every other native source.
build/transport.o: $(NATIVE_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" src/native/group.elisa

.PHONY: test
test: $(TRANSPORT) ridge
	PYTHONPATH="src:$(CORE)/src$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -m unittest discover -s tests -v

# Each system the transport is built for by `make cross`: the compiler's name for it, then zig's.
CROSS := x86_64-unknown-linux-gnu=x86_64-linux-gnu aarch64-unknown-linux-gnu=aarch64-linux-gnu \
	x86_64-apple-darwin=x86_64-macos arm64-apple-darwin=aarch64-macos \
	x86_64-unknown-freebsd=x86_64-freebsd aarch64-unknown-freebsd=aarch64-freebsd \
	x86_64-w64-windows-gnu=x86_64-windows-gnu aarch64-w64-windows-gnu=aarch64-windows-gnu
CROSS_TRIPLES := $(foreach pair,$(CROSS),$(firstword $(subst =, ,$(pair))))
zig_target = $(lastword $(subst =, ,$(filter $(1)=%,$(CROSS))))
library_of = build/cross/$(1)/_transport$(if $(findstring windows,$(1)),.dll,$(if $(findstring apple,$(1)),.dylib,.so))

# Builds the transport for every system in CROSS, and checks that a big-endian build stops with an error.
.PHONY: cross
cross: $(foreach triple,$(CROSS_TRIPLES),$(call library_of,$(triple))) build/cross/big-endian.log

build/cross/%/transport.o: $(NATIVE_SOURCES)
	mkdir -p "$(@D)"
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -target-triple $* -emit obj -o "$@" src/native/group.elisa

build/cross/%/_transport.so build/cross/%/_transport.dylib build/cross/%/_transport.dll: build/cross/%/transport.o
	$(ZIG) cc -target $(call zig_target,$*) -shared -o "$@" "$<" $(if $(findstring windows,$*),-lws2_32)

build/cross/big-endian.log: $(NATIVE_SOURCES)
	mkdir -p "$(@D)"
	! "$(ELISAC)" -target-triple aarch64_be-unknown-linux-gnu -emit obj -o build/cross/big-endian.o src/native/group.elisa > "$@.part" 2>&1
	grep -q "least significant byte first" "$@.part"
	mv "$@.part" "$@"

.PHONY: clean
clean:
	rm -rf build src/elisa_le_distributed/_transport.dylib src/elisa_le_distributed/_transport.so src/elisa_le_distributed/_transport.dll $(RIDGE_MODULE)

# Optional Learn-backed reduction for independently accumulated ridge states.
RIDGE_MODULE := src/elisa_le_distributed/_ridge$(if $(filter Windows_NT,$(OS)),.pyd,.so)
.PHONY: ridge
ridge: $(RIDGE_MODULE)

empty :=
space := $(empty) $(empty)
learn_estimation := $(subst $(space),\$(space),$(CORE))/src/estimation
$(RIDGE_MODULE): src/native/ridge.elisa src/native/training.elisa $(learn_estimation)/square_root_ridge.elisa $(learn_estimation)/linear.elisa
	mkdir -p build
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit pymodule-so -o "build/$(@F)" "$<"
	cp "build/$(@F)" "$@"
