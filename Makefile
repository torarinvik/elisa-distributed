.DELETE_ON_ERROR:

ELISAC ?= elisac-stage1
PYTHON ?= python3
# The core library this one trains with: a checkout beside this one by default.
CORE ?= ../elisa-learn
# Links the transports `make cross` builds for other systems: zig carries every system's C library.
ZIG ?= zig

NATIVE_SOURCES := $(filter-out src/native/ridge.elisa src/native/ridge_train.elisa src/native/launch.elisa,$(wildcard src/native/*.elisa))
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

# The program that starts a group of processes on this machine. Windows still uses the one in Python.
LAUNCHER := $(if $(filter Windows_NT,$(OS)),,src/elisa_le_distributed/_launch)

.PHONY: all
all: $(TRANSPORT) $(LAUNCHER)

src/elisa_le_distributed/_launch: src/native/launch.elisa src/native/fitting/processes.elisa $(NATIVE_SOURCES)
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o "$@" "$<"

$(TRANSPORT): build/transport.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES)

# The transport's entry file includes every other native source.
build/transport.o: $(NATIVE_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" src/native/group.elisa

.PHONY: test
test: all ridge population blocks
	PYTHONPATH="src:$(CORE)/src$${PYTHONPATH:+:$$PYTHONPATH}" "$(PYTHON)" -m unittest discover -s tests -v

# What needs no compiler: ruff on the code, and that no Python file loops more than its entry in
# tests/python_loops.txt.
RUFF ?= ruff

.PHONY: check
check:
	$(RUFF) check --select E4,E7,E9,F .
	"$(PYTHON)" tests/test_python_loops.py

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
	rm -rf build src/elisa_le_distributed/_transport.dylib src/elisa_le_distributed/_transport.so src/elisa_le_distributed/_transport.dll src/elisa_le_distributed/_launch $(RIDGE_MODULE) $(POPULATION) $(BLOCKS) $(RIDGE_LIBRARY)

# The C header of the transport, and a trainer that needs neither Python nor any other program.
FITTING_SOURCES := src/native/ridge_train.elisa $(wildcard src/native/fitting/*.elisa) $(NATIVE_SOURCES) $(CORE)/src/checkpoints/files.elisa $(wildcard $(CORE)/src/estimation/ridge_*.elisa) $(CORE)/src/estimation/square_root_ridge.elisa $(CORE)/src/estimation/linear.elisa
# Lists the libraries a program needs.
LINKED := $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),otool -L,ldd)

.PHONY: native test-native test-without-python
native: build/ridge_train build/elisa_group.h $(LAUNCHER)

build/ridge_train: $(FITTING_SOURCES)
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -I "$(CORE)/src" -emit exe -o "$@" "$<"

build/elisa_group.h: $(NATIVE_SOURCES)
	mkdir -p build
	"$(ELISAC)" -emit header -o "$@" src/native/group.elisa

build/group_consumer: tests/native/group_consumer.c build/transport.o build/elisa_group.h
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -o "$@" "$<" build/transport.o -lpthread

# Ridge fits by a program that takes its learners from Elisa Learn's library.
build/ridge_consumer: tests/native/ridge_consumer.c $(RIDGE_LIBRARY) build/elisa_ridge.h
	$(MAKE) -C "$(CORE)" library
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/ridge_fit.o "$(CORE)/build/libelisa_learn.a" \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# A fit shared out among processes, by a program that takes its networks from Elisa Learn's library.
build/population_consumer: tests/native/population_consumer.c build/population.o build/elisa_population.h
	$(MAKE) -C "$(CORE)" library
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/population.o "$(CORE)/build/libelisa_learn.a" \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# One network shared by processes that hold their parts on this machine's GPU. It passes over a machine without Metal.
build/blocks_consumer: tests/native/blocks_consumer.c build/blocks.o build/elisa_blocks.h
	$(MAKE) -C "$(CORE)" library
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/blocks.o "$(CORE)/build/libelisa_learn.a" \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# `make test-native PYTHON=` runs what needs no Python: a C group, and a trainer whose results agree with themselves.
test-native: native population blocks build/ridge_consumer build/group_consumer build/population_consumer build/blocks_consumer
	./build/group_consumer
	./build/ridge_consumer
	./build/population_consumer
	./build/blocks_consumer "$(CORE)/src/elisa_learn"
	for file in build/ridge_train build/ridge_consumer $(RIDGE_LIBRARY) build/group_consumer build/population_consumer build/blocks_consumer $(POPULATION) $(BLOCKS) $(LAUNCHER); do \
		$(LINKED) "$$file" > build/linked || exit 1; \
		if grep -i 'libpython\|Python\.framework' build/linked; then echo "$$file needs Python" >&2; exit 1; fi; \
	done
	if [ -n "$(PYTHON)" ]; then $(MAKE) ridge && $(MAKE) -C "$(CORE)" library && \
		PYTHONPATH="src:tests:$(CORE)/src" "$(PYTHON)" -m unittest native.test_ridge_train -v; fi

# Builds the transport, the launcher and the trainers anew and tests them while Python can neither start nor load.
# Elisa Learn keeps the script that withholds Python, and checks first that it stops programs that use it. The
# compiler's launcher would use Python to check that it is up to date, and is told not to.
test-without-python:
	"$(CORE)/scripts/without_python.sh" --self-test
	ELISA_ALLOW_STALE_STAGE1=1 "$(CORE)/scripts/without_python.sh" $(MAKE) --always-make all test-native PYTHON=

# Optional Learn-backed reduction for independently accumulated ridge states.
RIDGE_MODULE := src/elisa_le_distributed/_ridge$(if $(filter Windows_NT,$(OS)),.pyd,.so)
RIDGE_LIBRARY := src/elisa_le_distributed/_ridge_fit$(EXTENSION)
.PHONY: ridge
ridge: $(RIDGE_MODULE) $(RIDGE_LIBRARY) build/elisa_ridge.h

# Ridge fits by several processes: in a group, and with processes of the library's own.
$(RIDGE_LIBRARY): build/ridge_fit.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES) -lm

build/ridge_fit.o: src/native/fitting/ridge_interface.elisa $(FITTING_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit obj -o "$@" "$<"

build/elisa_ridge.h: src/native/fitting/ridge_interface.elisa $(FITTING_SOURCES)
	mkdir -p build
	"$(ELISAC)" -I "$(CORE)/src" -emit header -o "$@" "$<"

# The fit of a population shared out among processes, which trains with Elisa Learn's networks. Like them it may fuse
# a product and a sum, which a ridge fit must not.
POPULATION := src/elisa_le_distributed/_population_fit$(EXTENSION)
POPULATION_SOURCES := src/native/fitting/population.elisa src/native/fitting/population_fit.elisa $(NATIVE_SOURCES) \
	$(wildcard $(CORE)/src/*.elisa $(CORE)/src/networks/*.elisa $(CORE)/src/matrices/*.elisa) $(CORE)/src/objectives/grouping.elisa \
	$(CORE)/src/control/cancellation.elisa $(CORE)/src/interface/flag.elisa $(CORE)/src/interface/network_settings.elisa
.PHONY: population
population: $(POPULATION) build/elisa_population.h

$(POPULATION): build/population.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES) -lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

build/population.o: $(POPULATION_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

# The settings are Elisa Learn's, so the header takes them from the header of Elisa Learn's own library.
build/elisa_population.h: $(POPULATION_SOURCES)
	mkdir -p build
	"$(ELISAC)" -I "$(CORE)/src" -emit header -o "$@.part" "$<"
	awk '/^typedef struct ElisaLearn/ { next } /^struct ElisaLearn/ { skipped = 1 } !skipped { print } /^};/ { skipped = 0 } \
		/^#include <stdint.h>/ { print "\n#include \"elisa_learn_networks.h\"" }' "$@.part" > "$@"
	rm "$@.part"

# One network that several processes train over blocks. Its gradients are added up as the transport adds them, without
# fusing a product and a sum.
BLOCKS := src/elisa_le_distributed/_blocks$(EXTENSION)
BLOCK_SOURCES := $(wildcard src/native/blocks/*.elisa) $(NATIVE_SOURCES) $(wildcard $(CORE)/src/*.elisa $(CORE)/src/networks/*.elisa $(CORE)/src/matrices/*.elisa) \
	$(wildcard $(CORE)/src/gpu/*.elisa $(CORE)/src/gpu/blocks/*.elisa $(CORE)/src/gpu/newton/*.elisa) $(CORE)/src/checkpoints/files.elisa \
	$(CORE)/src/control/cancellation.elisa $(CORE)/src/interface/flag.elisa
.PHONY: blocks
blocks: $(BLOCKS) build/elisa_blocks.h

$(BLOCKS): build/blocks.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES) -lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

build/blocks.o: src/native/blocks/blocks.elisa $(BLOCK_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit obj -o "$@" "$<"

build/elisa_blocks.h: src/native/blocks/blocks.elisa $(BLOCK_SOURCES)
	mkdir -p build
	"$(ELISAC)" -I "$(CORE)/src" -emit header -o "$@" "$<"

# Groups whose every process has a machine of its own: containers on a network that no other computer reaches. The
# programs hold all they need, so nothing is fetched. `run.sh` says so where no Docker answers, and that is no success.
MACHINE ?= $(if $(filter x86_64 amd64,$(shell uname -m 2>/dev/null)),x86_64,aarch64)
MACHINES := build/machines/$(MACHINE)
MACHINE_CC := $(ZIG) cc -target $(MACHINE)-linux-musl -static -O2 -Wall -Wextra -Werror -Ibuild -Ibuild/machines
MACHINE_ELISA = ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -O2 -target-triple $(MACHINE)-unknown-linux-gnu -emit obj
MACHINE_COMMON := tests/machines/machine.h tests/machines/small_library.c
# Elisa Learn's library for the containers' system, built here so that its checkout stays as it is.
MACHINE_LEARN := $(MACHINES)/elisa_learn.o $(MACHINES)/elisa_learn_networks.o
LEARN_SOURCES := $(wildcard $(CORE)/src/*.elisa $(CORE)/src/*/*.elisa $(CORE)/src/gpu/blocks/*.elisa $(CORE)/src/gpu/newton/*.elisa)

.PHONY: test-machines
test-machines: $(foreach program,group ridge population blocks ridge_train network,$(MACHINES)/$(program))
	sh tests/machines/run.sh "$(MACHINES)" $(MACHINE_TESTS)

$(MACHINES)/transport.o: $(NATIVE_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -o "$@" src/native/group.elisa

$(MACHINES)/ridge_fit.o: src/native/fitting/ridge_interface.elisa $(FITTING_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/ridge_train.o: $(FITTING_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/population.o: $(POPULATION_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -o "$@" "$<"

$(MACHINES)/blocks.o: src/native/blocks/blocks.elisa $(BLOCK_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/elisa_learn.o: $(CORE)/src/interface/elisa_learn.elisa $(LEARN_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/elisa_learn_networks.o: $(CORE)/src/interface/elisa_learn_networks.elisa $(LEARN_SOURCES)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -o "$@" "$<"

build/machines/elisa_learn.h build/machines/elisa_learn_networks.h: build/machines/%.h: $(CORE)/src/interface/%.elisa $(LEARN_SOURCES)
	mkdir -p "$(@D)"
	"$(ELISAC)" -emit header -o "$@" "$<"

$(MACHINES)/group: tests/machines/group.c $(MACHINE_COMMON) $(MACHINES)/transport.o build/elisa_group.h
	$(MACHINE_CC) -o "$@" "$<" tests/machines/small_library.c $(MACHINES)/transport.o -lm

$(MACHINES)/ridge: tests/machines/ridge.c $(MACHINE_COMMON) $(MACHINES)/ridge_fit.o $(MACHINES)/elisa_learn.o build/elisa_ridge.h build/machines/elisa_learn.h
	$(MACHINE_CC) -o "$@" "$<" tests/machines/small_library.c $(MACHINES)/ridge_fit.o $(MACHINES)/elisa_learn.o -lm

$(MACHINES)/population $(MACHINES)/blocks: $(MACHINES)/%: tests/machines/%.c $(MACHINE_COMMON) $(MACHINES)/%.o $(MACHINE_LEARN) build/elisa_%.h build/machines/elisa_learn_networks.h
	$(MACHINE_CC) -o "$@" "$<" tests/machines/small_library.c $(MACHINES)/$*.o $(MACHINE_LEARN) -lm

$(MACHINES)/ridge_train: $(MACHINES)/ridge_train.o tests/machines/small_library.c
	$(MACHINE_CC) -o "$@" $^ -lm

$(MACHINES)/network: tests/machines/network.c
	mkdir -p "$(@D)"
	$(MACHINE_CC) -o "$@" "$<"

empty :=
space := $(empty) $(empty)
learn_estimation := $(subst $(space),\$(space),$(CORE))/src/estimation
$(RIDGE_MODULE): src/native/ridge.elisa src/native/fitting/ridge_tree.elisa src/native/training.elisa $(learn_estimation)/square_root_ridge.elisa $(learn_estimation)/linear.elisa
	mkdir -p build
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit pymodule-so -o "build/$(@F)" "$<"
	cp "build/$(@F)" "$@"
