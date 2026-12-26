.DELETE_ON_ERROR:

ELISAC ?= elisac-stage1
PYTHON ?= python3
# The core library this one trains with: a checkout beside this one by default.
CORE ?= ../elisa-learn
# Links the transports `make cross` builds for other systems: zig carries every system's C library.
ZIG ?= zig

# Where the compiler keeps its objects. After an edit it takes the object of a source whose own code is the same from there.
export ELISA_STAGE1_OBJECT_CACHE_DIR ?= $(CURDIR)/build/objects

# An object is made in parts, of a few functions each, and a part that an edit leaves as it was is taken from here. The parts
# are the same however many of them are made at once. Each compiler has a folder of its own.
PARTS := $(CURDIR)/build/parts
export ELISA_STAGE1_PARTITION_OPTIMIZE ?= 1
export ELISA_STAGE1_JOBS ?= 4
ifndef ELISA_STAGE1_PART_CACHE_DIR
  export ELISA_STAGE1_PART_CACHE_DIR := $(PARTS)/$(shell scripts/compiler_identity.sh "$(ELISAC)" 2>/dev/null | cksum | cut -d' ' -f1)
endif

# A source file and its stamp, so that a change to a file that it includes builds again what is made of it. Files of Elisa
# Learn are read from CORE. The stamp has the name of the source, with ~ for / and ^ for a space.
space := $(subst ,, )
included = $(subst $(space),\ ,$(1)) build/sources/$(subst /,~,$(subst $(space),^,$(1)))

# When make was started. What a stamp is for was built before that, and a stamp that changes gets a later second.
STARTED := $(shell date +%s)

# The transport's entry file, and the launcher's.
NATIVE_SOURCES := $(call included,src/native/transport.elisa)
LAUNCHER_SOURCES := $(call included,src/native/launch.elisa)
# Python loads the transport with ctypes: a .dylib on macOS, a .dll on Windows and a .so elsewhere.
ifeq ($(OS),Windows_NT)
  EXTENSION := .dll
  SYSTEM_LIBRARIES := -lws2_32 -lbcrypt
  EXECUTABLE := .exe
else ifeq ($(shell uname -s),Darwin)
  EXTENSION := .dylib
else
  EXTENSION := .so
endif
TRANSPORT := src/elisa_le_distributed/_transport$(EXTENSION)

# The program that starts a group of processes on this machine, and the one whose processes `elisa_ridge_train` starts.
LAUNCHER := src/elisa_le_distributed/_launch$(EXECUTABLE)
RIDGE_WORKER := src/elisa_le_distributed/ridge_train$(EXECUTABLE)

.PHONY: all
all: $(TRANSPORT) $(LAUNCHER)

# After an edit in Elisa Learn: all that it builds for this machine, and all of this library. What is built here takes the
# sources of Elisa Learn and not its library, so with `make -j4 with-learn` the two are built beside each other. What takes
# longest comes first.
.PHONY: with-learn
with-learn: LEARN_GOALS := src/elisa_learn/_cpu$(if $(filter Windows_NT,$(OS)),.pyd,.so) library ridge-qr $(if $(filter .dylib,$(EXTENSION)),metal)
with-learn: learn-library blocks population ridge all

# Which compiler built what is there. The stamp changes only when the compiler does, and everything that the compiler
# writes depends on it. Where there is no compiler, what was built stays as it is, so a stamp that is missing there gets
# an old date. Parts that no build took for a day go.
COMPILER_STAMP := build/compiler
.PHONY: look-at-compiler
$(COMPILER_STAMP): look-at-compiler
	@scripts/write_if_changed.sh "$@" "$(STARTED)" scripts/compiler_identity.sh "$(ELISAC)" || \
		[ -f "$@" ] || touch -t 197001020000 "$@"
	@mkdir -p "$(PARTS)" && find "$(PARTS)" -type f -mtime +0 -delete

# The stamp of a source: what it and every file that it includes say. It is written only when that changes.
.PHONY: look-at-sources
.PRECIOUS: build/sources/%
build/sources/%: look-at-sources
	@scripts/note_sources.sh "$@" "$(STARTED)" "$(subst ^,$(space),$(subst ~,/,$*))" "$(CORE)/src"

$(LAUNCHER): $(LAUNCHER_SOURCES) $(COMPILER_STAMP)
	"$(ELISAC)" -Wnever-leak=strict -O2 -emit exe -o "$@" "$<"

$(TRANSPORT): build/transport.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES)

# The compiler writes the object and the header of a library at once. Every make takes such a rule for two files only as
# a pattern, so the % of these rules stands for the dot.
build/transport%o build/elisa_group%h: $(NATIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o build/transport.o -header build/elisa_group.h "$<"

.PHONY: test
test: all ridge population blocks
	PYTHONPATH="src:$(CORE)/src$${PYTHONPATH:+:$$PYTHONPATH}" "$(PYTHON)" -m unittest discover -s tests -v

# What needs no compiler: ruff on the code, which also finds functions without complete type annotations, that no
# Python file loops more than its entry in tests/python_loops.txt, and that the C interface still has what
# tests/published_interface.txt lists.
RUFF ?= ruff

.PHONY: check
check:
	$(RUFF) check --select E4,E7,E9,F,ANN .
	"$(PYTHON)" tests/test_python_loops.py
	"$(PYTHON)" tests/test_published_interface.py

.PHONY: clean
clean:
	rm -rf build src/elisa_le_distributed/_transport.dylib src/elisa_le_distributed/_transport.so src/elisa_le_distributed/_transport.dll $(LAUNCHER) $(RIDGE_WORKER) $(RIDGE_MODULE) $(RIDGE_STUB) $(POPULATION) $(BLOCKS) $(RIDGE_LIBRARY)

# A trainer that needs neither Python nor any other program.
TRAINER_SOURCES := $(call included,src/native/ridge_train.elisa)
# Lists the libraries a program needs.
LINKED := $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),otool -L,ldd)

# The GPU that the tests in Elisa use besides the processor, and the folder of its backend, where Elisa Learn's is built.
SHARED_ON = $(or $(if $(wildcard $(CORE)/src/elisa_learn/_metal.dylib),metal),$(if $(wildcard $(CORE)/src/elisa_learn/_cuda.so),cuda),$(if $(wildcard $(CORE)/src/elisa_learn/_rocm.so),rocm)) "$(CORE)/src/elisa_learn"

.PHONY: native test-native test-without-python
native: build/ridge_train build/elisa_group.h $(LAUNCHER)

$(RIDGE_WORKER): build/ridge_train
	cp "$<" "$@"

build/ridge_train: $(TRAINER_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -Wnever-leak=strict -fstrict-fp -O2 -I "$(CORE)/src" -emit exe -o "$@" "$<"

build/group_consumer: tests/native/group_consumer.c tests/native/members.h build/transport.o build/elisa_group.h
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -o "$@" "$<" build/transport.o -lpthread

# Elisa Learn's library, built by one make however many programs take it, and copied here when it changed. Elisa Learn
# keeps its objects in its own folder.
LEARN_GOALS := library
.PHONY: learn-library
learn-library:
	unset ELISA_STAGE1_OBJECT_CACHE_DIR ELISA_STAGE1_PART_CACHE_DIR; $(MAKE) -C "$(CORE)" $(LEARN_GOALS)
build/libelisa_learn.a: learn-library
	@cmp -s "$(CORE)/$@" "$@" || cp "$(CORE)/$@" "$@"

# Ridge fits by a program that takes its learners from Elisa Learn's library.
build/ridge_consumer: tests/native/ridge_consumer.c tests/native/members.h build/ridge_train build/ridge_fit.o build/elisa_ridge.h build/libelisa_learn.a
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/ridge_fit.o build/libelisa_learn.a \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# A fit shared out among processes, by a program that takes its networks from Elisa Learn's library.
build/population_consumer: tests/native/population_consumer.c tests/native/members.h build/population.o build/elisa_population.h build/libelisa_learn.a
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/population.o build/libelisa_learn.a \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# One network shared by processes that hold their parts on the processor, and on this machine's GPU where Elisa Learn's
# library for it is built.
build/blocks_consumer: tests/native/blocks_consumer.c tests/native/members.h build/blocks.o build/elisa_blocks.h build/libelisa_learn.a
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/blocks.o build/libelisa_learn.a \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# The same for processes whose networks Elisa Learn's library holds and trains. The launcher starts them.
build/partners_consumer: tests/native/partners_consumer.c build/blocks.o build/elisa_blocks.h build/libelisa_learn.a
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -I"$(CORE)/build" -o "$@" "$<" build/blocks.o build/libelisa_learn.a \
		-lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# The launcher and the trainer when their processes fail, are killed or are asked to stop.
build/process_checks: tests/native/process_checks.c tests/native/arguments.h tests/native/members.h build/elisa_ridge.h
	$(CC) -Wall -Wextra -Werror -O2 -Ibuild -o "$@" "$<" -lpthread

# `make test-native PYTHON=` runs what needs no Python: a C group, and a trainer whose results agree with themselves.
test-native: native ridge-library population blocks build/ridge_consumer build/group_consumer build/population_consumer build/blocks_consumer build/partners_consumer build/joined_group build/shared_networks build/shared_populations build/watched_population build/restarted_training build/process_checks
	./build/group_consumer
	for processes in 1 2 3 7; do "$(LAUNCHER)" --processes $$processes build/joined_group || exit 1; done
	./build/ridge_consumer
	./build/population_consumer
	./build/blocks_consumer "$(CORE)/src/elisa_learn"
	for processes in 1 2 4; do "$(LAUNCHER)" --processes $$processes build/shared_networks $(SHARED_ON) && \
		"$(LAUNCHER)" --processes $$processes build/partners_consumer $(SHARED_ON) || exit 1; done
	# With eight processes some have no networks.
	for processes in 1 2 4 8; do "$(LAUNCHER)" --processes $$processes build/watched_population $(SHARED_ON) || exit 1; done
	# Each run reads the population that the one before it wrote. There are fewer networks than the most processes.
	rm -f build/population.checkpoint && kept=new && for processes in 4 8 2 1 3; do \
		"$(LAUNCHER)" --processes $$processes build/shared_populations build/population.checkpoint build/population.json $$kept $(SHARED_ON) || exit 1; kept=kept; done
	# Trainings whose processes are killed end in the file of one that nobody disturbs.
	rm -rf build/restarted && mkdir -p build/restarted
	./build/restarted_training check "$(LAUNCHER)" build/restarted/
	./build/process_checks "$(LAUNCHER)" build/ridge_train "$(RIDGE_LIBRARY)"
	for file in build/ridge_train build/ridge_consumer $(RIDGE_LIBRARY) build/group_consumer build/population_consumer build/blocks_consumer build/partners_consumer build/joined_group build/shared_networks build/shared_populations build/watched_population build/restarted_training $(POPULATION) $(BLOCKS) $(LAUNCHER); do \
		$(LINKED) "$$file" > build/linked || exit 1; \
		if grep -i 'libpython\|Python\.framework' build/linked; then echo "$$file needs Python" >&2; exit 1; fi; \
	done
	if [ -n "$(PYTHON)" ]; then $(MAKE) all ridge && $(MAKE) -C "$(CORE)" library && \
		PYTHONPATH="src:tests:$(CORE)/src" "$(PYTHON)" -m unittest native.test_ridge_train -v; fi

# Builds the transport, the launcher and the trainers anew and tests them while Python can neither start nor load.
# Elisa Learn keeps the script that withholds Python, and checks first that it stops programs that use it. The
# compiler's launcher would use Python to check that it is up to date, and is told not to.
test-without-python:
	"$(CORE)/scripts/without_python.sh" --self-test
	ELISA_ALLOW_STALE_STAGE1=1 "$(CORE)/scripts/without_python.sh" $(MAKE) --always-make all test-native PYTHON=

# Debian and Ubuntu, as root: the same tests in a root folder that holds no Python at all. The first target also builds
# there, with the compiler installed in COMPILER, and so shows what building needs. The second runs what was built
# outside, in a root folder without any compiler, and so shows what running needs.
COMPILER ?= $(HOME)/.elisac
IN_ROOT = make -j4 all test-native PYTHON= CORE="$(shell cd "$(CORE)" && pwd)"
.PHONY: python-free-build python-free-run
python-free-build:
	"$(CORE)/scripts/python_free_root.sh" "$(COMPILER)" . "$(CORE)" -- $(IN_ROOT)

python-free-run:
	$(MAKE) all test-native PYTHON=
	"$(CORE)/scripts/python_free_root.sh" none . "$(CORE)" -- $(IN_ROOT)

# Optional Learn-backed reduction for independently accumulated ridge states.
RIDGE_MODULE := src/elisa_le_distributed/_ridge$(if $(filter Windows_NT,$(OS)),.pyd,.so)
RIDGE_STUB := src/elisa_le_distributed/_ridge.pyi
RIDGE_LIBRARY := src/elisa_le_distributed/_ridge_fit$(EXTENSION)
.PHONY: ridge ridge-library
ridge: $(RIDGE_MODULE) ridge-library
ridge-library: $(RIDGE_LIBRARY) $(RIDGE_WORKER) build/elisa_ridge.h

# Ridge fits by several processes: in a group, and with processes of the library's own.
FITTING_SOURCES := $(call included,src/native/fitting/ridge_interface.elisa)
$(RIDGE_LIBRARY): build/ridge_fit.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES) -lm

build/ridge_fit%o build/elisa_ridge%h: $(FITTING_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit obj \
		-o build/ridge_fit.o -header build/elisa_ridge.h "$<"

# The fit of a population shared out among processes, which trains with Elisa Learn's networks. Like them it may fuse
# a product and a sum, which a ridge fit must not.
POPULATION := src/elisa_le_distributed/_population_fit$(EXTENSION)
POPULATION_SOURCES := $(call included,src/native/fitting/population.elisa)
.PHONY: population
population: $(POPULATION) build/elisa_population.h

$(POPULATION): build/population.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES) -lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

# A header whose settings are Elisa Learn's takes them from the header of Elisa Learn's own library. $(1) is the header, of
# which the compiler wrote $(1).part.
define LEARN_HEADER
awk '/^typedef struct ElisaLearn/ { next } /^struct ElisaLearn/ { skipped = 1 } !skipped { print } /^};/ { skipped = 0 } \
	/^#include <stdint.h>/ { print "\n#include \"elisa_learn_networks.h\"" }' "$(1).part" > "$(1)"
rm "$(1).part"
endef

build/population%o build/elisa_population%h: $(POPULATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -O2 -emit obj \
		-o build/population.o -header build/elisa_population.h.part "$<"
	$(call LEARN_HEADER,build/elisa_population.h)

# One network that several processes train over blocks. Its gradients are added up as the transport adds them, without
# fusing a product and a sum.
BLOCKS := src/elisa_le_distributed/_blocks$(EXTENSION)
BLOCK_SOURCES := $(call included,src/native/blocks/blocks.elisa)
.PHONY: blocks
blocks: $(BLOCKS) build/elisa_blocks.h

$(BLOCKS): build/blocks.o
	$(CC) -shared -o "$@" "$<" $(SYSTEM_LIBRARIES) -lm -lpthread $(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-framework Accelerate)

build/blocks%o build/elisa_blocks%h: $(BLOCK_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit obj \
		-o build/blocks.o -header build/elisa_blocks.h.part "$<"
	$(call LEARN_HEADER,build/elisa_blocks.h)

# Processes that call each other's collectives, train one of Elisa Learn's networks, or share a population of them, from
# programs in Elisa alone.
build/shared_networks: $(call included,tests/native/shared_networks.elisa)
build/shared_populations: $(call included,tests/native/shared_populations.elisa)
build/watched_population: $(call included,tests/native/watched_population.elisa)
build/joined_group: $(call included,tests/native/joined_group.elisa)
build/restarted_training: $(call included,tests/native/restarted_training.elisa)
build/joined_group build/shared_networks build/shared_populations build/watched_population build/restarted_training: build/%: tests/native/%.elisa $(COMPILER_STAMP)
	mkdir -p build
	"$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit exe \
		$(if $(filter Darwin,$(shell uname -s 2>/dev/null)),-link "-framework Accelerate") -o "$@" "$<"

# Groups whose every process has a machine of its own: containers on a network that no other computer reaches. The
# programs hold all they need, so nothing is fetched. `run.sh` says so where no Docker answers, and that is no success.
MACHINE ?= $(if $(filter x86_64 amd64,$(shell uname -m 2>/dev/null)),x86_64,aarch64)
MACHINES := build/machines/$(MACHINE)
MACHINE_CC := $(ZIG) cc -target $(MACHINE)-linux-musl -static -O2 -Wall -Wextra -Werror -Ibuild -Ibuild/machines
MACHINE_ELISA = ELISA_STAGE1_PIC=1 "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -O2 -target-triple $(MACHINE)-unknown-linux-gnu -emit obj
MACHINE_COMMON := tests/machines/machine.h tests/machines/small_library.c
# Elisa Learn's library for the containers' system, built here so that its checkout stays as it is.
MACHINE_LEARN := $(MACHINES)/elisa_learn.o $(MACHINES)/elisa_learn_networks.o
LEARN_SOURCES := $(call included,$(CORE)/src/interface/elisa_learn.elisa)
LEARN_NETWORK_SOURCES := $(call included,$(CORE)/src/interface/elisa_learn_networks.elisa)

.PHONY: test-machines
test-machines: $(foreach program,group ridge population blocks ridge_train network,$(MACHINES)/$(program))
	sh tests/machines/run.sh "$(MACHINES)" $(MACHINE_TESTS)

$(MACHINES)/transport.o: $(NATIVE_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -o "$@" src/native/transport.elisa

$(MACHINES)/ridge_fit.o: $(FITTING_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/ridge_train.o: $(TRAINER_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/population.o: $(POPULATION_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -o "$@" "$<"

$(MACHINES)/blocks.o: $(BLOCK_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/elisa_learn.o: $(LEARN_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -fstrict-fp -o "$@" "$<"

$(MACHINES)/elisa_learn_networks.o: $(LEARN_NETWORK_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	$(MACHINE_ELISA) -o "$@" "$<"

build/machines/elisa_learn.h: $(LEARN_SOURCES) $(COMPILER_STAMP)
	mkdir -p "$(@D)"
	"$(ELISAC)" -emit header -o "$@" "$<"

build/machines/elisa_learn_networks.h: $(LEARN_NETWORK_SOURCES) $(COMPILER_STAMP)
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

RIDGE_MODULE_SOURCES := $(call included,src/native/ridge.elisa)
$(RIDGE_MODULE): $(RIDGE_MODULE_SOURCES) $(COMPILER_STAMP)
	mkdir -p build
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -I "$(CORE)/src" -Wnever-leak=strict -fstrict-fp -O2 -emit pymodule-so -o "build/$(@F)" "$<"
	cp "build/$(notdir $(RIDGE_STUB))" "$(RIDGE_STUB)"
	cp "build/$(@F)" "$@"

include cross.mk
