.DELETE_ON_ERROR:

ELISAC ?= elisac-stage1
PYTHON ?= python3
# The core library this one trains with: a checkout beside this one by default.
CORE ?= ../elisa-latent-equilibrium

NATIVE_SOURCES := $(wildcard src/native/*.elisa)
# Python loads the transport with ctypes: a .dylib on macOS and a .so on Linux.
TRANSPORT := src/elisa_le_distributed/_transport$(if $(filter Darwin,$(shell uname -s)),.dylib,.so)

$(TRANSPORT): build/transport.o
	$(CC) -shared -o "$@" "$<"

# The transport's entry file includes every other native source.
build/transport.o: $(NATIVE_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" src/native/group.elisa

.PHONY: test
test: $(TRANSPORT)
	PYTHONPATH="src:$(CORE)/src$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -m unittest discover -s tests -v

.PHONY: clean
clean:
	rm -rf build $(TRANSPORT)
