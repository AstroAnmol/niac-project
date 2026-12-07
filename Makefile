# TODO: Move `libmongoclient.a` to /usr/local/lib so this can work on production servers
#

CC := g++ # This is the main compiler
# CC := clang --analyze # and comment out the linker last line for sanity
SRCDIR := src
BUILDDIR := build
TARGET := bin/runner
SWEEP := bin/boom_sweep

SRCEXT := cpp
SOURCES := $(shell find $(SRCDIR) -type f -name *.$(SRCEXT))
OBJECTS := $(patsubst $(SRCDIR)/%,$(BUILDDIR)/%,$(SOURCES:.$(SRCEXT)=.o))
# everything except main.o, shared by the runner, the boom sweep and the tests
LIB_OBJECTS := $(filter-out $(BUILDDIR)/main.o, $(OBJECTS))
CFLAGS := -O3 -std=c++17 # -Wall
OS := $(shell uname -s)
ifneq ($(OS),Darwin)
	CFLAGS += -fopenmp
endif

INC := -I include -I include/boost_1_91_0

all: $(TARGET) $(SWEEP)

$(TARGET): $(OBJECTS)
	@mkdir -p bin
	@echo " Linking..."
	@echo " $(CC) $(CFLAGS) $^ -o $(TARGET) $(LIB)"; $(CC) $(CFLAGS) $^ -o $(TARGET) $(LIB)

# Boom length/angle sweep (see sweep_config.json and run_boom_sweep.py)
$(SWEEP): $(LIB_OBJECTS) tools/boom_sweep.cpp
	@mkdir -p bin
	$(CC) $(CFLAGS) $(INC) tools/boom_sweep.cpp $(LIB_OBJECTS) -o $(SWEEP) $(LIB)

$(BUILDDIR)/%.o: $(SRCDIR)/%.$(SRCEXT)
	@mkdir -p $(BUILDDIR)
	@echo " $(CC) $(CFLAGS) $(INC) -c -o $@ $<"; $(CC) $(CFLAGS) $(INC) -c -o $@ $<

clean:
	@echo " Cleaning...";
	@echo " $(RM) -r $(BUILDDIR) $(TARGET) $(SWEEP)"; $(RM) -r $(BUILDDIR) $(TARGET) $(SWEEP)

# Tests
test_detection: $(LIB_OBJECTS) test/test_detection.cpp
	@mkdir -p bin
	$(CC) $(CFLAGS) $(INC) test/test_detection.cpp $(LIB_OBJECTS) -o bin/test_detection $(LIB)

# Checks that the fast shell search finds exactly the same hits as a full step-by-step scan
test_fast_scan: $(LIB_OBJECTS) test/test_fast_scan.cpp
	@mkdir -p bin
	$(CC) $(CFLAGS) $(INC) test/test_fast_scan.cpp $(LIB_OBJECTS) -o bin/test_fast_scan $(LIB)

# Spikes
ticket:
 # $(CC) $(CFLAGS) spikes/ticket.cpp $(INC) $(LIB) -o bin/ticket

.PHONY: all clean test_detection test_fast_scan
